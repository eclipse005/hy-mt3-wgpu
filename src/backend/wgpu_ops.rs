pub fn shader_source() -> String {
    format!(
        "{}\n{}\n{}",
        super::wgsl_common::HALF_TO_F32,
        super::wgsl_common::F32_TO_F16,
        r#"
// 所有 per-token 张量都是 [tokens][stride] 连续布局，token 索引走 workgroup_id.y。
struct Params {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input0: array<u32>;
@group(0) @binding(2) var<storage, read> input1: array<u32>;
@group(0) @binding(3) var<storage, read> weight: array<u32>;
@group(0) @binding(4) var<storage, read_write> output0: array<u32>;
@group(0) @binding(5) var<storage, read_write> output1: array<u32>;
@group(0) @binding(6) var<storage, read> rope_table: array<u32>;
@group(0) @binding(7) var<storage, read_write> scores: array<f32>;
var<workgroup> shared_max: array<f32, 64>;
var<workgroup> shared_sum: array<f32, 256>;

fn f32_at(index: u32) -> f32 {
    return bitcast<f32>(input0[index]);
}

fn f32_weight(index: u32) -> f32 {
    return bitcast<f32>(weight[index]);
}

fn as_f32(bits: u32) -> f32 {
    return bitcast<f32>(bits);
}

fn kv_f32(element: u32) -> f32 {
    let word = input1[element >> 1u];
    let bits = (word >> ((element & 1u) * 16u)) & 0xffffu;
    return half_to_f32(bits);
}

// params: a=dim, b=eps_bits, g=token stride
@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let base = group.y * params.g;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let value = f32_at(base + i);
        local_sum += value * value;
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
    for (var i = lane; i < dim; i += 256u) {
        output0[base + i] = bitcast<u32>(f32_at(base + i) * inv * f32_weight(i));
    }
}

// params: a=dim, b=eps_bits, g=token stride
@compute @workgroup_size(256, 1, 1)
fn residual_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let base = group.y * params.g;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let value = f32_at(base + i) + bitcast<f32>(input1[base + i]);
        local_sum += value * value;
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
    for (var i = lane; i < dim; i += 256u) {
        let value = f32_at(base + i) + bitcast<f32>(input1[base + i]);
        output0[base + i] = bitcast<u32>(value);
        output1[base + i] = bitcast<u32>(value * inv * f32_weight(i));
    }
}

// params: a=head_dim | heads<<16, c=position0, d=theta_bits, e=eps_bits,
//         f=token 段内偏移, g=input token stride, h=output token stride
fn rope_value(base: u32, lane: u32, half: u32, position: u32) -> f32 {
    if (lane < half) {
        let table = (position * half + lane) * 2u;
        let cosine = bitcast<f32>(rope_table[table]);
        let sine = bitcast<f32>(rope_table[table + 1u]);
        return f32_at(base + lane) * cosine - f32_at(base + lane + half) * sine;
    }
    let pair = lane - half;
    let table = (position * half + pair) * 2u;
    let cosine = bitcast<f32>(rope_table[table]);
    let sine = bitcast<f32>(rope_table[table + 1u]);
    return f32_at(base + pair + half) * cosine + f32_at(base + pair) * sine;
}

@compute @workgroup_size(128, 1, 1)
fn rope_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a & 0xffffu;
    let heads = params.a >> 16u;
    let head = group.x;
    if (head >= heads) { return; }
    let token = group.y;
    let position = params.c + token;
    let base = token * params.g + params.f + head * dim;
    let out_base = token * params.h + head * dim;
    let half = dim / 2u;
    var local_sum = 0.0;
    for (var j = lane; j < dim; j += 128u) {
        let value = rope_value(base, j, half, position);
        local_sum += value * value;
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.e));
    for (var j = lane; j < dim; j += 128u) {
        output0[out_base + j] = bitcast<u32>(rope_value(base, j, half, position) * inv * f32_weight(j));
    }
}

// params: a=head_dim, b=kv_heads, c=capacity, d=position0,
//         e=key token stride, f=value 段内偏移, g=input1 token stride
@compute @workgroup_size(64, 1, 1)
fn kv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    let token = gid.y;
    let dim = params.a;
    let heads = params.b;
    let pairs_per_head = dim / 2u;
    if (pair >= pairs_per_head * heads) { return; }
    let position = params.d + token;
    let head = pair / pairs_per_head;
    let lane = (pair % pairs_per_head) * 2u;
    let index0 = token * params.e + head * dim + lane;
    let v_base = token * params.g + params.f + head * dim + lane;
    let index1 = index0 + 1u;
    let stride = params.c * dim;
    let offset = head * stride + position * dim + lane;
    let packed_offset = offset / 2u;
    let key = f32_to_f16_bits(bitcast<f32>(input0[index0]))
            | (f32_to_f16_bits(bitcast<f32>(input0[index1])) << 16u);
    let value = f32_to_f16_bits(bitcast<f32>(input1[v_base]))
              | (f32_to_f16_bits(bitcast<f32>(input1[v_base + 1u])) << 16u);
    let region = heads * stride / 2u;
    output0[packed_offset] = key;
    output0[region + packed_offset] = value;
}

// params: a=head_dim, b=heads, c=kv_heads, d=capacity, e=position0,
//         f=query token stride, g=score token stride
@compute @workgroup_size(64, 1, 1)
fn attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x;
    let token = group.y;
    let dim = params.a;
    let heads = params.b;
    if (head >= heads) { return; }
    let kv_heads = params.c;
    let group_size = heads / kv_heads;
    let kv_head = head / group_size;
    let last = params.e + token;
    let stride = params.d * dim;
    let cache_base = kv_head * stride;
    let value_base = kv_heads * stride + cache_base;
    let query_base = token * params.f + head * dim;
    let score_base = (token * heads + head) * params.d;
    let scale = 1.0 / sqrt(f32(dim));
    var local_max = -3.402823466e38;
    for (var position = lane; position <= last; position += 64u) {
        var dot = 0.0;
        for (var j = 0u; j < dim; j++) {
            dot += f32_at(query_base + j) * kv_f32(cache_base + position * dim + j);
        }
        let score = dot * scale;
        scores[score_base + position] = score;
        local_max = max(local_max, score);
    }
    shared_max[lane] = local_max;
    workgroupBarrier();
    for (var stride_reduce = 32u; stride_reduce > 0u; stride_reduce >>= 1u) {
        if (lane < stride_reduce) { shared_max[lane] = max(shared_max[lane], shared_max[lane + stride_reduce]); }
        workgroupBarrier();
    }
    var local_sum = 0.0;
    for (var position = lane; position <= last; position += 64u) {
        local_sum += exp(scores[score_base + position] - shared_max[0]);
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride_reduce = 32u; stride_reduce > 0u; stride_reduce >>= 1u) {
        if (lane < stride_reduce) { shared_sum[lane] += shared_sum[lane + stride_reduce]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / shared_sum[0];
    let out_base = token * params.f + head * dim;
    for (var output_lane = lane; output_lane < dim; output_lane += 64u) {
        var accumulator = 0.0;
        for (var position = 0u; position <= last; position++) {
            let weight = exp(scores[score_base + position] - shared_max[0]) * inv_sum;
            accumulator += weight * kv_f32(value_base + position * dim + output_lane);
        }
        output0[out_base + output_lane] = bitcast<u32>(accumulator);
    }
}

// params: a=ffn, g=output token stride（input stride = 2*g）
@compute @workgroup_size(64, 1, 1)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let token = gid.y;
    if (index >= params.a) { return; }
    let gate = bitcast<f32>(input0[token * 2u * params.g + index]);
    let up = bitcast<f32>(input0[token * 2u * params.g + params.a + index]);
    output0[token * params.g + index] = bitcast<u32>(gate / (1.0 + exp(-gate)) * up);
}
"#
    )
}
