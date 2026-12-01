pub fn shader_source() -> String {
    format!(
        "{}\n{}\n{}",
        super::wgsl_common::HALF_TO_F32,
        super::wgsl_common::F32_TO_F16,
        r#"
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

@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let value = f32_at(i);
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
        output0[i] = bitcast<u32>(f32_at(i) * inv * f32_weight(i));
    }
}

@compute @workgroup_size(256, 1, 1)
fn residual_norm(@builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let value = f32_at(i) + bitcast<f32>(input1[i]);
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
        let value = f32_at(i) + bitcast<f32>(input1[i]);
        output0[i] = bitcast<u32>(value);
        output1[i] = bitcast<u32>(value * inv * f32_weight(i));
    }
}

fn rope_value(base: u32, lane: u32, half: u32) -> f32 {
    if (lane < half) {
        let table = (params.c * half + lane) * 2u;
        let cosine = bitcast<f32>(rope_table[table]);
        let sine = bitcast<f32>(rope_table[table + 1u]);
        return f32_at(base + lane) * cosine - f32_at(base + lane + half) * sine;
    }
    let pair = lane - half;
    let table = (params.c * half + pair) * 2u;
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
    let base = head * dim;
    let half = dim / 2u;
    var local_sum = 0.0;
    for (var j = lane; j < dim; j += 128u) {
        let value = rope_value(base, j, half);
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
        output0[base + j] = bitcast<u32>(rope_value(base, j, half) * inv * f32_weight(j));
    }
}

@compute @workgroup_size(64, 1, 1)
fn kv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    let dim = params.a;
    let heads = params.b;
    let pairs_per_head = dim / 2u;
    if (pair >= pairs_per_head * heads) { return; }
    let head = pair / pairs_per_head;
    let lane = (pair % pairs_per_head) * 2u;
    let index0 = head * dim + lane;
    let index1 = index0 + 1u;
    let stride = params.c * dim;
    let offset = head * stride + params.d * dim + lane;
    let packed_offset = offset / 2u;
    let key = f32_to_f16_bits(bitcast<f32>(input0[index0]))
            | (f32_to_f16_bits(bitcast<f32>(input0[index1])) << 16u);
    let value = f32_to_f16_bits(bitcast<f32>(input1[index0]))
              | (f32_to_f16_bits(bitcast<f32>(input1[index1])) << 16u);
    let region = heads * stride / 2u;
    output0[packed_offset] = key;
    output0[region + packed_offset] = value;
}

@compute @workgroup_size(64, 1, 1)
fn attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x;
    let dim = params.a;
    let heads = params.b;
    if (head >= heads) { return; }
    let kv_heads = params.c;
    let group_size = heads / kv_heads;
    let kv_head = head / group_size;
    let stride = params.d * dim;
    let cache_base = kv_head * stride;
    let value_base = kv_heads * stride + cache_base;
    let score_base = head * params.d;
    let scale = 1.0 / sqrt(f32(dim));
    var local_max = -3.402823466e38;
    for (var position = lane; position <= params.e; position += 64u) {
        var dot = 0.0;
        for (var j = 0u; j < dim; j++) {
            dot += bitcast<f32>(input0[head * dim + j])
                 * kv_f32(cache_base + position * dim + j);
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
    for (var position = lane; position <= params.e; position += 64u) {
        local_sum += exp(scores[score_base + position] - shared_max[0]);
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride_reduce = 32u; stride_reduce > 0u; stride_reduce >>= 1u) {
        if (lane < stride_reduce) { shared_sum[lane] += shared_sum[lane + stride_reduce]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / shared_sum[0];
    for (var output_lane = lane; output_lane < dim; output_lane += 64u) {
        var accumulator = 0.0;
        for (var position = 0u; position <= params.e; position++) {
            let weight = exp(scores[score_base + position] - shared_max[0]) * inv_sum;
            accumulator += weight * kv_f32(value_base + position * dim + output_lane);
        }
        output0[head * dim + output_lane] = bitcast<u32>(accumulator);
    }
}

@compute @workgroup_size(64, 1, 1)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.a) { return; }
    let gate = bitcast<f32>(input0[index]);
    let up = bitcast<f32>(input0[params.b + index]);
    output0[index] = bitcast<u32>(gate / (1.0 + exp(-gate)) * up);
}
"#
    )
}
