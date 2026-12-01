pub fn shader_source() -> String {
    format!(
        "{}\n{}",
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

var<workgroup> q_smem: array<vec2<f32>, 64>;
var<workgroup> shared_scores: array<f32, 64>;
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

// Online-softmax Flash Attention（不写全局 scores、不重算 exp、全硬件 unpack2x16float）。
// params: a=head_dim (<=128, 偶数), b=heads, c=kv_heads, d=capacity, e=position0,
//         f=query token stride, g=score token stride (未使用)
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
    let half_dim = dim / 2u;
    let stride_words = params.d * half_dim;
    let k_head_base = kv_head * stride_words;
    let v_head_base = kv_heads * stride_words + k_head_base;
    let query_base = token * params.f + head * dim;
    let scale = 1.0 / sqrt(f32(dim));

    if (lane < half_dim) {
        q_smem[lane] = vec2<f32>(
            f32_at(query_base + lane * 2u),
            f32_at(query_base + lane * 2u + 1u),
        );
    }
    workgroupBarrier();

    var running_max = -3.402823466e38;
    var running_sum = 0.0;
    var acc = vec2<f32>(0.0);

    for (var tile_start = 0u; tile_start <= last; tile_start += 64u) {
        let pos = tile_start + lane;
        var score = -3.402823466e38;
        if (pos <= last) {
            let k_base = k_head_base + pos * half_dim;
            var dot_val = 0.0;
            for (var j = 0u; j < half_dim; j++) {
                let k2 = unpack2x16float(input1[k_base + j]);
                dot_val += dot(q_smem[j], k2);
            }
            score = dot_val * scale;
        }
        shared_max[lane] = score;
        shared_scores[lane] = score;
        workgroupBarrier();

        for (var stride_reduce = 32u; stride_reduce > 0u; stride_reduce >>= 1u) {
            if (lane < stride_reduce) {
                shared_max[lane] = max(shared_max[lane], shared_max[lane + stride_reduce]);
            }
            workgroupBarrier();
        }

        let new_max = max(running_max, shared_max[0]);
        let rescale = select(0.0, exp(running_max - new_max), running_max > -3.0e38);
        let p = select(0.0, exp(shared_scores[lane] - new_max), pos <= last);
        shared_scores[lane] = p;
        shared_sum[lane] = p;
        workgroupBarrier();

        for (var stride_reduce = 32u; stride_reduce > 0u; stride_reduce >>= 1u) {
            if (lane < stride_reduce) {
                shared_sum[lane] += shared_sum[lane + stride_reduce];
            }
            workgroupBarrier();
        }

        running_sum = running_sum * rescale + shared_sum[0];
        running_max = new_max;
        acc = acc * rescale;

        if (lane < half_dim) {
            let tile_end = min(tile_start + 64u, last + 1u);
            for (var p_idx = tile_start; p_idx < tile_end; p_idx++) {
                let w = shared_scores[p_idx - tile_start];
                let v2 = unpack2x16float(input1[v_head_base + p_idx * half_dim + lane]);
                acc = fma(vec2<f32>(w), v2, acc);
            }
        }
        workgroupBarrier();
    }

    if (lane < half_dim) {
        let out2 = acc / running_sum;
        output0[query_base + lane * 2u] = bitcast<u32>(out2.x);
        output0[query_base + lane * 2u + 1u] = bitcast<u32>(out2.y);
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
