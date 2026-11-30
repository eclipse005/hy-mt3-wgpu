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

@compute @workgroup_size(64, 1, 1)
fn rms_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let dim = params.a;
    if (index >= dim) { return; }
    var sum = 0.0;
    for (var i = 0u; i < dim; i++) {
        let value = f32_at(i);
        sum += value * value;
    }
    let inv = 1.0 / sqrt(sum / f32(dim) + as_f32(params.b));
    output0[index] = bitcast<u32>(f32_at(index) * inv * f32_weight(index));
}

@compute @workgroup_size(64, 1, 1)
fn residual_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let dim = params.a;
    if (index >= dim) { return; }
    var sum = 0.0;
    for (var i = 0u; i < dim; i++) {
        let value = f32_at(i) + bitcast<f32>(input1[i]);
        sum += value * value;
    }
    let inv = 1.0 / sqrt(sum / f32(dim) + as_f32(params.b));
    let value = f32_at(index) + bitcast<f32>(input1[index]);
    output0[index] = bitcast<u32>(value);
    output1[index] = bitcast<u32>(value * inv * f32_weight(index));
}

@compute @workgroup_size(64, 1, 1)
fn rope_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let dim = params.a & 0xffffu;
    let heads = params.a >> 16u;
    if (index >= dim * heads) { return; }
    let head = index / dim;
    let lane = index % dim;
    let base = head * dim;
    let half = dim / 2u;
    let eps = as_f32(params.e);
    var sum = 0.0;
    for (var j = 0u; j < dim; j++) {
        var value = 0.0;
        if (j < half) {
            let table = (params.c * half + j) * 2u;
            let cosine = bitcast<f32>(rope_table[table]);
            let sine = bitcast<f32>(rope_table[table + 1u]);
            let left = f32_at(base + j);
            let right = f32_at(base + j + half);
            value = left * cosine - right * sine;
        } else {
            let pair = j - half;
            let table = (params.c * half + pair) * 2u;
            let cosine = bitcast<f32>(rope_table[table]);
            let sine = bitcast<f32>(rope_table[table + 1u]);
            let left = f32_at(base + pair);
            let right = f32_at(base + pair + half);
            value = right * cosine + left * sine;
        }
        sum += value * value;
    }
    let inv = 1.0 / sqrt(sum / f32(dim) + eps);
    var value = 0.0;
    if (lane < half) {
        let table = (params.c * half + lane) * 2u;
        let cosine = bitcast<f32>(rope_table[table]);
        let sine = bitcast<f32>(rope_table[table + 1u]);
        value = f32_at(base + lane) * cosine - f32_at(base + lane + half) * sine;
    } else {
        let pair = lane - half;
        let table = (params.c * half + pair) * 2u;
        let cosine = bitcast<f32>(rope_table[table]);
        let sine = bitcast<f32>(rope_table[table + 1u]);
        value = f32_at(base + pair + half) * cosine + f32_at(base + pair) * sine;
    }
    output0[index] = bitcast<u32>(value * inv * f32_weight(lane));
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
fn attention(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let dim = params.a;
    let heads = params.b;
    if (index >= dim * heads) { return; }
    let head = index / dim;
    let lane = index % dim;
    let kv_heads = params.c;
    let group = heads / kv_heads;
    let kv_head = head / group;
    let stride = params.d * dim;
    let cache_base = kv_head * stride;
    let value_base = kv_heads * stride + cache_base;
    let scale = 1.0 / sqrt(f32(dim));
    var max_score = -3.402823466e38;
    var sum = 0.0;
    var accumulator = 0.0;
    for (var position = 0u; position <= params.e; position++) {
        var dot = 0.0;
        for (var j = 0u; j < dim; j++) {
            dot += bitcast<f32>(input0[head * dim + j])
                 * kv_f32(cache_base + position * dim + j);
        }
        let score = dot * scale;
        let new_max = max(max_score, score);
        let alpha = exp(max_score - new_max);
        let probability = exp(score - new_max);
        accumulator = accumulator * alpha
                     + probability * kv_f32(value_base + position * dim + lane);
        sum = sum * alpha + probability;
        max_score = new_max;
    }
    output0[index] = bitcast<u32>(accumulator / sum);
}

@compute @workgroup_size(64, 1, 1)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.a) { return; }
    let gate = bitcast<f32>(input0[index]);
    let up = bitcast<f32>(input1[index]);
    output0[index] = bitcast<u32>(gate / (1.0 + exp(-gate)) * up);
}
"#
    )
}
