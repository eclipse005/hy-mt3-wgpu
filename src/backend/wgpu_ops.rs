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

var<workgroup> q_smem: array<vec2<f32>, 64>;
var<workgroup> shared_scores: array<f32, 64>;
var<workgroup> shared_max: array<f32, 64>;
var<workgroup> shared_sum: array<f32, 256>;
// attention_prefill 的分块 smem：32x65 K/V tile + 16x64 Q tile + 16x32 p + 16x16 归约。
var<workgroup> pf_kv_smem: array<u32, 2080>;
var<workgroup> pf_q_smem: array<vec2<f32>, 1024>;
var<workgroup> pf_p_smem: array<f32, 512>;
var<workgroup> pf_red_smem: array<f32, 256>;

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
//         f=query token stride, g=未使用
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

// Prefill 版 Tiled Flash Attention：BQ=16 个 query token x BKV=32 个 KV 位置。
// 一次 coalesced 装载的 K/V tile 被 16 个 query token 复用，prefill 的全局 K/V 读流量降 16 倍。
// uniformity：除 head 越界的 uniform return 外，所有 lane 都必须走满全部 workgroupBarrier。
// params: a=head_dim (<=128, 偶数), b=heads, c=kv_heads, d=capacity, e=position0,
//         f=query token stride, g=tokens（本 chunk 的 token 总数）
@compute @workgroup_size(256, 1, 1)
fn attention_prefill(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let head = group.x;
    let dim = params.a;
    let heads = params.b;
    if (head >= heads) { return; }

    let kv_heads = params.c;
    let group_size = heads / kv_heads;
    let kv_head = head / group_size;
    let half_dim = dim / 2u;
    let stride_words = params.d * half_dim;
    let k_head_base = kv_head * stride_words;
    let v_head_base = kv_heads * stride_words + k_head_base;
    let scale = 1.0 / sqrt(f32(dim));

    let wg_tok0 = group.y * 16u;
    let q_local = lid / 16u;
    let d_lane = lid % 16u;
    let tok = wg_tok0 + q_local;
    let valid_q = tok < params.g;
    let q_last = params.e + tok;
    // 组内最后一个有效 token 的因果上界（uniform，可安全作为循环边界）
    let max_tok = min(wg_tok0 + 15u, params.g - 1u);
    let max_last = params.e + max_tok;

    let ld_row = lid / 64u;
    let ld_j = lid % 64u;

    // Step 0: 协同装填 Q tile（16 行 x half_dim 列 vec2<f32>，4 轮 x 4 行 x 64 列）
    for (var s = 0u; s < 4u; s++) {
        let q_r = s * 4u + ld_row;
        let q_tok = wg_tok0 + q_r;
        if (ld_j < half_dim && q_tok < params.g) {
            let q_base = q_tok * params.f + head * dim;
            pf_q_smem[q_r * 64u + ld_j] = vec2<f32>(
                f32_at(q_base + ld_j * 2u),
                f32_at(q_base + ld_j * 2u + 1u),
            );
        }
    }
    workgroupBarrier();

    var running_max = -3.402823466e38;
    var running_sum = 0.0;
    var acc0 = vec2<f32>(0.0);
    var acc1 = vec2<f32>(0.0);
    var acc2 = vec2<f32>(0.0);
    var acc3 = vec2<f32>(0.0);

    for (var tile_start = 0u; tile_start <= max_last; tile_start += 32u) {
        let tile_len = min(32u, max_last + 1u - tile_start);

        // Step 1: coalesced 装载 K tile（256 线程 = 8 轮 x 4 行 x 64 列）
        for (var s = 0u; s < 8u; s++) {
            let p = s * 4u + ld_row;
            if (p < tile_len && ld_j < half_dim) {
                pf_kv_smem[p * 65u + ld_j] = input1[k_head_base + (tile_start + p) * half_dim + ld_j];
            }
        }
        workgroupBarrier();

        // Step 2: 每个 d_lane 算 2 个 KV 位置的分数（p0 = d_lane，p1 = d_lane + 16）
        let pos0 = tile_start + d_lane;
        let ok0 = valid_q && d_lane < tile_len && pos0 <= q_last;
        let pos1 = tile_start + d_lane + 16u;
        let ok1 = valid_q && (d_lane + 16u) < tile_len && pos1 <= q_last;
        var s0 = -3.402823466e38;
        var s1 = -3.402823466e38;
        if (ok0) {
            let q_row = q_local * 64u;
            let k_row = d_lane * 65u;
            var dot_val = 0.0;
            for (var j = 0u; j < half_dim; j++) {
                dot_val += dot(pf_q_smem[q_row + j], unpack2x16float(pf_kv_smem[k_row + j]));
            }
            s0 = dot_val * scale;
        }
        if (ok1) {
            let q_row = q_local * 64u;
            let k_row = (d_lane + 16u) * 65u;
            var dot_val = 0.0;
            for (var j = 0u; j < half_dim; j++) {
                dot_val += dot(pf_q_smem[q_row + j], unpack2x16float(pf_kv_smem[k_row + j]));
            }
            s1 = dot_val * scale;
        }

        // Step 3: 对 32 个分数做 16-lane online softmax 归约
        pf_red_smem[lid] = max(s0, s1);
        workgroupBarrier();
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (d_lane < stride) {
                pf_red_smem[lid] = max(pf_red_smem[lid], pf_red_smem[lid + stride]);
            }
            workgroupBarrier();
        }
        let tile_max = pf_red_smem[q_local * 16u];
        // 全组已读走 tile_max，随后覆写同一块 pf_red_smem 做求和归约，需要额外屏障防竞争。
        workgroupBarrier();
        let new_max = max(running_max, tile_max);
        let rescale = select(0.0, exp(running_max - new_max), running_max > -3.0e38);
        let w0 = select(0.0, exp(s0 - new_max), ok0);
        let w1 = select(0.0, exp(s1 - new_max), ok1);
        pf_p_smem[q_local * 32u + d_lane] = w0;
        pf_p_smem[q_local * 32u + d_lane + 16u] = w1;
        pf_red_smem[lid] = w0 + w1;
        workgroupBarrier();
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (d_lane < stride) {
                pf_red_smem[lid] += pf_red_smem[lid + stride];
            }
            workgroupBarrier();
        }
        running_sum = running_sum * rescale + pf_red_smem[q_local * 16u];
        running_max = new_max;
        acc0 *= rescale;
        acc1 *= rescale;
        acc2 *= rescale;
        acc3 *= rescale;

        // Step 4: 复用 pf_kv_smem 装载 V tile（Step 3 末已有屏障，K 读早已结束）
        for (var s = 0u; s < 8u; s++) {
            let p = s * 4u + ld_row;
            if (p < tile_len && ld_j < half_dim) {
                pf_kv_smem[p * 65u + ld_j] = input1[v_head_base + (tile_start + p) * half_dim + ld_j];
            }
        }
        workgroupBarrier();

        // Step 5: 按 p 权重把 V 累加进 acc0..acc3（j0..j3 = d_lane + {0,16,32,48}）
        let p_base = q_local * 32u;
        for (var p = 0u; p < tile_len; p++) {
            let w = pf_p_smem[p_base + p];
            let v_row = p * 65u;
            if (d_lane < half_dim) {
                acc0 = fma(vec2<f32>(w), unpack2x16float(pf_kv_smem[v_row + d_lane]), acc0);
            }
            if (d_lane + 16u < half_dim) {
                acc1 = fma(vec2<f32>(w), unpack2x16float(pf_kv_smem[v_row + d_lane + 16u]), acc1);
            }
            if (d_lane + 32u < half_dim) {
                acc2 = fma(vec2<f32>(w), unpack2x16float(pf_kv_smem[v_row + d_lane + 32u]), acc2);
            }
            if (d_lane + 48u < half_dim) {
                acc3 = fma(vec2<f32>(w), unpack2x16float(pf_kv_smem[v_row + d_lane + 48u]), acc3);
            }
        }
        workgroupBarrier();
    }

    // Step 6: 归一化并写回输出
    if (valid_q) {
        let inv_sum = 1.0 / running_sum;
        let out_base = tok * params.f + head * dim;
        if (d_lane < half_dim) {
            let o0 = acc0 * vec2<f32>(inv_sum);
            output0[out_base + d_lane * 2u] = bitcast<u32>(o0.x);
            output0[out_base + d_lane * 2u + 1u] = bitcast<u32>(o0.y);
        }
        if (d_lane + 16u < half_dim) {
            let o1 = acc1 * vec2<f32>(inv_sum);
            output0[out_base + (d_lane + 16u) * 2u] = bitcast<u32>(o1.x);
            output0[out_base + (d_lane + 16u) * 2u + 1u] = bitcast<u32>(o1.y);
        }
        if (d_lane + 32u < half_dim) {
            let o2 = acc2 * vec2<f32>(inv_sum);
            output0[out_base + (d_lane + 32u) * 2u] = bitcast<u32>(o2.x);
            output0[out_base + (d_lane + 32u) * 2u + 1u] = bitcast<u32>(o2.y);
        }
        if (d_lane + 48u < half_dim) {
            let o3 = acc3 * vec2<f32>(inv_sum);
            output0[out_base + (d_lane + 48u) * 2u] = bitcast<u32>(o3.x);
            output0[out_base + (d_lane + 48u) * 2u + 1u] = bitcast<u32>(o3.y);
        }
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
