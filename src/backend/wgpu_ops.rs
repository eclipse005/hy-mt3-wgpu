pub fn shader_source() -> String {
    format!(
        "{}{}\n{}",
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

var<workgroup> q_smem: array<vec2<f32>, 64>;
var<workgroup> shared_scores: array<f32, 64>;
var<workgroup> shared_max: array<f32, 64>;
var<workgroup> shared_sum: array<f32, 256>;
// 融合 kernel（single-pass norm / silu_mul / residual_norm + 量化）专用的工作组
// scratch。naga/SPIR-V 只给每个 entry point 实际引用到的 var<workgroup> 分配，
// 单个 kernel 不会因为别的 kernel 用了大数组而多占 smem。
var<workgroup> norm_buf: array<f32, 4096>;
var<workgroup> shared_amax_ops: array<f32, 256>;
var<workgroup> shared_max_ops: array<f32, 256>;
var<workgroup> shared_q_ops: array<i32, 256>;
var<workgroup> shared_d_ops: f32;
var<workgroup> shared_id_ops: f32;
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

// Rust/llama.cpp 的 round 是 ties-away-from-zero，WGSL round 是 ties-to-even，必须手写。
fn nearest_int(value: f32) -> i32 {
    let bits = bitcast<u32>(value + 12582912.0);
    return i32(bits & 0x007fffffu) - 0x00400000;
}

// params: a=dim, b=eps_bits, g=token stride
@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let base = group.y * params.g;
    if (dim <= 4096u) {
        // 单 pass：全局只读一遍，中间值缓存进 norm_buf，省掉第二遍全局读。
        var local_sum = 0.0;
        for (var i = lane; i < dim; i += 256u) {
            let v = f32_at(base + i);
            norm_buf[i] = v;
            local_sum += v * v;
        }
        shared_sum[lane] = local_sum;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
            workgroupBarrier();
        }
        let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
        for (var i = lane; i < dim; i += 256u) {
            output0[base + i] = bitcast<u32>(norm_buf[i] * inv * f32_weight(i));
        }
    } else {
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
}

// params: a=dim, b=eps_bits, g=token stride
@compute @workgroup_size(256, 1, 1)
fn residual_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let base = group.y * params.g;
    if (dim <= 4096u) {
        // 单 pass：hidden 和只算一遍，缓存进 norm_buf，省掉第二遍全局读。
        var local_sum = 0.0;
        for (var i = lane; i < dim; i += 256u) {
            let v = f32_at(base + i) + bitcast<f32>(input1[base + i]);
            output0[base + i] = bitcast<u32>(v);
            norm_buf[i] = v;
            local_sum += v * v;
        }
        shared_sum[lane] = local_sum;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
            workgroupBarrier();
        }
        let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
        for (var i = lane; i < dim; i += 256u) {
            output1[base + i] = bitcast<u32>(norm_buf[i] * inv * f32_weight(i));
        }
    } else {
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
    if (dim <= 128u) {
        // 单 pass：每个 lane 只调一次 rope_value，树归约出 inv 后直接写。
        var val = 0.0;
        if (lane < dim) {
            val = rope_value(base, lane, half, position);
        }
        shared_sum[lane] = val * val;
        workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
            workgroupBarrier();
        }
        let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.e));
        if (lane < dim) {
            output0[out_base + lane] = bitcast<u32>(val * inv * f32_weight(lane));
        }
    } else {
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
}

// 融合 rope_norm_k + kv_write：一次读完 qkv 里的 K/V，K 过 RoPE + per-head
// RMSNorm，然后 K/V 直接打成 F16 写进 kv_cache——省掉 key F32 中转 buffer、
// 一次全局往返和一次独立 dispatch。
// params: a=head_dim | kv_heads<<16, b=capacity, c=position0,
//         d=query_size（K 在 token 内的偏移；V = d + kv_heads*dim）,
//         e=eps_bits, f=qkv token stride（input0 = qkv）
@compute @workgroup_size(128, 1, 1)
fn rope_kv_write(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a & 0xffffu;
    let kv_heads = params.a >> 16u;
    let head = group.x;
    if (head >= kv_heads) { return; }
    let token = group.y;
    let position = params.c + token;
    let half = dim / 2u;
    let k_base = token * params.f + params.d + head * dim;
    let v_head_in = token * params.f + params.d + kv_heads * dim + head * dim;
    let stride_words = params.b * half;
    let region = kv_heads * stride_words;
    let kv_base = head * stride_words + position * half;
    if (dim <= 128u) {
        // 单 pass：每个 lane 算一次 rope_value，128-lane 树归约出 inv，复用
        // shared_sum 交换相邻的 normed K 再打包成 F16。
        var val = 0.0;
        if (lane < dim) {
            val = rope_value(k_base, lane, half, position);
        }
        shared_sum[lane] = val * val;
        workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
            workgroupBarrier();
        }
        let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.e));
        // 所有 lane 读走 shared_sum[0] 之后才能覆写它交换 normed K。
        workgroupBarrier();
        if (lane < dim) {
            shared_sum[lane] = val * inv * f32_weight(lane);
        }
        workgroupBarrier();
        if (lane < half) {
            let k_packed = f32_to_f16_bits(shared_sum[lane * 2u])
                | (f32_to_f16_bits(shared_sum[lane * 2u + 1u]) << 16u);
            let v_packed = f32_to_f16_bits(f32_at(v_head_in + lane * 2u))
                | (f32_to_f16_bits(f32_at(v_head_in + lane * 2u + 1u)) << 16u);
            output0[kv_base + lane] = k_packed;
            output0[region + kv_base + lane] = v_packed;
        }
    } else {
        var local_sum = 0.0;
        for (var j = lane; j < dim; j += 128u) {
            let value = rope_value(k_base, j, half, position);
            local_sum += value * value;
        }
        shared_sum[lane] = local_sum;
        workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
            workgroupBarrier();
        }
        let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.e));
        for (var j = lane; j < half; j += 128u) {
            let k0 = rope_value(k_base, j * 2u, half, position) * inv * f32_weight(j * 2u);
            let k1 = rope_value(k_base, j * 2u + 1u, half, position) * inv * f32_weight(j * 2u + 1u);
            let v0 = f32_at(v_head_in + j * 2u);
            let v1 = f32_at(v_head_in + j * 2u + 1u);
            output0[kv_base + j] = f32_to_f16_bits(k0) | (f32_to_f16_bits(k1) << 16u);
            output0[region + kv_base + j] = f32_to_f16_bits(v0) | (f32_to_f16_bits(v1) << 16u);
        }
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

// ==== 融合 silu_mul + 激活量化 ====
// 绑定：input0 = gate_up（token stride = 2*params.a，gate [0..a)，up [a..2a)），
//       output0 = activation_scratch。params: a = ffn。
// 归约 / 打包逻辑与 wgpu_activation 的对应 kernel 逐位一致。

@compute @workgroup_size(32, 1, 1)
fn silu_mul_q8_0(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let ffn = params.a;
    let block = group.x;
    let token = group.y;
    let in_base = token * 2u * ffn + block * 32u + lane;
    let gate = f32_at(in_base);
    let up = f32_at(in_base + ffn);
    let value = gate / (1.0 + exp(-gate)) * up;
    shared_amax_ops[lane] = abs(value);
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            shared_amax_ops[lane] = max(shared_amax_ops[lane], shared_amax_ops[lane + stride]);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let d = shared_amax_ops[0] / 127.0;
        shared_id_ops = select(0.0, 1.0 / d, d != 0.0);
        // pack2x16float 在本驱动上不是 RTNE，与 Rust f16::from_f32 不一致，改用显式转换。
        shared_d_ops = half_to_f32(f32_to_f16_bits(d));
    }
    workgroupBarrier();
    let scaled = value * shared_id_ops;
    let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
    shared_q_ops[lane] = clamp(i32(rounded), -127, 127);
    workgroupBarrier();
    let packed_base = token * (ffn / 32u) * 12u + block * 12u;
    if (lane == 0u) {
        output0[packed_base] = bitcast<u32>(shared_d_ops);
    }
    if (lane < 8u) {
        let idx = lane * 4u;
        let b0 = u32(shared_q_ops[idx + 0u]) & 0xffu;
        let b1 = u32(shared_q_ops[idx + 1u]) & 0xffu;
        let b2 = u32(shared_q_ops[idx + 2u]) & 0xffu;
        let b3 = u32(shared_q_ops[idx + 3u]) & 0xffu;
        output0[packed_base + 4u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn silu_mul_q8_k_q4k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let ffn = params.a;
    let blocks = ffn / 256u;
    let block = group.x;
    let token = group.y;
    let in_base = token * 2u * ffn + block * 256u + lane * 4u;
    let g0 = f32_at(in_base + 0u);
    let g1 = f32_at(in_base + 1u);
    let g2 = f32_at(in_base + 2u);
    let g3 = f32_at(in_base + 3u);
    let u0 = f32_at(in_base + ffn + 0u);
    let u1 = f32_at(in_base + ffn + 1u);
    let u2 = f32_at(in_base + ffn + 2u);
    let u3 = f32_at(in_base + ffn + 3u);
    let v0 = g0 / (1.0 + exp(-g0)) * u0;
    let v1 = g1 / (1.0 + exp(-g1)) * u1;
    let v2 = g2 / (1.0 + exp(-g2)) * u2;
    let v3 = g3 / (1.0 + exp(-g3)) * u3;
    var amax = abs(v0);
    var max_v = v0;
    if (abs(v1) > amax) { amax = abs(v1); max_v = v1; }
    if (abs(v2) > amax) { amax = abs(v2); max_v = v2; }
    if (abs(v3) > amax) { amax = abs(v3); max_v = v3; }
    shared_amax_ops[lane] = amax;
    shared_max_ops[lane] = max_v;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {
            shared_amax_ops[lane] = shared_amax_ops[lane + stride];
            shared_max_ops[lane] = shared_max_ops[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        if (shared_amax_ops[0] != 0.0) {
            shared_id_ops = -127.0 / shared_max_ops[0];
            shared_d_ops = 1.0 / shared_id_ops;
        } else {
            shared_id_ops = 0.0;
            shared_d_ops = 0.0;
        }
    }
    workgroupBarrier();
    let id = shared_id_ops;
    let q0 = clamp(nearest_int(v0 * id), -128, 127);
    let q1 = clamp(nearest_int(v1 * id), -128, 127);
    let q2 = clamp(nearest_int(v2 * id), -128, 127);
    let q3 = clamp(nearest_int(v3 * id), -128, 127);
    shared_q_ops[lane] = q0 + q1 + q2 + q3;
    workgroupBarrier();
    let packed_base = (token * blocks + block) * 76u;
    let packed_q = (u32(q0) & 0xffu)
        | ((u32(q1) & 0xffu) << 8u)
        | ((u32(q2) & 0xffu) << 16u)
        | ((u32(q3) & 0xffu) << 24u);
    output0[packed_base + 12u + lane] = packed_q;
    if (lane == 0u) {
        output0[packed_base] = bitcast<u32>(shared_d_ops);
    }
    if (lane < 8u) {
        // Q4_K 的子块是 32 元素：8 个 i32 和，与 kernel 的 bsum32 语义一一对应。
        let b = lane * 8u;
        let s = shared_q_ops[b + 0u] + shared_q_ops[b + 1u]
              + shared_q_ops[b + 2u] + shared_q_ops[b + 3u]
              + shared_q_ops[b + 4u] + shared_q_ops[b + 5u]
              + shared_q_ops[b + 6u] + shared_q_ops[b + 7u];
        output0[packed_base + 4u + lane] = bitcast<u32>(s);
    }
}

// Q6_K / IQ2_S / IQ3_S 的 dp4a kernel 不读 bsum（Q6_K 权重已用 q6_signed 就地
// 转换，无需校正项）：与 q4k 版唯一区别是不写 bsum4 / bsum32。
@compute @workgroup_size(64, 1, 1)
fn silu_mul_q8_k_nobsum(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let ffn = params.a;
    let blocks = ffn / 256u;
    let block = group.x;
    let token = group.y;
    let in_base = token * 2u * ffn + block * 256u + lane * 4u;
    let g0 = f32_at(in_base + 0u);
    let g1 = f32_at(in_base + 1u);
    let g2 = f32_at(in_base + 2u);
    let g3 = f32_at(in_base + 3u);
    let u0 = f32_at(in_base + ffn + 0u);
    let u1 = f32_at(in_base + ffn + 1u);
    let u2 = f32_at(in_base + ffn + 2u);
    let u3 = f32_at(in_base + ffn + 3u);
    let v0 = g0 / (1.0 + exp(-g0)) * u0;
    let v1 = g1 / (1.0 + exp(-g1)) * u1;
    let v2 = g2 / (1.0 + exp(-g2)) * u2;
    let v3 = g3 / (1.0 + exp(-g3)) * u3;
    var amax = abs(v0);
    var max_v = v0;
    if (abs(v1) > amax) { amax = abs(v1); max_v = v1; }
    if (abs(v2) > amax) { amax = abs(v2); max_v = v2; }
    if (abs(v3) > amax) { amax = abs(v3); max_v = v3; }
    shared_amax_ops[lane] = amax;
    shared_max_ops[lane] = max_v;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {
            shared_amax_ops[lane] = shared_amax_ops[lane + stride];
            shared_max_ops[lane] = shared_max_ops[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        if (shared_amax_ops[0] != 0.0) {
            shared_id_ops = -127.0 / shared_max_ops[0];
            shared_d_ops = 1.0 / shared_id_ops;
        } else {
            shared_id_ops = 0.0;
            shared_d_ops = 0.0;
        }
    }
    workgroupBarrier();
    let id = shared_id_ops;
    let q0 = clamp(nearest_int(v0 * id), -128, 127);
    let q1 = clamp(nearest_int(v1 * id), -128, 127);
    let q2 = clamp(nearest_int(v2 * id), -128, 127);
    let q3 = clamp(nearest_int(v3 * id), -128, 127);
    let packed_base = (token * blocks + block) * 76u;
    let packed_q = (u32(q0) & 0xffu)
        | ((u32(q1) & 0xffu) << 8u)
        | ((u32(q2) & 0xffu) << 16u)
        | ((u32(q3) & 0xffu) << 24u);
    output0[packed_base + 12u + lane] = packed_q;
    if (lane == 0u) {
        output0[packed_base] = bitcast<u32>(shared_d_ops);
    }
}

// ==== 融合 residual_norm + 激活量化 ====
// 绑定：input0 = hidden_in，input1 = projected，weight = norm 权重，
//       output0 = hidden_out，output1 = activation_scratch。
// params: a = dim（<= 4096，256 的倍数），b = eps_bits，g = token stride。
// Pass 1 与 single-pass residual_norm 相同：hidden 和只算一遍，缓存进 norm_buf。

@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_0(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let token = group.y;
    let base = token * params.g;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let v = f32_at(base + i) + bitcast<f32>(input1[base + i]);
        output0[base + i] = bitcast<u32>(v);
        norm_buf[i] = v;
        local_sum += v * v;
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
    let warp = lane / 32u;
    let wl = lane % 32u;
    let w_base = warp * 32u;
    let q8_blocks = dim / 32u;
    for (var chunk = 0u; chunk < dim; chunk += 256u) {
        let idx = chunk + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        shared_amax_ops[lane] = abs(value);
        workgroupBarrier();
        // 32-lane warp 内树归约：warp w 只碰自己的 32 项。
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (wl < stride) {
                shared_amax_ops[w_base + wl] = max(shared_amax_ops[w_base + wl], shared_amax_ops[w_base + wl + stride]);
            }
            workgroupBarrier();
        }
        let d_raw = shared_amax_ops[w_base] / 127.0;
        let id = select(0.0, 1.0 / d_raw, d_raw != 0.0);
        let scaled = value * id;
        let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
        shared_q_ops[lane] = clamp(i32(rounded), -127, 127);
        workgroupBarrier();
        let block = (chunk / 32u) + warp;
        let packed_base = token * q8_blocks * 12u + block * 12u;
        if (wl == 0u) {
            output1[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d_raw)));
        }
        if (wl < 8u) {
            let b0 = u32(shared_q_ops[w_base + wl * 4u + 0u]) & 0xffu;
            let b1 = u32(shared_q_ops[w_base + wl * 4u + 1u]) & 0xffu;
            let b2 = u32(shared_q_ops[w_base + wl * 4u + 2u]) & 0xffu;
            let b3 = u32(shared_q_ops[w_base + wl * 4u + 3u]) & 0xffu;
            output1[packed_base + 4u + wl] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        // 下一轮 chunk 复用 shared_amax_ops / shared_q_ops。
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_k_q4k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let token = group.y;
    let base = token * params.g;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let v = f32_at(base + i) + bitcast<f32>(input1[base + i]);
        output0[base + i] = bitcast<u32>(v);
        norm_buf[i] = v;
        local_sum += v * v;
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
    let q8k_blocks = dim / 256u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        shared_amax_ops[lane] = abs(value);
        shared_max_ops[lane] = value;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {
                shared_amax_ops[lane] = shared_amax_ops[lane + stride];
                shared_max_ops[lane] = shared_max_ops[lane + stride];
            }
            workgroupBarrier();
        }
        let amax0 = shared_amax_ops[0];
        let max0 = shared_max_ops[0];
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        shared_q_ops[lane] = clamp(nearest_int(value * id), -128, 127);
        workgroupBarrier();
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {
            output1[packed_base] = bitcast<u32>(d);
        }
        if (lane < 64u) {
            let b0 = u32(shared_q_ops[lane * 4u + 0u]) & 0xffu;
            let b1 = u32(shared_q_ops[lane * 4u + 1u]) & 0xffu;
            let b2 = u32(shared_q_ops[lane * 4u + 2u]) & 0xffu;
            let b3 = u32(shared_q_ops[lane * 4u + 3u]) & 0xffu;
            output1[packed_base + 12u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (lane < 8u) {
            var s = 0;
            for (var k = 0u; k < 32u; k++) {
                s += shared_q_ops[lane * 32u + k];
            }
            output1[packed_base + 4u + lane] = bitcast<u32>(s);
        }
        // 下一轮 blk 复用 shared_amax_ops / shared_max_ops / shared_q_ops。
        workgroupBarrier();
    }
}

// Q6_K / IQ2_S / IQ3_S 的 dp4a kernel 不读 bsum：与 q4k 版唯一区别是不写 bsum32。
@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_k_nobsum(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dim = params.a;
    let token = group.y;
    let base = token * params.g;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let v = f32_at(base + i) + bitcast<f32>(input1[base + i]);
        output0[base + i] = bitcast<u32>(v);
        norm_buf[i] = v;
        local_sum += v * v;
    }
    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
    let q8k_blocks = dim / 256u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        shared_amax_ops[lane] = abs(value);
        shared_max_ops[lane] = value;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {
                shared_amax_ops[lane] = shared_amax_ops[lane + stride];
                shared_max_ops[lane] = shared_max_ops[lane + stride];
            }
            workgroupBarrier();
        }
        let amax0 = shared_amax_ops[0];
        let max0 = shared_max_ops[0];
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        shared_q_ops[lane] = clamp(nearest_int(value * id), -128, 127);
        workgroupBarrier();
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {
            output1[packed_base] = bitcast<u32>(d);
        }
        if (lane < 64u) {
            let b0 = u32(shared_q_ops[lane * 4u + 0u]) & 0xffu;
            let b1 = u32(shared_q_ops[lane * 4u + 1u]) & 0xffu;
            let b2 = u32(shared_q_ops[lane * 4u + 2u]) & 0xffu;
            let b3 = u32(shared_q_ops[lane * 4u + 3u]) & 0xffu;
            output1[packed_base + 12u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        // 下一轮 blk 复用 shared_amax_ops / shared_max_ops / shared_q_ops。
        workgroupBarrier();
    }
}
"#
    )
}
