//! Ops shader（RMSNorm / RoPE / KV 写入 / attention / 融合量化）。
//!
//! `shader_source_for(subgroups)` 生成两个变体：
//! - `subgroups = false`：与历史版本逐字节一致（smem 树形归约）。
//! - `subgroups = true`：WG 级归约换成「subgroup 内建归约 + 每 subgroup 1 个
//!   smem slot + 1 次屏障合并」，量化 kernel 的打包走 `subgroupShuffleXor`
//!   直写（掩码 < 16，对 sg_size = 16/32/64 都正确）。
//!   注意：不写 `enable subgroups;` —— naga 30 的 WGSL 前端直接报 "not yet
//!   implemented" 解析错误；subgroup builtins / 内建函数实际由 naga
//!   Capabilities::SUBGROUP 门控，wgpu 从设备的 Features::SUBGROUP 推导（见
//!   device.rs 的 required_features）。设备探测条件：
//!   `Features::SUBGROUP && subgroup_min_size >= 16 && subgroup_max_size <= 64`。
/// 仅测试使用（tests.rs 的 naga 校验）：非测试构建直接编译掉，避免
/// dead_code 告警。生产路径走 shader_source_for。
#[cfg(test)]
pub fn shader_source() -> String {
    shader_source_for(false)
}

pub fn shader_source_for(subgroups: bool) -> String {
    let mut s = String::with_capacity(40960);
    s.push_str(super::wgsl_common::HALF_TO_F32);
    s.push_str(super::wgsl_common::F32_TO_F16);
    s.push_str(PRELUDE);
    if subgroups {
        s.push_str(SUBGROUP_HELPERS);
    }
    push_norm_kernels(&mut s, subgroups);
    push_rope_kernels(&mut s, subgroups);
    s.push_str(KV_WRITE_SILU_MUL);
    push_attention(&mut s, subgroups);
    push_attention_prefill(&mut s, subgroups);
    push_silu_quant_kernels(&mut s, subgroups);
    push_residual_quant_kernels(&mut s, subgroups);
    s
}

const PRELUDE: &str = r#"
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
@group(0) @binding(7) var<storage, read_write> output2: array<u32>;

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
"#;

/// subgroup 变体专用的 WG 级 f32 求和 helper：subgroup 内 `subgroupAdd`，
/// sg_lane == 0 的 lane 把部分和写进 `shared_sum[lane / sg_size]`，一次屏障
/// 后串行读出（num_sgs = WG_SIZE / sg_size，最多 16）。所有 lane 必须以相同
/// 控制流调用；调用方如要复用 shared_sum，需在读完后再补一次屏障。
const SUBGROUP_HELPERS: &str = r#"
fn wg_subgroup_sum(value: f32, lane: u32, sg_lane: u32, sg_size: u32, num_sgs: u32) -> f32 {
    let sg_sum = subgroupAdd(value);
    if (sg_lane == 0u) {
        shared_sum[lane / sg_size] = sg_sum;
    }
    workgroupBarrier();
    var total_sum = 0.0;
    for (var k = 0u; k < num_sgs; k++) {
        total_sum += shared_sum[k];
    }
    return total_sum;
}
"#;

/// subgroup 声明后缀：仅在 subgroups 变体里追加（subgroup builtins 由设备
/// Features::SUBGROUP 推导的 naga capability 门控，见文件头注释）。
fn subgroup_params() -> &'static str {
    r#",
        @builtin(subgroup_size) sg_size: u32,
        @builtin(subgroup_invocation_id) sg_lane: u32"#
}

fn push_norm_kernels(s: &mut String, subgroups: bool) {
    let params = if subgroups { subgroup_params() } else { "" };
    if subgroups {
        s.push_str(&format!(
            r#"// params: a=dim, b=eps_bits, g=token stride
@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    let dim = params.a;
    let base = group.y * params.g;
    let num_sgs = 256u / sg_size;
    if (dim <= 4096u) {{
        // 单 pass：全局只读一遍，中间值缓存进 norm_buf，省掉第二遍全局读。
        var local_sum = 0.0;
        for (var i = lane; i < dim; i += 256u) {{
            let v = f32_at(base + i);
            norm_buf[i] = v;
            local_sum += v * v;
        }}
        let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.b));
        for (var i = lane; i < dim; i += 256u) {{
            output0[base + i] = bitcast<u32>(norm_buf[i] * inv * f32_weight(i));
        }}
    }} else {{
        var local_sum = 0.0;
        for (var i = lane; i < dim; i += 256u) {{
            let value = f32_at(base + i);
            local_sum += value * value;
        }}
        let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.b));
        for (var i = lane; i < dim; i += 256u) {{
            output0[base + i] = bitcast<u32>(f32_at(base + i) * inv * f32_weight(i));
        }}
    }}
}}

// params: a=dim, b=eps_bits, g=token stride
@compute @workgroup_size(256, 1, 1)
fn residual_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    let dim = params.a;
    let base = group.y * params.g;
    let num_sgs = 256u / sg_size;
    if (dim <= 4096u) {{
        // 单 pass：hidden 和只算一遍，缓存进 norm_buf，省掉第二遍全局读。
        var local_sum = 0.0;
        for (var i = lane; i < dim; i += 256u) {{
            let v = f32_at(base + i) + bitcast<f32>(input1[base + i]);
            output0[base + i] = bitcast<u32>(v);
            norm_buf[i] = v;
            local_sum += v * v;
        }}
        let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.b));
        for (var i = lane; i < dim; i += 256u) {{
            output1[base + i] = bitcast<u32>(norm_buf[i] * inv * f32_weight(i));
        }}
    }} else {{
        var local_sum = 0.0;
        for (var i = lane; i < dim; i += 256u) {{
            let value = f32_at(base + i) + bitcast<f32>(input1[base + i]);
            local_sum += value * value;
        }}
        let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.b));
        for (var i = lane; i < dim; i += 256u) {{
            let value = f32_at(base + i) + bitcast<f32>(input1[base + i]);
            output0[base + i] = bitcast<u32>(value);
            output1[base + i] = bitcast<u32>(value * inv * f32_weight(i));
        }}
    }}
}}

"#
        ));
    } else {
        s.push_str(
            r#"// params: a=dim, b=eps_bits, g=token stride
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

"#,
        );
    }
}

fn push_rope_kernels(s: &mut String, subgroups: bool) {
    let params = if subgroups { subgroup_params() } else { "" };
    // rope_value 与两个变体无关。
    s.push_str(
        r#"// params: a=head_dim | heads<<16, c=position0, d=theta_bits, e=eps_bits,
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

"#,
    );
    if subgroups {
        s.push_str(&format!(
            r#"@compute @workgroup_size(128, 1, 1)
fn rope_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    let dim = params.a & 0xffffu;
    let heads = params.a >> 16u;
    let head = group.x;
    if (head >= heads) {{ return; }}
    let token = group.y;
    let position = params.c + token;
    let base = token * params.g + params.f + head * dim;
    let out_base = token * params.h + head * dim;
    let half = dim / 2u;
    let num_sgs = 128u / sg_size;
    if (dim <= 128u) {{
        // 单 pass：每个 lane 只调一次 rope_value，subgroup 归约出 inv 后直接写。
        var val = 0.0;
        if (lane < dim) {{
            val = rope_value(base, lane, half, position);
        }}
        let total_sum = wg_subgroup_sum(val * val, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.e));
        if (lane < dim) {{
            output0[out_base + lane] = bitcast<u32>(val * inv * f32_weight(lane));
        }}
    }} else {{
        var local_sum = 0.0;
        for (var j = lane; j < dim; j += 128u) {{
            let value = rope_value(base, j, half, position);
            local_sum += value * value;
        }}
        let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.e));
        for (var j = lane; j < dim; j += 128u) {{
            output0[out_base + j] = bitcast<u32>(rope_value(base, j, half, position) * inv * f32_weight(j));
        }}
    }}
}}

// 融合 rope_norm_k + kv_write：一次读完 qkv 里的 K/V，K 过 RoPE + per-head
// RMSNorm，然后 K/V 直接打成 F16 写进 kv_cache——省掉 key F32 中转 buffer、
// 一次全局往返和一次独立 dispatch。
// params: a=head_dim | kv_heads<<16, b=capacity, c=position0,
//         d=query_size（K 在 token 内的偏移；V = d + kv_heads*dim）,
//         e=eps_bits, f=qkv token stride（input0 = qkv）
@compute @workgroup_size(128, 1, 1)
fn rope_kv_write(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    let dim = params.a & 0xffffu;
    let kv_heads = params.a >> 16u;
    let head = group.x;
    if (head >= kv_heads) {{ return; }}
    let token = group.y;
    let position = params.c + token;
    let half = dim / 2u;
    let k_base = token * params.f + params.d + head * dim;
    let v_head_in = token * params.f + params.d + kv_heads * dim + head * dim;
    let stride_words = params.b * half;
    let region = kv_heads * stride_words;
    let kv_base = head * stride_words + position * half;
    let num_sgs = 128u / sg_size;
    if (dim <= 128u) {{
        // 单 pass：每个 lane 算一次 rope_value，subgroup 归约出 inv，复用
        // shared_sum 交换相邻的 normed K 再打包成 F16。
        var val = 0.0;
        if (lane < dim) {{
            val = rope_value(k_base, lane, half, position);
        }}
        let total_sum = wg_subgroup_sum(val * val, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.e));
        // 所有 lane 读走 shared_sum[0..num_sgs) 之后才能覆写它交换 normed K。
        workgroupBarrier();
        if (lane < dim) {{
            shared_sum[lane] = val * inv * f32_weight(lane);
        }}
        workgroupBarrier();
        if (lane < half) {{
            let k_packed = f32_to_f16_bits(shared_sum[lane * 2u])
                | (f32_to_f16_bits(shared_sum[lane * 2u + 1u]) << 16u);
            let v_packed = f32_to_f16_bits(f32_at(v_head_in + lane * 2u))
                | (f32_to_f16_bits(f32_at(v_head_in + lane * 2u + 1u)) << 16u);
            output0[kv_base + lane] = k_packed;
            output0[region + kv_base + lane] = v_packed;
        }}
    }} else {{
        var local_sum = 0.0;
        for (var j = lane; j < dim; j += 128u) {{
            let value = rope_value(k_base, j, half, position);
            local_sum += value * value;
        }}
        let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
        let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.e));
        for (var j = lane; j < half; j += 128u) {{
            let k0 = rope_value(k_base, j * 2u, half, position) * inv * f32_weight(j * 2u);
            let k1 = rope_value(k_base, j * 2u + 1u, half, position) * inv * f32_weight(j * 2u + 1u);
            let v0 = f32_at(v_head_in + j * 2u);
            let v1 = f32_at(v_head_in + j * 2u + 1u);
            output0[kv_base + j] = f32_to_f16_bits(k0) | (f32_to_f16_bits(k1) << 16u);
            output0[region + kv_base + j] = f32_to_f16_bits(v0) | (f32_to_f16_bits(v1) << 16u);
        }}
    }}
}}

"#
        ));
    } else {
        s.push_str(
            r#"@compute @workgroup_size(128, 1, 1)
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

"#,
        );
    }
}

/// kv_write 与未融合的 silu_mul：两个变体完全相同（无归约）。
const KV_WRITE_SILU_MUL: &str = r#"// params: a=head_dim, b=kv_heads, c=capacity, d=position0,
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

// Online-softmax Flash Attention（不写全局 scores、不重算 exp、全硬件 unpack2x16float）。
// params: a=head_dim (<=128, 偶数), b=heads, c=kv_heads, d=capacity, e=position0,
//         f=query token stride, g=未使用
"#;

fn push_attention(s: &mut String, subgroups: bool) {
    if subgroups {
        s.push_str(&format!(
            r#"@compute @workgroup_size(64, 1, 1)
fn attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{}) {{
    let head = group.x;
    let token = group.y;
    let dim = params.a;
    let heads = params.b;
    if (head >= heads) {{ return; }}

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
    let num_sgs = 64u / sg_size;

    if (lane < half_dim) {{
        q_smem[lane] = vec2<f32>(
            f32_at(query_base + lane * 2u),
            f32_at(query_base + lane * 2u + 1u),
        );
    }}
    workgroupBarrier();

    var running_max = -3.402823466e38;
    var running_sum = 0.0;
    var acc = vec2<f32>(0.0);

    for (var tile_start = 0u; tile_start <= last; tile_start += 64u) {{
        let pos = tile_start + lane;
        var score = -3.402823466e38;
        if (pos <= last) {{
            let k_base = k_head_base + pos * half_dim;
            var dot_val = 0.0;
            for (var j = 0u; j < half_dim; j++) {{
                let k2 = unpack2x16float(input1[k_base + j]);
                dot_val += dot(q_smem[j], k2);
            }}
            score = dot_val * scale;
        }}
        // subgroup max：subgroupMax + 每 subgroup 1 slot，1 次屏障合并
        //（num_sgs <= 4）。
        let sg_m = subgroupMax(score);
        if (sg_lane == 0u) {{
            shared_max[lane / sg_size] = sg_m;
        }}
        workgroupBarrier();
        var m = -3.402823466e38;
        for (var k = 0u; k < num_sgs; k++) {{
            m = max(m, shared_max[k]);
        }}
        let new_max = max(running_max, m);
        let rescale = select(0.0, exp(running_max - new_max), running_max > -3.0e38);
        let p = select(0.0, exp(score - new_max), pos <= last);
        shared_scores[lane] = p;
        let sg_s = subgroupAdd(p);
        if (sg_lane == 0u) {{
            shared_sum[lane / sg_size] = sg_s;
        }}
        workgroupBarrier();
        var s = 0.0;
        for (var k = 0u; k < num_sgs; k++) {{
            s += shared_sum[k];
        }}

        running_sum = running_sum * rescale + s;
        running_max = new_max;
        acc = acc * rescale;

        if (lane < half_dim) {{
            let tile_end = min(tile_start + 64u, last + 1u);
            for (var p_idx = tile_start; p_idx < tile_end; p_idx++) {{
                let w = shared_scores[p_idx - tile_start];
                let v2 = unpack2x16float(input1[v_head_base + p_idx * half_dim + lane]);
                acc = fma(vec2<f32>(w), v2, acc);
            }}
        }}
        // 下一轮 tile 会覆写 shared_max / shared_sum / shared_scores。
        workgroupBarrier();
    }}

    if (lane < half_dim) {{
        let out2 = acc / running_sum;
        output0[query_base + lane * 2u] = bitcast<u32>(out2.x);
        output0[query_base + lane * 2u + 1u] = bitcast<u32>(out2.y);
    }}
}}

"#,
            subgroup_params()
        ));
    } else {
        s.push_str(
            r#"@compute @workgroup_size(64, 1, 1)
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

"#,
        );
    }
}

/// attention_prefill：Step 2 的 pf_q_smem 合并读循环与 Step 3/4 之间的屏障
/// 处理在两个变体里共用；Step 3 的 softmax 归约按 subgroups 选择。
fn push_attention_prefill(s: &mut String, subgroups: bool) {
    s.push_str(
        r#"// Prefill 版 Tiled Flash Attention：BQ=16 个 query token x BKV=32 个 KV 位置。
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

        // Step 2: 每个 d_lane 算 2 个 KV 位置的分数（p0 = d_lane，p1 = d_lane + 16）。
        // 合并成单循环：q 行向量只读一次 pf_q_smem，同时累积两个点积。
        let pos0 = tile_start + d_lane;
        let ok0 = valid_q && d_lane < tile_len && pos0 <= q_last;
        let pos1 = tile_start + d_lane + 16u;
        let ok1 = valid_q && (d_lane + 16u) < tile_len && pos1 <= q_last;
        var s0 = -3.402823466e38;
        var s1 = -3.402823466e38;
        if (ok0 && ok1) {
            let q_row = q_local * 64u;
            let k_row0 = d_lane * 65u;
            let k_row1 = (d_lane + 16u) * 65u;
            var dot0 = 0.0;
            var dot1 = 0.0;
            for (var j = 0u; j < half_dim; j++) {
                let qv = pf_q_smem[q_row + j];
                dot0 += dot(qv, unpack2x16float(pf_kv_smem[k_row0 + j]));
                dot1 += dot(qv, unpack2x16float(pf_kv_smem[k_row1 + j]));
            }
            s0 = dot0 * scale;
            s1 = dot1 * scale;
        } else if (ok0) {
            let q_row = q_local * 64u;
            let k_row0 = d_lane * 65u;
            var dot0 = 0.0;
            for (var j = 0u; j < half_dim; j++) {
                dot0 += dot(pf_q_smem[q_row + j], unpack2x16float(pf_kv_smem[k_row0 + j]));
            }
            s0 = dot0 * scale;
        } else if (ok1) {
            let q_row = q_local * 64u;
            let k_row1 = (d_lane + 16u) * 65u;
            var dot1 = 0.0;
            for (var j = 0u; j < half_dim; j++) {
                dot1 += dot(pf_q_smem[q_row + j], unpack2x16float(pf_kv_smem[k_row1 + j]));
            }
            s1 = dot1 * scale;
        }
"#,
    );
    if subgroups {
        // 注意：causal attention 里 pos0 < pos1，所以 ok1 蕴含 ok0；else if (ok1)
        // 只是防御分支。Step 3 零屏障：XOR 掩码 8/4/2/1 < 16 不会跨 16-lane 的
        // q_local 组（sg_size = 16/32/64 都正确）。
        s.push_str(
            r#"
        // Step 3: subgroup online softmax（XOR shuffle，零 smem 往返、零屏障）
        var tile_max = max(s0, s1);
        tile_max = max(tile_max, subgroupShuffleXor(tile_max, 8u));
        tile_max = max(tile_max, subgroupShuffleXor(tile_max, 4u));
        tile_max = max(tile_max, subgroupShuffleXor(tile_max, 2u));
        tile_max = max(tile_max, subgroupShuffleXor(tile_max, 1u));
        let new_max = max(running_max, tile_max);
        let rescale = select(0.0, exp(running_max - new_max), running_max > -3.0e38);
        let w0 = select(0.0, exp(s0 - new_max), ok0);
        let w1 = select(0.0, exp(s1 - new_max), ok1);
        pf_p_smem[q_local * 32u + d_lane] = w0;
        pf_p_smem[q_local * 32u + d_lane + 16u] = w1;
        var tile_sum = w0 + w1;
        tile_sum += subgroupShuffleXor(tile_sum, 8u);
        tile_sum += subgroupShuffleXor(tile_sum, 4u);
        tile_sum += subgroupShuffleXor(tile_sum, 2u);
        tile_sum += subgroupShuffleXor(tile_sum, 1u);
        running_sum = running_sum * rescale + tile_sum;
        running_max = new_max;
        acc0 *= rescale;
        acc1 *= rescale;
        acc2 *= rescale;
        acc3 *= rescale;

        // Step 3 无屏障：K tile 的读必须全部结束后才能覆写 pf_kv_smem 装 V；
        // 这一次屏障同时保证 Step 5 读到全部 pf_p_smem 写入。
        workgroupBarrier();

        // Step 4: 复用 pf_kv_smem 装载 V tile
        for (var s = 0u; s < 8u; s++) {
            let p = s * 4u + ld_row;
            if (p < tile_len && ld_j < half_dim) {
                pf_kv_smem[p * 65u + ld_j] = input1[v_head_base + (tile_start + p) * half_dim + ld_j];
            }
        }
        workgroupBarrier();
"#,
        );
    } else {
        s.push_str(
            r#"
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
"#,
        );
    }
    s.push_str(
        r#"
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

"#,
    );
}

fn push_silu_quant_kernels(s: &mut String, subgroups: bool) {
    let params32 = if subgroups { subgroup_params() } else { "" };
    let params64 = params32;
    // 两个变体共用的 silu/amax 前奏（q8_0：256 线程 = 8 个 32 元素块）。
    let q8_0_prelude = r#"    let ffn = params.a;
    let total_blocks = ffn / 32u;
    let warp = lane / 32u;
    let wl = lane % 32u;
    let block = group.x * 8u + warp;
    let valid = block < total_blocks;
    let token = group.y;
    let in_base = token * 2u * ffn;
    var value = 0.0;
    if (valid) {
        let elem = block * 32u + wl;
        let gate = f32_at(in_base + elem);
        let up = f32_at(in_base + ffn + elem);
        value = gate / (1.0 + exp(-gate)) * up;
    }
"#;
    let q8_k_prelude = r#"    let ffn = params.a;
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
"#;
    if subgroups {
        s.push_str(&format!(
            r#"// ==== 融合 silu_mul + 激活量化 ====
// 绑定：input0 = gate_up（token stride = 2*params.a，gate [0..a)，up [a..2a)），
//       output0 = activation_scratch。params: a = ffn。
// 归约 / 打包逻辑与 wgpu_activation 的对应 kernel 逐位一致。

// silu_mul_q8_0：WG=256（8 个 32 元素块）。每个 warp 独立归约；
// sg_size >= 32 时 XOR 16 合并半个 subgroup 内的两个 16-lane 组，零屏障；
// sg_size == 16 时双 subgroup 各写一个 slot + 1 次工作组统一屏障。
// 打包用 XOR shuffle（1/2/3 < 16，任何 sg_size 都正确）。
@compute @workgroup_size(256, 1, 1)
fn silu_mul_q8_0(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params32}) {{
    {q8_0_prelude}    var amax32 = abs(value);
    amax32 = max(amax32, subgroupShuffleXor(amax32, 8u));
    amax32 = max(amax32, subgroupShuffleXor(amax32, 4u));
    amax32 = max(amax32, subgroupShuffleXor(amax32, 2u));
    amax32 = max(amax32, subgroupShuffleXor(amax32, 1u));
    if (sg_size >= 32u) {{
        amax32 = max(amax32, subgroupShuffleXor(amax32, 16u));
    }} else {{
        if ((lane & 15u) == 0u) {{
            shared_amax_ops[lane >> 4u] = amax32;
        }}
        workgroupBarrier();
        amax32 = max(shared_amax_ops[warp * 2u], shared_amax_ops[warp * 2u + 1u]);
    }}
    let d = amax32 / 127.0;
    let id = select(0.0, 1.0 / d, d != 0.0);
    // Rust/llama.cpp 的 round 是 ties-away-from-zero，WGSL round 是 ties-to-even，必须手写。
    let scaled = value * id;
    let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
    let q = clamp(i32(rounded), -127, 127);
    let packed_base = token * total_blocks * 12u + block * 12u;
    if (valid && wl == 0u) {{
        // pack2x16float 在本驱动上不是 RTNE，与 Rust f16::from_f32 不一致，改用显式转换。
        output0[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d)));
    }}
    let q1 = subgroupShuffleXor(q, 1u);
    let q2 = subgroupShuffleXor(q, 2u);
    let q3 = subgroupShuffleXor(q, 3u);
    if (valid && (wl & 3u) == 0u) {{
        let b0 = u32(q) & 0xffu;
        let b1 = u32(q1) & 0xffu;
        let b2 = u32(q2) & 0xffu;
        let b3 = u32(q3) & 0xffu;
        output0[packed_base + 4u + (wl >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }}
}}

@compute @workgroup_size(64, 1, 1)
fn silu_mul_q8_k_q4k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params64}) {{
    {q8_k_prelude}    // subgroup amax / max_v 归约：每 subgroup 1 个 slot，1 次屏障合并
    //（num_sgs = 64 / sg_size <= 4）。
    let sg_amax = subgroupMax(amax);
    let sg_max_v = subgroupMax(select(-3.402823466e38, max_v, amax == sg_amax));
    let num_sgs = 64u / sg_size;
    if (sg_lane == 0u) {{
        shared_amax_ops[lane / sg_size] = sg_amax;
        shared_max_ops[lane / sg_size] = sg_max_v;
    }}
    workgroupBarrier();
    var amax0 = shared_amax_ops[0];
    var max0 = shared_max_ops[0];
    for (var k = 1u; k < num_sgs; k++) {{
        let a = shared_amax_ops[k];
        if (a > amax0) {{
            amax0 = a;
            max0 = shared_max_ops[k];
        }}
    }}
    let id = select(0.0, -127.0 / max0, amax0 != 0.0);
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
    if (lane == 0u) {{
        output0[packed_base] = bitcast<u32>(select(0.0, 1.0 / id, amax0 != 0.0));
    }}
    // bsum32：每 lane 持 4 元素和（lane*4..lane*4+4），8 个连续 lane = 32 元素
    // = 1 个 Q4_K 子块；XOR shuffle（4/2/1）零 smem 零屏障。
    var bs32 = q0 + q1 + q2 + q3;
    bs32 += subgroupShuffleXor(bs32, 4u);
    bs32 += subgroupShuffleXor(bs32, 2u);
    bs32 += subgroupShuffleXor(bs32, 1u);
    if ((lane & 7u) == 0u) {{
        output0[packed_base + 4u + (lane >> 3u)] = bitcast<u32>(bs32);
    }}
}}

// Q6_K / IQ2_S / IQ3_S 的 dp4a kernel 不读 bsum（Q6_K 权重已用 q6_signed 就地
// 转换，无需校正项）：与 q4k 版唯一区别是不写 bsum4 / bsum32。
@compute @workgroup_size(64, 1, 1)
fn silu_mul_q8_k_nobsum(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params64}) {{
    {q8_k_prelude}    // subgroup amax / max_v 归约：每 subgroup 1 个 slot，1 次屏障合并。
    let sg_amax = subgroupMax(amax);
    let sg_max_v = subgroupMax(select(-3.402823466e38, max_v, amax == sg_amax));
    let num_sgs = 64u / sg_size;
    if (sg_lane == 0u) {{
        shared_amax_ops[lane / sg_size] = sg_amax;
        shared_max_ops[lane / sg_size] = sg_max_v;
    }}
    workgroupBarrier();
    var amax0 = shared_amax_ops[0];
    var max0 = shared_max_ops[0];
    for (var k = 1u; k < num_sgs; k++) {{
        let a = shared_amax_ops[k];
        if (a > amax0) {{
            amax0 = a;
            max0 = shared_max_ops[k];
        }}
    }}
    let id = select(0.0, -127.0 / max0, amax0 != 0.0);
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
    if (lane == 0u) {{
        output0[packed_base] = bitcast<u32>(select(0.0, 1.0 / id, amax0 != 0.0));
    }}
}}

"#,
        ));
    } else {
        s.push_str(&format!(
            r#"// ==== 融合 silu_mul + 激活量化 ====
// 绑定：input0 = gate_up（token stride = 2*params.a，gate [0..a)，up [a..2a)），
//       output0 = activation_scratch。params: a = ffn。
// 归约 / 打包逻辑与 wgpu_activation 的对应 kernel 逐位一致。

@compute @workgroup_size(256, 1, 1)
fn silu_mul_q8_0(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    {q8_0_prelude}    let w_base = warp * 32u;
    shared_amax_ops[lane] = abs(value);
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {{
        if (wl < stride) {{
            shared_amax_ops[w_base + wl] = max(shared_amax_ops[w_base + wl], shared_amax_ops[w_base + wl + stride]);
        }}
        workgroupBarrier();
    }}
    let d = shared_amax_ops[w_base] / 127.0;
    let id = select(0.0, 1.0 / d, d != 0.0);
    let scaled = value * id;
    let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
    shared_q_ops[lane] = clamp(i32(rounded), -127, 127);
    workgroupBarrier();
    let packed_base = token * total_blocks * 12u + block * 12u;
    if (valid && wl == 0u) {{
        output0[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d)));
    }}
    if (valid && wl < 8u) {{
        let idx = w_base + wl * 4u;
        let b0 = u32(shared_q_ops[idx + 0u]) & 0xffu;
        let b1 = u32(shared_q_ops[idx + 1u]) & 0xffu;
        let b2 = u32(shared_q_ops[idx + 2u]) & 0xffu;
        let b3 = u32(shared_q_ops[idx + 3u]) & 0xffu;
        output0[packed_base + 4u + wl] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }}
}}

@compute @workgroup_size(64, 1, 1)
fn silu_mul_q8_k_q4k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    {q8_k_prelude}    shared_amax_ops[lane] = amax;
    shared_max_ops[lane] = max_v;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {{
            shared_amax_ops[lane] = shared_amax_ops[lane + stride];
            shared_max_ops[lane] = shared_max_ops[lane + stride];
        }}
        workgroupBarrier();
    }}
    if (lane == 0u) {{
        if (shared_amax_ops[0] != 0.0) {{
            shared_id_ops = -127.0 / shared_max_ops[0];
            shared_d_ops = 1.0 / shared_id_ops;
        }} else {{
            shared_id_ops = 0.0;
            shared_d_ops = 0.0;
        }}
    }}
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
    if (lane == 0u) {{
        output0[packed_base] = bitcast<u32>(shared_d_ops);
    }}
    if (lane < 8u) {{
        // Q4_K 的子块是 32 元素：8 个 i32 和，与 kernel 的 bsum32 语义一一对应。
        let b = lane * 8u;
        let s = shared_q_ops[b + 0u] + shared_q_ops[b + 1u]
              + shared_q_ops[b + 2u] + shared_q_ops[b + 3u]
              + shared_q_ops[b + 4u] + shared_q_ops[b + 5u]
              + shared_q_ops[b + 6u] + shared_q_ops[b + 7u];
        output0[packed_base + 4u + lane] = bitcast<u32>(s);
    }}
}}

// Q6_K / IQ2_S / IQ3_S 的 dp4a kernel 不读 bsum（Q6_K 权重已用 q6_signed 就地
// 转换，无需校正项）：与 q4k 版唯一区别是不写 bsum4 / bsum32。
@compute @workgroup_size(64, 1, 1)
fn silu_mul_q8_k_nobsum(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    {q8_k_prelude}    shared_amax_ops[lane] = amax;
    shared_max_ops[lane] = max_v;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {{
            shared_amax_ops[lane] = shared_amax_ops[lane + stride];
            shared_max_ops[lane] = shared_max_ops[lane + stride];
        }}
        workgroupBarrier();
    }}
    if (lane == 0u) {{
        if (shared_amax_ops[0] != 0.0) {{
            shared_id_ops = -127.0 / shared_max_ops[0];
            shared_d_ops = 1.0 / shared_id_ops;
        }} else {{
            shared_id_ops = 0.0;
            shared_d_ops = 0.0;
        }}
    }}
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
    if (lane == 0u) {{
        output0[packed_base] = bitcast<u32>(shared_d_ops);
    }}
}}

"#,
        ));
    }
}

fn push_residual_quant_kernels(s: &mut String, subgroups: bool) {
    let params = if subgroups { subgroup_params() } else { "" };
    // Pass 1（residual + hidden 和缓存进 norm_buf）两个变体完全一致。
    let pass1 = r#"    let dim = params.a;
    let token = group.y;
    let base = token * params.g;
    var local_sum = 0.0;
    for (var i = lane; i < dim; i += 256u) {
        let v = f32_at(base + i) + bitcast<f32>(input1[base + i]);
        output0[base + i] = bitcast<u32>(v);
        norm_buf[i] = v;
        local_sum += v * v;
    }
"#;
    let sum_sub = r#"    let num_sgs = 256u / sg_size;
    let total_sum = wg_subgroup_sum(local_sum, lane, sg_lane, sg_size, num_sgs);
    let inv = 1.0 / sqrt(total_sum / f32(dim) + as_f32(params.b));
"#;
    let sum_smem = r#"    shared_sum[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { shared_sum[lane] += shared_sum[lane + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(shared_sum[0] / f32(dim) + as_f32(params.b));
"#;
    if subgroups {
        s.push_str(&format!(
            r#"// ==== 融合 residual_norm + 激活量化 ====
// 绑定：input0 = hidden_in，input1 = projected，weight = norm 权重，
//       output0 = hidden_out，output1 = activation_scratch。
// params: a = dim（<= 4096，256 的倍数），b = eps_bits，g = token stride。
// Pass 1 与 single-pass residual_norm 相同：hidden 和只算一遍，缓存进 norm_buf。

@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_0(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    {pass1}{sum_sub}    let warp = lane / 32u;
    let wl = lane % 32u;
    let q8_blocks = dim / 32u;
    for (var chunk = 0u; chunk < dim; chunk += 256u) {{
        let idx = chunk + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        // 32-lane warp 内 amax：XOR shuffle（8/4/2/1 恒有效）；sg_size >= 32
        // 再补掩码 16 —— 此时整个 chunk 循环零屏障。sg_size == 16 时双缓冲
        // shared_amax_ops[0..16 / 16..32]，每轮只需 1 次屏障。
        let sg16_base = ((chunk >> 8u) & 1u) * 16u;
        var amax32 = abs(value);
        amax32 = max(amax32, subgroupShuffleXor(amax32, 8u));
        amax32 = max(amax32, subgroupShuffleXor(amax32, 4u));
        amax32 = max(amax32, subgroupShuffleXor(amax32, 2u));
        amax32 = max(amax32, subgroupShuffleXor(amax32, 1u));
        if (sg_size >= 32u) {{
            amax32 = max(amax32, subgroupShuffleXor(amax32, 16u));
        }} else {{
            if ((lane & 15u) == 0u) {{
                shared_amax_ops[sg16_base + (lane >> 4u)] = amax32;
            }}
            workgroupBarrier();
            amax32 = max(shared_amax_ops[sg16_base + warp * 2u], shared_amax_ops[sg16_base + warp * 2u + 1u]);
        }}
        let d_raw = amax32 / 127.0;
        let id = select(0.0, 1.0 / d_raw, d_raw != 0.0);
        let scaled = value * id;
        let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
        let q = clamp(i32(rounded), -127, 127);
        let block = (chunk / 32u) + warp;
        let packed_base = token * q8_blocks * 12u + block * 12u;
        if (wl == 0u) {{
            output1[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d_raw)));
        }}
        let q1 = subgroupShuffleXor(q, 1u);
        let q2 = subgroupShuffleXor(q, 2u);
        let q3 = subgroupShuffleXor(q, 3u);
        if ((wl & 3u) == 0u) {{
            let b0 = u32(q) & 0xffu;
            let b1 = u32(q1) & 0xffu;
            let b2 = u32(q2) & 0xffu;
            let b3 = u32(q3) & 0xffu;
            output1[packed_base + 4u + (wl >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }}
    }}
}}

@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_k_q4k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    {pass1}{sum_sub}    let q8k_blocks = dim / 256u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {{
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        let slot_base = (blk & 1u) * 16u;
        let amax = abs(value);
        let sg_amax = subgroupMax(amax);
        let sg_max_v = subgroupMax(select(-3.402823466e38, value, amax == sg_amax));
        if (sg_lane == 0u) {{
            shared_amax_ops[slot_base + lane / sg_size] = sg_amax;
            shared_max_ops[slot_base + lane / sg_size] = sg_max_v;
        }}
        workgroupBarrier();
        var amax0 = shared_amax_ops[slot_base];
        var max0 = shared_max_ops[slot_base];
        for (var k = 1u; k < num_sgs; k++) {{
            let a = shared_amax_ops[slot_base + k];
            if (a > amax0) {{
                amax0 = a;
                max0 = shared_max_ops[slot_base + k];
            }}
        }}
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        let q = clamp(nearest_int(value * id), -128, 127);
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {{
            output1[packed_base] = bitcast<u32>(d);
        }}
        let q1 = subgroupShuffleXor(q, 1u);
        let q2 = subgroupShuffleXor(q, 2u);
        let q3 = subgroupShuffleXor(q, 3u);
        if ((lane & 3u) == 0u) {{
            let b0 = u32(q) & 0xffu;
            let b1 = u32(q1) & 0xffu;
            let b2 = u32(q2) & 0xffu;
            let b3 = u32(q3) & 0xffu;
            output1[packed_base + 12u + (lane >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }}
        // bsum32：s16 = 对齐 16-lane 组的 16 元素和；sg_size >= 32 时再 XOR 16
        // 合并成 32 元素子块和（零屏障）；sg_size == 16 时经双缓冲 shared_q_ops 配对。
        var s16 = q;
        s16 += subgroupShuffleXor(s16, 8u);
        s16 += subgroupShuffleXor(s16, 4u);
        s16 += subgroupShuffleXor(s16, 2u);
        s16 += subgroupShuffleXor(s16, 1u);
        if (sg_size >= 32u) {{
            let s32 = s16 + subgroupShuffleXor(s16, 16u);
            if ((lane & 31u) == 0u) {{
                output1[packed_base + 4u + (lane >> 5u)] = bitcast<u32>(s32);
            }}
        }} else {{
            if ((lane & 15u) == 0u) {{
                shared_q_ops[slot_base + (lane >> 4u)] = s16;
            }}
            workgroupBarrier();
            if (lane < 8u) {{
                output1[packed_base + 4u + lane] = bitcast<u32>(shared_q_ops[slot_base + lane * 2u] + shared_q_ops[slot_base + lane * 2u + 1u]);
            }}
        }}
    }}
}}

// Q6_K / IQ2_S / IQ3_S 的 dp4a kernel 不读 bsum：与 q4k 版唯一区别是不写 bsum32。
@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_k_nobsum(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32{params}) {{
    {pass1}{sum_sub}    let q8k_blocks = dim / 256u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {{
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        let slot_base = (blk & 1u) * 16u;
        let amax = abs(value);
        let sg_amax = subgroupMax(amax);
        let sg_max_v = subgroupMax(select(-3.402823466e38, value, amax == sg_amax));
        if (sg_lane == 0u) {{
            shared_amax_ops[slot_base + lane / sg_size] = sg_amax;
            shared_max_ops[slot_base + lane / sg_size] = sg_max_v;
        }}
        workgroupBarrier();
        var amax0 = shared_amax_ops[slot_base];
        var max0 = shared_max_ops[slot_base];
        for (var k = 1u; k < num_sgs; k++) {{
            let a = shared_amax_ops[slot_base + k];
            if (a > amax0) {{
                amax0 = a;
                max0 = shared_max_ops[slot_base + k];
            }}
        }}
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        let q = clamp(nearest_int(value * id), -128, 127);
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {{
            output1[packed_base] = bitcast<u32>(d);
        }}
        let q1 = subgroupShuffleXor(q, 1u);
        let q2 = subgroupShuffleXor(q, 2u);
        let q3 = subgroupShuffleXor(q, 3u);
        if ((lane & 3u) == 0u) {{
            let b0 = u32(q) & 0xffu;
            let b1 = u32(q1) & 0xffu;
            let b2 = u32(q2) & 0xffu;
            let b3 = u32(q3) & 0xffu;
            output1[packed_base + 12u + (lane >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }}
    }}
}}

"#,
        ));
    } else {
        s.push_str(&format!(
            r#"// ==== 融合 residual_norm + 激活量化 ====
// 绑定：input0 = hidden_in，input1 = projected，weight = norm 权重，
//       output0 = hidden_out，output1 = activation_scratch。
// params: a = dim（<= 4096，256 的倍数），b = eps_bits，g = token stride。
// Pass 1 与 single-pass residual_norm 相同：hidden 和只算一遍，缓存进 norm_buf。

@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_0(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    {pass1}{sum_smem}    let warp = lane / 32u;
    let wl = lane % 32u;
    let w_base = warp * 32u;
    let q8_blocks = dim / 32u;
    for (var chunk = 0u; chunk < dim; chunk += 256u) {{
        let idx = chunk + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        shared_amax_ops[lane] = abs(value);
        workgroupBarrier();
        // 32-lane warp 内树归约：warp w 只碰自己的 32 项。
        for (var stride = 16u; stride > 0u; stride >>= 1u) {{
            if (wl < stride) {{
                shared_amax_ops[w_base + wl] = max(shared_amax_ops[w_base + wl], shared_amax_ops[w_base + wl + stride]);
            }}
            workgroupBarrier();
        }}
        let d_raw = shared_amax_ops[w_base] / 127.0;
        let id = select(0.0, 1.0 / d_raw, d_raw != 0.0);
        let scaled = value * id;
        let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
        shared_q_ops[lane] = clamp(i32(rounded), -127, 127);
        workgroupBarrier();
        let block = (chunk / 32u) + warp;
        let packed_base = token * q8_blocks * 12u + block * 12u;
        if (wl == 0u) {{
            output1[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d_raw)));
        }}
        if (wl < 8u) {{
            let b0 = u32(shared_q_ops[w_base + wl * 4u + 0u]) & 0xffu;
            let b1 = u32(shared_q_ops[w_base + wl * 4u + 1u]) & 0xffu;
            let b2 = u32(shared_q_ops[w_base + wl * 4u + 2u]) & 0xffu;
            let b3 = u32(shared_q_ops[w_base + wl * 4u + 3u]) & 0xffu;
            output1[packed_base + 4u + wl] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }}
        // 下一轮 chunk 复用 shared_amax_ops / shared_q_ops。
        workgroupBarrier();
    }}
}}

@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_k_q4k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    {pass1}{sum_smem}    let q8k_blocks = dim / 256u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {{
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        shared_amax_ops[lane] = abs(value);
        shared_max_ops[lane] = value;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {{
            if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {{
                shared_amax_ops[lane] = shared_amax_ops[lane + stride];
                shared_max_ops[lane] = shared_max_ops[lane + stride];
            }}
            workgroupBarrier();
        }}
        let amax0 = shared_amax_ops[0];
        let max0 = shared_max_ops[0];
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        shared_q_ops[lane] = clamp(nearest_int(value * id), -128, 127);
        workgroupBarrier();
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {{
            output1[packed_base] = bitcast<u32>(d);
        }}
        if (lane < 64u) {{
            let b0 = u32(shared_q_ops[lane * 4u + 0u]) & 0xffu;
            let b1 = u32(shared_q_ops[lane * 4u + 1u]) & 0xffu;
            let b2 = u32(shared_q_ops[lane * 4u + 2u]) & 0xffu;
            let b3 = u32(shared_q_ops[lane * 4u + 3u]) & 0xffu;
            output1[packed_base + 12u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }}
        if (lane < 8u) {{
            var s = 0;
            for (var k = 0u; k < 32u; k++) {{
                s += shared_q_ops[lane * 32u + k];
            }}
            output1[packed_base + 4u + lane] = bitcast<u32>(s);
        }}
        // 下一轮 blk 复用 shared_amax_ops / shared_max_ops / shared_q_ops。
        workgroupBarrier();
    }}
}}

// Q6_K / IQ2_S / IQ3_S 的 dp4a kernel 不读 bsum：与 q4k 版唯一区别是不写 bsum32。
@compute @workgroup_size(256, 1, 1)
fn residual_norm_q8_k_nobsum(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    {pass1}{sum_smem}    let q8k_blocks = dim / 256u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {{
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        shared_amax_ops[lane] = abs(value);
        shared_max_ops[lane] = value;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {{
            if (lane < stride && shared_amax_ops[lane + stride] > shared_amax_ops[lane]) {{
                shared_amax_ops[lane] = shared_amax_ops[lane + stride];
                shared_max_ops[lane] = shared_max_ops[lane + stride];
            }}
            workgroupBarrier();
        }}
        let amax0 = shared_amax_ops[0];
        let max0 = shared_max_ops[0];
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        shared_q_ops[lane] = clamp(nearest_int(value * id), -128, 127);
        workgroupBarrier();
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {{
            output1[packed_base] = bitcast<u32>(d);
        }}
        if (lane < 64u) {{
            let b0 = u32(shared_q_ops[lane * 4u + 0u]) & 0xffu;
            let b1 = u32(shared_q_ops[lane * 4u + 1u]) & 0xffu;
            let b2 = u32(shared_q_ops[lane * 4u + 2u]) & 0xffu;
            let b3 = u32(shared_q_ops[lane * 4u + 3u]) & 0xffu;
            output1[packed_base + 12u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }}
        // 下一轮 blk 复用 shared_amax_ops / shared_max_ops / shared_q_ops。
        workgroupBarrier();
    }}
}}
"#,
        ));
    }
    push_dual_residual_quant_kernels(
        s,
        subgroups,
        pass1,
        if subgroups { sum_sub } else { sum_smem },
    );
}

/// 一次 residual_norm 同时写 Q8_K 与 Q8_0 激活。Q8_0 按 32-lane warp 处理，
/// Q8_K 按 256-lane super-block 处理；两者复用同一个 `value`，subgroup 变体的
/// Q8_0 smem slot 位于 32..64，和 Q8_K 的 0..32 ping-pong 区完全分离。
fn push_dual_residual_quant_kernels(s: &mut String, subgroups: bool, pass1: &str, sum: &str) {
    let params = if subgroups { subgroup_params() } else { "" };
    for (entry, with_bsum) in [
        ("residual_norm_dual_q8_k_q4k_q8_0", true),
        ("residual_norm_dual_q8_k_nobsum_q8_0", false),
    ] {
        s.push_str("// 绑定：input0=hidden_in，input1=projected，weight=norm_weight，\n");
        s.push_str("//       output0=hidden_out，output1=Q8_K scratch，output2=Q8_0 scratch。\n");
        s.push_str("@compute @workgroup_size(256, 1, 1)\nfn ");
        s.push_str(entry);
        s.push_str(
            "(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32",
        );
        s.push_str(params);
        s.push_str(") {\n");
        s.push_str(pass1);
        s.push_str(sum);
        if subgroups {
            s.push_str(
                r#"    let q8k_blocks = dim / 256u;
    let q8_0_blocks = dim / 32u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        {
            let warp = lane / 32u;
            let wl = lane % 32u;
            let block = blk * 8u + warp;
            var amax32 = abs(value);
            amax32 = max(amax32, subgroupShuffleXor(amax32, 8u));
            amax32 = max(amax32, subgroupShuffleXor(amax32, 4u));
            amax32 = max(amax32, subgroupShuffleXor(amax32, 2u));
            amax32 = max(amax32, subgroupShuffleXor(amax32, 1u));
            if (sg_size >= 32u) {
                amax32 = max(amax32, subgroupShuffleXor(amax32, 16u));
            } else {
                let q8_slot_base = 32u + (blk & 1u) * 16u;
                if ((lane & 15u) == 0u) {
                    shared_amax_ops[q8_slot_base + (lane >> 4u)] = amax32;
                }
                workgroupBarrier();
                amax32 = max(shared_amax_ops[q8_slot_base + warp * 2u], shared_amax_ops[q8_slot_base + warp * 2u + 1u]);
            }
            let d_raw = amax32 / 127.0;
            let id0 = select(0.0, 1.0 / d_raw, d_raw != 0.0);
            let scaled = value * id0;
            let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
            let q0 = clamp(i32(rounded), -127, 127);
            let packed_base = token * q8_0_blocks * 12u + block * 12u;
            if (wl == 0u) {
                output2[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d_raw)));
            }
            let q1_0 = subgroupShuffleXor(q0, 1u);
            let q2_0 = subgroupShuffleXor(q0, 2u);
            let q3_0 = subgroupShuffleXor(q0, 3u);
            if ((wl & 3u) == 0u) {
                let b0 = u32(q0) & 0xffu;
                let b1 = u32(q1_0) & 0xffu;
                let b2 = u32(q2_0) & 0xffu;
                let b3 = u32(q3_0) & 0xffu;
                output2[packed_base + 4u + (wl >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        }

        let slot_base = (blk & 1u) * 16u;
        let amax = abs(value);
        let sg_amax = subgroupMax(amax);
        let sg_max_v = subgroupMax(select(-3.402823466e38, value, amax == sg_amax));
        if (sg_lane == 0u) {
            shared_amax_ops[slot_base + lane / sg_size] = sg_amax;
            shared_max_ops[slot_base + lane / sg_size] = sg_max_v;
        }
        workgroupBarrier();
        var amax0 = shared_amax_ops[slot_base];
        var max0 = shared_max_ops[slot_base];
        for (var k = 1u; k < num_sgs; k++) {
            let a = shared_amax_ops[slot_base + k];
            if (a > amax0) {
                amax0 = a;
                max0 = shared_max_ops[slot_base + k];
            }
        }
        let id = select(0.0, -127.0 / max0, amax0 != 0.0);
        let d = select(0.0, 1.0 / id, amax0 != 0.0);
        let q = clamp(nearest_int(value * id), -128, 127);
        let packed_base = (token * q8k_blocks + blk) * 76u;
        if (lane == 0u) {
            output1[packed_base] = bitcast<u32>(d);
        }
        let q1 = subgroupShuffleXor(q, 1u);
        let q2 = subgroupShuffleXor(q, 2u);
        let q3 = subgroupShuffleXor(q, 3u);
        if ((lane & 3u) == 0u) {
            let b0 = u32(q) & 0xffu;
            let b1 = u32(q1) & 0xffu;
            let b2 = u32(q2) & 0xffu;
            let b3 = u32(q3) & 0xffu;
            output1[packed_base + 12u + (lane >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
"#,
            );
            if with_bsum {
                s.push_str(
                    r#"        var s16 = q;
        s16 += subgroupShuffleXor(s16, 8u);
        s16 += subgroupShuffleXor(s16, 4u);
        s16 += subgroupShuffleXor(s16, 2u);
        s16 += subgroupShuffleXor(s16, 1u);
        if (sg_size >= 32u) {
            let s32 = s16 + subgroupShuffleXor(s16, 16u);
            if ((lane & 31u) == 0u) {
                output1[packed_base + 4u + (lane >> 5u)] = bitcast<u32>(s32);
            }
        } else {
            if ((lane & 15u) == 0u) {
                shared_q_ops[slot_base + (lane >> 4u)] = s16;
            }
            workgroupBarrier();
            if (lane < 8u) {
                output1[packed_base + 4u + lane] = bitcast<u32>(shared_q_ops[slot_base + lane * 2u] + shared_q_ops[slot_base + lane * 2u + 1u]);
            }
        }
"#,
                );
            }
            s.push_str("    }\n}\n");
        } else {
            s.push_str(
                r#"    let q8k_blocks = dim / 256u;
    let q8_0_blocks = dim / 32u;
    for (var blk = 0u; blk < q8k_blocks; blk++) {
        let idx = blk * 256u + lane;
        let value = norm_buf[idx] * inv * f32_weight(idx);
        {
            let warp = lane / 32u;
            let wl = lane % 32u;
            let w_base = warp * 32u;
            let block = blk * 8u + warp;
            shared_amax_ops[lane] = abs(value);
            workgroupBarrier();
            for (var stride = 16u; stride > 0u; stride >>= 1u) {
                if (wl < stride) {
                    shared_amax_ops[w_base + wl] = max(shared_amax_ops[w_base + wl], shared_amax_ops[w_base + wl + stride]);
                }
                workgroupBarrier();
            }
            let d_raw = shared_amax_ops[w_base] / 127.0;
            let id0 = select(0.0, 1.0 / d_raw, d_raw != 0.0);
            let scaled = value * id0;
            let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
            shared_q_ops[lane] = clamp(i32(rounded), -127, 127);
            workgroupBarrier();
            let packed_base = token * q8_0_blocks * 12u + block * 12u;
            if (wl == 0u) {
                output2[packed_base] = bitcast<u32>(half_to_f32(f32_to_f16_bits(d_raw)));
            }
            if (wl < 8u) {
                let at = w_base + wl * 4u;
                let b0 = u32(shared_q_ops[at + 0u]) & 0xffu;
                let b1 = u32(shared_q_ops[at + 1u]) & 0xffu;
                let b2 = u32(shared_q_ops[at + 2u]) & 0xffu;
                let b3 = u32(shared_q_ops[at + 3u]) & 0xffu;
                output2[packed_base + 4u + wl] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
            workgroupBarrier();
        }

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
"#,
            );
            if with_bsum {
                s.push_str(
                    r#"        if (lane < 8u) {
            var sum = 0;
            for (var k = 0u; k < 32u; k++) {
                sum += shared_q_ops[lane * 32u + k];
            }
            output1[packed_base + 4u + lane] = bitcast<u32>(sum);
        }
"#,
                );
            }
            s.push_str(
                r#"        workgroupBarrier();
    }
}
"#,
            );
        }
    }
}
