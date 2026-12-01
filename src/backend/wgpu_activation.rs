use crate::gguf::QuantType;

// Q8_0 的激活量化布局：每 32 个元素 = 12 个 u32（3 个 vec4）
//   [0] f32 scale，[1..4) 填充，[4..12) 8 个打包 int8
pub(crate) const Q8_0_ACT_WORDS_PER_BLOCK: u32 = 12;

// Q4_K / Q6_K / IQ2_S / IQ3_S (Q8_K) 的激活量化布局：每 256 个元素 = 76 个 u32（19 个 vec4）
//   vec4[0]:     [d_x, 0, 0, 0]
//   vec4[1..3):  8 个 u32 的子块和，语义随消费者量化类型而定：
//                Q4_K -> 8 个 32-元素和的 i32；Q6_K -> 16 个 16-元素和的 i16 对；
//                IQ2_S / IQ3_S -> 复用 Q6_K 布局，但 kernel 不读 bsum
//   vec4[3..19): 16 个 vec4 = 256 个打包 int8
pub(crate) const Q4_K_ACT_WORDS_PER_BLOCK: u32 = 76;

// 仅测试使用（tests.rs 的 naga 校验 / 布局探针）：非测试构建直接编译掉，
// 避免 dead_code 告警。wgpu_activation 本身是 backend 内的私有模块，
// 不属于 crate 公开 API。
#[cfg(test)]
pub fn activation_words(quant: QuantType, cols: usize) -> usize {
    activation_words_for(quant, cols, true)
}

pub fn activation_words_for(quant: QuantType, cols: usize, dp4a: bool) -> usize {
    match quant {
        QuantType::F32 | QuantType::F16 => cols,
        QuantType::Q8_0 => (cols / 32) * Q8_0_ACT_WORDS_PER_BLOCK as usize,
        QuantType::Q4_K | QuantType::Q6_K | QuantType::IQ2_S | QuantType::IQ3_S if dp4a => {
            (cols / 256) * Q4_K_ACT_WORDS_PER_BLOCK as usize
        }
        _ => (cols / quant.block_len()) * (quant.block_len() + 1),
    }
}

// 仅测试使用（tests.rs 的 naga 校验），生产路径走 shader_source_for。
#[cfg(test)]
pub fn shader_source(quant: QuantType) -> String {
    shader_source_for(quant, true)
}

pub fn shader_source_for(quant: QuantType, dp4a: bool) -> String {
    if quant == QuantType::Q8_0 {
        return q8_0_activation_shader();
    }
    if matches!(
        quant,
        QuantType::Q4_K | QuantType::Q6_K | QuantType::IQ2_S | QuantType::IQ3_S
    ) && dp4a
    {
        return if quant == QuantType::Q4_K {
            q8_k_packed_activation_shader()
        } else {
            q8_k_packed16_activation_shader()
        };
    }
    let quant_id = match quant {
        QuantType::F32 => 0,
        QuantType::F16 => 1,
        QuantType::Q4_K => 12,
        QuantType::Q6_K => 14,
        QuantType::IQ2_S => 22,
        QuantType::IQ3_S => 21,
        _ => unreachable!(),
    };
    let body = format!(
        r#"
const QTYPE: u32 = {quant_id}u;
struct Params {{ cols: u32, block_len: u32 }};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
var<workgroup> shared_amax: array<f32, 64>;
var<workgroup> shared_max: array<f32, 64>;
var<workgroup> shared_d: f32;
var<workgroup> shared_id: f32;

fn nearest_int(value: f32) -> i32 {{
    let bits = bitcast<u32>(value + 12582912.0);
    return i32(bits & 0x007fffffu) - 0x00400000;
}}

@compute @workgroup_size(64, 1, 1)
fn quantize_activation(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let block = group.x;
    let token = group.y;
    let length = params.block_len;
    let blocks = params.cols / length;
    let base = token * params.cols + block * length;
    let packed_base = token * blocks * (length + 1u) + block * (length + 1u);
    var amax = 0.0;
    var max_value = 0.0;
    if (QTYPE != 0u && QTYPE != 1u) {{
        for (var j = lane; j < 256u; j += 64u) {{
            let value = bitcast<f32>(input[base + j]);
            let ax = abs(value);
            if (ax > amax) {{ amax = ax; max_value = value; }}
        }}
    }}
    shared_amax[lane] = amax;
    shared_max[lane] = max_value;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (lane < stride && shared_amax[lane + stride] > shared_amax[lane]) {{
            shared_amax[lane] = shared_amax[lane + stride];
            shared_max[lane] = shared_max[lane + stride];
        }}
        workgroupBarrier();
    }}
    if (lane == 0u) {{
        if (QTYPE != 0u && QTYPE != 1u) {{
            if (shared_amax[0] != 0.0) {{
                shared_id = -127.0 / shared_max[0];
                shared_d = 1.0 / shared_id;
            }} else {{ shared_id = 0.0; shared_d = 0.0; }}
        }}
    }}
    workgroupBarrier();
    if (QTYPE == 0u || QTYPE == 1u) {{
        for (var j = lane; j < length; j += 64u) {{
            output[base + j] = input[base + j];
        }}
    }} else {{
        if (lane == 0u) {{ output[packed_base] = bitcast<u32>(shared_d); }}
        for (var j = lane; j < length; j += 64u) {{
            let value = bitcast<f32>(input[base + j]);
            let q = min(nearest_int(value * shared_id), 127);
            output[packed_base + 1u + j] = bitcast<u32>(q);
        }}
    }}
}}
"#
    );
    format!(
        "{}\n{}\n{body}",
        super::wgsl_common::HALF_TO_F32,
        super::wgsl_common::F32_TO_F16
    )
}

fn q8_0_activation_shader() -> String {
    let body = r#"
struct Params {
    cols: u32,
    block_len: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

var<workgroup> shared_amax: array<f32, 32>;
var<workgroup> shared_q: array<i32, 32>;
var<workgroup> shared_d: f32;
var<workgroup> shared_id: f32;

@compute @workgroup_size(32, 1, 1)
fn quantize_activation(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let block = group.x;
    let token = group.y;
    let base = token * params.cols + block * 32u;
    let value = bitcast<f32>(input[base + lane]);
    shared_amax[lane] = abs(value);
    workgroupBarrier();

    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            shared_amax[lane] = max(shared_amax[lane], shared_amax[lane + stride]);
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        let d = shared_amax[0] / 127.0;
        shared_id = select(0.0, 1.0 / d, d != 0.0);
        // pack2x16float 在本驱动上不是 RTNE，与 Rust f16::from_f32 不一致，改用显式转换。
        shared_d = half_to_f32(f32_to_f16_bits(d));
    }
    workgroupBarrier();

    // Rust/llama.cpp 的 round 是 ties-away-from-zero，WGSL round 是 ties-to-even，必须手写。
    let scaled = value * shared_id;
    let rounded = trunc(scaled + select(-0.5, 0.5, scaled >= 0.0));
    shared_q[lane] = clamp(i32(rounded), -127, 127);
    workgroupBarrier();

    let packed_base = token * (params.cols / 32u) * 12u + block * 12u;
    if (lane == 0u) {
        output[packed_base] = bitcast<u32>(shared_d);
    }
    if (lane < 8u) {
        let idx = lane * 4u;
        let b0 = u32(shared_q[idx + 0u]) & 0xffu;
        let b1 = u32(shared_q[idx + 1u]) & 0xffu;
        let b2 = u32(shared_q[idx + 2u]) & 0xffu;
        let b3 = u32(shared_q[idx + 3u]) & 0xffu;
        output[packed_base + 4u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}
"#;
    format!(
        "{}\n{}\n{body}",
        super::wgsl_common::HALF_TO_F32,
        super::wgsl_common::F32_TO_F16
    )
}

fn q8_k_packed_activation_shader() -> String {
    r#"
struct Params {
    cols: u32,
    block_len: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

var<workgroup> shared_amax: array<f32, 64>;
var<workgroup> shared_max: array<f32, 64>;
var<workgroup> shared_bsum4: array<i32, 64>;
var<workgroup> shared_d: f32;
var<workgroup> shared_id: f32;

fn nearest_int(value: f32) -> i32 {
    let bits = bitcast<u32>(value + 12582912.0);
    return i32(bits & 0x007fffffu) - 0x00400000;
}

@compute @workgroup_size(64, 1, 1)
fn quantize_activation(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let block = group.x;
    let token = group.y;
    let blocks = params.cols / 256u;
    let base = token * params.cols + block * 256u + lane * 4u;

    let v0 = bitcast<f32>(input[base + 0u]);
    let v1 = bitcast<f32>(input[base + 1u]);
    let v2 = bitcast<f32>(input[base + 2u]);
    let v3 = bitcast<f32>(input[base + 3u]);

    var amax = abs(v0);
    var max_v = v0;
    if (abs(v1) > amax) { amax = abs(v1); max_v = v1; }
    if (abs(v2) > amax) { amax = abs(v2); max_v = v2; }
    if (abs(v3) > amax) { amax = abs(v3); max_v = v3; }

    shared_amax[lane] = amax;
    shared_max[lane] = max_v;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride && shared_amax[lane + stride] > shared_amax[lane]) {
            shared_amax[lane] = shared_amax[lane + stride];
            shared_max[lane] = shared_max[lane + stride];
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        if (shared_amax[0] != 0.0) {
            shared_id = -127.0 / shared_max[0];
            shared_d = 1.0 / shared_id;
        } else {
            shared_id = 0.0;
            shared_d = 0.0;
        }
    }
    workgroupBarrier();

    let id = shared_id;
    let q0 = clamp(nearest_int(v0 * id), -128, 127);
    let q1 = clamp(nearest_int(v1 * id), -128, 127);
    let q2 = clamp(nearest_int(v2 * id), -128, 127);
    let q3 = clamp(nearest_int(v3 * id), -128, 127);
    shared_bsum4[lane] = q0 + q1 + q2 + q3;
    workgroupBarrier();

    let packed_base = (token * blocks + block) * 76u;
    let packed_q = (u32(q0) & 0xffu)
        | ((u32(q1) & 0xffu) << 8u)
        | ((u32(q2) & 0xffu) << 16u)
        | ((u32(q3) & 0xffu) << 24u);
    output[packed_base + 12u + lane] = packed_q;

    if (lane == 0u) {
        output[packed_base] = bitcast<u32>(shared_d);
    }
    if (lane < 8u) {
        // Q4_K 的子块是 32 元素：8 个 i32 和，与 kernel 的 bsum32 语义一一对应。
        let b = lane * 8u;
        let s = shared_bsum4[b + 0u] + shared_bsum4[b + 1u]
              + shared_bsum4[b + 2u] + shared_bsum4[b + 3u]
              + shared_bsum4[b + 4u] + shared_bsum4[b + 5u]
              + shared_bsum4[b + 6u] + shared_bsum4[b + 7u];
        output[packed_base + 4u + lane] = bitcast<u32>(s);
    }
}
"#
    .to_owned()
}

fn q8_k_packed16_activation_shader() -> String {
    r#"
struct Params {
    cols: u32,
    block_len: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

var<workgroup> shared_amax: array<f32, 64>;
var<workgroup> shared_max: array<f32, 64>;
var<workgroup> shared_bsum4: array<i32, 64>;
var<workgroup> shared_d: f32;
var<workgroup> shared_id: f32;

fn nearest_int(value: f32) -> i32 {
    let bits = bitcast<u32>(value + 12582912.0);
    return i32(bits & 0x007fffffu) - 0x00400000;
}

@compute @workgroup_size(64, 1, 1)
fn quantize_activation(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let block = group.x;
    let token = group.y;
    let blocks = params.cols / 256u;
    let base = token * params.cols + block * 256u + lane * 4u;

    let v0 = bitcast<f32>(input[base + 0u]);
    let v1 = bitcast<f32>(input[base + 1u]);
    let v2 = bitcast<f32>(input[base + 2u]);
    let v3 = bitcast<f32>(input[base + 3u]);

    var amax = abs(v0);
    var max_v = v0;
    if (abs(v1) > amax) { amax = abs(v1); max_v = v1; }
    if (abs(v2) > amax) { amax = abs(v2); max_v = v2; }
    if (abs(v3) > amax) { amax = abs(v3); max_v = v3; }

    shared_amax[lane] = amax;
    shared_max[lane] = max_v;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride && shared_amax[lane + stride] > shared_amax[lane]) {
            shared_amax[lane] = shared_amax[lane + stride];
            shared_max[lane] = shared_max[lane + stride];
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        if (shared_amax[0] != 0.0) {
            shared_id = -127.0 / shared_max[0];
            shared_d = 1.0 / shared_id;
        } else {
            shared_id = 0.0;
            shared_d = 0.0;
        }
    }
    workgroupBarrier();

    let id = shared_id;
    let q0 = clamp(nearest_int(v0 * id), -128, 127);
    let q1 = clamp(nearest_int(v1 * id), -128, 127);
    let q2 = clamp(nearest_int(v2 * id), -128, 127);
    let q3 = clamp(nearest_int(v3 * id), -128, 127);
    shared_bsum4[lane] = q0 + q1 + q2 + q3;
    workgroupBarrier();

    let packed_base = (token * blocks + block) * 76u;
    let packed_q = (u32(q0) & 0xffu)
        | ((u32(q1) & 0xffu) << 8u)
        | ((u32(q2) & 0xffu) << 16u)
        | ((u32(q3) & 0xffu) << 24u);
    output[packed_base + 12u + lane] = packed_q;

    if (lane == 0u) {
        output[packed_base] = bitcast<u32>(shared_d);
    }
    if (lane < 8u) {
        // Q6_K 的 scale 是 16 元素一组：每个 u32 装 2 个 i16 的 16-元素和。
        let b = lane * 8u;
        let s0 = shared_bsum4[b + 0u] + shared_bsum4[b + 1u]
               + shared_bsum4[b + 2u] + shared_bsum4[b + 3u];
        let s1 = shared_bsum4[b + 4u] + shared_bsum4[b + 5u]
               + shared_bsum4[b + 6u] + shared_bsum4[b + 7u];
        output[packed_base + 4u + lane] = (u32(s0) & 0xffffu) | ((u32(s1) & 0xffffu) << 16u);
    }
}
"#
    .to_owned()
}
