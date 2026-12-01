use crate::gguf::QuantType;

// Q8_0 的激活量化布局：每 32 个元素 = 12 个 u32
//   [0] f32 scale，[1..4) 填充，[4..12) 8 个打包 int8
// 8 个 qs 字落在 16 字节边界上，kernel 才能用 vec4<u32> 一次 load 4 个字。
pub(crate) const Q8_0_ACT_WORDS_PER_BLOCK: u32 = 12;
pub(crate) const Q8_0_ACT_QS_OFFSET: u32 = 4;

pub fn activation_words(quant: QuantType, cols: usize) -> usize {
    match quant {
        QuantType::F32 | QuantType::F16 => cols,
        QuantType::Q8_0 => (cols / 32) * Q8_0_ACT_WORDS_PER_BLOCK as usize,
        _ => (cols / quant.block_len()) * (quant.block_len() + 1),
    }
}

pub fn shader_source(quant: QuantType) -> String {
    if quant == QuantType::Q8_0 {
        return q8_0_activation_shader();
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
        "{}
{}
{body}",
        super::wgsl_common::HALF_TO_F32,
        super::wgsl_common::F32_TO_F16
    )
}
