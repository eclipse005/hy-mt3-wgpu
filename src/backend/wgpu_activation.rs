use crate::gguf::QuantType;

pub fn shader_source(quant: QuantType) -> String {
    let quant_id = match quant {
        QuantType::F32 => 0,
        QuantType::F16 => 1,
        QuantType::Q8_0 => 8,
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
    let length = params.block_len;
    let base = block * length;
    let packed_base = block * (length + 1u);
    var amax = 0.0;
    var max_value = 0.0;
    if (QTYPE == 8u) {{
        for (var j = lane; j < 32u; j += 64u) {{
            let value = bitcast<f32>(input[base + j]);
            amax = max(amax, abs(value));
        }}
    }} else if (QTYPE != 0u && QTYPE != 1u) {{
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
        if (QTYPE == 8u) {{
            let d = shared_amax[0] / 127.0;
            shared_id = select(0.0, 1.0 / d, d != 0.0);
            shared_d = half_to_f32(f32_to_f16_bits(d));
        }} else if (QTYPE != 0u && QTYPE != 1u) {{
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
            var q = 0;
            if (QTYPE == 8u) {{ q = i32(round(value * shared_id)); }}
            else {{ q = min(nearest_int(value * shared_id), 127); }}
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
