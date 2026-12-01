use crate::gguf::QuantType;

pub fn entry_point(quant: QuantType) -> &'static str {
    if quant == QuantType::Q8_0 {
        "linear_q8_dp4a"
    } else {
        "linear"
    }
}

pub fn shader_source(quant: QuantType) -> String {
    if quant == QuantType::Q8_0 {
        return q8_0_dp4a_shader();
    }
    let quant_id = match quant {
        QuantType::F32 => 0,
        QuantType::F16 => 1,
        QuantType::Q4_K => 12,
        QuantType::Q6_K => 14,
        QuantType::IQ2_S => 22,
        QuantType::IQ3_S => 21,
        _ => unreachable!("unsupported WGSL quantization"),
    };
    let body = format!(
        r#"
const QTYPE: u32 = {quant_id}u;

struct Params {{
    cols: u32,
    rows: u32,
    row_offset: u32,
    block_bytes: u32,
    act_stride: u32,
    out_stride: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> tables: array<u32>;
var<workgroup> partial: array<f32, 64>;

fn byte_at(offset: u32) -> u32 {{
    return (weight[offset >> 2u] >> ((offset & 3u) * 8u)) & 0xffu;
}}

fn u32_at(offset: u32) -> u32 {{
    return byte_at(offset)
        | (byte_at(offset + 1u) << 8u)
        | (byte_at(offset + 2u) << 16u)
        | (byte_at(offset + 3u) << 24u);
}}

fn signed_byte(value: u32) -> i32 {{
    return select(i32(value), i32(value) - 256, value >= 128u);
}}

fn block_len() -> u32 {{
    if (QTYPE == 0u || QTYPE == 1u) {{ return 1u; }}
    return 256u;
}}

fn scale_min(scales: u32, index: u32) -> vec2<u32> {{
    let base = scales + 4u;
    if (index < 4u) {{
        return vec2<u32>(byte_at(base + index) & 63u,
                         byte_at(base + index + 4u) & 63u);
    }}
    let scale = (byte_at(base + index + 4u) & 15u)
              | ((byte_at(base + index - 4u) >> 6u) << 4u);
    let min = (byte_at(base + index + 4u) >> 4u)
            | ((byte_at(base + index) >> 6u) << 4u);
    return vec2<u32>(scale, min);
}}

fn iq2_grid_byte(index: u32, lane: u32) -> u32 {{
    let word_index = index * 2u + lane / 4u;
    return (tables[word_index] >> ((lane % 4u) * 8u)) & 0xffu;
}}

fn iq3_grid_byte(index: u32, lane: u32) -> u32 {{
    return (tables[2048u + index] >> ((lane % 4u) * 8u)) & 0xffu;
}}

fn dequant(row: u32, block: u32, lane: u32) -> f32 {{
    if (QTYPE == 0u) {{
        return bitcast<f32>(u32_at((row * params.cols + block) * 4u));
    }}
    if (QTYPE == 1u) {{
        return half_to_f32(u32_at((row * params.cols + block) * 2u) & 0xffffu);
    }}
    if (QTYPE == 12u) {{
        let base = (row * (params.cols / 256u) + block) * 144u;
        let d = half_to_f32(u32_at(base) & 0xffffu);
        let dmin = half_to_f32(u32_at(base + 2u) & 0xffffu);
        let group = lane / 32u;
        let local = lane % 32u;
        let sm = scale_min(base, group);
        let q = byte_at(base + 16u + (group / 2u) * 32u + local);
        let value = select(q & 15u, q >> 4u, (group & 1u) != 0u);
        return d * f32(sm.x) * f32(value) - dmin * f32(sm.y);
    }}
    if (QTYPE == 14u) {{
        let base = (row * (params.cols / 256u) + block) * 210u;
        let half = lane / 128u;
        let within = lane % 128u;
        let local = within % 32u;
        let quadrant = within / 32u;
        let ql_index = half * 64u + select(local, local + 32u, (quadrant & 1u) != 0u);
        let qh_index = base + 128u + half * 32u + local;
        let ql = byte_at(base + ql_index);
        let low = select(ql & 15u, ql >> 4u, quadrant >= 2u);
        let qh = byte_at(qh_index);
        let q = i32(low | (((qh >> (quadrant * 2u)) & 3u) << 4u)) - 32;
        let scale = signed_byte(byte_at(base + 192u + lane / 16u));
        let d = half_to_f32(u32_at(base + 208u) & 0xffffu);
        return d * f32(scale) * f32(q);
    }}
    if (QTYPE == 22u) {{
        let base = (row * (params.cols / 256u) + block) * 82u;
        let d = half_to_f32(u32_at(base) & 0xffffu);
        let block32 = lane / 32u;
        let local = lane % 32u;
        let grid_lane = local / 8u;
        let j = local % 8u;
        let qs = byte_at(base + 2u + block32 * 4u + grid_lane);
        let qh = byte_at(base + 66u + block32);
        let index = qs | ((qh << (8u - 2u * grid_lane)) & 0x300u);
        let scale_byte = byte_at(base + 74u + block32);
        let scale = select(scale_byte & 15u, scale_byte >> 4u, grid_lane >= 2u);
        let sign = byte_at(base + 34u + block32 * 4u + grid_lane);
        let value = f32(iq2_grid_byte(index, j)) * select(1.0, -1.0, (sign & (1u << j)) != 0u);
        return d * (0.5 + f32(scale)) * 0.25 * value;
    }}
    if (QTYPE == 21u) {{
        let base = (row * (params.cols / 256u) + block) * 110u;
        let d = half_to_f32(u32_at(base) & 0xffffu);
        let block64 = lane / 64u;
        let half = (lane % 64u) / 32u;
        let within = lane % 32u;
        let grid_lane = within / 8u;
        let j = within % 8u;
        let qs_offset = base + 2u + block64 * 16u + half * 8u + grid_lane * 2u + select(0u, 1u, j >= 4u);
        let qs = byte_at(qs_offset);
        let qh = byte_at(base + 66u + block64 * 2u + half);
        let shift = select(8u - 2u * grid_lane, 7u - 2u * grid_lane, j >= 4u);
        let index = qs | ((qh << shift) & 0x100u);
        let scale_byte = byte_at(base + 106u + block64);
        let scale = select(scale_byte & 15u, scale_byte >> 4u, half != 0u);
        let sign = byte_at(base + 74u + block64 * 8u + half * 4u + grid_lane);
        let value = f32(iq3_grid_byte(index, j % 4u)) * select(1.0, -1.0, (sign & (1u << j)) != 0u);
        return d * (1.0 + 2.0 * f32(scale)) * value;
    }}
    return 0.0;
}}

@compute @workgroup_size(64, 1, 1)
fn linear(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    let act = group.y * params.act_stride;
    if (row >= params.rows) {{ return; }}
    var sum = 0.0;
    if (QTYPE == 0u || QTYPE == 1u) {{
        for (var column = lane; column < params.cols; column += 64u) {{
            sum += dequant(row, column, 0u) * bitcast<f32>(input[act + column]);
        }}
    }} else {{
        let length = block_len();
        for (var column = lane; column < params.cols; column += 64u) {{
            let block = column / length;
            let within = column % length;
            let packed = block * (length + 1u);
            let activation = f32(i32(input[act + packed + 1u + within])) * bitcast<f32>(input[act + packed]);
            sum += dequant(row, block, within) * activation;
        }}
    }}
    partial[lane] = sum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (lane < stride) {{ partial[lane] += partial[lane + stride]; }}
        workgroupBarrier();
    }}
    if (lane == 0u) {{ output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lane]); }}
}}
"#
    );
    format!("{}\n{body}", super::wgsl_common::HALF_TO_F32)
}

fn q8_0_dp4a_shader() -> String {
    r#"
struct Params {
    cols: u32,
    rows: u32,
    row_offset: u32,
    block_bytes: u32,
    act_stride: u32,
    out_stride: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> tables: array<u32>;

const ROWS_PER_WG: u32 = 8u;
const LANES_PER_ROW: u32 = 32u;
const TILE_BLOCKS: u32 = 64u;
const ACT_WORDS_PER_BLOCK: u32 = 9u;
const WORDS_PER_PAIR: u32 = 17u;

var<workgroup> x_smem: array<u32, 576>;
var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn linear_q8_dp4a(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let row_in_wg = lid / LANES_PER_ROW;
    let lane = lid % LANES_PER_ROW;
    let row = group.x * ROWS_PER_WG + row_in_wg;
    let act_token = group.y * params.act_stride;
    let valid_row = row < params.rows;

    // 4 lane 覆盖一个 34 字节 block 的 8 个 qs 字，每 lane 2 个字（8 个权重），
    // 每次迭代 1 个 warp 处理 8 个 block，摊薄循环与地址计算的成本。
    let blk_slot = lane >> 1u;
    let u32_slot = (lane & 1u) * 4u;

    let total_blocks = params.cols / 32u;
    let num_pairs = (total_blocks + 1u) / 2u;
    let row_pair_base = row * num_pairs;

    var acc = 0.0;

    for (var tile_start = 0u; tile_start < total_blocks; tile_start += TILE_BLOCKS) {
        let tile_blocks = min(TILE_BLOCKS, total_blocks - tile_start);
        let tile_words = tile_blocks * ACT_WORDS_PER_BLOCK;
        let global_act_base = act_token + tile_start * ACT_WORDS_PER_BLOCK;

        for (var i = lid; i < tile_words; i += 256u) {
            x_smem[i] = input[global_act_base + i];
        }
        workgroupBarrier();

        if (valid_row) {
            for (var local_blk = blk_slot; local_blk < tile_blocks; local_blk += 16u) {
                let global_blk = tile_start + local_blk;
                let pair_idx = global_blk >> 1u;
                let is_hi = global_blk & 1u;
                let pair_base = (row_pair_base + pair_idx) * WORDS_PER_PAIR;

                let scales = unpack2x16float(weight[pair_base]);
                let d_w = select(scales.x, scales.y, is_hi != 0u);
                let word_base = pair_base + 1u + is_hi * 8u + u32_slot;

                let act_base = local_blk * ACT_WORDS_PER_BLOCK;
                let d_x = bitcast<f32>(x_smem[act_base]);
                let x_base = act_base + 1u + u32_slot;

                let prod = dot4I8Packed(weight[word_base], x_smem[x_base])
                         + dot4I8Packed(weight[word_base + 1u], x_smem[x_base + 1u])
                         + dot4I8Packed(weight[word_base + 2u], x_smem[x_base + 2u])
                         + dot4I8Packed(weight[word_base + 3u], x_smem[x_base + 3u]);
                acc += f32(prod) * (d_w * d_x);
            }
        }
        workgroupBarrier();
    }

    partial[lid] = acc;
    workgroupBarrier();

    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            partial[lid] += partial[lid + stride];
        }
        workgroupBarrier();
    }

    if (valid_row && lane == 0u) {
        output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lid]);
    }
}
"#
    .to_owned()
}
