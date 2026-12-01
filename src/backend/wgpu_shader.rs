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
    tokens: u32,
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

/// `dot4I8Packed` 需要 Vulkan 的 integer dot product 扩展。wgpu 30 既没有对应的
/// feature flag，也查不到适配器能力，所以调用方只能「试着建 pipeline、失败就用
/// 这个标量回退」。两者结构完全一致，只有点积函数不同。
pub fn q8_0_scalar_shader() -> String {
    format!(
        "{}
{}",
        q8_0_dp4a_shader().replace("dot4I8Packed(", "dot4("),
        r#"
fn dot4(w: u32, x: u32) -> i32 {
    var acc = 0;
    for (var k = 0u; k < 4u; k++) {
        let shift = k * 8u;
        let wb = (w >> shift) & 0xffu;
        let xb = (x >> shift) & 0xffu;
        acc += select(i32(wb), i32(wb) - 256, wb >= 128u)
             * select(i32(xb), i32(xb) - 256, xb >= 128u);
    }
    return acc;
}
"#
    )
}

pub fn gemm_shader_source() -> String {
    q8_0_gemm_shader()
}

pub fn gemm_wide_shader_source() -> String {
    q8_0_gemm_wide_shader()
}

fn q8_0_gemm_shader() -> String {
    r#"
struct Params {
    cols: u32,
    rows: u32,
    row_offset: u32,
    block_bytes: u32,
    act_stride: u32,
    out_stride: u32,
    tokens: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> tables: array<u32>;

const GEMM_BM: u32 = 64u;
const GEMM_BT: u32 = 32u;
const WORDS_PER_PAIR: u32 = 17u;
const ACT_WORDS_PER_BLOCK: u32 = 9u;

// 128 threads = 16 row slots x 8 token slots；每线程算 4 行 x 4 token，
// 一个 weight u32 被 4 个 token 复用。全部用标量，避免动态下标掉进 local memory。
@compute @workgroup_size(16, 8, 1)
fn linear_q8_gemm(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let row_slot = lid / 8u;
    let token_slot = lid % 8u;
    let row0 = group.x * GEMM_BM + row_slot * 4u;
    let token0 = group.y * GEMM_BT + token_slot * 4u;
    if (row0 >= params.rows) { return; }

    let last_token = params.tokens - 1u;
    let total_blocks = params.cols / 32u;
    let num_pairs = (total_blocks + 1u) / 2u;

    let t0 = min(token0 + 0u, last_token);
    let t1 = min(token0 + 1u, last_token);
    let t2 = min(token0 + 2u, last_token);
    let t3 = min(token0 + 3u, last_token);
    let act0 = t0 * params.act_stride;
    let act1 = t1 * params.act_stride;
    let act2 = t2 * params.act_stride;
    let act3 = t3 * params.act_stride;
    let out0 = t0 * params.out_stride + params.row_offset + row0;
    let out1 = t1 * params.out_stride + params.row_offset + row0;
    let out2 = t2 * params.out_stride + params.row_offset + row0;
    let out3 = t3 * params.out_stride + params.row_offset + row0;

    let row1 = min(row0 + 1u, params.rows - 1u);
    let row2 = min(row0 + 2u, params.rows - 1u);
    let row3 = min(row0 + 3u, params.rows - 1u);
    let row_ok1 = row0 + 1u < params.rows;
    let row_ok2 = row0 + 2u < params.rows;
    let row_ok3 = row0 + 3u < params.rows;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var block = 0u; block < total_blocks; block++) {
        let pair = block / 2u;
        let hi = block % 2u;
        let p0 = (row0 * num_pairs + pair) * WORDS_PER_PAIR;
        let p1 = (row1 * num_pairs + pair) * WORDS_PER_PAIR;
        let p2 = (row2 * num_pairs + pair) * WORDS_PER_PAIR;
        let p3 = (row3 * num_pairs + pair) * WORDS_PER_PAIR;
        let s0 = unpack2x16float(weight[p0]);
        let s1 = unpack2x16float(weight[p1]);
        let s2 = unpack2x16float(weight[p2]);
        let s3 = unpack2x16float(weight[p3]);
        let dw0 = select(s0.x, s0.y, hi == 1u);
        let dw1 = select(s1.x, s1.y, hi == 1u);
        let dw2 = select(s2.x, s2.y, hi == 1u);
        let dw3 = select(s3.x, s3.y, hi == 1u);
        let w0 = p0 + 1u + hi * 8u;
        let w1 = p1 + 1u + hi * 8u;
        let w2 = p2 + 1u + hi * 8u;
        let w3 = p3 + 1u + hi * 8u;
        let ab = block * ACT_WORDS_PER_BLOCK;
        let dx = vec4<f32>(
            bitcast<f32>(input[act0 + ab]),
            bitcast<f32>(input[act1 + ab]),
            bitcast<f32>(input[act2 + ab]),
            bitcast<f32>(input[act3 + ab]),
        );

        var i0 = vec4<i32>(0);
        var i1 = vec4<i32>(0);
        var i2 = vec4<i32>(0);
        var i3 = vec4<i32>(0);
        for (var slot = 0u; slot < 8u; slot++) {
            let b0 = weight[w0 + slot];
            let b1 = weight[w1 + slot];
            let b2 = weight[w2 + slot];
            let b3 = weight[w3 + slot];
            let a0 = input[act0 + ab + 1u + slot];
            let a1 = input[act1 + ab + 1u + slot];
            let a2 = input[act2 + ab + 1u + slot];
            let a3 = input[act3 + ab + 1u + slot];
            i0 += vec4<i32>(dot4I8Packed(b0, a0), dot4I8Packed(b0, a1), dot4I8Packed(b0, a2), dot4I8Packed(b0, a3));
            i1 += vec4<i32>(dot4I8Packed(b1, a0), dot4I8Packed(b1, a1), dot4I8Packed(b1, a2), dot4I8Packed(b1, a3));
            i2 += vec4<i32>(dot4I8Packed(b2, a0), dot4I8Packed(b2, a1), dot4I8Packed(b2, a2), dot4I8Packed(b2, a3));
            i3 += vec4<i32>(dot4I8Packed(b3, a0), dot4I8Packed(b3, a1), dot4I8Packed(b3, a2), dot4I8Packed(b3, a3));
        }
        acc0 += vec4<f32>(i0) * (dw0 * dx);
        acc1 += vec4<f32>(i1) * (dw1 * dx);
        acc2 += vec4<f32>(i2) * (dw2 * dx);
        acc3 += vec4<f32>(i3) * (dw3 * dx);
    }

    output[out0] = bitcast<u32>(acc0.x);
    output[out1] = bitcast<u32>(acc0.y);
    output[out2] = bitcast<u32>(acc0.z);
    output[out3] = bitcast<u32>(acc0.w);
    if (row_ok1) {
        output[out0 + 1u] = bitcast<u32>(acc1.x);
        output[out1 + 1u] = bitcast<u32>(acc1.y);
        output[out2 + 1u] = bitcast<u32>(acc1.z);
        output[out3 + 1u] = bitcast<u32>(acc1.w);
    }
    if (row_ok2) {
        output[out0 + 2u] = bitcast<u32>(acc2.x);
        output[out1 + 2u] = bitcast<u32>(acc2.y);
        output[out2 + 2u] = bitcast<u32>(acc2.z);
        output[out3 + 2u] = bitcast<u32>(acc2.w);
    }
    if (row_ok3) {
        output[out0 + 3u] = bitcast<u32>(acc3.x);
        output[out1 + 3u] = bitcast<u32>(acc3.y);
        output[out2 + 3u] = bitcast<u32>(acc3.z);
        output[out3 + 3u] = bitcast<u32>(acc3.w);
    }
}
"#
    .to_owned()
}

// 宽变体：每线程 8 行 x 4 token，每 slot 12 次 load 换 32 次 dp4a（窄版是 8 换 16）。
// BM=128，所以只适合行数够多的张量，否则 workgroup 数太少。
fn q8_0_gemm_wide_shader() -> String {
    r#"
struct Params {
    cols: u32,
    rows: u32,
    row_offset: u32,
    block_bytes: u32,
    act_stride: u32,
    out_stride: u32,
    tokens: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> tables: array<u32>;

const WIDE_BM: u32 = 128u;
const WIDE_BT: u32 = 32u;
const WORDS_PER_PAIR: u32 = 17u;
const ACT_WORDS_PER_BLOCK: u32 = 9u;

@compute @workgroup_size(16, 8, 1)
fn linear_q8_gemm_wide(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let row_slot = lid / 8u;
    let token_slot = lid % 8u;
    let row0u = group.x * WIDE_BM + row_slot * 8;
    let token0 = group.y * WIDE_BT + token_slot * 4u;
    if (row0u >= params.rows) { return; }

    let last_token = params.tokens - 1u;
    let total_blocks = params.cols / 32u;
    let num_pairs = (total_blocks + 1u) / 2u;
    let t0u = min(token0 + 0u, last_token);
    let t1u = min(token0 + 1u, last_token);
    let t2u = min(token0 + 2u, last_token);
    let t3u = min(token0 + 3u, last_token);
    let act0 = t0u * params.act_stride;
    let act1 = t1u * params.act_stride;
    let act2 = t2u * params.act_stride;
    let act3 = t3u * params.act_stride;
    let out0u = t0u * params.out_stride + params.row_offset + row0u;
    let out1u = t1u * params.out_stride + params.row_offset + row0u;
    let out2u = t2u * params.out_stride + params.row_offset + row0u;
    let out3u = t3u * params.out_stride + params.row_offset + row0u;
    let out4u = t0u * params.out_stride + params.row_offset + row0u;
    let out5u = t1u * params.out_stride + params.row_offset + row0u;
    let out6u = t2u * params.out_stride + params.row_offset + row0u;
    let out7u = t3u * params.out_stride + params.row_offset + row0u;
    let row1u = min(row0u + 1u, params.rows - 1u);
    let row2u = min(row0u + 2u, params.rows - 1u);
    let row3u = min(row0u + 3u, params.rows - 1u);
    let row4u = min(row0u + 4u, params.rows - 1u);
    let row5u = min(row0u + 5u, params.rows - 1u);
    let row6u = min(row0u + 6u, params.rows - 1u);
    let row7u = min(row0u + 7u, params.rows - 1u);
    let row_ok1u = row0u + 1u < params.rows;
    let row_ok2u = row0u + 2u < params.rows;
    let row_ok3u = row0u + 3u < params.rows;
    let row_ok4u = row0u + 4u < params.rows;
    let row_ok5u = row0u + 5u < params.rows;
    let row_ok6u = row0u + 6u < params.rows;
    let row_ok7u = row0u + 7u < params.rows;
    var acc0u = vec4<f32>(0.0);
    var acc1u = vec4<f32>(0.0);
    var acc2u = vec4<f32>(0.0);
    var acc3u = vec4<f32>(0.0);
    var acc4u = vec4<f32>(0.0);
    var acc5u = vec4<f32>(0.0);
    var acc6u = vec4<f32>(0.0);
    var acc7u = vec4<f32>(0.0);

    for (var block = 0u; block < total_blocks; block++) {
        let pair = block / 2u;
        let hi = block % 2u;
        let p0u = (row0u * num_pairs + pair) * WORDS_PER_PAIR;
        let p1u = (row1u * num_pairs + pair) * WORDS_PER_PAIR;
        let p2u = (row2u * num_pairs + pair) * WORDS_PER_PAIR;
        let p3u = (row3u * num_pairs + pair) * WORDS_PER_PAIR;
        let p4u = (row4u * num_pairs + pair) * WORDS_PER_PAIR;
        let p5u = (row5u * num_pairs + pair) * WORDS_PER_PAIR;
        let p6u = (row6u * num_pairs + pair) * WORDS_PER_PAIR;
        let p7u = (row7u * num_pairs + pair) * WORDS_PER_PAIR;
        let s0u = unpack2x16float(weight[p0u]);
        let s1u = unpack2x16float(weight[p1u]);
        let s2u = unpack2x16float(weight[p2u]);
        let s3u = unpack2x16float(weight[p3u]);
        let s4u = unpack2x16float(weight[p4u]);
        let s5u = unpack2x16float(weight[p5u]);
        let s6u = unpack2x16float(weight[p6u]);
        let s7u = unpack2x16float(weight[p7u]);
        let dw0u = select(s0u.x, s0u.y, hi == 1u);
        let dw1u = select(s1u.x, s1u.y, hi == 1u);
        let dw2u = select(s2u.x, s2u.y, hi == 1u);
        let dw3u = select(s3u.x, s3u.y, hi == 1u);
        let dw4u = select(s4u.x, s4u.y, hi == 1u);
        let dw5u = select(s5u.x, s5u.y, hi == 1u);
        let dw6u = select(s6u.x, s6u.y, hi == 1u);
        let dw7u = select(s7u.x, s7u.y, hi == 1u);
        let w0u = p0u + 1u + hi * 8u;
        let w1u = p1u + 1u + hi * 8u;
        let w2u = p2u + 1u + hi * 8u;
        let w3u = p3u + 1u + hi * 8u;
        let w4u = p4u + 1u + hi * 8u;
        let w5u = p5u + 1u + hi * 8u;
        let w6u = p6u + 1u + hi * 8u;
        let w7u = p7u + 1u + hi * 8u;
        let ab = block * ACT_WORDS_PER_BLOCK;
        let dx = vec4<f32>(
            bitcast<f32>(input[act0 + ab]),
            bitcast<f32>(input[act1 + ab]),
            bitcast<f32>(input[act2 + ab]),
            bitcast<f32>(input[act3 + ab]),
        );

        var i0u = vec4<i32>(0);
        var i1u = vec4<i32>(0);
        var i2u = vec4<i32>(0);
        var i3u = vec4<i32>(0);
        var i4u = vec4<i32>(0);
        var i5u = vec4<i32>(0);
        var i6u = vec4<i32>(0);
        var i7u = vec4<i32>(0);
        for (var slot = 0u; slot < 8u; slot++) {
            let b0u = weight[w0u + slot];
            let b1u = weight[w1u + slot];
            let b2u = weight[w2u + slot];
            let b3u = weight[w3u + slot];
            let b4u = weight[w4u + slot];
            let b5u = weight[w5u + slot];
            let b6u = weight[w6u + slot];
            let b7u = weight[w7u + slot];
            let a0u = input[act0 + ab + 1u + slot];
            let a1u = input[act1 + ab + 1u + slot];
            let a2u = input[act2 + ab + 1u + slot];
            let a3u = input[act3 + ab + 1u + slot];
            i0u += vec4<i32>(dot4I8Packed(b0u, a0u), dot4I8Packed(b0u, a1u), dot4I8Packed(b0u, a2u), dot4I8Packed(b0u, a3u));
            i1u += vec4<i32>(dot4I8Packed(b1u, a0u), dot4I8Packed(b1u, a1u), dot4I8Packed(b1u, a2u), dot4I8Packed(b1u, a3u));
            i2u += vec4<i32>(dot4I8Packed(b2u, a0u), dot4I8Packed(b2u, a1u), dot4I8Packed(b2u, a2u), dot4I8Packed(b2u, a3u));
            i3u += vec4<i32>(dot4I8Packed(b3u, a0u), dot4I8Packed(b3u, a1u), dot4I8Packed(b3u, a2u), dot4I8Packed(b3u, a3u));
            i4u += vec4<i32>(dot4I8Packed(b4u, a0u), dot4I8Packed(b4u, a1u), dot4I8Packed(b4u, a2u), dot4I8Packed(b4u, a3u));
            i5u += vec4<i32>(dot4I8Packed(b5u, a0u), dot4I8Packed(b5u, a1u), dot4I8Packed(b5u, a2u), dot4I8Packed(b5u, a3u));
            i6u += vec4<i32>(dot4I8Packed(b6u, a0u), dot4I8Packed(b6u, a1u), dot4I8Packed(b6u, a2u), dot4I8Packed(b6u, a3u));
            i7u += vec4<i32>(dot4I8Packed(b7u, a0u), dot4I8Packed(b7u, a1u), dot4I8Packed(b7u, a2u), dot4I8Packed(b7u, a3u));
        }
        acc0u += vec4<f32>(i0u) * (dw0u * dx);
        acc1u += vec4<f32>(i1u) * (dw1u * dx);
        acc2u += vec4<f32>(i2u) * (dw2u * dx);
        acc3u += vec4<f32>(i3u) * (dw3u * dx);
        acc4u += vec4<f32>(i4u) * (dw4u * dx);
        acc5u += vec4<f32>(i5u) * (dw5u * dx);
        acc6u += vec4<f32>(i6u) * (dw6u * dx);
        acc7u += vec4<f32>(i7u) * (dw7u * dx);
    }

    output[out0u] = bitcast<u32>(acc0u.x);
    output[out1u] = bitcast<u32>(acc0u.y);
    output[out2u] = bitcast<u32>(acc0u.z);
    output[out3u] = bitcast<u32>(acc0u.w);
    if (row_ok1u) {
        output[out0u + 1u] = bitcast<u32>(acc1u.x);
        output[out1u + 1u] = bitcast<u32>(acc1u.y);
        output[out2u + 1u] = bitcast<u32>(acc1u.z);
        output[out3u + 1u] = bitcast<u32>(acc1u.w);
    }
    if (row_ok2u) {
        output[out0u + 2u] = bitcast<u32>(acc2u.x);
        output[out1u + 2u] = bitcast<u32>(acc2u.y);
        output[out2u + 2u] = bitcast<u32>(acc2u.z);
        output[out3u + 2u] = bitcast<u32>(acc2u.w);
    }
    if (row_ok3u) {
        output[out0u + 3u] = bitcast<u32>(acc3u.x);
        output[out1u + 3u] = bitcast<u32>(acc3u.y);
        output[out2u + 3u] = bitcast<u32>(acc3u.z);
        output[out3u + 3u] = bitcast<u32>(acc3u.w);
    }
    if (row_ok4u) {
        output[out0u + 4u] = bitcast<u32>(acc4u.x);
        output[out1u + 4u] = bitcast<u32>(acc4u.y);
        output[out2u + 4u] = bitcast<u32>(acc4u.z);
        output[out3u + 4u] = bitcast<u32>(acc4u.w);
    }
    if (row_ok5u) {
        output[out0u + 5u] = bitcast<u32>(acc5u.x);
        output[out1u + 5u] = bitcast<u32>(acc5u.y);
        output[out2u + 5u] = bitcast<u32>(acc5u.z);
        output[out3u + 5u] = bitcast<u32>(acc5u.w);
    }
    if (row_ok6u) {
        output[out0u + 6u] = bitcast<u32>(acc6u.x);
        output[out1u + 6u] = bitcast<u32>(acc6u.y);
        output[out2u + 6u] = bitcast<u32>(acc6u.z);
        output[out3u + 6u] = bitcast<u32>(acc6u.w);
    }
    if (row_ok7u) {
        output[out0u + 7u] = bitcast<u32>(acc7u.x);
        output[out1u + 7u] = bitcast<u32>(acc7u.y);
        output[out2u + 7u] = bitcast<u32>(acc7u.z);
        output[out3u + 7u] = bitcast<u32>(acc7u.w);
    }
}
"#
    .to_owned()
}
