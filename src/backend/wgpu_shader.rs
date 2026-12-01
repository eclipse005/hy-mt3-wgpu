use std::fmt::Write;

use crate::gguf::QuantType;

pub fn entry_point(quant: QuantType) -> &'static str {
    match quant {
        QuantType::Q8_0 => "linear_q8_dp4a",
        QuantType::Q4_K => "linear_q4k_dp4a",
        QuantType::Q6_K => "linear_q6k_dp4a",
        QuantType::IQ2_S => "linear_iq2s_dp4a",
        QuantType::IQ3_S => "linear_iq3s_dp4a",
        _ => "linear",
    }
}

const Q8_COMMON: &str = r#"    struct Params {
        cols: u32,
        rows: u32,
        row_offset: u32,
        block_bytes: u32,
        act_stride: u32,
        out_stride: u32,
        tokens: u32,
        scales_stride: u32,
        split_k: u32,
        split_plane: u32,
        pad0: u32,
        pad1: u32,
    };

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<vec4<u32>>;
    @group(0) @binding(2) var<storage, read> weight: array<vec4<u32>>;
    @group(0) @binding(3) var<storage, read_write> output: array<u32>;
    @group(0) @binding(4) var<storage, read> tables: array<u32>;
    @group(0) @binding(5) var<storage, read> weight_scale: array<u32>;

    const ACT_VEC4_PER_BLOCK: u32 = 3u;
    var<workgroup> partial: array<f32, 256>;

    // 一个 vec4 = 4 个 u32 = 16 个 int8 权重
    fn dot4(w: vec4<u32>, x: vec4<u32>) -> i32 {
        return dot4I8Packed(w.x, x.x) + dot4I8Packed(w.y, x.y)
             + dot4I8Packed(w.z, x.z) + dot4I8Packed(w.w, x.w);
    }

    fn unpack_i16_lo(w: u32) -> i32 {
        return extractBits(bitcast<i32>(w), 0u, 16u);
    }

    fn unpack_i16_hi(w: u32) -> i32 {
        return extractBits(bitcast<i32>(w), 16u, 16u);
    }

    fn bsum32(w: u32) -> i32 {
        return unpack_i16_lo(w) + unpack_i16_hi(w);
    }

    // 把 4 个打包的非负 u8 网格值（<=127）按 s4 的 4 个符号位取二补码（无进位，g==0 安全）。
    fn apply_signs4(g: u32, s4: u32) -> u32 {
        let nz = ((g + 0x7f7f7f7fu) >> 7u) & 0x01010101u;
        let inc = ((s4 * 0x00204081u) & 0x01010101u) & nz;
        let m = inc * 255u;
        return (g ^ m) + inc;
    }

    // IQ3_S：2 个低 8 位索引 + 4 个高位 bit + 16 个符号位 -> 16 个有符号 i8（1 个 vec4）。
    fn iq3s_unpack_vec4(q: u32, qh_nibble: u32, s16: u32) -> vec4<u32> {
        let i0 = (q & 0xffu) | ((qh_nibble & 1u) << 8u);
        let i1 = ((q >> 8u) & 0xffu) | (((qh_nibble >> 1u) & 1u) << 8u);
        let i2 = ((q >> 16u) & 0xffu) | (((qh_nibble >> 2u) & 1u) << 8u);
        let i3 = ((q >> 24u) & 0xffu) | (((qh_nibble >> 3u) & 1u) << 8u);
        return vec4<u32>(
            apply_signs4(tables[2048u + i0], s16 & 0xfu),
            apply_signs4(tables[2048u + i1], (s16 >> 4u) & 0xfu),
            apply_signs4(tables[2048u + i2], (s16 >> 8u) & 0xfu),
            apply_signs4(tables[2048u + i3], (s16 >> 12u) & 0xfu),
        );
    }

    // IQ2_S：2 个低 8 位索引 + 4 位高位 + 16 个符号位 -> 16 个有符号 i8（1 个 vec4）。
    fn iq2s_unpack_vec4(q16: u32, qh4: u32, s16: u32) -> vec4<u32> {
        let i0 = (q16 & 0xffu) | ((qh4 & 3u) << 8u);
        let i1 = ((q16 >> 8u) & 0xffu) | (((qh4 >> 2u) & 3u) << 8u);
        return vec4<u32>(
            apply_signs4(tables[i0 * 2u], s16 & 0xfu),
            apply_signs4(tables[i0 * 2u + 1u], (s16 >> 4u) & 0xfu),
            apply_signs4(tables[i1 * 2u], (s16 >> 8u) & 0xfu),
            apply_signs4(tables[i1 * 2u + 1u], (s16 >> 12u) & 0xfu),
        );
    }"#;

const Q8_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 8u;
    const LANES_PER_ROW: u32 = 32u;
    const TILE_BLOCKS: u32 = 64u;
    var<workgroup> x_smem: array<vec4<u32>, 192>;

    // 2 个 lane 摊一个 32 权重 block（各 1 个 vec4 = 16 个权重），warp 一轮 16 块。
    @compute @workgroup_size(256, 1, 1)
    fn linear_q8_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_in_wg = lid / LANES_PER_ROW;
        let lane = lid % LANES_PER_ROW;
        let row = group.x * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_blocks = params.cols / 32u;
        let num_pairs = (total_blocks + 1u) / 2u;
        let blk_slot = lane >> 1u;
        let word_half = lane & 1u;
        let qs_row = row * (num_pairs * 4u);
        let scale_row = row * params.scales_stride;
        let act_base = group.y * (params.act_stride / 4u);

        var acc = 0.0;
        for (var tile_start = 0u; tile_start < total_blocks; tile_start += TILE_BLOCKS) {
            let tile_blocks = min(TILE_BLOCKS, total_blocks - tile_start);
            let tile_vec4 = tile_blocks * ACT_VEC4_PER_BLOCK;
            let src = act_base + tile_start * ACT_VEC4_PER_BLOCK;
            for (var i = lid; i < tile_vec4; i += 256u) {
                x_smem[i] = input[src + i];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_blk = blk_slot; local_blk < tile_blocks; local_blk += 16u) {
                    let global_blk = tile_start + local_blk;
                    let pair = global_blk >> 1u;
                    let hi = global_blk & 1u;
                    let s = unpack2x16float(weight_scale[scale_row + pair]);
                    let d_w = select(s.x, s.y, hi == 1u);
                    let w = weight[qs_row + hi * (num_pairs * 2u) + pair * 2u + word_half];
                    let x = x_smem[local_blk * ACT_VEC4_PER_BLOCK + 1u + word_half];
                    let d_x = bitcast<f32>(x_smem[local_blk * ACT_VEC4_PER_BLOCK].x);
                    acc += f32(dot4(w, x)) * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        partial[lid] = acc;
        workgroupBarrier();
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        if (valid && lane == 0u) {
            output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lid]);
        }
    }"#;

const Q8_GEMM: &str = r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 32u;

    // 每线程 4 行 x 4 token；支持 group.z 方向的 Split-K，按 pair 展开使 weight_scale 只读一次。
    @compute @workgroup_size(16, 8, 1)
    fn linear_q8_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let token_slot = lid % 8u;
        let row0 = group.y * GEMM_BM + row_slot * 4u;
        let token0 = group.x * GEMM_BT + token_slot * 4u;
        if (row0 >= params.rows || token0 >= params.tokens) { return; }

        let total_blocks = params.cols / 32u;
        let np = (total_blocks + 1u) / 2u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let pairs_per_split = (np + split_k - 1u) / split_k;
        let pair_start = split_id * pairs_per_split;
        let pair_end = min(pair_start + pairs_per_split, np);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(token0 + 0u, last_token) * act_vec4_stride;
        let at1 = min(token0 + 1u, last_token) * act_vec4_stride;
        let at2 = min(token0 + 2u, last_token) * act_vec4_stride;
        let at3 = min(token0 + 3u, last_token) * act_vec4_stride;

        let r0 = min(row0 + 0u, last_row);
        let r1 = min(row0 + 1u, last_row);
        let r2 = min(row0 + 2u, last_row);
        let r3 = min(row0 + 3u, last_row);
        let qr0 = r0 * params.scales_stride;
        let qr1 = r1 * params.scales_stride;
        let qr2 = r2 * params.scales_stride;
        let qr3 = r3 * params.scales_stride;
        let w_row_stride = np * 4u;
        let w_hi_off = np * 2u;
        let wb0 = r0 * w_row_stride;
        let wb1 = r1 * w_row_stride;
        let wb2 = r2 * w_row_stride;
        let wb3 = r3 * w_row_stride;

        var acc0u = vec4<f32>(0.0);
        var acc1u = vec4<f32>(0.0);
        var acc2u = vec4<f32>(0.0);
        var acc3u = vec4<f32>(0.0);

        for (var pair = pair_start; pair < pair_end; pair++) {
            let sc0 = weight_scale[qr0 + pair];
            let sc1 = weight_scale[qr1 + pair];
            let sc2 = weight_scale[qr2 + pair];
            let sc3 = weight_scale[qr3 + pair];
            let p2 = pair * 2u;

            // hi = 0
            {
                let blk_off = (pair * 2u) * ACT_VEC4_PER_BLOCK;
                let a0 = input[at0 + blk_off + 1u];
                let a0h = input[at0 + blk_off + 2u];
                let a1 = input[at1 + blk_off + 1u];
                let a1h = input[at1 + blk_off + 2u];
                let a2 = input[at2 + blk_off + 1u];
                let a2h = input[at2 + blk_off + 2u];
                let a3 = input[at3 + blk_off + 1u];
                let a3h = input[at3 + blk_off + 2u];
                let dx = vec4<f32>(
                    bitcast<f32>(input[at0 + blk_off].x),
                    bitcast<f32>(input[at1 + blk_off].x),
                    bitcast<f32>(input[at2 + blk_off].x),
                    bitcast<f32>(input[at3 + blk_off].x),
                );
                let w0l = weight[wb0 + p2];
                let w0h = weight[wb0 + p2 + 1u];
                let i0u = vec4<i32>(dot4(w0l, a0) + dot4(w0h, a0h), dot4(w0l, a1) + dot4(w0h, a1h), dot4(w0l, a2) + dot4(w0h, a2h), dot4(w0l, a3) + dot4(w0h, a3h));
                acc0u += vec4<f32>(i0u) * (unpack2x16float(sc0).x * dx);

                let w1l = weight[wb1 + p2];
                let w1h = weight[wb1 + p2 + 1u];
                let i1u = vec4<i32>(dot4(w1l, a0) + dot4(w1h, a0h), dot4(w1l, a1) + dot4(w1h, a1h), dot4(w1l, a2) + dot4(w1h, a2h), dot4(w1l, a3) + dot4(w1h, a3h));
                acc1u += vec4<f32>(i1u) * (unpack2x16float(sc1).x * dx);

                let w2l = weight[wb2 + p2];
                let w2h = weight[wb2 + p2 + 1u];
                let i2u = vec4<i32>(dot4(w2l, a0) + dot4(w2h, a0h), dot4(w2l, a1) + dot4(w2h, a1h), dot4(w2l, a2) + dot4(w2h, a2h), dot4(w2l, a3) + dot4(w2h, a3h));
                acc2u += vec4<f32>(i2u) * (unpack2x16float(sc2).x * dx);

                let w3l = weight[wb3 + p2];
                let w3h = weight[wb3 + p2 + 1u];
                let i3u = vec4<i32>(dot4(w3l, a0) + dot4(w3h, a0h), dot4(w3l, a1) + dot4(w3h, a1h), dot4(w3l, a2) + dot4(w3h, a2h), dot4(w3l, a3) + dot4(w3h, a3h));
                acc3u += vec4<f32>(i3u) * (unpack2x16float(sc3).x * dx);
            }

            // hi = 1
            let blk1 = pair * 2u + 1u;
            if (blk1 < total_blocks) {
                let blk_off = blk1 * ACT_VEC4_PER_BLOCK;
                let a0 = input[at0 + blk_off + 1u];
                let a0h = input[at0 + blk_off + 2u];
                let a1 = input[at1 + blk_off + 1u];
                let a1h = input[at1 + blk_off + 2u];
                let a2 = input[at2 + blk_off + 1u];
                let a2h = input[at2 + blk_off + 2u];
                let a3 = input[at3 + blk_off + 1u];
                let a3h = input[at3 + blk_off + 2u];
                let dx = vec4<f32>(
                    bitcast<f32>(input[at0 + blk_off].x),
                    bitcast<f32>(input[at1 + blk_off].x),
                    bitcast<f32>(input[at2 + blk_off].x),
                    bitcast<f32>(input[at3 + blk_off].x),
                );
                let p2h = w_hi_off + p2;
                let w0l = weight[wb0 + p2h];
                let w0h = weight[wb0 + p2h + 1u];
                let i0u = vec4<i32>(dot4(w0l, a0) + dot4(w0h, a0h), dot4(w0l, a1) + dot4(w0h, a1h), dot4(w0l, a2) + dot4(w0h, a2h), dot4(w0l, a3) + dot4(w0h, a3h));
                acc0u += vec4<f32>(i0u) * (unpack2x16float(sc0).y * dx);

                let w1l = weight[wb1 + p2h];
                let w1h = weight[wb1 + p2h + 1u];
                let i1u = vec4<i32>(dot4(w1l, a0) + dot4(w1h, a0h), dot4(w1l, a1) + dot4(w1h, a1h), dot4(w1l, a2) + dot4(w1h, a2h), dot4(w1l, a3) + dot4(w1h, a3h));
                acc1u += vec4<f32>(i1u) * (unpack2x16float(sc1).y * dx);

                let w2l = weight[wb2 + p2h];
                let w2h = weight[wb2 + p2h + 1u];
                let i2u = vec4<i32>(dot4(w2l, a0) + dot4(w2h, a0h), dot4(w2l, a1) + dot4(w2h, a1h), dot4(w2l, a2) + dot4(w2h, a2h), dot4(w2l, a3) + dot4(w2h, a3h));
                acc2u += vec4<f32>(i2u) * (unpack2x16float(sc2).y * dx);

                let w3l = weight[wb3 + p2h];
                let w3h = weight[wb3 + p2h + 1u];
                let i3u = vec4<i32>(dot4(w3l, a0) + dot4(w3h, a0h), dot4(w3l, a1) + dot4(w3h, a1h), dot4(w3l, a2) + dot4(w3h, a2h), dot4(w3l, a3) + dot4(w3h, a3h));
                acc3u += vec4<f32>(i3u) * (unpack2x16float(sc3).y * dx);
            }
        }

        let out_base = split_id * params.split_plane + token0 * params.out_stride + params.row_offset + row0;
        let tok_ok1 = token0 + 1u < params.tokens;
        let tok_ok2 = token0 + 2u < params.tokens;
        let tok_ok3 = token0 + 3u < params.tokens;

        if (row0 + 0u < params.rows) {
            output[out_base + 0u] = bitcast<u32>(acc0u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 0u] = bitcast<u32>(acc0u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 0u] = bitcast<u32>(acc0u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 0u] = bitcast<u32>(acc0u.w); }
        }
        if (row0 + 1u < params.rows) {
            output[out_base + 1u] = bitcast<u32>(acc1u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 1u] = bitcast<u32>(acc1u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 1u] = bitcast<u32>(acc1u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 1u] = bitcast<u32>(acc1u.w); }
        }
        if (row0 + 2u < params.rows) {
            output[out_base + 2u] = bitcast<u32>(acc2u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 2u] = bitcast<u32>(acc2u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 2u] = bitcast<u32>(acc2u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 2u] = bitcast<u32>(acc2u.w); }
        }
        if (row0 + 3u < params.rows) {
            output[out_base + 3u] = bitcast<u32>(acc3u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 3u] = bitcast<u32>(acc3u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 3u] = bitcast<u32>(acc3u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 3u] = bitcast<u32>(acc3u.w); }
        }
    }"#;

const Q8_GEMM_WIDE: &str = r#"
    const GEMM_BM: u32 = 128u;
    const GEMM_BT: u32 = 32u;

    // 每线程 8 行 x 4 token；支持 group.z 方向的 Split-K，按 pair 展开使 weight_scale 只读一次。
    @compute @workgroup_size(16, 8, 1)
    fn linear_q8_gemm_wide(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let token_slot = lid % 8u;
        let row0 = group.y * GEMM_BM + row_slot * 8u;
        let token0 = group.x * GEMM_BT + token_slot * 4u;
        if (row0 >= params.rows || token0 >= params.tokens) { return; }

        let total_blocks = params.cols / 32u;
        let np = (total_blocks + 1u) / 2u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let pairs_per_split = (np + split_k - 1u) / split_k;
        let pair_start = split_id * pairs_per_split;
        let pair_end = min(pair_start + pairs_per_split, np);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(token0 + 0u, last_token) * act_vec4_stride;
        let at1 = min(token0 + 1u, last_token) * act_vec4_stride;
        let at2 = min(token0 + 2u, last_token) * act_vec4_stride;
        let at3 = min(token0 + 3u, last_token) * act_vec4_stride;

        let r0 = min(row0 + 0u, last_row);
        let r1 = min(row0 + 1u, last_row);
        let r2 = min(row0 + 2u, last_row);
        let r3 = min(row0 + 3u, last_row);
        let r4 = min(row0 + 4u, last_row);
        let r5 = min(row0 + 5u, last_row);
        let r6 = min(row0 + 6u, last_row);
        let r7 = min(row0 + 7u, last_row);
        let w_row_stride = np * 4u;
        let w_hi_off = np * 2u;
        let ss = params.scales_stride;

        var acc0u = vec4<f32>(0.0);
        var acc1u = vec4<f32>(0.0);
        var acc2u = vec4<f32>(0.0);
        var acc3u = vec4<f32>(0.0);
        var acc4u = vec4<f32>(0.0);
        var acc5u = vec4<f32>(0.0);
        var acc6u = vec4<f32>(0.0);
        var acc7u = vec4<f32>(0.0);

        for (var pair = pair_start; pair < pair_end; pair++) {
            let sc0 = weight_scale[r0 * ss + pair];
            let sc1 = weight_scale[r1 * ss + pair];
            let sc2 = weight_scale[r2 * ss + pair];
            let sc3 = weight_scale[r3 * ss + pair];
            let sc4 = weight_scale[r4 * ss + pair];
            let sc5 = weight_scale[r5 * ss + pair];
            let sc6 = weight_scale[r6 * ss + pair];
            let sc7 = weight_scale[r7 * ss + pair];
            let p2 = pair * 2u;

            // hi = 0
            {
                let blk_off = (pair * 2u) * ACT_VEC4_PER_BLOCK;
                let a0 = input[at0 + blk_off + 1u];
                let a0h = input[at0 + blk_off + 2u];
                let a1 = input[at1 + blk_off + 1u];
                let a1h = input[at1 + blk_off + 2u];
                let a2 = input[at2 + blk_off + 1u];
                let a2h = input[at2 + blk_off + 2u];
                let a3 = input[at3 + blk_off + 1u];
                let a3h = input[at3 + blk_off + 2u];
                let dx = vec4<f32>(
                    bitcast<f32>(input[at0 + blk_off].x),
                    bitcast<f32>(input[at1 + blk_off].x),
                    bitcast<f32>(input[at2 + blk_off].x),
                    bitcast<f32>(input[at3 + blk_off].x),
                );
                let w0 = r0 * w_row_stride + p2;
                let w0l = weight[w0]; let w0h = weight[w0 + 1u];
                acc0u += vec4<f32>(vec4<i32>(dot4(w0l, a0) + dot4(w0h, a0h), dot4(w0l, a1) + dot4(w0h, a1h), dot4(w0l, a2) + dot4(w0h, a2h), dot4(w0l, a3) + dot4(w0h, a3h))) * (unpack2x16float(sc0).x * dx);

                let w1 = r1 * w_row_stride + p2;
                let w1l = weight[w1]; let w1h = weight[w1 + 1u];
                acc1u += vec4<f32>(vec4<i32>(dot4(w1l, a0) + dot4(w1h, a0h), dot4(w1l, a1) + dot4(w1h, a1h), dot4(w1l, a2) + dot4(w1h, a2h), dot4(w1l, a3) + dot4(w1h, a3h))) * (unpack2x16float(sc1).x * dx);

                let w2 = r2 * w_row_stride + p2;
                let w2l = weight[w2]; let w2h = weight[w2 + 1u];
                acc2u += vec4<f32>(vec4<i32>(dot4(w2l, a0) + dot4(w2h, a0h), dot4(w2l, a1) + dot4(w2h, a1h), dot4(w2l, a2) + dot4(w2h, a2h), dot4(w2l, a3) + dot4(w2h, a3h))) * (unpack2x16float(sc2).x * dx);

                let w3 = r3 * w_row_stride + p2;
                let w3l = weight[w3]; let w3h = weight[w3 + 1u];
                acc3u += vec4<f32>(vec4<i32>(dot4(w3l, a0) + dot4(w3h, a0h), dot4(w3l, a1) + dot4(w3h, a1h), dot4(w3l, a2) + dot4(w3h, a2h), dot4(w3l, a3) + dot4(w3h, a3h))) * (unpack2x16float(sc3).x * dx);

                let w4 = r4 * w_row_stride + p2;
                let w4l = weight[w4]; let w4h = weight[w4 + 1u];
                acc4u += vec4<f32>(vec4<i32>(dot4(w4l, a0) + dot4(w4h, a0h), dot4(w4l, a1) + dot4(w4h, a1h), dot4(w4l, a2) + dot4(w4h, a2h), dot4(w4l, a3) + dot4(w4h, a3h))) * (unpack2x16float(sc4).x * dx);

                let w5 = r5 * w_row_stride + p2;
                let w5l = weight[w5]; let w5h = weight[w5 + 1u];
                acc5u += vec4<f32>(vec4<i32>(dot4(w5l, a0) + dot4(w5h, a0h), dot4(w5l, a1) + dot4(w5h, a1h), dot4(w5l, a2) + dot4(w5h, a2h), dot4(w5l, a3) + dot4(w5h, a3h))) * (unpack2x16float(sc5).x * dx);

                let w6 = r6 * w_row_stride + p2;
                let w6l = weight[w6]; let w6h = weight[w6 + 1u];
                acc6u += vec4<f32>(vec4<i32>(dot4(w6l, a0) + dot4(w6h, a0h), dot4(w6l, a1) + dot4(w6h, a1h), dot4(w6l, a2) + dot4(w6h, a2h), dot4(w6l, a3) + dot4(w6h, a3h))) * (unpack2x16float(sc6).x * dx);

                let w7 = r7 * w_row_stride + p2;
                let w7l = weight[w7]; let w7h = weight[w7 + 1u];
                acc7u += vec4<f32>(vec4<i32>(dot4(w7l, a0) + dot4(w7h, a0h), dot4(w7l, a1) + dot4(w7h, a1h), dot4(w7l, a2) + dot4(w7h, a2h), dot4(w7l, a3) + dot4(w7h, a3h))) * (unpack2x16float(sc7).x * dx);
            }

            // hi = 1
            let blk1 = pair * 2u + 1u;
            if (blk1 < total_blocks) {
                let blk_off = blk1 * ACT_VEC4_PER_BLOCK;
                let a0 = input[at0 + blk_off + 1u];
                let a0h = input[at0 + blk_off + 2u];
                let a1 = input[at1 + blk_off + 1u];
                let a1h = input[at1 + blk_off + 2u];
                let a2 = input[at2 + blk_off + 1u];
                let a2h = input[at2 + blk_off + 2u];
                let a3 = input[at3 + blk_off + 1u];
                let a3h = input[at3 + blk_off + 2u];
                let dx = vec4<f32>(
                    bitcast<f32>(input[at0 + blk_off].x),
                    bitcast<f32>(input[at1 + blk_off].x),
                    bitcast<f32>(input[at2 + blk_off].x),
                    bitcast<f32>(input[at3 + blk_off].x),
                );
                let p2h = w_hi_off + p2;
                let w0 = r0 * w_row_stride + p2h;
                let w0l = weight[w0]; let w0h = weight[w0 + 1u];
                acc0u += vec4<f32>(vec4<i32>(dot4(w0l, a0) + dot4(w0h, a0h), dot4(w0l, a1) + dot4(w0h, a1h), dot4(w0l, a2) + dot4(w0h, a2h), dot4(w0l, a3) + dot4(w0h, a3h))) * (unpack2x16float(sc0).y * dx);

                let w1 = r1 * w_row_stride + p2h;
                let w1l = weight[w1]; let w1h = weight[w1 + 1u];
                acc1u += vec4<f32>(vec4<i32>(dot4(w1l, a0) + dot4(w1h, a0h), dot4(w1l, a1) + dot4(w1h, a1h), dot4(w1l, a2) + dot4(w1h, a2h), dot4(w1l, a3) + dot4(w1h, a3h))) * (unpack2x16float(sc1).y * dx);

                let w2 = r2 * w_row_stride + p2h;
                let w2l = weight[w2]; let w2h = weight[w2 + 1u];
                acc2u += vec4<f32>(vec4<i32>(dot4(w2l, a0) + dot4(w2h, a0h), dot4(w2l, a1) + dot4(w2h, a1h), dot4(w2l, a2) + dot4(w2h, a2h), dot4(w2l, a3) + dot4(w2h, a3h))) * (unpack2x16float(sc2).y * dx);

                let w3 = r3 * w_row_stride + p2h;
                let w3l = weight[w3]; let w3h = weight[w3 + 1u];
                acc3u += vec4<f32>(vec4<i32>(dot4(w3l, a0) + dot4(w3h, a0h), dot4(w3l, a1) + dot4(w3h, a1h), dot4(w3l, a2) + dot4(w3h, a2h), dot4(w3l, a3) + dot4(w3h, a3h))) * (unpack2x16float(sc3).y * dx);

                let w4 = r4 * w_row_stride + p2h;
                let w4l = weight[w4]; let w4h = weight[w4 + 1u];
                acc4u += vec4<f32>(vec4<i32>(dot4(w4l, a0) + dot4(w4h, a0h), dot4(w4l, a1) + dot4(w4h, a1h), dot4(w4l, a2) + dot4(w4h, a2h), dot4(w4l, a3) + dot4(w4h, a3h))) * (unpack2x16float(sc4).y * dx);

                let w5 = r5 * w_row_stride + p2h;
                let w5l = weight[w5]; let w5h = weight[w5 + 1u];
                acc5u += vec4<f32>(vec4<i32>(dot4(w5l, a0) + dot4(w5h, a0h), dot4(w5l, a1) + dot4(w5h, a1h), dot4(w5l, a2) + dot4(w5h, a2h), dot4(w5l, a3) + dot4(w5h, a3h))) * (unpack2x16float(sc5).y * dx);

                let w6 = r6 * w_row_stride + p2h;
                let w6l = weight[w6]; let w6h = weight[w6 + 1u];
                acc6u += vec4<f32>(vec4<i32>(dot4(w6l, a0) + dot4(w6h, a0h), dot4(w6l, a1) + dot4(w6h, a1h), dot4(w6l, a2) + dot4(w6h, a2h), dot4(w6l, a3) + dot4(w6h, a3h))) * (unpack2x16float(sc6).y * dx);

                let w7 = r7 * w_row_stride + p2h;
                let w7l = weight[w7]; let w7h = weight[w7 + 1u];
                acc7u += vec4<f32>(vec4<i32>(dot4(w7l, a0) + dot4(w7h, a0h), dot4(w7l, a1) + dot4(w7h, a1h), dot4(w7l, a2) + dot4(w7h, a2h), dot4(w7l, a3) + dot4(w7h, a3h))) * (unpack2x16float(sc7).y * dx);
            }
        }

        let out_base = split_id * params.split_plane + token0 * params.out_stride + params.row_offset + row0;
        let tok_ok1 = token0 + 1u < params.tokens;
        let tok_ok2 = token0 + 2u < params.tokens;
        let tok_ok3 = token0 + 3u < params.tokens;

        if (row0 + 0u < params.rows) {
            output[out_base + 0u] = bitcast<u32>(acc0u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 0u] = bitcast<u32>(acc0u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 0u] = bitcast<u32>(acc0u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 0u] = bitcast<u32>(acc0u.w); }
        }
        if (row0 + 1u < params.rows) {
            output[out_base + 1u] = bitcast<u32>(acc1u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 1u] = bitcast<u32>(acc1u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 1u] = bitcast<u32>(acc1u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 1u] = bitcast<u32>(acc1u.w); }
        }
        if (row0 + 2u < params.rows) {
            output[out_base + 2u] = bitcast<u32>(acc2u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 2u] = bitcast<u32>(acc2u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 2u] = bitcast<u32>(acc2u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 2u] = bitcast<u32>(acc2u.w); }
        }
        if (row0 + 3u < params.rows) {
            output[out_base + 3u] = bitcast<u32>(acc3u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 3u] = bitcast<u32>(acc3u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 3u] = bitcast<u32>(acc3u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 3u] = bitcast<u32>(acc3u.w); }
        }
        if (row0 + 4u < params.rows) {
            output[out_base + 4u] = bitcast<u32>(acc4u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 4u] = bitcast<u32>(acc4u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 4u] = bitcast<u32>(acc4u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 4u] = bitcast<u32>(acc4u.w); }
        }
        if (row0 + 5u < params.rows) {
            output[out_base + 5u] = bitcast<u32>(acc5u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 5u] = bitcast<u32>(acc5u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 5u] = bitcast<u32>(acc5u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 5u] = bitcast<u32>(acc5u.w); }
        }
        if (row0 + 6u < params.rows) {
            output[out_base + 6u] = bitcast<u32>(acc6u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 6u] = bitcast<u32>(acc6u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 6u] = bitcast<u32>(acc6u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 6u] = bitcast<u32>(acc6u.w); }
        }
        if (row0 + 7u < params.rows) {
            output[out_base + 7u] = bitcast<u32>(acc7u.x);
            if (tok_ok1) { output[out_base + 1u * params.out_stride + 7u] = bitcast<u32>(acc7u.y); }
            if (tok_ok2) { output[out_base + 2u * params.out_stride + 7u] = bitcast<u32>(acc7u.z); }
            if (tok_ok3) { output[out_base + 3u * params.out_stride + 7u] = bitcast<u32>(acc7u.w); }
        }
    }"#;

pub fn gemm_shader_source() -> String {
    format!("{Q8_COMMON}\n{Q8_GEMM}")
}

pub fn gemm_wide_shader_source() -> String {
    format!("{Q8_COMMON}\n{Q8_GEMM_WIDE}")
}

// Q4_K decode: 8 行/WG、1 warp/行、8 lane 合并读 1 个 128B super-block（4 super-blocks/iter）。
const Q4K_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 8u;
    const LANES_PER_ROW: u32 = 32u;
    const Q4K_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q4k_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_in_wg = lid / LANES_PER_ROW;
        let lane = lid % LANES_PER_ROW;
        let row = group.x * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let v4_slot = lane & 7u;
        let gp = v4_slot >> 1u;
        let half_in_gp = v4_slot & 1u;
        let sub_lo = gp * 2u;
        let sub_hi = sub_lo + 1u;

        let qs_row = row * (total_sbs * 8u);
        let sc_row = row * params.scales_stride;
        let act_base = group.y * (params.act_stride / 4u);
        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let shift4 = vec4<u32>(4u);

        var acc = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * Q4K_ACT_VEC4;
            let src = act_base + tile_start * Q4K_ACT_VEC4;
            for (var i = lid; i < tile_vec4; i += 256u) {
                x_smem[i] = input[src + i];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_sb = sb_slot; local_sb < tile_sbs; local_sb += 4u) {
                    let sb = tile_start + local_sb;
                    let sc_base = sc_row + sb * 4u;
                    let dm = unpack2x16float(weight_scale[sc_base]);
                    let s0 = weight_scale[sc_base + 1u];
                    let s1 = weight_scale[sc_base + 2u];
                    let s2 = weight_scale[sc_base + 3u];
                    let sc_lo_w = s0 & 0x3f3f3f3fu;
                    let m_lo_w = s1 & 0x3f3f3f3fu;
                    let sc_hi_w = (s2 & 0x0f0f0f0fu) | ((s0 >> 2u) & 0x30303030u);
                    let m_hi_w = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 >> 2u) & 0x30303030u);

                    let sc_w = select(sc_lo_w, sc_hi_w, gp >= 2u);
                    let m_w = select(m_lo_w, m_hi_w, gp >= 2u);
                    let sh = (gp & 1u) * 16u;
                    let sc0 = i32((sc_w >> sh) & 0xffu);
                    let sc1 = i32((sc_w >> (sh + 8u)) & 0xffu);

                    let w = weight[qs_row + sb * 8u + v4_slot];
                    let w_lo = w & mask_lo;
                    let w_hi = (w >> shift4) & mask_lo;

                    let ab = local_sb * Q4K_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + sub_lo * 2u + half_in_gp];
                    let x_hi = x_smem[ab + 3u + sub_hi * 2u + half_in_gp];

                    let d_term = f32(dot4(w_lo, x_lo) * sc0 + dot4(w_hi, x_hi) * sc1) * (dm.x * d_x);
                    acc += d_term;
                    if (half_in_gp == 0u) {
                        let m0 = i32((m_w >> sh) & 0xffu);
                        let m1 = i32((m_w >> (sh + 8u)) & 0xffu);
                        let bvec = x_smem[ab + 1u + (gp >> 1u)];
                        let bsum0 = bitcast<i32>(select(bvec.x, bvec.z, (gp & 1u) != 0u));
                        let bsum1 = bitcast<i32>(select(bvec.y, bvec.w, (gp & 1u) != 0u));
                        acc -= f32(bsum0 * m0 + bsum1 * m1) * (dm.y * d_x);
                    }
                }
            }
            workgroupBarrier();
        }

        partial[lid] = acc;
        workgroupBarrier();
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        if (valid && lane == 0u) {
            output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn q4_k_dp4a_shader() -> String {
    format!(
        "{Q8_COMMON}
{Q4K_DECODE}"
    )
}

/// Q4_K prefill GEMM：BM=64 × BT=64（WG=256），共享内存协同装填分块，与
/// Q6_K / IQ2_S / IQ3_S 同构。256 线程每 quarter 每线程恰好解包 1 个 vec4：
/// quarter 的低 nibble 流 = 第一个 32-权重子块（sub_lo）、高 nibble 流 = 第二个
/// （sub_hi）；scl/ml/sch/mh 每 super-block 只解包一次，m 项与 bsum32 走精确
/// i32 累加，每 256 权重只做一次浮点乘加。
pub fn gemm_q4k_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const Q4K_ACT_VEC4: u32 = 19u;

    // 每行存当前 quarter 的 16 个 u32，stride 17（+1 padding）避开 bank 冲突。
    var<workgroup> w_smem: array<u32, 1088>;
    var<workgroup> x_smem: array<u32, 1088>;
    // 每行 / 每 token 2 slot：quarter 的低 nibble 流（sub_lo）与高 nibble 流（sub_hi）。
    var<workgroup> w_sc_smem: array<i32, 128>;
    var<workgroup> w_m_smem: array<i32, 128>;
    var<workgroup> x_bs_smem: array<i32, 128>;

    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(256, 1, 1)
    fn linear_q4k_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 16u;
        let token_slot = lid % 16u;
        let lr0 = row_slot * 4u;
        let lr1 = lr0 + 1u;
        let lr2 = lr0 + 2u;
        let lr3 = lr0 + 3u;
        let lt0 = token_slot * 4u;
        let lt1 = lt0 + 1u;
        let lt2 = lt0 + 2u;
        let lt3 = lt0 + 3u;
        let row0 = group.y * GEMM_BM + lr0;
        let token0 = group.x * GEMM_BT + lt0;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(token0 + 0u, last_token) * act_vec4_stride;
        let at1 = min(token0 + 1u, last_token) * act_vec4_stride;
        let at2 = min(token0 + 2u, last_token) * act_vec4_stride;
        let at3 = min(token0 + 3u, last_token) * act_vec4_stride;

        let r0 = min(row0 + 0u, last_row);
        let r1 = min(row0 + 1u, last_row);
        let r2 = min(row0 + 2u, last_row);
        let r3 = min(row0 + 3u, last_row);
        let w_row_stride = total_sbs * 8u;
        let ss = params.scales_stride;

        // 协同装填映射：256 线程 = 64 行 x 4 vec4，每线程恰好 1 个 vec4。
        let load_idx = lid / 4u;
        let load_v4 = lid % 4u;
        let load_row = group.y * GEMM_BM + load_idx;
        let load_tok = group.x * GEMM_BT + load_idx;
        let w_ok = load_row < params.rows;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_idx * 17u + load_v4 * 4u;
        // v4=0,1 -> 低 nibble 流（sub_lo），v4=2,3 -> 高 nibble 流（sub_hi）。
        let sc_dst = load_idx * 2u + (load_v4 >> 1u);
        let h = load_v4 & 1u;
        let is_hi = (load_v4 >> 1u) != 0u;
        let even_v4 = (load_v4 & 1u) == 0u;
        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let shift4 = vec4<u32>(4u);

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        for (var sb = sb_start; sb < sb_end; sb++) {
            let ab = sb * Q4K_ACT_VEC4;
            let dx = vec4<f32>(
                bitcast<f32>(input[at0 + ab].x),
                bitcast<f32>(input[at1 + ab].x),
                bitcast<f32>(input[at2 + ab].x),
                bitcast<f32>(input[at3 + ab].x),
            );
            let dm0 = unpack2x16float(weight_scale[r0 * ss + sb * 4u]);
            let dm1 = unpack2x16float(weight_scale[r1 * ss + sb * 4u]);
            let dm2 = unpack2x16float(weight_scale[r2 * ss + sb * 4u]);
            let dm3 = unpack2x16float(weight_scale[r3 * ss + sb * 4u]);

            var sb_acc0 = vec4<i32>(0);
            var sb_acc1 = vec4<i32>(0);
            var sb_acc2 = vec4<i32>(0);
            var sb_acc3 = vec4<i32>(0);
            var sb_min0 = vec4<i32>(0);
            var sb_min1 = vec4<i32>(0);
            var sb_min2 = vec4<i32>(0);
            var sb_min3 = vec4<i32>(0);

            // scl/ml（sub 0..3）与 sch/mh（sub 4..7）每 super-block 只解包一次。
            var scl = 0u;
            var ml = 0u;
            var sch = 0u;
            var mh = 0u;
            if (w_ok && even_v4) {
                let sc_sb = load_row * ss + sb * 4u;
                let s0 = weight_scale[sc_sb + 1u];
                let s1 = weight_scale[sc_sb + 2u];
                let s2 = weight_scale[sc_sb + 3u];
                scl = s0 & 0x3f3f3f3fu;
                ml = s1 & 0x3f3f3f3fu;
                sch = (s2 & 0x0f0f0f0fu) | ((s0 >> 2u) & 0x30303030u);
                mh = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 >> 2u) & 0x30303030u);
            }

            for (var q = 0u; q < 4u; q++) {
                if (w_ok) {
                    // h 选 quarter 内第几个 vec4：其低 nibble 是 sub_lo 的权重、
                    // 高 nibble 是 sub_hi 的权重（GGUF q4_K 的 nibble 布局）。
                    let raw = weight[load_row * w_row_stride + sb * 8u + q * 2u + h];
                    let wu = select(raw & mask_lo, (raw >> shift4) & mask_lo, is_hi);
                    w_smem[v4_dst] = wu.x;
                    w_smem[v4_dst + 1u] = wu.y;
                    w_smem[v4_dst + 2u] = wu.z;
                    w_smem[v4_dst + 3u] = wu.w;
                    // 每 slot 只让偶数 lane 写（v4=0 -> slot0，v4=2 -> slot1）。
                    if (even_v4) {
                        let scw = select(scl, sch, q >= 2u);
                        let mw = select(ml, mh, q >= 2u);
                        let bit_sh = (q & 1u) * 16u + (load_v4 >> 1u) * 8u;
                        w_sc_smem[sc_dst] = i32((scw >> bit_sh) & 0xffu);
                        w_m_smem[sc_dst] = i32((mw >> bit_sh) & 0xffu);
                    }
                } else {
                    w_smem[v4_dst] = 0u;
                    w_smem[v4_dst + 1u] = 0u;
                    w_smem[v4_dst + 2u] = 0u;
                    w_smem[v4_dst + 3u] = 0u;
                    if (even_v4) {
                        w_sc_smem[sc_dst] = 0;
                        w_m_smem[sc_dst] = 0;
                    }
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv.x;
                    x_smem[v4_dst + 1u] = xv.y;
                    x_smem[v4_dst + 2u] = xv.z;
                    x_smem[v4_dst + 3u] = xv.w;
                    if (even_v4) {
                        let bv = input[load_tok * act_vec4_stride + ab + 1u + (q >> 1u)];
                        let odd_q = (q & 1u) != 0u;
                        let b_lo = bitcast<i32>(select(bv.x, bv.z, odd_q));
                        let b_hi = bitcast<i32>(select(bv.y, bv.w, odd_q));
                        x_bs_smem[sc_dst] = select(b_lo, b_hi, is_hi);
                    }
                } else {
                    x_smem[v4_dst] = 0u;
                    x_smem[v4_dst + 1u] = 0u;
                    x_smem[v4_dst + 2u] = 0u;
                    x_smem[v4_dst + 3u] = 0u;
                    if (even_v4) {
                        x_bs_smem[sc_dst] = 0;
                    }
                }
                workgroupBarrier();
"#,
    );
    // 计算相：D 项 2 个 scale 组 x 8 个 u32 字全部展开；m 项与 bsum32 用精确 i32。
    push_gemm_compute_groups(&mut s, &[(2, 8), (2, 8)]);
    s.push_str(
        r#"                let bs0 = vec4<i32>(x_bs_smem[lt0 * 2u], x_bs_smem[lt1 * 2u], x_bs_smem[lt2 * 2u], x_bs_smem[lt3 * 2u]);
                let bs1 = vec4<i32>(x_bs_smem[lt0 * 2u + 1u], x_bs_smem[lt1 * 2u + 1u], x_bs_smem[lt2 * 2u + 1u], x_bs_smem[lt3 * 2u + 1u]);
                sb_min0 += bs0 * w_m_smem[lr0 * 2u] + bs1 * w_m_smem[lr0 * 2u + 1u];
                sb_min1 += bs0 * w_m_smem[lr1 * 2u] + bs1 * w_m_smem[lr1 * 2u + 1u];
                sb_min2 += bs0 * w_m_smem[lr2 * 2u] + bs1 * w_m_smem[lr2 * 2u + 1u];
                sb_min3 += bs0 * w_m_smem[lr3 * 2u] + bs1 * w_m_smem[lr3 * 2u + 1u];
                workgroupBarrier();
            }

            acc0 += (vec4<f32>(sb_acc0) * dm0.x - vec4<f32>(sb_min0) * dm0.y) * dx;
            acc1 += (vec4<f32>(sb_acc1) * dm1.x - vec4<f32>(sb_min1) * dm1.y) * dx;
            acc2 += (vec4<f32>(sb_acc2) * dm2.x - vec4<f32>(sb_min2) * dm2.y) * dx;
            acc3 += (vec4<f32>(sb_acc3) * dm3.x - vec4<f32>(sb_min3) * dm3.y) * dx;
        }

        let out_base = split_id * params.split_plane + token0 * params.out_stride + params.row_offset + row0;
        let tok_ok0 = token0 + 0u < params.tokens;
        let tok_ok1 = token0 + 1u < params.tokens;
        let tok_ok2 = token0 + 2u < params.tokens;
        let tok_ok3 = token0 + 3u < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[out_base + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[out_base + 1u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[out_base + 2u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[out_base + 3u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
        }}"
        )
        .unwrap();
    }
    s.push_str("    }\n");
    s
}

// Q6_K decode: 8 行/WG、1 warp/行、8 lane 合并读一个 192B super-block（4 super-blocks/iter）。
// 每个 lane 负责 32 权重（2 个 16-元素子块），用 Q8_K 的 bsum16 省掉逐权重 -32。
const Q6K_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 8u;
    const LANES_PER_ROW: u32 = 32u;
    const Q6K_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q6k_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_in_wg = lid / LANES_PER_ROW;
        let lane = lid % LANES_PER_ROW;
        let row = group.x * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let g = lane & 7u;

        let qs_row = row * (total_sbs * 16u);
        let sc_row = row * params.scales_stride;
        let act_base = group.y * (params.act_stride / 4u);

        var acc = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * Q6K_ACT_VEC4;
            let src = act_base + tile_start * Q6K_ACT_VEC4;
            for (var i = lid; i < tile_vec4; i += 256u) {
                x_smem[i] = input[src + i];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_sb = sb_slot; local_sb < tile_sbs; local_sb += 4u) {
                    let sb = tile_start + local_sb;
                    let sc_base = sc_row + sb * 5u;
                    let d_w = unpack2x16float(weight_scale[sc_base]).x;
                    let sc_w = weight_scale[sc_base + 1u + (g >> 1u)];
                    let sh = (g & 1u) * 16u;
                    let sc0 = extractBits(bitcast<i32>(sc_w), sh, 8u);
                    let sc1 = extractBits(bitcast<i32>(sc_w), sh + 8u, 8u);

                    let w_sb = qs_row + sb * 16u;
                    let odd_g = (g & 1u) != 0u;
                    let u_lo = weight[w_sb + g * 2u];
                    let u_hi = weight[w_sb + g * 2u + 1u];

                    let ab = local_sb * Q6K_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let bvec = x_smem[ab + 1u + (g >> 2u)];
                    let bw = select(
                        select(bvec.x, bvec.y, odd_g),
                        select(bvec.z, bvec.w, odd_g),
                        (g & 2u) != 0u,
                    );
                    let b0 = unpack_i16_lo(bw);
                    let b1 = unpack_i16_hi(bw);

                    let x_lo = x_smem[ab + 3u + g * 2u];
                    let x_hi = x_smem[ab + 3u + g * 2u + 1u];

                    let s_i = (dot4(u_lo, x_lo) - b0 * 32) * sc0
                            + (dot4(u_hi, x_hi) - b1 * 32) * sc1;
                    acc += f32(s_i) * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        partial[lid] = acc;
        workgroupBarrier();
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        if (valid && lane == 0u) {
            output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn q6_k_dp4a_shader() -> String {
    format!(
        "{Q8_COMMON}
{Q6K_DECODE}"
    )
}

/// Q6_K prefill GEMM：BM=64 × BT=64（WG=256），共享内存协同装填分块。
/// 256 线程每 quarter 每线程恰好装 1 个 vec4（64 行 x 4 vec4），装填时用 SWAR 把
/// 打包的 [0..63] 权重就地转成 [-32..31] 的 i8，配合打包 Q8_K 激活直接 dp4a，
/// 省掉旧 kernel 的 bsum 校正读；每 quarter 走「装填 -> barrier -> 计算 -> barrier」。
pub fn gemm_q6k_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const Q6K_ACT_VEC4: u32 = 19u;

    // 每行存当前 quarter 的 16 个 u32，stride 17（+1 padding）避开 bank 冲突。
    var<workgroup> w_smem: array<u32, 1088>;
    var<workgroup> x_smem: array<u32, 1088>;
    var<workgroup> w_sc_smem: array<i32, 256>;

    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(256, 1, 1)
    fn linear_q6k_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 16u;
        let token_slot = lid % 16u;
        let lr0 = row_slot * 4u;
        let lr1 = lr0 + 1u;
        let lr2 = lr0 + 2u;
        let lr3 = lr0 + 3u;
        let lt0 = token_slot * 4u;
        let lt1 = lt0 + 1u;
        let lt2 = lt0 + 2u;
        let lt3 = lt0 + 3u;
        let row0 = group.y * GEMM_BM + lr0;
        let token0 = group.x * GEMM_BT + lt0;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(token0 + 0u, last_token) * act_vec4_stride;
        let at1 = min(token0 + 1u, last_token) * act_vec4_stride;
        let at2 = min(token0 + 2u, last_token) * act_vec4_stride;
        let at3 = min(token0 + 3u, last_token) * act_vec4_stride;

        let r0 = min(row0 + 0u, last_row);
        let r1 = min(row0 + 1u, last_row);
        let r2 = min(row0 + 2u, last_row);
        let r3 = min(row0 + 3u, last_row);
        let w_row_stride = total_sbs * 16u;
        let ss = params.scales_stride;

        // 协同装填映射：256 线程 = 64 行 x 4 vec4，每线程恰好 1 个 vec4。
        let load_idx = lid / 4u;
        let load_v4 = lid % 4u;
        let load_row = group.y * GEMM_BM + load_idx;
        let load_tok = group.x * GEMM_BT + load_idx;
        let w_ok = load_row < params.rows;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_idx * 17u + load_v4 * 4u;
        let sc_dst = load_idx * 4u + load_v4;

        // SWAR [0..63] -> [-32..31]：bit5 取反后展开成 0xE0 符号掩码。
        let mask20 = vec4<u32>(0x20202020u);
        let mask1f = vec4<u32>(0x1f1f1f1fu);
        let shift1 = vec4<u32>(1u);
        let shift2 = vec4<u32>(2u);

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        for (var sb = sb_start; sb < sb_end; sb++) {
            let ab = sb * Q6K_ACT_VEC4;
            let dx = vec4<f32>(
                bitcast<f32>(input[at0 + ab].x),
                bitcast<f32>(input[at1 + ab].x),
                bitcast<f32>(input[at2 + ab].x),
                bitcast<f32>(input[at3 + ab].x),
            );
            let d0 = unpack2x16float(weight_scale[r0 * ss + sb * 5u]).x;
            let d1 = unpack2x16float(weight_scale[r1 * ss + sb * 5u]).x;
            let d2 = unpack2x16float(weight_scale[r2 * ss + sb * 5u]).x;
            let d3 = unpack2x16float(weight_scale[r3 * ss + sb * 5u]).x;

            var sb_acc0 = vec4<i32>(0);
            var sb_acc1 = vec4<i32>(0);
            var sb_acc2 = vec4<i32>(0);
            var sb_acc3 = vec4<i32>(0);

            for (var q = 0u; q < 4u; q++) {
                if (w_ok) {
                    let v = weight[load_row * w_row_stride + sb * 16u + q * 4u + load_v4];
                    let neg = (v ^ mask20) & mask20;
                    let sv = (v & mask1f) | neg | (neg << shift1) | (neg << shift2);
                    w_smem[v4_dst] = sv.x;
                    w_smem[v4_dst + 1u] = sv.y;
                    w_smem[v4_dst + 2u] = sv.z;
                    w_smem[v4_dst + 3u] = sv.w;
                    let scw = weight_scale[load_row * ss + sb * 5u + 1u + q];
                    w_sc_smem[sc_dst] = extractBits(bitcast<i32>(scw), load_v4 * 8u, 8u);
                } else {
                    w_smem[v4_dst] = 0u;
                    w_smem[v4_dst + 1u] = 0u;
                    w_smem[v4_dst + 2u] = 0u;
                    w_smem[v4_dst + 3u] = 0u;
                    w_sc_smem[sc_dst] = 0;
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv.x;
                    x_smem[v4_dst + 1u] = xv.y;
                    x_smem[v4_dst + 2u] = xv.z;
                    x_smem[v4_dst + 3u] = xv.w;
                } else {
                    x_smem[v4_dst] = 0u;
                    x_smem[v4_dst + 1u] = 0u;
                    x_smem[v4_dst + 2u] = 0u;
                    x_smem[v4_dst + 3u] = 0u;
                }
                workgroupBarrier();
"#,
    );
    // 计算相：4 个子块 x 4 个 u32 字全部展开；p{r} 的 4 个分量对应线程的 4 个 token。
    for v4 in 0..4u32 {
        s.push_str("                {\n");
        for r in 0..4 {
            writeln!(
                s,
                "                    let sc{r} = w_sc_smem[lr{r} * 4u + {v4}u];"
            )
            .unwrap();
        }
        for r in 0..4 {
            writeln!(s, "                    var p{r} = vec4<i32>(0);").unwrap();
        }
        for c in 0..4u32 {
            let k = v4 * 4 + c;
            s.push_str("                    {\n");
            for t in 0..4 {
                writeln!(
                    s,
                    "                        let xv{t} = x_smem[lt{t} * 17u + {k}u];"
                )
                .unwrap();
            }
            for r in 0..4 {
                writeln!(
                    s,
                    "                        let wv{r} = w_smem[lr{r} * 17u + {k}u];
                        p{r} += vec4<i32>(dot4I8Packed(wv{r}, xv0), dot4I8Packed(wv{r}, xv1), dot4I8Packed(wv{r}, xv2), dot4I8Packed(wv{r}, xv3));"
                )
                .unwrap();
            }
            s.push_str("                    }\n");
        }
        for r in 0..4 {
            writeln!(s, "                    sb_acc{r} += p{r} * sc{r};").unwrap();
        }
        s.push_str("                }\n");
    }
    s.push_str(
        r#"                workgroupBarrier();
            }

            acc0 += vec4<f32>(sb_acc0) * (d0 * dx);
            acc1 += vec4<f32>(sb_acc1) * (d1 * dx);
            acc2 += vec4<f32>(sb_acc2) * (d2 * dx);
            acc3 += vec4<f32>(sb_acc3) * (d3 * dx);
        }

        let out_base = split_id * params.split_plane + token0 * params.out_stride + params.row_offset + row0;
        let tok_ok0 = token0 + 0u < params.tokens;
        let tok_ok1 = token0 + 1u < params.tokens;
        let tok_ok2 = token0 + 2u < params.tokens;
        let tok_ok3 = token0 + 3u < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[out_base + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[out_base + 1u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[out_base + 2u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[out_base + 3u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
        }}"
        )
        .unwrap();
    }
    s.push_str(
        "    }
",
    );
    s
}

// IQ3_S decode: 8 行/WG、1 warp/行、8 lane 摊 1 个 super-block（每 lane 负责 1 个 32-权重子块）。
// weight 每 sb 6 vec4（qs[0..4) + signs[4..6)）；weight_scale 每 sb 4 u32（d、scales、qh[0..4]、qh[4..8]）。
const IQ3S_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 8u;
    const LANES_PER_ROW: u32 = 32u;
    const IQ_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_iq3s_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_in_wg = lid / LANES_PER_ROW;
        let lane = lid % LANES_PER_ROW;
        let row = group.x * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let g = lane & 7u;
        let odd_g = (g & 1u) != 0u;
        let hi2_g = (g & 2u) != 0u;

        let qs_row = row * (total_sbs * 6u);
        let sc_row = row * params.scales_stride;
        let act_base = group.y * (params.act_stride / 4u);

        var acc = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * IQ_ACT_VEC4;
            let src = act_base + tile_start * IQ_ACT_VEC4;
            for (var i = lid; i < tile_vec4; i += 256u) {
                x_smem[i] = input[src + i];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_sb = sb_slot; local_sb < tile_sbs; local_sb += 4u) {
                    let sb = tile_start + local_sb;
                    let sc_base = sc_row + sb * 4u;
                    let d_w = unpack2x16float(weight_scale[sc_base]).x;
                    let scales_w = weight_scale[sc_base + 1u];
                    let ls = i32(1u + 2u * ((scales_w >> (g * 4u)) & 0xfu));
                    let qh_w = weight_scale[sc_base + 2u + (g >> 2u)];
                    let qh_b = (qh_w >> ((g & 3u) * 8u)) & 0xffu;

                    let w_sb = qs_row + sb * 6u;
                    let qv = weight[w_sb + (g >> 1u)];
                    let q0 = select(qv.x, qv.z, odd_g);
                    let q1 = select(qv.y, qv.w, odd_g);
                    let sv = weight[w_sb + 4u + (g >> 2u)];
                    let sw = select(select(sv.x, sv.y, odd_g), select(sv.z, sv.w, odd_g), hi2_g);

                    let w_lo = iq3s_unpack_vec4(q0, qh_b & 0xfu, sw & 0xffffu);
                    let w_hi = iq3s_unpack_vec4(q1, (qh_b >> 4u) & 0xfu, sw >> 16u);

                    let ab = local_sb * IQ_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + g * 2u];
                    let x_hi = x_smem[ab + 3u + g * 2u + 1u];

                    let s_i = (dot4(w_lo, x_lo) + dot4(w_hi, x_hi)) * ls;
                    acc += f32(s_i) * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        partial[lid] = acc;
        workgroupBarrier();
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        if (valid && lane == 0u) {
            output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn iq3_s_dp4a_shader() -> String {
    format!("{Q8_COMMON}\n{IQ3S_DECODE}")
}

/// 生成一个 quarter 的计算相（协同装填 barrier 之后，每行 16 个 u32 字）。
/// `groups` 描述共享同一 ls 的子块分组：`(w_sc_smem 行内 slot 数, 本组字数)`——
/// Q6_K / IQ2_S 是 4 组 x 4 字（slot = lr*4+组号），IQ3_S 是 2 组 x 8 字
/// （slot = lr*2+组号，v4=0,1 与 v4=2,3 各共享一个 32-权重组的 ls）。
fn push_gemm_compute_groups(s: &mut String, groups: &[(u32, u32)]) {
    let mut k = 0u32;
    for (grp, &(sc_slots, words)) in groups.iter().enumerate() {
        let grp = grp as u32;
        s.push_str("                {\n");
        for r in 0..4 {
            writeln!(
                s,
                "                    let sc{r} = w_sc_smem[lr{r} * {sc_slots}u + {grp}u];"
            )
            .unwrap();
        }
        for r in 0..4 {
            writeln!(s, "                    var p{r} = vec4<i32>(0);").unwrap();
        }
        for _ in 0..words {
            s.push_str("                    {\n");
            for t in 0..4 {
                writeln!(
                    s,
                    "                        let xv{t} = x_smem[lt{t} * 17u + {k}u];"
                )
                .unwrap();
            }
            for r in 0..4 {
                writeln!(
                    s,
                    "                        let wv{r} = w_smem[lr{r} * 17u + {k}u];
                        p{r} += vec4<i32>(dot4I8Packed(wv{r}, xv0), dot4I8Packed(wv{r}, xv1), dot4I8Packed(wv{r}, xv2), dot4I8Packed(wv{r}, xv3));"
                )
                .unwrap();
            }
            s.push_str("                    }\n");
            k += 1;
        }
        for r in 0..4 {
            writeln!(s, "                    sb_acc{r} += p{r} * sc{r};").unwrap();
        }
        s.push_str("                }\n");
    }
}

/// IQ3_S prefill GEMM：BM=64 × BT=64（WG=256），共享内存协同装填分块。
/// 256 线程每 quarter 每线程恰好解包 1 个 vec4（16 权重），`iq3s_unpack_vec4`
/// 的查表 + 符号 ALU 从旧 kernel 的每线程 64 次降到 1 次；每 quarter 走
/// 「装填 -> barrier -> 计算 -> barrier」。IQ3_S 的 ls 按 32-权重组共享
/// （v4=0,1 / v4=2,3 成对），w_sc_smem 每行只留 2 slot，计算相合并成
/// 2 组 x 8 字，每 quarter 省 8 次 i32 乘法。
pub fn gemm_iq3s_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const IQ_ACT_VEC4: u32 = 19u;

    // 每行存当前 quarter 的 16 个 u32，stride 17（+1 padding）避开 bank 冲突。
    var<workgroup> w_smem: array<u32, 1088>;
    var<workgroup> x_smem: array<u32, 1088>;
    var<workgroup> w_sc_smem: array<i32, 128>;

    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(256, 1, 1)
    fn linear_iq3s_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 16u;
        let token_slot = lid % 16u;
        let lr0 = row_slot * 4u;
        let lr1 = lr0 + 1u;
        let lr2 = lr0 + 2u;
        let lr3 = lr0 + 3u;
        let lt0 = token_slot * 4u;
        let lt1 = lt0 + 1u;
        let lt2 = lt0 + 2u;
        let lt3 = lt0 + 3u;
        let row0 = group.y * GEMM_BM + lr0;
        let token0 = group.x * GEMM_BT + lt0;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(token0 + 0u, last_token) * act_vec4_stride;
        let at1 = min(token0 + 1u, last_token) * act_vec4_stride;
        let at2 = min(token0 + 2u, last_token) * act_vec4_stride;
        let at3 = min(token0 + 3u, last_token) * act_vec4_stride;

        let r0 = min(row0 + 0u, last_row);
        let r1 = min(row0 + 1u, last_row);
        let r2 = min(row0 + 2u, last_row);
        let r3 = min(row0 + 3u, last_row);
        let w_row_stride = total_sbs * 6u;
        let ss = params.scales_stride;

        // 协同装填映射：256 线程 = 64 行 x 4 vec4，每线程恰好 1 个 vec4。
        let load_idx = lid / 4u;
        let load_v4 = lid % 4u;
        let load_row = group.y * GEMM_BM + load_idx;
        let load_tok = group.x * GEMM_BT + load_idx;
        let w_ok = load_row < params.rows;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_idx * 17u + load_v4 * 4u;
        // v4=0,1 共享 group 2q 的 ls，v4=2,3 共享 group 2q+1 的：每行每 quarter 2 slot。
        let sc_dst = load_idx * 2u + (load_v4 >> 1u);

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        for (var sb = sb_start; sb < sb_end; sb++) {
            let ab = sb * IQ_ACT_VEC4;
            let dx = vec4<f32>(
                bitcast<f32>(input[at0 + ab].x),
                bitcast<f32>(input[at1 + ab].x),
                bitcast<f32>(input[at2 + ab].x),
                bitcast<f32>(input[at3 + ab].x),
            );
            let d0 = unpack2x16float(weight_scale[r0 * ss + sb * 4u]).x;
            let d1 = unpack2x16float(weight_scale[r1 * ss + sb * 4u]).x;
            let d2 = unpack2x16float(weight_scale[r2 * ss + sb * 4u]).x;
            let d3 = unpack2x16float(weight_scale[r3 * ss + sb * 4u]).x;

            var sb_acc0 = vec4<i32>(0);
            var sb_acc1 = vec4<i32>(0);
            var sb_acc2 = vec4<i32>(0);
            var sb_acc3 = vec4<i32>(0);

            for (var q = 0u; q < 4u; q++) {
                if (w_ok) {
                    // sub16 = q*4+load_v4 是超块内 16-权重子块序号；g 是 32-权重组。
                    let sub16 = q * 4u + load_v4;
                    let g = sub16 >> 1u;
                    let hi16 = (sub16 & 1u) != 0u;
                    let odd_g = (g & 1u) != 0u;
                    let hi2_g = (g & 2u) != 0u;
                    let w_sb = load_row * w_row_stride + sb * 6u;
                    let sc_sb = load_row * ss + sb * 4u;
                    let scales_w = weight_scale[sc_sb + 1u];
                    let ls = i32(1u + 2u * ((scales_w >> (g * 4u)) & 0xfu));
                    let qh_w = weight_scale[sc_sb + 2u + (g >> 2u)];
                    let qh_b = (qh_w >> ((g & 3u) * 8u)) & 0xffu;
                    let qv = weight[w_sb + (g >> 1u)];
                    let q0 = select(qv.x, qv.z, odd_g);
                    let q1 = select(qv.y, qv.w, odd_g);
                    let sv = weight[w_sb + 4u + (g >> 2u)];
                    let sw = select(select(sv.x, sv.y, odd_g), select(sv.z, sv.w, odd_g), hi2_g);
                    let q32 = select(q0, q1, hi16);
                    let qh4 = select(qh_b & 0xfu, (qh_b >> 4u) & 0xfu, hi16);
                    let s16 = select(sw & 0xffffu, sw >> 16u, hi16);
                    let wu = iq3s_unpack_vec4(q32, qh4, s16);
                    w_smem[v4_dst] = wu.x;
                    w_smem[v4_dst + 1u] = wu.y;
                    w_smem[v4_dst + 2u] = wu.z;
                    w_smem[v4_dst + 3u] = wu.w;
                    // 每 slot 只让偶数 lane 写（v4=0 -> slot0，v4=2 -> slot1）。
                    if ((load_v4 & 1u) == 0u) {
                        w_sc_smem[sc_dst] = ls;
                    }
                } else {
                    w_smem[v4_dst] = 0u;
                    w_smem[v4_dst + 1u] = 0u;
                    w_smem[v4_dst + 2u] = 0u;
                    w_smem[v4_dst + 3u] = 0u;
                    if ((load_v4 & 1u) == 0u) {
                        w_sc_smem[sc_dst] = 0;
                    }
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv.x;
                    x_smem[v4_dst + 1u] = xv.y;
                    x_smem[v4_dst + 2u] = xv.z;
                    x_smem[v4_dst + 3u] = xv.w;
                } else {
                    x_smem[v4_dst] = 0u;
                    x_smem[v4_dst + 1u] = 0u;
                    x_smem[v4_dst + 2u] = 0u;
                    x_smem[v4_dst + 3u] = 0u;
                }
                workgroupBarrier();
"#,
    );
    // 计算相：2 个 scale 组 x 8 个 u32 字全部展开；p{r} 的 4 个分量对应线程的 4 个 token。
    push_gemm_compute_groups(&mut s, &[(2, 8), (2, 8)]);
    s.push_str(
        r#"                workgroupBarrier();
            }

            acc0 += vec4<f32>(sb_acc0) * (d0 * dx);
            acc1 += vec4<f32>(sb_acc1) * (d1 * dx);
            acc2 += vec4<f32>(sb_acc2) * (d2 * dx);
            acc3 += vec4<f32>(sb_acc3) * (d3 * dx);
        }

        let out_base = split_id * params.split_plane + token0 * params.out_stride + params.row_offset + row0;
        let tok_ok0 = token0 + 0u < params.tokens;
        let tok_ok1 = token0 + 1u < params.tokens;
        let tok_ok2 = token0 + 2u < params.tokens;
        let tok_ok3 = token0 + 3u < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[out_base + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[out_base + 1u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[out_base + 2u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[out_base + 3u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
        }}"
        )
        .unwrap();
    }
    s.push_str("    }\n");
    s
}

// IQ2_S decode: 8 行/WG、1 warp/行、8 lane 摊 1 个 super-block（每 lane 负责 1 个 32-权重 block32）。
// weight 每 sb 4 vec4（qs[0..2) + signs[2..4)）；weight_scale 每 sb 5 u32（d、qh[0..4]、qh[4..8]、scales[0..4]、scales[4..8]）。
const IQ2S_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 8u;
    const LANES_PER_ROW: u32 = 32u;
    const IQ_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_iq2s_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_in_wg = lid / LANES_PER_ROW;
        let lane = lid % LANES_PER_ROW;
        let row = group.x * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let g = lane & 7u;
        let odd_g = (g & 1u) != 0u;
        let hi2_g = (g & 2u) != 0u;
        let half = g >> 2u;
        let byte_sh = (g & 3u) * 8u;

        let qs_row = row * (total_sbs * 4u);
        let sc_row = row * params.scales_stride;
        let act_base = group.y * (params.act_stride / 4u);

        var acc = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * IQ_ACT_VEC4;
            let src = act_base + tile_start * IQ_ACT_VEC4;
            for (var i = lid; i < tile_vec4; i += 256u) {
                x_smem[i] = input[src + i];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_sb = sb_slot; local_sb < tile_sbs; local_sb += 4u) {
                    let sb = tile_start + local_sb;
                    let sc_base = sc_row + sb * 5u;
                    // IQ2_S 的 scale 是 d * (0.5 + nibble) * 0.25 = d * 0.125 * (1 + 2 * nibble)
                    let d_w = unpack2x16float(weight_scale[sc_base]).x * 0.125;
                    let qh_b = (weight_scale[sc_base + 1u + half] >> byte_sh) & 0xffu;
                    let sc_b = (weight_scale[sc_base + 3u + half] >> byte_sh) & 0xffu;
                    let ls1 = i32(1u + 2u * (sc_b & 0xfu));
                    let ls2 = i32(1u + 2u * (sc_b >> 4u));

                    let w_sb = qs_row + sb * 4u;
                    let qv = weight[w_sb + half];
                    let qw = select(select(qv.x, qv.y, odd_g), select(qv.z, qv.w, odd_g), hi2_g);
                    let sv = weight[w_sb + 2u + half];
                    let sw = select(select(sv.x, sv.y, odd_g), select(sv.z, sv.w, odd_g), hi2_g);

                    let w_lo = iq2s_unpack_vec4(qw & 0xffffu, qh_b & 0xfu, sw & 0xffffu);
                    let w_hi = iq2s_unpack_vec4(qw >> 16u, (qh_b >> 4u) & 0xfu, sw >> 16u);

                    let ab = local_sb * IQ_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + g * 2u];
                    let x_hi = x_smem[ab + 3u + g * 2u + 1u];

                    let s_i = dot4(w_lo, x_lo) * ls1 + dot4(w_hi, x_hi) * ls2;
                    acc += f32(s_i) * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        partial[lid] = acc;
        workgroupBarrier();
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        if (valid && lane == 0u) {
            output[group.y * params.out_stride + params.row_offset + row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn iq2_s_dp4a_shader() -> String {
    format!("{Q8_COMMON}\n{IQ2S_DECODE}")
}

/// IQ2_S prefill GEMM：BM=64 × BT=64（WG=256），共享内存协同装填分块。
/// 256 线程每 quarter 每线程恰好解包 1 个 vec4（16 权重），`iq2s_unpack_vec4`
/// 的查表 + 符号 ALU 从旧 kernel 的每线程 64 次降到 1 次；每 16-权重子块
/// 有自己的 ls，所以 w_sc_smem 与 Q6_K 一样是每行 4 slot，计算相逐字节同构；
/// 每 quarter 走「装填 -> barrier -> 计算 -> barrier」。
pub fn gemm_iq2s_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const IQ_ACT_VEC4: u32 = 19u;

    // 每行存当前 quarter 的 16 个 u32，stride 17（+1 padding）避开 bank 冲突。
    var<workgroup> w_smem: array<u32, 1088>;
    var<workgroup> x_smem: array<u32, 1088>;
    var<workgroup> w_sc_smem: array<i32, 256>;

    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(256, 1, 1)
    fn linear_iq2s_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 16u;
        let token_slot = lid % 16u;
        let lr0 = row_slot * 4u;
        let lr1 = lr0 + 1u;
        let lr2 = lr0 + 2u;
        let lr3 = lr0 + 3u;
        let lt0 = token_slot * 4u;
        let lt1 = lt0 + 1u;
        let lt2 = lt0 + 2u;
        let lt3 = lt0 + 3u;
        let row0 = group.y * GEMM_BM + lr0;
        let token0 = group.x * GEMM_BT + lt0;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(token0 + 0u, last_token) * act_vec4_stride;
        let at1 = min(token0 + 1u, last_token) * act_vec4_stride;
        let at2 = min(token0 + 2u, last_token) * act_vec4_stride;
        let at3 = min(token0 + 3u, last_token) * act_vec4_stride;

        let r0 = min(row0 + 0u, last_row);
        let r1 = min(row0 + 1u, last_row);
        let r2 = min(row0 + 2u, last_row);
        let r3 = min(row0 + 3u, last_row);
        let w_row_stride = total_sbs * 4u;
        let ss = params.scales_stride;

        // 协同装填映射：256 线程 = 64 行 x 4 vec4，每线程恰好 1 个 vec4。
        let load_idx = lid / 4u;
        let load_v4 = lid % 4u;
        let load_row = group.y * GEMM_BM + load_idx;
        let load_tok = group.x * GEMM_BT + load_idx;
        let w_ok = load_row < params.rows;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_idx * 17u + load_v4 * 4u;
        let sc_dst = load_idx * 4u + load_v4;

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        for (var sb = sb_start; sb < sb_end; sb++) {
            let ab = sb * IQ_ACT_VEC4;
            let dx = vec4<f32>(
                bitcast<f32>(input[at0 + ab].x),
                bitcast<f32>(input[at1 + ab].x),
                bitcast<f32>(input[at2 + ab].x),
                bitcast<f32>(input[at3 + ab].x),
            );
            let d0 = unpack2x16float(weight_scale[r0 * ss + sb * 5u]).x * 0.125;
            let d1 = unpack2x16float(weight_scale[r1 * ss + sb * 5u]).x * 0.125;
            let d2 = unpack2x16float(weight_scale[r2 * ss + sb * 5u]).x * 0.125;
            let d3 = unpack2x16float(weight_scale[r3 * ss + sb * 5u]).x * 0.125;

            var sb_acc0 = vec4<i32>(0);
            var sb_acc1 = vec4<i32>(0);
            var sb_acc2 = vec4<i32>(0);
            var sb_acc3 = vec4<i32>(0);

            for (var q = 0u; q < 4u; q++) {
                if (w_ok) {
                    // sub16 = q*4+load_v4 是超块内 16-权重子块序号；g 是 32-权重组。
                    let sub16 = q * 4u + load_v4;
                    let g = sub16 >> 1u;
                    let hi16 = (sub16 & 1u) != 0u;
                    let half = g >> 2u;
                    let odd_g = (g & 1u) != 0u;
                    let hi2_g = (g & 2u) != 0u;
                    let byte_sh = (g & 3u) * 8u;
                    let w_sb = load_row * w_row_stride + sb * 4u;
                    let sc_sb = load_row * ss + sb * 5u;
                    let qv = weight[w_sb + half];
                    let qw = select(select(qv.x, qv.y, odd_g), select(qv.z, qv.w, odd_g), hi2_g);
                    let sv = weight[w_sb + 2u + half];
                    let sw = select(select(sv.x, sv.y, odd_g), select(sv.z, sv.w, odd_g), hi2_g);
                    let qh_b = (weight_scale[sc_sb + 1u + half] >> byte_sh) & 0xffu;
                    let sc_b = (weight_scale[sc_sb + 3u + half] >> byte_sh) & 0xffu;
                    let q16 = select(qw & 0xffffu, qw >> 16u, hi16);
                    let qh4 = select(qh_b & 0xfu, (qh_b >> 4u) & 0xfu, hi16);
                    let s16 = select(sw & 0xffffu, sw >> 16u, hi16);
                    let ls = i32(1u + 2u * select(sc_b & 0xfu, sc_b >> 4u, hi16));
                    let wu = iq2s_unpack_vec4(q16, qh4, s16);
                    w_smem[v4_dst] = wu.x;
                    w_smem[v4_dst + 1u] = wu.y;
                    w_smem[v4_dst + 2u] = wu.z;
                    w_smem[v4_dst + 3u] = wu.w;
                    w_sc_smem[sc_dst] = ls;
                } else {
                    w_smem[v4_dst] = 0u;
                    w_smem[v4_dst + 1u] = 0u;
                    w_smem[v4_dst + 2u] = 0u;
                    w_smem[v4_dst + 3u] = 0u;
                    w_sc_smem[sc_dst] = 0;
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv.x;
                    x_smem[v4_dst + 1u] = xv.y;
                    x_smem[v4_dst + 2u] = xv.z;
                    x_smem[v4_dst + 3u] = xv.w;
                } else {
                    x_smem[v4_dst] = 0u;
                    x_smem[v4_dst + 1u] = 0u;
                    x_smem[v4_dst + 2u] = 0u;
                    x_smem[v4_dst + 3u] = 0u;
                }
                workgroupBarrier();
"#,
    );
    // 计算相：4 个子块 x 4 个 u32 字全部展开；p{r} 的 4 个分量对应线程的 4 个 token。
    push_gemm_compute_groups(&mut s, &[(4, 4), (4, 4), (4, 4), (4, 4)]);
    s.push_str(
        r#"                workgroupBarrier();
            }

            acc0 += vec4<f32>(sb_acc0) * (d0 * dx);
            acc1 += vec4<f32>(sb_acc1) * (d1 * dx);
            acc2 += vec4<f32>(sb_acc2) * (d2 * dx);
            acc3 += vec4<f32>(sb_acc3) * (d3 * dx);
        }

        let out_base = split_id * params.split_plane + token0 * params.out_stride + params.row_offset + row0;
        let tok_ok0 = token0 + 0u < params.tokens;
        let tok_ok1 = token0 + 1u < params.tokens;
        let tok_ok2 = token0 + 2u < params.tokens;
        let tok_ok3 = token0 + 3u < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[out_base + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[out_base + 1u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[out_base + 2u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[out_base + 3u * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
        }}"
        )
        .unwrap();
    }
    s.push_str("    }\n");
    s
}

pub fn reduce_splitk_shader_source() -> String {
    r#"
struct ReduceParams {
    total_vec4: u32,
    split_k: u32,
    split_plane_vec4: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> partials: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn reduce_splitk(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total_vec4) { return; }
    var sum = vec4<f32>(0.0);
    for (var s = 0u; s < params.split_k; s++) {
        sum += partials[s * params.split_plane_vec4 + idx];
    }
    output[idx] = sum;
}
"#
    .to_owned()
}

fn q8_0_dp4a_shader() -> String {
    format!("{Q8_COMMON}\n{Q8_DECODE}")
}

/// `dot4I8Packed` 需要 Vulkan 的 integer dot product 扩展，而 wgpu 30 既没有对应
/// feature flag 也查不到适配器能力，所以只能「试着建 pipeline、失败就用这个标量
/// 回退」。两者结构完全一致，只有点积函数不同。
pub fn q8_0_scalar_shader() -> String {
    const DOT4I8: &str = r#"

fn dot4i8(w: u32, x: u32) -> i32 {
    var acc = 0;
    for (var k = 0u; k < 4u; k++) {
        let shift = k * 8u;
        let wb = (w >> shift) & 0xffu;
        let xb = (x >> shift) & 0xffu;
        acc += select(i32(wb), i32(wb) - 256, wb >= 128u)
             * select(i32(xb), i32(xb) - 256, xb >= 128u);
    }
    return acc;
}"#;
    format!(
        "{}\n{}\n{}",
        Q8_COMMON.replace("dot4I8Packed(", "dot4i8("),
        Q8_DECODE,
        DOT4I8
    )
}

pub fn shader_source(quant: QuantType) -> String {
    match quant {
        QuantType::Q8_0 => q8_0_dp4a_shader(),
        QuantType::Q4_K => q4_k_dp4a_shader(),
        QuantType::Q6_K => q6_k_dp4a_shader(),
        QuantType::IQ2_S => iq2_s_dp4a_shader(),
        QuantType::IQ3_S => iq3_s_dp4a_shader(),
        _ => generic_shader_source(quant),
    }
}

/// 每元素反量化的通用 kernel（入口名 `linear`）。dp4a 不可用时是 Q8_0/Q4_K 的回退。
pub fn generic_shader_source(quant: QuantType) -> String {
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
    scales_stride: u32,
    split_k: u32,
    split_plane: u32,
    pad0: u32,
    pad1: u32,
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
