use crate::gguf::QuantType;

pub fn entry_point(quant: QuantType) -> &'static str {
    if quant == QuantType::Q8_0 {
        "linear_q8_dp4a"
    } else {
        "linear"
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
    };

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<vec4<u32>>;
    @group(0) @binding(2) var<storage, read> weight: array<vec4<u32>>;
    @group(0) @binding(3) var<storage, read_write> output: array<u32>;
    @group(0) @binding(4) var<storage, read> tables: array<u32>;
    @group(0) @binding(5) var<storage, read> weight_scale: array<u32>;

    const ACT_VEC4_PER_BLOCK: u32 = 3u;
    var<workgroup> partial: array<f32, 256>;

    // 一个 vec4 = 4 个 int8 = 4 个权重
    fn dot4(w: vec4<u32>, x: vec4<u32>) -> i32 {
        return dot4I8Packed(w.x, x.x) + dot4I8Packed(w.y, x.y)
             + dot4I8Packed(w.z, x.z) + dot4I8Packed(w.w, x.w);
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

    // 每线程 4 行 x 4 token；一个 weight vec4 被 4 个 token 复用。
    @compute @workgroup_size(16, 8, 1)
    fn linear_q8_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let token_slot = lid % 8u;
        let row0 = group.x * GEMM_BM + row_slot * 4u;
        let token0 = group.y * GEMM_BT + token_slot * 4u;
        let np = (params.cols / 32u + 1u) / 2u;
        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let at0 = min(token0 + 0u, last_token) * (params.act_stride / 4u);
        let at1 = min(token0 + 1u, last_token) * (params.act_stride / 4u);
        let at2 = min(token0 + 2u, last_token) * (params.act_stride / 4u);
        let at3 = min(token0 + 3u, last_token) * (params.act_stride / 4u);
        let out_base = min(token0, last_token) * params.out_stride + params.row_offset + row0;

        var acc0u = vec4<f32>(0.0);
        var acc1u = vec4<f32>(0.0);
        var acc2u = vec4<f32>(0.0);
        var acc3u = vec4<f32>(0.0);

        for (var pair = 0u; pair < np; pair++) {
            for (var hi = 0u; hi < 2u; hi++) {
                let blk = pair * 2u + hi;
                let a0 = input[at0 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a0h = input[at0 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let a1 = input[at1 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a1h = input[at1 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let a2 = input[at2 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a2h = input[at2 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let a3 = input[at3 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a3h = input[at3 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let dx = vec4<f32>(
                    bitcast<f32>(input[at0 + blk * ACT_VEC4_PER_BLOCK].x),
                    bitcast<f32>(input[at1 + blk * ACT_VEC4_PER_BLOCK].x),
                    bitcast<f32>(input[at2 + blk * ACT_VEC4_PER_BLOCK].x),
                    bitcast<f32>(input[at3 + blk * ACT_VEC4_PER_BLOCK].x),
                );
            let qr0u = min(row0 + 0u, last_row) * params.scales_stride;
            let wr0 = min(row0 + 0u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w0l = weight[wr0];
            let w0h = weight[wr0 + 1u];
            let s0u = unpack2x16float(weight_scale[qr0u + pair]);
            let dw0u = select(s0u.x, s0u.y, hi == 1u);
            let i0u = vec4<i32>(
                dot4(w0l, a0) + dot4(w0h, a0h),
                dot4(w0l, a1) + dot4(w0h, a1h),
                dot4(w0l, a2) + dot4(w0h, a2h),
                dot4(w0l, a3) + dot4(w0h, a3h),
            );
            acc0u += vec4<f32>(i0u) * (dw0u * dx);
            let qr1u = min(row0 + 1u, last_row) * params.scales_stride;
            let wr1 = min(row0 + 1u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w1l = weight[wr1];
            let w1h = weight[wr1 + 1u];
            let s1u = unpack2x16float(weight_scale[qr1u + pair]);
            let dw1u = select(s1u.x, s1u.y, hi == 1u);
            let i1u = vec4<i32>(
                dot4(w1l, a0) + dot4(w1h, a0h),
                dot4(w1l, a1) + dot4(w1h, a1h),
                dot4(w1l, a2) + dot4(w1h, a2h),
                dot4(w1l, a3) + dot4(w1h, a3h),
            );
            acc1u += vec4<f32>(i1u) * (dw1u * dx);
            let qr2u = min(row0 + 2u, last_row) * params.scales_stride;
            let wr2 = min(row0 + 2u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w2l = weight[wr2];
            let w2h = weight[wr2 + 1u];
            let s2u = unpack2x16float(weight_scale[qr2u + pair]);
            let dw2u = select(s2u.x, s2u.y, hi == 1u);
            let i2u = vec4<i32>(
                dot4(w2l, a0) + dot4(w2h, a0h),
                dot4(w2l, a1) + dot4(w2h, a1h),
                dot4(w2l, a2) + dot4(w2h, a2h),
                dot4(w2l, a3) + dot4(w2h, a3h),
            );
            acc2u += vec4<f32>(i2u) * (dw2u * dx);
            let qr3u = min(row0 + 3u, last_row) * params.scales_stride;
            let wr3 = min(row0 + 3u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w3l = weight[wr3];
            let w3h = weight[wr3 + 1u];
            let s3u = unpack2x16float(weight_scale[qr3u + pair]);
            let dw3u = select(s3u.x, s3u.y, hi == 1u);
            let i3u = vec4<i32>(
                dot4(w3l, a0) + dot4(w3h, a0h),
                dot4(w3l, a1) + dot4(w3h, a1h),
                dot4(w3l, a2) + dot4(w3h, a2h),
                dot4(w3l, a3) + dot4(w3h, a3h),
            );
            acc3u += vec4<f32>(i3u) * (dw3u * dx);
            }
        }

        if (row0 < params.rows) {
            output[out_base + 0u * params.out_stride + 0u] = bitcast<u32>(acc0u.x);
            output[out_base + 1u * params.out_stride + 0u] = bitcast<u32>(acc0u.y);
            output[out_base + 2u * params.out_stride + 0u] = bitcast<u32>(acc0u.z);
            output[out_base + 3u * params.out_stride + 0u] = bitcast<u32>(acc0u.w);
        }
        if (row0 + 1u < params.rows) {
            output[out_base + 0u * params.out_stride + 1u] = bitcast<u32>(acc1u.x);
            output[out_base + 1u * params.out_stride + 1u] = bitcast<u32>(acc1u.y);
            output[out_base + 2u * params.out_stride + 1u] = bitcast<u32>(acc1u.z);
            output[out_base + 3u * params.out_stride + 1u] = bitcast<u32>(acc1u.w);
        }
        if (row0 + 2u < params.rows) {
            output[out_base + 0u * params.out_stride + 2u] = bitcast<u32>(acc2u.x);
            output[out_base + 1u * params.out_stride + 2u] = bitcast<u32>(acc2u.y);
            output[out_base + 2u * params.out_stride + 2u] = bitcast<u32>(acc2u.z);
            output[out_base + 3u * params.out_stride + 2u] = bitcast<u32>(acc2u.w);
        }
        if (row0 + 3u < params.rows) {
            output[out_base + 0u * params.out_stride + 3u] = bitcast<u32>(acc3u.x);
            output[out_base + 1u * params.out_stride + 3u] = bitcast<u32>(acc3u.y);
            output[out_base + 2u * params.out_stride + 3u] = bitcast<u32>(acc3u.z);
            output[out_base + 3u * params.out_stride + 3u] = bitcast<u32>(acc3u.w);
        }
    }"#;

const Q8_GEMM_WIDE: &str = r#"
    const GEMM_BM: u32 = 128u;
    const GEMM_BT: u32 = 32u;

    // 每线程 8 行 x 4 token；一个 weight vec4 被 4 个 token 复用。
    @compute @workgroup_size(16, 8, 1)
    fn linear_q8_gemm_wide(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let token_slot = lid % 8u;
        let row0 = group.x * GEMM_BM + row_slot * 8u;
        let token0 = group.y * GEMM_BT + token_slot * 4u;
        let np = (params.cols / 32u + 1u) / 2u;
        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let at0 = min(token0 + 0u, last_token) * (params.act_stride / 4u);
        let at1 = min(token0 + 1u, last_token) * (params.act_stride / 4u);
        let at2 = min(token0 + 2u, last_token) * (params.act_stride / 4u);
        let at3 = min(token0 + 3u, last_token) * (params.act_stride / 4u);
        let out_base = min(token0, last_token) * params.out_stride + params.row_offset + row0;

        var acc0u = vec4<f32>(0.0);
        var acc1u = vec4<f32>(0.0);
        var acc2u = vec4<f32>(0.0);
        var acc3u = vec4<f32>(0.0);
        var acc4u = vec4<f32>(0.0);
        var acc5u = vec4<f32>(0.0);
        var acc6u = vec4<f32>(0.0);
        var acc7u = vec4<f32>(0.0);

        for (var pair = 0u; pair < np; pair++) {
            for (var hi = 0u; hi < 2u; hi++) {
                let blk = pair * 2u + hi;
                let a0 = input[at0 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a0h = input[at0 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let a1 = input[at1 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a1h = input[at1 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let a2 = input[at2 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a2h = input[at2 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let a3 = input[at3 + blk * ACT_VEC4_PER_BLOCK + 1u];
                let a3h = input[at3 + blk * ACT_VEC4_PER_BLOCK + 2u];
                let dx = vec4<f32>(
                    bitcast<f32>(input[at0 + blk * ACT_VEC4_PER_BLOCK].x),
                    bitcast<f32>(input[at1 + blk * ACT_VEC4_PER_BLOCK].x),
                    bitcast<f32>(input[at2 + blk * ACT_VEC4_PER_BLOCK].x),
                    bitcast<f32>(input[at3 + blk * ACT_VEC4_PER_BLOCK].x),
                );
            let qr0u = min(row0 + 0u, last_row) * params.scales_stride;
            let wr0 = min(row0 + 0u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w0l = weight[wr0];
            let w0h = weight[wr0 + 1u];
            let s0u = unpack2x16float(weight_scale[qr0u + pair]);
            let dw0u = select(s0u.x, s0u.y, hi == 1u);
            let i0u = vec4<i32>(
                dot4(w0l, a0) + dot4(w0h, a0h),
                dot4(w0l, a1) + dot4(w0h, a1h),
                dot4(w0l, a2) + dot4(w0h, a2h),
                dot4(w0l, a3) + dot4(w0h, a3h),
            );
            acc0u += vec4<f32>(i0u) * (dw0u * dx);
            let qr1u = min(row0 + 1u, last_row) * params.scales_stride;
            let wr1 = min(row0 + 1u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w1l = weight[wr1];
            let w1h = weight[wr1 + 1u];
            let s1u = unpack2x16float(weight_scale[qr1u + pair]);
            let dw1u = select(s1u.x, s1u.y, hi == 1u);
            let i1u = vec4<i32>(
                dot4(w1l, a0) + dot4(w1h, a0h),
                dot4(w1l, a1) + dot4(w1h, a1h),
                dot4(w1l, a2) + dot4(w1h, a2h),
                dot4(w1l, a3) + dot4(w1h, a3h),
            );
            acc1u += vec4<f32>(i1u) * (dw1u * dx);
            let qr2u = min(row0 + 2u, last_row) * params.scales_stride;
            let wr2 = min(row0 + 2u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w2l = weight[wr2];
            let w2h = weight[wr2 + 1u];
            let s2u = unpack2x16float(weight_scale[qr2u + pair]);
            let dw2u = select(s2u.x, s2u.y, hi == 1u);
            let i2u = vec4<i32>(
                dot4(w2l, a0) + dot4(w2h, a0h),
                dot4(w2l, a1) + dot4(w2h, a1h),
                dot4(w2l, a2) + dot4(w2h, a2h),
                dot4(w2l, a3) + dot4(w2h, a3h),
            );
            acc2u += vec4<f32>(i2u) * (dw2u * dx);
            let qr3u = min(row0 + 3u, last_row) * params.scales_stride;
            let wr3 = min(row0 + 3u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w3l = weight[wr3];
            let w3h = weight[wr3 + 1u];
            let s3u = unpack2x16float(weight_scale[qr3u + pair]);
            let dw3u = select(s3u.x, s3u.y, hi == 1u);
            let i3u = vec4<i32>(
                dot4(w3l, a0) + dot4(w3h, a0h),
                dot4(w3l, a1) + dot4(w3h, a1h),
                dot4(w3l, a2) + dot4(w3h, a2h),
                dot4(w3l, a3) + dot4(w3h, a3h),
            );
            acc3u += vec4<f32>(i3u) * (dw3u * dx);
            let qr4u = min(row0 + 4u, last_row) * params.scales_stride;
            let wr4 = min(row0 + 4u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w4l = weight[wr4];
            let w4h = weight[wr4 + 1u];
            let s4u = unpack2x16float(weight_scale[qr4u + pair]);
            let dw4u = select(s4u.x, s4u.y, hi == 1u);
            let i4u = vec4<i32>(
                dot4(w4l, a0) + dot4(w4h, a0h),
                dot4(w4l, a1) + dot4(w4h, a1h),
                dot4(w4l, a2) + dot4(w4h, a2h),
                dot4(w4l, a3) + dot4(w4h, a3h),
            );
            acc4u += vec4<f32>(i4u) * (dw4u * dx);
            let qr5u = min(row0 + 5u, last_row) * params.scales_stride;
            let wr5 = min(row0 + 5u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w5l = weight[wr5];
            let w5h = weight[wr5 + 1u];
            let s5u = unpack2x16float(weight_scale[qr5u + pair]);
            let dw5u = select(s5u.x, s5u.y, hi == 1u);
            let i5u = vec4<i32>(
                dot4(w5l, a0) + dot4(w5h, a0h),
                dot4(w5l, a1) + dot4(w5h, a1h),
                dot4(w5l, a2) + dot4(w5h, a2h),
                dot4(w5l, a3) + dot4(w5h, a3h),
            );
            acc5u += vec4<f32>(i5u) * (dw5u * dx);
            let qr6u = min(row0 + 6u, last_row) * params.scales_stride;
            let wr6 = min(row0 + 6u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w6l = weight[wr6];
            let w6h = weight[wr6 + 1u];
            let s6u = unpack2x16float(weight_scale[qr6u + pair]);
            let dw6u = select(s6u.x, s6u.y, hi == 1u);
            let i6u = vec4<i32>(
                dot4(w6l, a0) + dot4(w6h, a0h),
                dot4(w6l, a1) + dot4(w6h, a1h),
                dot4(w6l, a2) + dot4(w6h, a2h),
                dot4(w6l, a3) + dot4(w6h, a3h),
            );
            acc6u += vec4<f32>(i6u) * (dw6u * dx);
            let qr7u = min(row0 + 7u, last_row) * params.scales_stride;
            let wr7 = min(row0 + 7u, last_row) * (np * 4u) + hi * (np * 2u) + pair * 2u;
            let w7l = weight[wr7];
            let w7h = weight[wr7 + 1u];
            let s7u = unpack2x16float(weight_scale[qr7u + pair]);
            let dw7u = select(s7u.x, s7u.y, hi == 1u);
            let i7u = vec4<i32>(
                dot4(w7l, a0) + dot4(w7h, a0h),
                dot4(w7l, a1) + dot4(w7h, a1h),
                dot4(w7l, a2) + dot4(w7h, a2h),
                dot4(w7l, a3) + dot4(w7h, a3h),
            );
            acc7u += vec4<f32>(i7u) * (dw7u * dx);
            }
        }

        if (row0 < params.rows) {
            output[out_base + 0u * params.out_stride + 0u] = bitcast<u32>(acc0u.x);
            output[out_base + 1u * params.out_stride + 0u] = bitcast<u32>(acc0u.y);
            output[out_base + 2u * params.out_stride + 0u] = bitcast<u32>(acc0u.z);
            output[out_base + 3u * params.out_stride + 0u] = bitcast<u32>(acc0u.w);
        }
        if (row0 + 1u < params.rows) {
            output[out_base + 0u * params.out_stride + 1u] = bitcast<u32>(acc1u.x);
            output[out_base + 1u * params.out_stride + 1u] = bitcast<u32>(acc1u.y);
            output[out_base + 2u * params.out_stride + 1u] = bitcast<u32>(acc1u.z);
            output[out_base + 3u * params.out_stride + 1u] = bitcast<u32>(acc1u.w);
        }
        if (row0 + 2u < params.rows) {
            output[out_base + 0u * params.out_stride + 2u] = bitcast<u32>(acc2u.x);
            output[out_base + 1u * params.out_stride + 2u] = bitcast<u32>(acc2u.y);
            output[out_base + 2u * params.out_stride + 2u] = bitcast<u32>(acc2u.z);
            output[out_base + 3u * params.out_stride + 2u] = bitcast<u32>(acc2u.w);
        }
        if (row0 + 3u < params.rows) {
            output[out_base + 0u * params.out_stride + 3u] = bitcast<u32>(acc3u.x);
            output[out_base + 1u * params.out_stride + 3u] = bitcast<u32>(acc3u.y);
            output[out_base + 2u * params.out_stride + 3u] = bitcast<u32>(acc3u.z);
            output[out_base + 3u * params.out_stride + 3u] = bitcast<u32>(acc3u.w);
        }
        if (row0 + 4u < params.rows) {
            output[out_base + 0u * params.out_stride + 4u] = bitcast<u32>(acc4u.x);
            output[out_base + 1u * params.out_stride + 4u] = bitcast<u32>(acc4u.y);
            output[out_base + 2u * params.out_stride + 4u] = bitcast<u32>(acc4u.z);
            output[out_base + 3u * params.out_stride + 4u] = bitcast<u32>(acc4u.w);
        }
        if (row0 + 5u < params.rows) {
            output[out_base + 0u * params.out_stride + 5u] = bitcast<u32>(acc5u.x);
            output[out_base + 1u * params.out_stride + 5u] = bitcast<u32>(acc5u.y);
            output[out_base + 2u * params.out_stride + 5u] = bitcast<u32>(acc5u.z);
            output[out_base + 3u * params.out_stride + 5u] = bitcast<u32>(acc5u.w);
        }
        if (row0 + 6u < params.rows) {
            output[out_base + 0u * params.out_stride + 6u] = bitcast<u32>(acc6u.x);
            output[out_base + 1u * params.out_stride + 6u] = bitcast<u32>(acc6u.y);
            output[out_base + 2u * params.out_stride + 6u] = bitcast<u32>(acc6u.z);
            output[out_base + 3u * params.out_stride + 6u] = bitcast<u32>(acc6u.w);
        }
        if (row0 + 7u < params.rows) {
            output[out_base + 0u * params.out_stride + 7u] = bitcast<u32>(acc7u.x);
            output[out_base + 1u * params.out_stride + 7u] = bitcast<u32>(acc7u.y);
            output[out_base + 2u * params.out_stride + 7u] = bitcast<u32>(acc7u.z);
            output[out_base + 3u * params.out_stride + 7u] = bitcast<u32>(acc7u.w);
        }
    }"#;

pub fn gemm_shader_source() -> String {
    format!("{Q8_COMMON}\n{Q8_GEMM}")
}

pub fn gemm_wide_shader_source() -> String {
    format!("{Q8_COMMON}\n{Q8_GEMM_WIDE}")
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
    scales_stride: u32,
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
