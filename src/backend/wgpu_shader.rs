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
        tok_offset: u32,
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

/// 生成 Q8_0 GEMM 一个 pair 的计算相（装填 barrier 之后）。
/// 一个 pair = 2 个 32-权重 block（b = 0/1，各占 2 个 vec4<u32>），block 级 f32
/// scale 存于 w_d_smem / x_d_smem 的 `[idx * 2 + b]`。`rows`：每线程行数；
/// `w_stride`：w_smem 的转置行距（窄版 66、宽版 130）。`immediate`：宽版传 true，
/// 每个 vec4 立即乘 scale 进 acc（同一时刻只活 1 个 i32 p，寄存器更省）；窄版传
/// false，i32 p 累加器跨同一 block 的 2 个 vec4 合并后一次乘 scale（与 K/IQ 同构）。
fn push_q8_gemm_compute(s: &mut String, rows: u32, w_stride: u32, immediate: bool) {
    for b in 0..2u32 {
        let v4a = b * 2;
        let v4b = v4a + 1;
        let dx = (0..4)
            .map(|t| format!("x_d_smem[lt{t} * 2u + {b}u]"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            s,
            "                {{
                    let dx = vec4<f32>({dx});"
        )
        .unwrap();
        if immediate {
            for v4 in [v4a, v4b] {
                writeln!(s, "                    {{").unwrap();
                for t in 0..4 {
                    writeln!(
                        s,
                        "                        let xv{t} = x_smem[{v4}u * 66u + lt{t}];"
                    )
                    .unwrap();
                }
                for r in 0..rows {
                    writeln!(
                        s,
                        "                        let wv{r} = w_smem[{v4}u * {w_stride}u + lr{r}];
                        acc{r} += vec4<f32>(vec4<i32>(dot4(wv{r}, xv0), dot4(wv{r}, xv1), dot4(wv{r}, xv2), dot4(wv{r}, xv3))) * (w_d_smem[lr{r} * 2u + {b}u] * dx);"
                    )
                    .unwrap();
                }
                writeln!(s, "                    }}").unwrap();
            }
        } else {
            for r in 0..rows {
                writeln!(s, "                    var p{r} = vec4<i32>(0);").unwrap();
            }
            for v4 in [v4a, v4b] {
                writeln!(s, "                    {{").unwrap();
                for t in 0..4 {
                    writeln!(
                        s,
                        "                        let xv{t} = x_smem[{v4}u * 66u + lt{t}];"
                    )
                    .unwrap();
                }
                for r in 0..rows {
                    writeln!(
                        s,
                        "                        let wv{r} = w_smem[{v4}u * {w_stride}u + lr{r}];
                        p{r} += vec4<i32>(dot4(wv{r}, xv0), dot4(wv{r}, xv1), dot4(wv{r}, xv2), dot4(wv{r}, xv3));"
                    )
                    .unwrap();
                }
                writeln!(s, "                    }}").unwrap();
            }
            for r in 0..rows {
                writeln!(
                    s,
                    "                    acc{r} += vec4<f32>(p{r}) * (w_d_smem[lr{r} * 2u + {b}u] * dx);"
                )
                .unwrap();
            }
        }
        writeln!(s, "                }}").unwrap();
    }
}

/// 生成 Q8_0 GEMM 的写回段：每线程 `rows` 行 x 4 个交错 token，行 / token 越界
/// 全部由守卫丢弃（kernel 没有 early return，任何线程都要走到这里）。
fn push_q8_gemm_stores(s: &mut String, rows: u32) {
    s.push_str(
        r#"        let split_row_base = split_id * params.split_plane + params.row_offset + row0;
        let tok_ok0 = t0 < params.tokens;
        let tok_ok1 = t1 < params.tokens;
        let tok_ok2 = t2 < params.tokens;
        let tok_ok3 = t3 < params.tokens;
"#,
    );
    for r in 0..rows {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[split_row_base + t0 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[split_row_base + t1 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[split_row_base + t2 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[split_row_base + t3 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
        }}"
        )
        .unwrap();
    }
}

/// Q8_0 prefill GEMM（窄版）：BM=64 x BT=64（BK=64 = 一对两个 32-权重 block），
/// @workgroup_size(256, 1, 1)，转置 [v4][idx] 共享内存布局全程 STS.128/LDS.128。
/// BT=64 让 121~128 token 的 prefill 从 4 次全量 VRAM 权重扫描降到 2 次
/// （1.8B 的 gate_up 权重 5.8 GB，远超 2 MB L2）。
pub fn gemm_shader_source() -> String {
    let mut s = String::with_capacity(12288);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;

    // 转置 [v4][idx] 布局（行距 66，66 % 8 = 2 让 8 连续 lane 命中 8 个不同
    // 4-bank 组）+ block 级 f32 scale（[idx * 2 + blk_hi]）。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_d_smem: array<f32, 128>;
    var<workgroup> x_d_smem: array<f32, 128>;

    // 每线程 4 行 x 4 token；支持 group.z 方向的 Split-K，按 pair（2 个 block）分块。
    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(256, 1, 1)
    fn linear_q8_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 16u;
        let token_slot = lid % 16u;
        let lr0 = row_slot * 4u;
        let lr1 = lr0 + 1u;
        let lr2 = lr0 + 2u;
        let lr3 = lr0 + 3u;
        // 交错 token：lt 每 16 一档，计算相 x_smem LDS.128 的连续 lane 命中不同 4-bank 组。
        let lt0 = token_slot;
        let lt1 = token_slot + 16u;
        let lt2 = token_slot + 32u;
        let lt3 = token_slot + 48u;
        let row0 = group.y * GEMM_BM + lr0;
        let wg_tok = group.x * GEMM_BT;
        let t0 = wg_tok + lt0;
        let t1 = wg_tok + lt1;
        let t2 = wg_tok + lt2;
        let t3 = wg_tok + lt3;

        let total_blocks = params.cols / 32u;
        let np = (total_blocks + 1u) / 2u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let pairs_per_split = (np + split_k - 1u) / split_k;
        let pair_start = split_id * pairs_per_split;
        let pair_end = min(pair_start + pairs_per_split, np);

        let act_vec4_stride = params.act_stride / 4u;
        let w_row_stride = np * 4u;
        let w_hi_off = np * 2u;
        let ss = params.scales_stride;

        // 协同装填映射：256 线程 = 64 行 x 4 vec4，每线程恰好 1 个 vec4。
        // v4=0,1 装低 block（blk_hi=0）、v4=2,3 装高 block（blk_hi=1）。
        let load_idx = lid / 4u;
        let load_v4 = lid % 4u;
        let load_row = group.y * GEMM_BM + load_idx;
        let load_tok = wg_tok + load_idx;
        let w_ok = load_row < params.rows;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_v4 * 66u + load_idx;
        let blk_hi = load_v4 >> 1u;
        let v4_in_blk = load_v4 & 1u;
        let d_dst = load_idx * 2u + blk_hi;

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);

        for (var pair = pair_start; pair < pair_end; pair++) {
            let blk = pair * 2u + blk_hi;
            let blk_ok = blk < total_blocks;
            let w_base = select(pair * 2u, w_hi_off + pair * 2u, blk_hi != 0u);
            if (w_ok && blk_ok) {
                w_smem[v4_dst] = weight[load_row * w_row_stride + w_base + v4_in_blk];
                if (v4_in_blk == 0u) {
                    let sc = unpack2x16float(weight_scale[load_row * ss + pair]);
                    w_d_smem[d_dst] = select(sc.x, sc.y, blk_hi != 0u);
                }
            } else {
                w_smem[v4_dst] = vec4<u32>(0u);
                if (v4_in_blk == 0u) { w_d_smem[d_dst] = 0.0; }
            }
            if (x_ok && blk_ok) {
                let blk_off = blk * ACT_VEC4_PER_BLOCK;
                x_smem[v4_dst] = input[load_tok * act_vec4_stride + blk_off + 1u + v4_in_blk];
                if (v4_in_blk == 0u) {
                    x_d_smem[d_dst] = bitcast<f32>(input[load_tok * act_vec4_stride + blk_off].x);
                }
            } else {
                x_smem[v4_dst] = vec4<u32>(0u);
                if (v4_in_blk == 0u) { x_d_smem[d_dst] = 0.0; }
            }
            workgroupBarrier();
"#,
    );
    push_q8_gemm_compute(&mut s, 4, 66, false);
    s.push_str(
        r#"            workgroupBarrier();
        }

"#,
    );
    push_q8_gemm_stores(&mut s, 4);
    s.push_str("    }\n");
    s
}

/// Q8_0 prefill GEMM（宽版）：BM=128 x BT=64，每线程 8 行 x 4 token。
/// w_smem 行距 130（130 % 8 = 2）：STS.128 的 8 连续 lane 命中 8 个不同 4-bank
/// 组（{0,2,4,6,1,3,5,7}），计算相同行 lane 全广播，均无 bank 冲突；协同装填
/// 每线程装 2 个 W vec4（行 load_idx 与 load_idx+64）+ 1 个 X vec4。计算相每个
/// vec4 立即乘 scale 进 acc，把寄存器占用压在窄版的 ~1.2 倍以内。
pub fn gemm_wide_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 128u;
    const GEMM_BT: u32 = 64u;

    // w_smem 行距 130：STS.128 的 8 连续 lane 命中 8 个不同 4-bank 组
    // （{0,2,4,6,1,3,5,7}），计算相同行 lane 全广播，均无 bank 冲突。
    var<workgroup> w_smem: array<vec4<u32>, 520>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_d_smem: array<f32, 256>;
    var<workgroup> x_d_smem: array<f32, 128>;

    // 每线程 8 行 x 4 token；支持 group.z 方向的 Split-K，按 pair（2 个 block）分块。
    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(256, 1, 1)
    fn linear_q8_gemm_wide(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 16u;
        let token_slot = lid % 16u;
        let lr0 = row_slot * 8u;
        let lr1 = lr0 + 1u;
        let lr2 = lr0 + 2u;
        let lr3 = lr0 + 3u;
        let lr4 = lr0 + 4u;
        let lr5 = lr0 + 5u;
        let lr6 = lr0 + 6u;
        let lr7 = lr0 + 7u;
        // 交错 token：lt 每 16 一档，计算相 x_smem LDS.128 的连续 lane 命中不同 4-bank 组。
        let lt0 = token_slot;
        let lt1 = token_slot + 16u;
        let lt2 = token_slot + 32u;
        let lt3 = token_slot + 48u;
        let row0 = group.y * GEMM_BM + lr0;
        let wg_tok = group.x * GEMM_BT;
        let t0 = wg_tok + lt0;
        let t1 = wg_tok + lt1;
        let t2 = wg_tok + lt2;
        let t3 = wg_tok + lt3;

        let total_blocks = params.cols / 32u;
        let np = (total_blocks + 1u) / 2u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let pairs_per_split = (np + split_k - 1u) / split_k;
        let pair_start = split_id * pairs_per_split;
        let pair_end = min(pair_start + pairs_per_split, np);

        let act_vec4_stride = params.act_stride / 4u;
        let w_row_stride = np * 4u;
        let w_hi_off = np * 2u;
        let ss = params.scales_stride;

        // 协同装填映射：256 线程 = 128 行 x 2 + 64 token x 4 vec4，每线程装
        // 2 个 W vec4（行 load_idx 与 load_idx+64）+ 1 个 X vec4。
        let load_idx = lid / 4u;
        let load_v4 = lid % 4u;
        let load_row = group.y * GEMM_BM + load_idx;
        let load_row_hi = load_row + 64u;
        let load_tok = wg_tok + load_idx;
        let w_ok = load_row < params.rows;
        let w_ok_hi = load_row_hi < params.rows;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_v4 * 130u + load_idx;
        let v4_dst_hi = v4_dst + 64u;
        let blk_hi = load_v4 >> 1u;
        let v4_in_blk = load_v4 & 1u;
        let d_dst = load_idx * 2u + blk_hi;
        let d_dst_hi = d_dst + 128u;
        let x_dst = load_v4 * 66u + load_idx;

        var acc0 = vec4<f32>(0.0);
        var acc1 = vec4<f32>(0.0);
        var acc2 = vec4<f32>(0.0);
        var acc3 = vec4<f32>(0.0);
        var acc4 = vec4<f32>(0.0);
        var acc5 = vec4<f32>(0.0);
        var acc6 = vec4<f32>(0.0);
        var acc7 = vec4<f32>(0.0);

        for (var pair = pair_start; pair < pair_end; pair++) {
            let blk = pair * 2u + blk_hi;
            let blk_ok = blk < total_blocks;
            let w_base = select(pair * 2u, w_hi_off + pair * 2u, blk_hi != 0u);
            if (w_ok && blk_ok) {
                w_smem[v4_dst] = weight[load_row * w_row_stride + w_base + v4_in_blk];
                if (v4_in_blk == 0u) {
                    let sc = unpack2x16float(weight_scale[load_row * ss + pair]);
                    w_d_smem[d_dst] = select(sc.x, sc.y, blk_hi != 0u);
                }
            } else {
                w_smem[v4_dst] = vec4<u32>(0u);
                if (v4_in_blk == 0u) { w_d_smem[d_dst] = 0.0; }
            }
            if (w_ok_hi && blk_ok) {
                w_smem[v4_dst_hi] = weight[load_row_hi * w_row_stride + w_base + v4_in_blk];
                if (v4_in_blk == 0u) {
                    let sc = unpack2x16float(weight_scale[load_row_hi * ss + pair]);
                    w_d_smem[d_dst_hi] = select(sc.x, sc.y, blk_hi != 0u);
                }
            } else {
                w_smem[v4_dst_hi] = vec4<u32>(0u);
                if (v4_in_blk == 0u) { w_d_smem[d_dst_hi] = 0.0; }
            }
            if (x_ok && blk_ok) {
                let blk_off = blk * ACT_VEC4_PER_BLOCK;
                x_smem[x_dst] = input[load_tok * act_vec4_stride + blk_off + 1u + v4_in_blk];
                if (v4_in_blk == 0u) {
                    x_d_smem[d_dst] = bitcast<f32>(input[load_tok * act_vec4_stride + blk_off].x);
                }
            } else {
                x_smem[x_dst] = vec4<u32>(0u);
                if (v4_in_blk == 0u) { x_d_smem[d_dst] = 0.0; }
            }
            workgroupBarrier();
"#,
    );
    push_q8_gemm_compute(&mut s, 8, 130, true);
    s.push_str(
        r#"            workgroupBarrier();
        }

"#,
    );
    push_q8_gemm_stores(&mut s, 8);
    s.push_str("    }\n");
    s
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

    // 转置 [v4][idx] 布局（stride 66）：装填与计算全程 STS.128/LDS.128，8 连续 lane
    // 命中 8 个不同 4-bank 组（v4_dst % 8 = {0,2,4,6,1,3,5,7}），无 bank 冲突。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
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
        // 交错 token：lt 每 16 一档，计算相 x_smem LDS.128 的连续 lane 命中不同 4-bank 组。
        let lt0 = token_slot;
        let lt1 = token_slot + 16u;
        let lt2 = token_slot + 32u;
        let lt3 = token_slot + 48u;
        let row0 = group.y * GEMM_BM + lr0;
        let wg_tok = group.x * GEMM_BT;
        let t0 = wg_tok + lt0;
        let t1 = wg_tok + lt1;
        let t2 = wg_tok + lt2;
        let t3 = wg_tok + lt3;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(t0, last_token) * act_vec4_stride;
        let at1 = min(t1, last_token) * act_vec4_stride;
        let at2 = min(t2, last_token) * act_vec4_stride;
        let at3 = min(t3, last_token) * act_vec4_stride;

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
        let v4_dst = load_v4 * 66u + load_idx;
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
                    w_smem[v4_dst] = wu;
                    // 每 slot 只让偶数 lane 写（v4=0 -> slot0，v4=2 -> slot1）。
                    if (even_v4) {
                        let scw = select(scl, sch, q >= 2u);
                        let mw = select(ml, mh, q >= 2u);
                        let bit_sh = (q & 1u) * 16u + (load_v4 >> 1u) * 8u;
                        w_sc_smem[sc_dst] = i32((scw >> bit_sh) & 0xffu);
                        w_m_smem[sc_dst] = i32((mw >> bit_sh) & 0xffu);
                    }
                } else {
                    w_smem[v4_dst] = vec4<u32>(0u);
                    if (even_v4) {
                        w_sc_smem[sc_dst] = 0;
                        w_m_smem[sc_dst] = 0;
                    }
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv;
                    if (even_v4) {
                        let bv = input[load_tok * act_vec4_stride + ab + 1u + (q >> 1u)];
                        let odd_q = (q & 1u) != 0u;
                        let b_lo = bitcast<i32>(select(bv.x, bv.z, odd_q));
                        let b_hi = bitcast<i32>(select(bv.y, bv.w, odd_q));
                        x_bs_smem[sc_dst] = select(b_lo, b_hi, is_hi);
                    }
                } else {
                    x_smem[v4_dst] = vec4<u32>(0u);
                    if (even_v4) {
                        x_bs_smem[sc_dst] = 0;
                    }
                }
                workgroupBarrier();
"#,
    );
    // 计算相：D 项 2 个 scale 组 x 2 个 vec4<u32>（LDS.128 + dot4）；m 项与 bsum32 用精确 i32。
    push_gemm_compute_groups(&mut s, &[(2, 2), (2, 2)]);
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

        let split_row_base = split_id * params.split_plane + params.row_offset + row0;
        let tok_ok0 = t0 < params.tokens;
        let tok_ok1 = t1 < params.tokens;
        let tok_ok2 = t2 < params.tokens;
        let tok_ok3 = t3 < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[split_row_base + t0 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[split_row_base + t1 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[split_row_base + t2 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[split_row_base + t3 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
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

    // 转置 [v4][idx] 布局（stride 66）：装填与计算全程 STS.128/LDS.128，8 连续 lane
    // 命中 8 个不同 4-bank 组（v4_dst % 8 = {0,2,4,6,1,3,5,7}），无 bank 冲突。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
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
        // 交错 token：lt 每 16 一档，计算相 x_smem LDS.128 的连续 lane 命中不同 4-bank 组。
        let lt0 = token_slot;
        let lt1 = token_slot + 16u;
        let lt2 = token_slot + 32u;
        let lt3 = token_slot + 48u;
        let row0 = group.y * GEMM_BM + lr0;
        let wg_tok = group.x * GEMM_BT;
        let t0 = wg_tok + lt0;
        let t1 = wg_tok + lt1;
        let t2 = wg_tok + lt2;
        let t3 = wg_tok + lt3;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(t0, last_token) * act_vec4_stride;
        let at1 = min(t1, last_token) * act_vec4_stride;
        let at2 = min(t2, last_token) * act_vec4_stride;
        let at3 = min(t3, last_token) * act_vec4_stride;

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
        let v4_dst = load_v4 * 66u + load_idx;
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
                    w_smem[v4_dst] = sv;
                    let scw = weight_scale[load_row * ss + sb * 5u + 1u + q];
                    w_sc_smem[sc_dst] = extractBits(bitcast<i32>(scw), load_v4 * 8u, 8u);
                } else {
                    w_smem[v4_dst] = vec4<u32>(0u);
                    w_sc_smem[sc_dst] = 0;
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv;
                } else {
                    x_smem[v4_dst] = vec4<u32>(0u);
                }
                workgroupBarrier();
"#,
    );
    // 计算相：4 个子块 x 1 个 vec4<u32>（LDS.128 + dot4），与 IQ2_S 同构走 push_gemm_compute_groups。
    push_gemm_compute_groups(&mut s, &[(4, 1), (4, 1), (4, 1), (4, 1)]);
    s.push_str(
        r#"                workgroupBarrier();
            }

            acc0 += vec4<f32>(sb_acc0) * (d0 * dx);
            acc1 += vec4<f32>(sb_acc1) * (d1 * dx);
            acc2 += vec4<f32>(sb_acc2) * (d2 * dx);
            acc3 += vec4<f32>(sb_acc3) * (d3 * dx);
        }

        let split_row_base = split_id * params.split_plane + params.row_offset + row0;
        let tok_ok0 = t0 < params.tokens;
        let tok_ok1 = t1 < params.tokens;
        let tok_ok2 = t2 < params.tokens;
        let tok_ok3 = t3 < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[split_row_base + t0 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[split_row_base + t1 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[split_row_base + t2 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[split_row_base + t3 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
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

/// 生成一个 quarter 的计算相（协同装填 barrier 之后，每行 16 个 u32 = 4 个 vec4<u32>）。
/// `groups` 描述共享同一 scale 的子块分组：`(w_sc_smem 行内 slot 数, 本组 vec4 数)`——
/// Q6_K / IQ2_S 是 4 组 x 1 vec4（slot = lr*4+组号），Q4_K / IQ3_S 是 2 组 x 2 vec4
/// （slot = lr*2+组号，v4=0,1 与 v4=2,3 各共享一个 32-权重组的 scale）。
/// 共享内存是转置 [v4][idx]（stride 66）布局，全程 128-bit LDS：x 方向连续 token
/// 命中 8 个不同 4-bank 组、w 方向同行 lane 全广播，均无 bank 冲突；单 vec4 组
/// 64 条 IDP4A 只配 8 条 LDS.128（旧标量版 32 条 LDS.32 且 2-way 冲突）。
fn push_gemm_compute_groups(s: &mut String, groups: &[(u32, u32)]) {
    let mut v4 = 0u32;
    for (grp, &(sc_slots, num_vec4s)) in groups.iter().enumerate() {
        let grp = grp as u32;
        s.push_str("                {\n");
        if num_vec4s == 1 {
            // 单 vec4 组：dot4 一次折完 16 权重，免掉 p 累加器，直接乘 scale 进 sb_acc。
            for t in 0..4 {
                writeln!(
                    s,
                    "                    let xv{t} = x_smem[{v4}u * 66u + lt{t}];"
                )
                .unwrap();
            }
            for r in 0..4 {
                writeln!(
                    s,
                    "                    let wv{r} = w_smem[{v4}u * 66u + lr{r}];
                    let sc{r} = w_sc_smem[lr{r} * {sc_slots}u + {grp}u];
                    sb_acc{r} += vec4<i32>(dot4(wv{r}, xv0), dot4(wv{r}, xv1), dot4(wv{r}, xv2), dot4(wv{r}, xv3)) * sc{r};"
                )
                .unwrap();
            }
        } else {
            for r in 0..4 {
                writeln!(s, "                    var p{r} = vec4<i32>(0);").unwrap();
            }
            for _ in 0..num_vec4s {
                s.push_str("                    {\n");
                for t in 0..4 {
                    writeln!(
                        s,
                        "                        let xv{t} = x_smem[{v4}u * 66u + lt{t}];"
                    )
                    .unwrap();
                }
                for r in 0..4 {
                    writeln!(
                        s,
                        "                        let wv{r} = w_smem[{v4}u * 66u + lr{r}];
                        p{r} += vec4<i32>(dot4(wv{r}, xv0), dot4(wv{r}, xv1), dot4(wv{r}, xv2), dot4(wv{r}, xv3));"
                    )
                    .unwrap();
                }
                s.push_str("                    }\n");
                v4 += 1;
            }
            for r in 0..4 {
                writeln!(
                    s,
                    "                    sb_acc{r} += p{r} * w_sc_smem[lr{r} * {sc_slots}u + {grp}u];"
                )
                .unwrap();
            }
        }
        s.push_str("                }\n");
        if num_vec4s == 1 {
            v4 += 1;
        }
    }
}

/// IQ3_S prefill GEMM：BM=64 × BT=64（WG=256），共享内存协同装填分块。
/// 256 线程每 quarter 每线程恰好解包 1 个 vec4（16 权重），`iq3s_unpack_vec4`
/// 的查表 + 符号 ALU 从旧 kernel 的每线程 64 次降到 1 次；每 quarter 走
/// 「装填 -> barrier -> 计算 -> barrier」。IQ3_S 的 ls 按 32-权重组共享
/// （v4=0,1 / v4=2,3 成对），w_sc_smem 每行只留 2 slot，计算相合并成
/// 2 组 x 2 vec4，每 quarter 省 8 次 i32 乘法。
pub fn gemm_iq3s_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const IQ_ACT_VEC4: u32 = 19u;

    // 转置 [v4][idx] 布局（stride 66）：装填与计算全程 STS.128/LDS.128，8 连续 lane
    // 命中 8 个不同 4-bank 组（v4_dst % 8 = {0,2,4,6,1,3,5,7}），无 bank 冲突。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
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
        // 交错 token：lt 每 16 一档，计算相 x_smem LDS.128 的连续 lane 命中不同 4-bank 组。
        let lt0 = token_slot;
        let lt1 = token_slot + 16u;
        let lt2 = token_slot + 32u;
        let lt3 = token_slot + 48u;
        let row0 = group.y * GEMM_BM + lr0;
        let wg_tok = group.x * GEMM_BT;
        let t0 = wg_tok + lt0;
        let t1 = wg_tok + lt1;
        let t2 = wg_tok + lt2;
        let t3 = wg_tok + lt3;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(t0, last_token) * act_vec4_stride;
        let at1 = min(t1, last_token) * act_vec4_stride;
        let at2 = min(t2, last_token) * act_vec4_stride;
        let at3 = min(t3, last_token) * act_vec4_stride;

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
        let v4_dst = load_v4 * 66u + load_idx;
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
                    w_smem[v4_dst] = wu;
                    // 每 slot 只让偶数 lane 写（v4=0 -> slot0，v4=2 -> slot1）。
                    if ((load_v4 & 1u) == 0u) {
                        w_sc_smem[sc_dst] = ls;
                    }
                } else {
                    w_smem[v4_dst] = vec4<u32>(0u);
                    if ((load_v4 & 1u) == 0u) {
                        w_sc_smem[sc_dst] = 0;
                    }
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv;
                } else {
                    x_smem[v4_dst] = vec4<u32>(0u);
                }
                workgroupBarrier();
"#,
    );
    // 计算相：2 个 scale 组 x 2 个 vec4<u32>（LDS.128 + dot4）；p{r} 的 4 个分量对应线程的 4 个 token。
    push_gemm_compute_groups(&mut s, &[(2, 2), (2, 2)]);
    s.push_str(
        r#"                workgroupBarrier();
            }

            acc0 += vec4<f32>(sb_acc0) * (d0 * dx);
            acc1 += vec4<f32>(sb_acc1) * (d1 * dx);
            acc2 += vec4<f32>(sb_acc2) * (d2 * dx);
            acc3 += vec4<f32>(sb_acc3) * (d3 * dx);
        }

        let split_row_base = split_id * params.split_plane + params.row_offset + row0;
        let tok_ok0 = t0 < params.tokens;
        let tok_ok1 = t1 < params.tokens;
        let tok_ok2 = t2 < params.tokens;
        let tok_ok3 = t3 < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[split_row_base + t0 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[split_row_base + t1 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[split_row_base + t2 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[split_row_base + t3 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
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

    // 转置 [v4][idx] 布局（stride 66）：装填与计算全程 STS.128/LDS.128，8 连续 lane
    // 命中 8 个不同 4-bank 组（v4_dst % 8 = {0,2,4,6,1,3,5,7}），无 bank 冲突。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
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
        // 交错 token：lt 每 16 一档，计算相 x_smem LDS.128 的连续 lane 命中不同 4-bank 组。
        let lt0 = token_slot;
        let lt1 = token_slot + 16u;
        let lt2 = token_slot + 32u;
        let lt3 = token_slot + 48u;
        let row0 = group.y * GEMM_BM + lr0;
        let wg_tok = group.x * GEMM_BT;
        let t0 = wg_tok + lt0;
        let t1 = wg_tok + lt1;
        let t2 = wg_tok + lt2;
        let t3 = wg_tok + lt3;

        let total_sbs = params.cols / 256u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);

        let last_row = params.rows - 1u;
        let last_token = params.tokens - 1u;
        let act_vec4_stride = params.act_stride / 4u;
        let at0 = min(t0, last_token) * act_vec4_stride;
        let at1 = min(t1, last_token) * act_vec4_stride;
        let at2 = min(t2, last_token) * act_vec4_stride;
        let at3 = min(t3, last_token) * act_vec4_stride;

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
        let v4_dst = load_v4 * 66u + load_idx;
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
                    w_smem[v4_dst] = wu;
                    w_sc_smem[sc_dst] = ls;
                } else {
                    w_smem[v4_dst] = vec4<u32>(0u);
                    w_sc_smem[sc_dst] = 0;
                }
                if (x_ok) {
                    let xv = input[load_tok * act_vec4_stride + ab + 3u + q * 4u + load_v4];
                    x_smem[v4_dst] = xv;
                } else {
                    x_smem[v4_dst] = vec4<u32>(0u);
                }
                workgroupBarrier();
"#,
    );
    // 计算相：4 个子块 x 1 个 vec4<u32>（LDS.128 + dot4），直接累加进 sb_acc。
    push_gemm_compute_groups(&mut s, &[(4, 1), (4, 1), (4, 1), (4, 1)]);
    s.push_str(
        r#"                workgroupBarrier();
            }

            acc0 += vec4<f32>(sb_acc0) * (d0 * dx);
            acc1 += vec4<f32>(sb_acc1) * (d1 * dx);
            acc2 += vec4<f32>(sb_acc2) * (d2 * dx);
            acc3 += vec4<f32>(sb_acc3) * (d3 * dx);
        }

        let split_row_base = split_id * params.split_plane + params.row_offset + row0;
        let tok_ok0 = t0 < params.tokens;
        let tok_ok1 = t1 < params.tokens;
        let tok_ok2 = t2 < params.tokens;
        let tok_ok3 = t3 < params.tokens;
"#,
    );
    for r in 0..4 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[split_row_base + t0 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.x); }}
            if (tok_ok1) {{ output[split_row_base + t1 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.y); }}
            if (tok_ok2) {{ output[split_row_base + t2 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.z); }}
            if (tok_ok3) {{ output[split_row_base + t3 * params.out_stride + {r}u] = bitcast<u32>(acc{r}.w); }}
        }}"
        )
        .unwrap();
    }
    s.push_str("    }\n");
    s
}

/// MMVQ 每 token 累加段的 codegen：t=0 无条件累加（tok_count >= 1 恒成立），
/// t>=1 用 workgroup-uniform 的 `if (tok_count > t)` 守卫。累加器是显式标量
/// 寄存器 a0..a7——不用运行时下标的数组，寄存器分配保持编译期可见，GPU
/// 编译器不会把 accumulator 溢出到 local memory。
fn push_mmvq_token_accum(s: &mut String, body: impl Fn(&mut String, u32)) {
    body(s, 0);
    for t in 1..8u32 {
        writeln!(s, "            if (tok_count > {t}u) {{").unwrap();
        body(s, t);
        writeln!(s, "            }}").unwrap();
    }
}

/// MMVQ 的行内归约与写回：每行 32 个 lane 各持有 8 个 token 的部分和
/// （标量寄存器 a0..a7），分两个 pass、每次 4 个 token 打包成 vec4<f32> 做
/// 树形归约（stride 16 -> 1，只有前 stride 个 lane 参与写），最后由 lane 0
/// 按 tok_count 把各 token 的和写到 output[row_offset + tok * out_stride + row]。
/// pass 2 由 workgroup-uniform 的 tok_count 门控（barrier 安全），开头的
/// barrier 保证 pass 1 对 partial_v4 的读全部完成后才覆写。
fn push_mmvq_reduce_and_store(s: &mut String) {
    s.push_str(
        r#"        partial_v4[lid] = vec4<f32>(a0, a1, a2, a3);
        workgroupBarrier();
        for (var stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) { partial_v4[lid] += partial_v4[lid + stride]; }
            workgroupBarrier();
        }
        if (valid && lane == 0u) {
            let dst = tok_start * params.out_stride + params.row_offset + row;
            output[dst] = bitcast<u32>(partial_v4[lid].x);
            if (tok_count > 1u) { output[dst + params.out_stride] = bitcast<u32>(partial_v4[lid].y); }
            if (tok_count > 2u) { output[dst + params.out_stride * 2u] = bitcast<u32>(partial_v4[lid].z); }
            if (tok_count > 3u) { output[dst + params.out_stride * 3u] = bitcast<u32>(partial_v4[lid].w); }
        }
        // pass 2：token 4..8。tok_count 是 workgroup-uniform，这里的 barrier 同样安全。
        if (tok_count > 4u) {
            workgroupBarrier();
            partial_v4[lid] = vec4<f32>(a4, a5, a6, a7);
            workgroupBarrier();
            for (var stride = 16u; stride > 0u; stride >>= 1u) {
                if (lane < stride) { partial_v4[lid] += partial_v4[lid + stride]; }
                workgroupBarrier();
            }
            if (valid && lane == 0u) {
                let dst = (tok_start + 4u) * params.out_stride + params.row_offset + row;
                output[dst] = bitcast<u32>(partial_v4[lid].x);
                if (tok_count > 5u) { output[dst + params.out_stride] = bitcast<u32>(partial_v4[lid].y); }
                if (tok_count > 6u) { output[dst + params.out_stride * 2u] = bitcast<u32>(partial_v4[lid].z); }
                if (tok_count > 7u) { output[dst + params.out_stride * 3u] = bitcast<u32>(partial_v4[lid].w); }
            }
        }
"#,
    );
}

/// MMVQ（多 token 小批量）kernel 的公共骨架：256 线程 = 8 行 x 32 lane，
/// group.y 每 workgroup 最多处理 MMVQ_BT=8 个 token（tok_offset 起算）。K 维按
/// tile 协同装填进 x_smem 之后，权重每 tile 只解包一遍，逐 token 累加进标量
/// 寄存器 a0..a7——同样的权重块对最多 8 个 token 只读一遍，而 decode kernel
/// 要按 token 读 rem 遍。`total`/`tile`/`unit`：K 维总量 / tile 步长 / 每单元
/// vec4 数的表达式；`header` 是常量与 workgroup 内存声明，`prologue` 是
/// 循环不变的 let，`compute` 是装填 barrier 之后的权重解包 + token 累加段。
/// 共享内存全部低于 16 KiB（WebGPU 最小保证），任何 GPU 都能建出 pipeline。
fn mmvq_shader_source(
    entry: &str,
    header: &str,
    prologue: &str,
    compute: &str,
    total: &str,
    tile: &str,
    unit: &str,
    units: &str,
) -> String {
    let mut s = String::with_capacity(10240);
    s.push_str(Q8_COMMON);
    s.push_str(&format!(
        r#"
{header}

    @compute @workgroup_size(256, 1, 1)
    fn {entry}(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {{
        let row_in_wg = lid / LANES_PER_ROW;
        let lane = lid % LANES_PER_ROW;
        let row = group.x * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        // tok_start / tok_count 是 workgroup-uniform：这里的 early return 与
        // 后续全部 barrier 都在统一控制流里。
        let tok_start = params.tok_offset + group.y * MMVQ_BT;
        if (tok_start >= params.tokens) {{ return; }}
        let tok_count = min(MMVQ_BT, params.tokens - tok_start);
        let act_vec4_stride = params.act_stride / 4u;

{prologue}
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var a4 = 0.0;
        var a5 = 0.0;
        var a6 = 0.0;
        var a7 = 0.0;
        for (var tile_start = 0u; tile_start < {total}; tile_start += {tile}) {{
            let {units} = min({tile}, {total} - tile_start);
            let tile_vec4 = {units} * {unit};
            let total_x = tok_count * tile_vec4;
            for (var idx = lid; idx < total_x; idx += 256u) {{
                let lt = idx / tile_vec4;
                let off = idx % tile_vec4;
                x_smem[lt * tile_vec4 + off] = input[(tok_start + lt) * act_vec4_stride + tile_start * {unit} + off];
            }}
            workgroupBarrier();
{compute}
            workgroupBarrier();
        }}

"#,
    ));
    push_mmvq_reduce_and_store(&mut s);
    s.push_str("    }\n");
    s
}

/// MMVQ 公共头：共享内存预算（含 Q8_COMMON 的 partial 1 KiB）——
/// Q8_0：384 x 16 B x_smem + 4 KiB partial_v4 + 1 KiB = 11.0 KiB；
/// K/IQ：608 x 16 B x_smem + 4 KiB partial_v4 + 1 KiB = 14.5 KiB。
const MMVQ_HEAD: &str = r#"    const ROWS_PER_WG: u32 = 8u;
    const LANES_PER_ROW: u32 = 32u;
    const MMVQ_BT: u32 = 8u;"#;

fn mmvq_q8_compute() -> String {
    let mut c = String::new();
    c.push_str(
        r#"            if (valid && blk_slot < tile_blocks) {
                let global_blk = tile_start + blk_slot;
                let pair = global_blk >> 1u;
                let hi = global_blk & 1u;
                let s = unpack2x16float(weight_scale[scale_row + pair]);
                let d_w = select(s.x, s.y, hi == 1u);
                let w = weight[qs_row + hi * (num_pairs * 2u) + pair * 2u + word_half];
"#,
    );
    push_mmvq_token_accum(&mut c, |c, t| {
        writeln!(
            c,
            "                let xb = {t}u * tile_vec4 + blk_slot * ACT_VEC4_PER_BLOCK;
                a{t} += f32(dot4(w, x_smem[xb + 1u + word_half])) * (d_w * bitcast<f32>(x_smem[xb].x));"
        )
        .unwrap();
    });
    c.push_str("            }\n");
    c
}

/// Q8_0 MMVQ：每 lane 负责 1 个 32-权重 block 的半个 vec4（16 权重），
/// 32 lane 一轮摊 16 个 block（TILE_BLOCKS=16），权重与 scale 每 tile 只读一遍。
pub fn mmvq_q8_shader_source() -> String {
    mmvq_shader_source(
        "linear_q8_mmvq",
        &format!(
            "{MMVQ_HEAD}\n    const TILE_BLOCKS: u32 = 16u;\n    var<workgroup> x_smem: array<vec4<u32>, 384>;\n    var<workgroup> partial_v4: array<vec4<f32>, 256>;"
        ),
        r#"        let total_blocks = params.cols / 32u;
        let num_pairs = (total_blocks + 1u) / 2u;
        let blk_slot = lane >> 1u;
        let word_half = lane & 1u;
        let qs_row = row * (num_pairs * 4u);
        let scale_row = row * params.scales_stride;"#,
        &mmvq_q8_compute(),
        "total_blocks",
        "TILE_BLOCKS",
        "ACT_VEC4_PER_BLOCK",
        "tile_blocks",
    )
}

fn mmvq_q4k_compute() -> String {
    let mut c = String::new();
    c.push_str(
        r#"            if (valid && sb_slot < tile_sbs) {
                let sb = tile_start + sb_slot;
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
                let m0 = i32((m_w >> sh) & 0xffu);
                let m1 = i32((m_w >> (sh + 8u)) & 0xffu);
                let w = weight[qs_row + sb * 8u + v4_slot];
                let w_lo = w & mask_lo;
                let w_hi = (w >> shift4) & mask_lo;
"#,
    );
    push_mmvq_token_accum(&mut c, |c, t| {
        writeln!(
            c,
            r#"                let ab = {t}u * tile_vec4 + sb_slot * Q4K_ACT_VEC4;
                let d_x = bitcast<f32>(x_smem[ab].x);
                let x_lo = x_smem[ab + 3u + sub_lo * 2u + half_in_gp];
                let x_hi = x_smem[ab + 3u + sub_hi * 2u + half_in_gp];
                a{t} += f32(dot4(w_lo, x_lo) * sc0 + dot4(w_hi, x_hi) * sc1) * (dm.x * d_x);
                if (half_in_gp == 0u) {{
                    let bvec = x_smem[ab + 1u + (gp >> 1u)];
                    let bsum0 = bitcast<i32>(select(bvec.x, bvec.z, (gp & 1u) != 0u));
                    let bsum1 = bitcast<i32>(select(bvec.y, bvec.w, (gp & 1u) != 0u));
                    a{t} -= f32(bsum0 * m0 + bsum1 * m1) * (dm.y * d_x);
                }}"#
        )
        .unwrap();
    });
    c.push_str("            }\n");
    c
}

/// Q4_K MMVQ：8 lane 摊 1 个 128B super-block（每 lane 1 个 32-权重子块的
/// nibble 流），TILE_SB=4 个 super-block 一轮，scale/min/q 每 tile 只解包一遍。
pub fn mmvq_q4k_shader_source() -> String {
    mmvq_shader_source(
        "linear_q4k_mmvq",
        &format!(
            "{MMVQ_HEAD}\n    const Q4K_ACT_VEC4: u32 = 19u;\n    const TILE_SB: u32 = 4u;\n    var<workgroup> x_smem: array<vec4<u32>, 608>;\n    var<workgroup> partial_v4: array<vec4<f32>, 256>;"
        ),
        r#"        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let v4_slot = lane & 7u;
        let gp = v4_slot >> 1u;
        let half_in_gp = v4_slot & 1u;
        let sub_lo = gp * 2u;
        let sub_hi = sub_lo + 1u;
        let qs_row = row * (total_sbs * 8u);
        let sc_row = row * params.scales_stride;
        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let shift4 = vec4<u32>(4u);"#,
        &mmvq_q4k_compute(),
        "total_sbs",
        "TILE_SB",
        "Q4K_ACT_VEC4",
        "tile_sbs",
    )
}

fn mmvq_q6k_compute() -> String {
    let mut c = String::new();
    c.push_str(
        r#"            if (valid && sb_slot < tile_sbs) {
                let sb = tile_start + sb_slot;
                let sc_base = sc_row + sb * 5u;
                let d_w = unpack2x16float(weight_scale[sc_base]).x;
                let sc_w = weight_scale[sc_base + 1u + (g >> 1u)];
                let sh = (g & 1u) * 16u;
                let sc0 = extractBits(bitcast<i32>(sc_w), sh, 8u);
                let sc1 = extractBits(bitcast<i32>(sc_w), sh + 8u, 8u);
                let w_sb = qs_row + sb * 16u;
                let u_lo = weight[w_sb + g * 2u];
                let u_hi = weight[w_sb + g * 2u + 1u];
"#,
    );
    push_mmvq_token_accum(&mut c, |c, t| {
        writeln!(
            c,
            r#"                let ab = {t}u * tile_vec4 + sb_slot * Q6K_ACT_VEC4;
                let d_x = bitcast<f32>(x_smem[ab].x);
                let bvec = x_smem[ab + 1u + (g >> 2u)];
                let bw = select(select(bvec.x, bvec.y, odd_g), select(bvec.z, bvec.w, odd_g), (g & 2u) != 0u);
                let b0 = unpack_i16_lo(bw);
                let b1 = unpack_i16_hi(bw);
                let x_lo = x_smem[ab + 3u + g * 2u];
                let x_hi = x_smem[ab + 3u + g * 2u + 1u];
                a{t} += f32((dot4(u_lo, x_lo) - b0 * 32) * sc0 + (dot4(u_hi, x_hi) - b1 * 32) * sc1) * (d_w * d_x);"#
        )
        .unwrap();
    });
    c.push_str("            }\n");
    c
}

/// Q6_K MMVQ：8 lane 摊 1 个 super-block（每 lane 负责 1 个 32-权重组，
/// 2 个 16-元素子块），bsum16 校正逐 token 重读，权重每 tile 只解包一遍。
pub fn mmvq_q6k_shader_source() -> String {
    mmvq_shader_source(
        "linear_q6k_mmvq",
        &format!(
            "{MMVQ_HEAD}\n    const Q6K_ACT_VEC4: u32 = 19u;\n    const TILE_SB: u32 = 4u;\n    var<workgroup> x_smem: array<vec4<u32>, 608>;\n    var<workgroup> partial_v4: array<vec4<f32>, 256>;"
        ),
        r#"        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let g = lane & 7u;
        let odd_g = (g & 1u) != 0u;
        let qs_row = row * (total_sbs * 16u);
        let sc_row = row * params.scales_stride;"#,
        &mmvq_q6k_compute(),
        "total_sbs",
        "TILE_SB",
        "Q6K_ACT_VEC4",
        "tile_sbs",
    )
}

fn mmvq_iq3s_compute() -> String {
    let mut c = String::new();
    c.push_str(
        r#"            if (valid && sb_slot < tile_sbs) {
                let sb = tile_start + sb_slot;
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
"#,
    );
    push_mmvq_token_accum(&mut c, |c, t| {
        writeln!(
            c,
            r#"                let ab = {t}u * tile_vec4 + sb_slot * IQ_ACT_VEC4;
                let d_x = bitcast<f32>(x_smem[ab].x);
                let x_lo = x_smem[ab + 3u + g * 2u];
                let x_hi = x_smem[ab + 3u + g * 2u + 1u];
                a{t} += f32((dot4(w_lo, x_lo) + dot4(w_hi, x_hi)) * ls) * (d_w * d_x);"#
        )
        .unwrap();
    });
    c.push_str("            }\n");
    c
}

/// IQ3_S MMVQ：8 lane 摊 1 个 super-block（每 lane 1 个 32-权重组），
/// 查表 + 符号解包每 tile 只做一遍，逐 token 只重读激活。
pub fn mmvq_iq3s_shader_source() -> String {
    mmvq_shader_source(
        "linear_iq3s_mmvq",
        &format!(
            "{MMVQ_HEAD}\n    const IQ_ACT_VEC4: u32 = 19u;\n    const TILE_SB: u32 = 4u;\n    var<workgroup> x_smem: array<vec4<u32>, 608>;\n    var<workgroup> partial_v4: array<vec4<f32>, 256>;"
        ),
        r#"        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let g = lane & 7u;
        let odd_g = (g & 1u) != 0u;
        let hi2_g = (g & 2u) != 0u;
        let qs_row = row * (total_sbs * 6u);
        let sc_row = row * params.scales_stride;"#,
        &mmvq_iq3s_compute(),
        "total_sbs",
        "TILE_SB",
        "IQ_ACT_VEC4",
        "tile_sbs",
    )
}

fn mmvq_iq2s_compute() -> String {
    let mut c = String::new();
    c.push_str(
        r#"            if (valid && sb_slot < tile_sbs) {
                let sb = tile_start + sb_slot;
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
"#,
    );
    push_mmvq_token_accum(&mut c, |c, t| {
        writeln!(
            c,
            r#"                let ab = {t}u * tile_vec4 + sb_slot * IQ_ACT_VEC4;
                let d_x = bitcast<f32>(x_smem[ab].x);
                let x_lo = x_smem[ab + 3u + g * 2u];
                let x_hi = x_smem[ab + 3u + g * 2u + 1u];
                a{t} += f32(dot4(w_lo, x_lo) * ls1 + dot4(w_hi, x_hi) * ls2) * (d_w * d_x);"#
        )
        .unwrap();
    });
    c.push_str("            }\n");
    c
}

/// IQ2_S MMVQ：8 lane 摊 1 个 super-block（每 lane 1 个 32-权重 block32），
/// 查表 + 符号解包每 tile 只做一遍，逐 token 只重读激活。
pub fn mmvq_iq2s_shader_source() -> String {
    mmvq_shader_source(
        "linear_iq2s_mmvq",
        &format!(
            "{MMVQ_HEAD}\n    const IQ_ACT_VEC4: u32 = 19u;\n    const TILE_SB: u32 = 4u;\n    var<workgroup> x_smem: array<vec4<u32>, 608>;\n    var<workgroup> partial_v4: array<vec4<f32>, 256>;"
        ),
        r#"        let total_sbs = params.cols / 256u;
        let sb_slot = lane >> 3u;
        let g = lane & 7u;
        let odd_g = (g & 1u) != 0u;
        let hi2_g = (g & 2u) != 0u;
        let half = g >> 2u;
        let byte_sh = (g & 3u) * 8u;
        let qs_row = row * (total_sbs * 4u);
        let sc_row = row * params.scales_stride;"#,
        &mmvq_iq2s_compute(),
        "total_sbs",
        "TILE_SB",
        "IQ_ACT_VEC4",
        "tile_sbs",
    )
}

pub fn reduce_splitk_shader_source() -> String {
    r#"
struct ReduceParams {
    total_vec4: u32,
    split_k: u32,
    split_plane_vec4: u32,
    rows_vec4: u32,
    out_stride_vec4: u32,
    row_offset_vec4: u32,
    pad0: u32,
    pad1: u32,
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
    // partials 是 GEMM 写出的稠密布局 [split_id][token][0..rows)；
    // 按 target 输出的真实 row_offset/out_stride 写回（混量化 fused group
    // 的各 group 只占输出的一段行）。
    let tok = idx / params.rows_vec4;
    let row_v4 = idx % params.rows_vec4;
    output[tok * params.out_stride_vec4 + params.row_offset_vec4 + row_v4] = sum;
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
