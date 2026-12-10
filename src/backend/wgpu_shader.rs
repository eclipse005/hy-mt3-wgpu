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

    // 一个 32-权重 block（2 个 vec4）与对应激活的点积：嵌套左结合的
    // dot4I8Packed 求和，标量回退 shader 的 dot4I8Packed->dot4i8 替换自动覆盖。
    fn dot8(wa: vec4<u32>, wb: vec4<u32>, xa: vec4<u32>, xb: vec4<u32>) -> i32 {
        return dot4(wa, xa) + dot4(wb, xb);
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
    }

    // Q6_K 压缩 6-bit 打包：按字节把 [0..63] 的无符号值就地转成 [-32..31]
    // 的二补码 i8（bit5 取反展开成 0xE0 符号掩码：v<32 -> v+224，v>=32 -> v-32）。
    fn q6_signed(u: vec4<u32>) -> vec4<u32> {
        let s = (u ^ vec4<u32>(0x20202020u)) & vec4<u32>(0x20202020u);
        return (u & vec4<u32>(0x1f1f1f1fu)) | s | (s << vec4<u32>(1u)) | (s << vec4<u32>(2u));
    }"#;

const Q8_DECODE: &str = r#"
    // 16 行 = 一个重排行组 rg16；一行 16 lane（每 lane 1 个 vec4 = 16 权重），
    // 一个 warp 的 32 lane 覆盖整行组的一个 block，8 个 warp 每轮流式读 8 个
    // 连续 (rg16, blk)（每 warp 512 B 连续，LDG.128 全合并）。
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const TILE_BLOCKS: u32 = 64u;
    var<workgroup> x_smem: array<vec4<u32>, 192>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q8_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let word_half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_blocks = params.cols / 32u;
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
                for (var local_blk = warp; local_blk < tile_blocks; local_blk += 8u) {
                    let global_blk = tile_start + local_blk;
                    let w = weight[(rg16 * total_blocks + global_blk) * 32u + lane];
                    let sc = unpack2x16float(weight_scale[(rg16 * total_blocks + global_blk) * 8u + (row_in_wg >> 1u)]);
                    let d_w = select(sc.x, sc.y, (row_in_wg & 1u) == 1u);
                    let x = x_smem[local_blk * ACT_VEC4_PER_BLOCK + 1u + word_half];
                    let d_x = bitcast<f32>(x_smem[local_blk * ACT_VEC4_PER_BLOCK].x);
                    acc += f32(dot4(w, x)) * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        // 16 路归约：每行的 16 个部分和（8 warp x 2 half）落在 partial 的连续
        // 16 个 slot，树形求和（stride 8/4/2/1）。
        partial[row_in_wg * 16u + warp * 2u + word_half] = acc;
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(partial[lid]);
        }
    }"#;

/// 生成 BK=32 双缓冲 GEMM 的计算相：从 cur buffer 读 4 行 x 2 v4 的权重与 8 个
/// 交错 token 的激活，dot8 结果按块 scale 累加进 8 个 vec4<f32> 累加器
/// （acc{0..3}_lo = token t0..t3，acc{0..3}_hi = token t4..t7）。行 / 列下标只用
/// lr0 / lt0 加常数偏移，编译器可全部折叠进立即数。
fn push_q8_gemm_bk32_compute(s: &mut String) {
    for r in 0..4u32 {
        writeln!(
            s,
            "                let wd{r} = w_d_smem[cur_sd + lr0 + {r}u];"
        )
        .unwrap();
    }
    for r in 0..4u32 {
        writeln!(
            s,
            "                let wa{r} = w_smem[cur_sm + lr0 + {r}u];"
        )
        .unwrap();
        writeln!(
            s,
            "                let wb{r} = w_smem[cur_sm + 66u + lr0 + {r}u];"
        )
        .unwrap();
    }
    const COMPS: [&str; 4] = ["x", "y", "z", "w"];
    for t in 0..8u32 {
        let off = t * 8;
        writeln!(s, "                {{").unwrap();
        writeln!(
            s,
            "                    let xa = x_smem[cur_sm + lt0 + {off}u];"
        )
        .unwrap();
        writeln!(
            s,
            "                    let xb = x_smem[cur_sm + 66u + lt0 + {off}u];"
        )
        .unwrap();
        writeln!(
            s,
            "                    let dx = x_d_smem[cur_sd + lt0 + {off}u];"
        )
        .unwrap();
        for r in 0..4u32 {
            let (acc, comp) = if t < 4 {
                (format!("acc{r}_lo"), COMPS[t as usize])
            } else {
                (format!("acc{r}_hi"), COMPS[(t - 4) as usize])
            };
            writeln!(
                s,
                "                    {acc}.{comp} = fma(f32(dot8(wa{r}, wb{r}, xa, xb)), wd{r} * dx, {acc}.{comp});"
            )
            .unwrap();
        }
        writeln!(s, "                }}").unwrap();
    }
}

/// BK=32 GEMM 的写回段：每线程 4 行 x 8 个交错 token（t{0..7} = lt0 + t*8），
/// 行 / token 越界全部由守卫丢弃。row0 与 t0..t7 在 K 循环之后才物化——K 循环
/// 内只用常数偏移表达式，避免整个循环背着 18 个多余活寄存器。
fn push_q8_gemm_bk32_stores(s: &mut String) {
    s.push_str(
        r#"        let row0 = group.y * GEMM_BM + lr0;
        let split_row_base = split_id * params.split_plane + params.row_offset + row0;
        let t0 = wg_tok + lt0;
        let t1 = t0 + 8u;
        let t2 = t0 + 16u;
        let t3 = t0 + 24u;
        let t4 = t0 + 32u;
        let t5 = t0 + 40u;
        let t6 = t0 + 48u;
        let t7 = t0 + 56u;
        let tok_ok0 = t0 < params.tokens;
        let tok_ok1 = t1 < params.tokens;
        let tok_ok2 = t2 < params.tokens;
        let tok_ok3 = t3 < params.tokens;
        let tok_ok4 = t4 < params.tokens;
        let tok_ok5 = t5 < params.tokens;
        let tok_ok6 = t6 < params.tokens;
        let tok_ok7 = t7 < params.tokens;
"#,
    );
    for r in 0..4u32 {
        writeln!(
            s,
            "        if (row0 + {r}u < params.rows) {{
            if (tok_ok0) {{ output[split_row_base + t0 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_lo.x); }}
            if (tok_ok1) {{ output[split_row_base + t1 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_lo.y); }}
            if (tok_ok2) {{ output[split_row_base + t2 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_lo.z); }}
            if (tok_ok3) {{ output[split_row_base + t3 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_lo.w); }}
            if (tok_ok4) {{ output[split_row_base + t4 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_hi.x); }}
            if (tok_ok5) {{ output[split_row_base + t5 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_hi.y); }}
            if (tok_ok6) {{ output[split_row_base + t6 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_hi.z); }}
            if (tok_ok7) {{ output[split_row_base + t7 * params.out_stride + {r}u] = bitcast<u32>(acc{r}_hi.w); }}
        }}"
        )
        .unwrap();
    }
}

/// Q8_0 prefill GEMM：BM=64 x BT=64，BK=32（单个 32-权重 block），WG=128（4
/// warp，每线程 4 行 x 8 token = 32 个输出）。双缓冲共享内存 9.25 KiB（48 KiB
/// 上限下每 SM 驻 5 个 workgroup）：prologue 装入 blk_start，K 循环每步先把
/// blk+1 预取进 10 个寄存器（LDG 与 dot8 计算重叠），算完 cur 再写入 nxt
/// buffer，末尾一个 barrier 交付。支持 group.z 方向的 Split-K，按 block 分段。
pub fn gemm_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;

    // 双缓冲：2 buffer x [2 v4][行距 66]（66 % 8 = 2，8 连续 lane 命中 8 个不同
    // 4-bank 组）+ 每 buffer 64 个 f32 的 block 级 scale。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_d_smem: array<f32, 128>;
    var<workgroup> x_d_smem: array<f32, 128>;

    // 没有 early return：越界线程也要走到每个 barrier，最后由 store 守卫丢弃结果。
    @compute @workgroup_size(128, 1, 1)
    fn linear_q8_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let lt0 = lid % 8u;
        let lr0 = row_slot * 4u;
        let warp = lid / 32u;
        let lane = lid % 32u;

        // 协同装填映射：128 线程 = 4 warp，每 warp 装一个 rg16 的一个 block
        // （32 个连续 vec4 = 512 B）。
        let load_idx = lid >> 1u;
        let load_v4 = lid & 1u;
        let load_rg16 = group.y * 4u + warp;
        let padded_rg16s = (params.rows + 15u) / 16u;
        let w_ok = load_rg16 < padded_rg16s;
        let wg_tok = group.x * GEMM_BT;
        let load_tok = wg_tok + load_idx;
        let x_ok = load_tok < params.tokens;
        let v4_dst = load_v4 * 66u + load_idx;
        let scale_dst = (warp * 8u + lane) * 2u;

        let nb = params.cols / 32u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let blks_per_split = (nb + split_k - 1u) / split_k;
        let blk_start = split_id * blks_per_split;
        let blk_end = min(blk_start + blks_per_split, nb);

        let act_vec4_stride = params.act_stride / 4u;
        let w_rg_base = load_rg16 * nb;
        let x_tok_base = load_tok * act_vec4_stride;

        var acc0_lo = vec4<f32>(0.0);
        var acc1_lo = vec4<f32>(0.0);
        var acc2_lo = vec4<f32>(0.0);
        var acc3_lo = vec4<f32>(0.0);
        var acc0_hi = vec4<f32>(0.0);
        var acc1_hi = vec4<f32>(0.0);
        var acc2_hi = vec4<f32>(0.0);
        var acc3_hi = vec4<f32>(0.0);

        // 空分段（Split-K 尾段越界）只跳过 K 循环：累加器保持 0，store 照常写出
        // （reduce 读到全 0 部分和）。分支是 workgroup-uniform 的。
        if (blk_start < blk_end) {
            // prologue：blk_start 装入 buffer 0。
            if (w_ok) {
                w_smem[v4_dst] = weight[(w_rg_base + blk_start) * 32u + lane];
                if (lane < 8u) {
                    let sc = unpack2x16float(weight_scale[(w_rg_base + blk_start) * 8u + lane]);
                    w_d_smem[scale_dst] = sc.x;
                    w_d_smem[scale_dst + 1u] = sc.y;
                }
            } else {
                w_smem[v4_dst] = vec4<u32>(0u);
                if (lane < 8u) {
                    w_d_smem[scale_dst] = 0.0;
                    w_d_smem[scale_dst + 1u] = 0.0;
                }
            }
            if (x_ok) {
                let x_off = x_tok_base + blk_start * ACT_VEC4_PER_BLOCK;
                x_smem[v4_dst] = input[x_off + 1u + load_v4];
                if (load_v4 == 0u) { x_d_smem[load_idx] = bitcast<f32>(input[x_off].x); }
            } else {
                x_smem[v4_dst] = vec4<u32>(0u);
                if (load_v4 == 0u) { x_d_smem[load_idx] = 0.0; }
            }
            workgroupBarrier();

            for (var blk = blk_start; blk < blk_end; blk++) {
                let step = blk - blk_start;
                let cur = step & 1u;
                let nxt = 1u - cur;
                let cur_sm = cur * 132u;
                let cur_sd = cur * 64u;
                let nxt_sm = nxt * 132u;
                let nxt_sd = nxt * 64u;
                let has_next = blk + 1u < blk_end;
                let nb_next = min(blk + 1u, blk_end - 1u);

                // 预取 blk+1 进 10 个寄存器（LDG 先行，与 cur 的 dot8 计算重叠）；
                // 越界线程保持 0，不做任何 OOB 读。
                var pw = vec4<u32>(0u);
                var pwd = 0u;
                if (w_ok) {
                    pw = weight[(w_rg_base + nb_next) * 32u + lane];
                    if (lane < 8u) { pwd = weight_scale[(w_rg_base + nb_next) * 8u + lane]; }
                }
                var px = vec4<u32>(0u);
                var pxd = 0u;
                if (x_ok) {
                    let x_off = x_tok_base + nb_next * ACT_VEC4_PER_BLOCK;
                    px = input[x_off + 1u + load_v4];
                    if (load_v4 == 0u) { pxd = input[x_off].x; }
                }

                // 计算 cur buffer。
"#,
    );
    push_q8_gemm_bk32_compute(&mut s);
    s.push_str(
        r#"                // 写入 nxt buffer（has_next 是 uniform 的，无发散；末轮的 nxt
                // 之后不会被读）。
                if (has_next) {
                    w_smem[nxt_sm + v4_dst] = pw;
                    if (lane < 8u) {
                        let sc = unpack2x16float(pwd);
                        w_d_smem[nxt_sd + scale_dst] = sc.x;
                        w_d_smem[nxt_sd + scale_dst + 1u] = sc.y;
                    }
                    x_smem[nxt_sm + v4_dst] = px;
                    if (load_v4 == 0u) { x_d_smem[nxt_sd + load_idx] = bitcast<f32>(pxd); }
                }
                workgroupBarrier();
            }
        }

        // stores
"#,
    );
    push_q8_gemm_bk32_stores(&mut s);
    s.push_str("    }\n");
    s
}

// Q4_K decode：16 行/WG = 一个重排行组 rg16、一行 16 lane（每 lane 1 个 vec4），
// 一个 warp 的 32 lane 恰好读完一个 (rg16, sb, q) quarter 的 32 个连续 vec4
//（512 B），8 个 warp 每轮流式读 8 个连续 quarter（4 KB，LDG.128 全合并）。
// 6-bit scale 已在加载期解包成预解包 u8，GPU 端零位运算。
const Q4K_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const Q4K_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q4k_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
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
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    let raw = weight[(rg16 * total_q + global_q) * 32u + lane];
                    let w_lo = raw & mask_lo;
                    let w_hi = (raw >> shift4) & mask_lo;
                    let sc_sb = (rg16 * total_sbs + sb) * 80u;
                    let dm = unpack2x16float(weight_scale[sc_sb + row_in_wg]);
                    let sm = weight_scale[sc_sb + 16u + q * 16u + row_in_wg];
                    let sc0 = f32(sm & 0xffu);
                    let sc1 = f32((sm >> 8u) & 0xffu);
                    let m0 = f32((sm >> 16u) & 0xffu);
                    let m1 = f32(sm >> 24u);

                    let ab = local_sb * Q4K_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + q * 4u + half];
                    let x_hi = x_smem[ab + 5u + q * 4u + half];
                    acc += (f32(dot4(w_lo, x_lo)) * sc0 + f32(dot4(w_hi, x_hi)) * sc1)
                         * (dm.x * d_x);
                    if (half == 0u) {
                        let bv = x_smem[ab + 1u + (q >> 1u)];
                        let odd_q = (q & 1u) != 0u;
                        let b0 = bitcast<i32>(select(bv.x, bv.z, odd_q));
                        let b1 = bitcast<i32>(select(bv.y, bv.w, odd_q));
                        acc -= (f32(b0) * m0 + f32(b1) * m1) * (dm.y * d_x);
                    }
                }
            }
            workgroupBarrier();
        }

        // 16 路归约：每行的 16 个部分和（8 warp x 2 half）落在 partial 的连续
        // 16 个 slot，树形求和（stride 8/4/2/1）。
        partial[row_in_wg * 16u + warp * 2u + half] = acc;
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn q4_k_dp4a_shader(subgroups: bool) -> String {
    decode_reduction(
        format!(
            "{Q8_COMMON}
{Q4K_DECODE}"
        ),
        subgroups,
    )
}

/// 生成 Q4_K BK=32 双缓冲 GEMM 单个 buffer 的计算相（两个半区各调一次）：
/// 先做分离的 wm * xbs m 项（fma 后 wm0..3 与 xbs 立即释放），再装 wd/wa/wb
/// 做 8 个交错 token 的 dot8 fma。行 / 列下标只用 lr0 / lt0 加常数偏移，编译器
/// 可全部折叠进立即数。
fn push_q4k_gemm_bk32_compute(s: &mut String, buf: u32) {
    const COMPS: [&str; 4] = ["x", "y", "z", "w"];
    let acc_name = |t: u32, r: u32| -> (String, &'static str) {
        if t < 4 {
            (format!("acc{r}_lo"), COMPS[t as usize])
        } else {
            (format!("acc{r}_hi"), COMPS[(t - 4) as usize])
        }
    };
    let sm = buf * 132;
    let sd = buf * 64;
    writeln!(
        s,
        "                {{ // buf {buf}：先 m 项（释放 wm/xbs），后 d 项 dot8。"
    )
    .unwrap();
    // m 项：xbs = bsum * d_x（预折叠 f32），wm = m * dmin。
    for r in 0..4u32 {
        writeln!(
            s,
            "                let wm{r} = w_m_smem[{sd}u + lr0 + {r}u];"
        )
        .unwrap();
    }
    for t in 0..8u32 {
        let off = t * 8;
        writeln!(s, "                {{").unwrap();
        writeln!(
            s,
            "                    let xbs = x_bs_smem[{sd}u + lt0 + {off}u];"
        )
        .unwrap();
        for r in 0..4u32 {
            let (acc, comp) = acc_name(t, r);
            writeln!(s, "                    {acc}.{comp} -= xbs * wm{r};").unwrap();
        }
        writeln!(s, "                }}").unwrap();
    }
    // d 项：wd = sc * d（预折叠 f32），dot8 覆盖整个 32-权重子块。
    for r in 0..4u32 {
        writeln!(
            s,
            "                let wd{r} = w_sc_smem[{sd}u + lr0 + {r}u];"
        )
        .unwrap();
    }
    for r in 0..4u32 {
        writeln!(s, "                let wa{r} = w_smem[{sm}u + lr0 + {r}u];").unwrap();
        writeln!(
            s,
            "                let wb{r} = w_smem[{sm}u + 66u + lr0 + {r}u];"
        )
        .unwrap();
    }
    for t in 0..8u32 {
        let off = t * 8;
        writeln!(s, "                {{").unwrap();
        writeln!(
            s,
            "                    let xa = x_smem[{sm}u + lt0 + {off}u];"
        )
        .unwrap();
        writeln!(
            s,
            "                    let xb = x_smem[{sm}u + 66u + lt0 + {off}u];"
        )
        .unwrap();
        writeln!(s, "                    let dx = x_d_smem[lt0 + {off}u];").unwrap();
        for r in 0..4u32 {
            let (acc, comp) = acc_name(t, r);
            writeln!(
                s,
                "                    {acc}.{comp} = fma(f32(dot8(wa{r}, wb{r}, xa, xb)), wd{r} * dx, {acc}.{comp});"
            )
            .unwrap();
        }
        writeln!(s, "                }}").unwrap();
    }
    writeln!(s, "                }}").unwrap();
}

/// Q4_K prefill GEMM：BM=64 × BT=64，WG=128（4 warp，每线程 4 行 x 8 token =
/// 32 个输出）。BK=64（一个 quarter 拆成 buf0=sub_lo / buf1=sub_hi 两半），
/// 循环顶部直接加载并解包进 smem，计算相不背着活 prefetch 寄存器以抬高 SM 占用率；
/// scale/min/d/bsum 全部在装填时预折叠成 f32（sc*d、m*dmin、b*d_x），K 循环里
/// 零 6-bit 位运算。Split-K 沿 super-block 分段（q_start..q_end）。
pub fn gemm_q4k_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const Q4K_ACT_VEC4: u32 = 19u;

    // BK=64（sub_lo 写 buf 0，sub_hi 写 buf 1）：[v4][idx] 布局（stride 66），
    // 两个半区共用同一 quarter 的 x_d_smem（64 f32）。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_sc_smem: array<f32, 128>;
    var<workgroup> w_m_smem: array<f32, 128>;
    var<workgroup> x_d_smem: array<f32, 64>;
    var<workgroup> x_bs_smem: array<f32, 128>;

    // 没有 early return：空分段（Split-K 尾段）也走到 store（写全 0 部分和给
    // reduce）。分支是 workgroup-uniform 的。
    @compute @workgroup_size(128, 1, 1)
    fn linear_q4k_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let lt0 = lid % 8u;
        let lr0 = row_slot * 4u;
        let warp = lid / 32u;
        let lane = lid % 32u;

        // 协同装填映射：128 线程 = 4 warp，每 warp 装一个 rg16 的一个 quarter
        // （32 个连续 vec4 = 512 B，LDG.128 全合并）；lane = (row_in_wg, half)。
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let load_idx = lid >> 1u;
        let load_rg16 = group.y * 4u + warp;
        let padded_rg16s = (params.rows + 15u) / 16u;
        let w_ok = load_rg16 < padded_rg16s;
        let wg_tok = group.x * GEMM_BT;
        let load_tok = wg_tok + load_idx;
        let x_ok = load_tok < params.tokens;
        let v4_dst = half * 66u + load_idx;
        let w_row = warp * 16u + row_in_wg;
        let act_vec4_stride = params.act_stride / 4u;
        let x_tok_base = load_tok * act_vec4_stride;

        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);
        let q_start = sb_start * 4u;
        let q_end = sb_end * 4u;

        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let shift4 = vec4<u32>(4u);

        var acc0_lo = vec4<f32>(0.0);
        var acc1_lo = vec4<f32>(0.0);
        var acc2_lo = vec4<f32>(0.0);
        var acc3_lo = vec4<f32>(0.0);
        var acc0_hi = vec4<f32>(0.0);
        var acc1_hi = vec4<f32>(0.0);
        var acc2_hi = vec4<f32>(0.0);
        var acc3_hi = vec4<f32>(0.0);

        // dm_cur 与 xd_cur 每个 super-block 一份（qq == 0u 时更新）；其余权重/激活在
        // 循环顶部直接加载并一次拆完 sub_lo/sub_hi 进 smem，计算相零活 prefetch 寄存器
        // （释放 13 个寄存器抬高 SM 占用率，靠多驻留 WG 硬件掩盖 LDG 延迟）。
        var dm_cur = 0u;
        var xd_cur = 0.0;

        for (var qi = q_start; qi < q_end; qi++) {
            let sn = qi >> 2u;
            let qq = qi & 3u;
            let ab = sn * Q4K_ACT_VEC4;
            let sc_sb = (load_rg16 * total_sbs + sn) * 80u;
            let odd_qi = (qq & 1u) != 0u;
            var raw = vec4<u32>(0u);
            var sm = 0u;
            if (w_ok) {
                raw = weight[(load_rg16 * total_q + qi) * 32u + lane];
                if (half == 0u) {
                    if (qq == 0u) { dm_cur = weight_scale[sc_sb + row_in_wg]; }
                    sm = weight_scale[sc_sb + 16u + qq * 16u + row_in_wg];
                }
            }
            var xlo = vec4<u32>(0u);
            var xhi = vec4<u32>(0u);
            var bv = vec4<u32>(0u);
            if (x_ok) {
                xlo = input[x_tok_base + ab + 3u + qq * 4u + half];
                xhi = input[x_tok_base + ab + 5u + qq * 4u + half];
                if (half == 0u) {
                    if (qq == 0u) { xd_cur = bitcast<f32>(input[x_tok_base + ab].x); }
                    bv = input[x_tok_base + ab + 1u + (qq >> 1u)];
                }
            }
            w_smem[v4_dst] = raw & mask_lo;
            w_smem[132u + v4_dst] = (raw >> shift4) & mask_lo;
            if (half == 0u) {
                let dm = unpack2x16float(dm_cur);
                w_sc_smem[w_row] = f32(sm & 0xffu) * dm.x;
                w_m_smem[w_row] = f32((sm >> 16u) & 0xffu) * dm.y;
                w_sc_smem[64u + w_row] = f32((sm >> 8u) & 0xffu) * dm.x;
                w_m_smem[64u + w_row] = f32(sm >> 24u) * dm.y;
            }
            x_smem[v4_dst] = xlo;
            x_smem[132u + v4_dst] = xhi;
            if (half == 0u) {
                x_d_smem[load_idx] = xd_cur;
                let b0 = bitcast<i32>(select(bv.x, bv.z, odd_qi));
                let b1 = bitcast<i32>(select(bv.y, bv.w, odd_qi));
                x_bs_smem[load_idx] = f32(b0) * xd_cur;
                x_bs_smem[64u + load_idx] = f32(b1) * xd_cur;
            }
            workgroupBarrier();
"#,
    );
    push_q4k_gemm_bk32_compute(&mut s, 0);
    push_q4k_gemm_bk32_compute(&mut s, 1);
    s.push_str(
        r#"                workgroupBarrier();
            }

        // stores
"#,
    );
    push_q8_gemm_bk32_stores(&mut s);
    s.push_str("    }\n");
    // Applying a smaller/larger shared stride changes only padding, never a
    // value; the NVIDIA-tuned 66 (66 % 8 = 2) can be re-derived for Apple's
    // 32-lane SIMD. `HY_GEMM_PAD` is the A/B hook.
    let pad: u32 = std::env::var("HY_GEMM_PAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(66);
    if pad != 66 {
        s = s.replace("66u", &format!("{pad}u"));
        s = s.replace("132u", &format!("{}u", pad * 2));
        s = s.replace(
            "array<vec4<u32>, 264>",
            &format!("array<vec4<u32>, {}>", pad * 4),
        );
    }
    s
}

// Q6_K decode：16 行/WG = 一个重排行组 rg16、一行 16 lane。一个 warp 的 32 lane
// 一次读完一个 (rg16, sb, q) quarter 的 ql（32 个连续 vec4 = 全部 16 行的低
// nibble 流）+ 自己行的 qh（1 vec4）；8 个 warp 每轮流式读 8 个连续 quarter
//（6 KB，LDG.128 全合并）。压缩 6-bit 用 q6_signed 就地转有符号，权重已是
// [-32..31]，不需要 bsum 校正项。
const Q6K_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const Q6K_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q6k_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let act_base = group.y * (params.act_stride / 4u);
        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let mask_2b = vec4<u32>(0x03030303u);
        let shift4 = vec4<u32>(4u);
        let qh_sh_lo = vec4<u32>(half * 2u);
        let qh_sh_hi = vec4<u32>(4u + half * 2u);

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
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    let w_base = (rg16 * total_q + global_q) * 48u;
                    let ql = weight[w_base + lane];
                    let qh = weight[w_base + 32u + row_in_wg];
                    let w_lo = q6_signed((ql & mask_lo) | (((qh >> qh_sh_lo) & mask_2b) << shift4));
                    let w_hi = q6_signed(((ql >> shift4) & mask_lo) | (((qh >> qh_sh_hi) & mask_2b) << shift4));
                    let sc_sb = (rg16 * total_sbs + sb) * 80u;
                    let d_w = unpack2x16float(weight_scale[sc_sb + row_in_wg]).x;
                    let si = bitcast<i32>(weight_scale[sc_sb + 16u + q * 16u + row_in_wg]);
                    let s_lo = f32(extractBits(si, half * 8u, 8u));
                    let s_hi = f32(extractBits(si, (2u + half) * 8u, 8u));

                    let ab = local_sb * Q6K_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + q * 4u + half];
                    let x_hi = x_smem[ab + 5u + q * 4u + half];
                    acc += (f32(dot4(w_lo, x_lo)) * s_lo + f32(dot4(w_hi, x_hi)) * s_hi)
                         * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        // 16 路归约：每行的 16 个部分和（8 warp x 2 half）落在 partial 的连续
        // 16 个 slot，树形求和（stride 8/4/2/1）。
        partial[row_in_wg * 16u + warp * 2u + half] = acc;
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn q6_k_dp4a_shader(subgroups: bool) -> String {
    decode_reduction(format!("{Q8_COMMON}\n{Q6K_DECODE}"), subgroups)
}

/// 生成 Q6_K / IQ2_S BK=64 GEMM 的计算相：4 个 16-权重子块逐个处理，每个 v4 只装
/// wd0..3 + w0..3（16 个 w 寄存器），8 个交错 token 各一次 dot4 fma。
/// 保持运行时 `for (var v4 = 0u; v4 < 4u; v4++)` 循环（实测展开 4 份或引入 16 个
/// i32 临时累加器都会推高寄存器压力并打掉占用率，在 7B Q6_K/IQ2_S 上明显变慢）。
fn push_q6k_gemm_bk64_compute(s: &mut String) {
    const COMPS: [&str; 4] = ["x", "y", "z", "w"];
    s.push_str(
        r#"                for (var v4 = 0u; v4 < 4u; v4++) {
                    let wd0 = w_sc_smem[v4 * 66u + lr0];
                    let wd1 = w_sc_smem[v4 * 66u + lr0 + 1u];
                    let wd2 = w_sc_smem[v4 * 66u + lr0 + 2u];
                    let wd3 = w_sc_smem[v4 * 66u + lr0 + 3u];
                    let w0 = w_smem[v4 * 66u + lr0];
                    let w1 = w_smem[v4 * 66u + lr0 + 1u];
                    let w2 = w_smem[v4 * 66u + lr0 + 2u];
                    let w3 = w_smem[v4 * 66u + lr0 + 3u];
"#,
    );
    for t in 0..8u32 {
        let off = t * 8;
        writeln!(s, "                    {{").unwrap();
        writeln!(
            s,
            "                        let x = x_smem[v4 * 66u + lt0 + {off}u];"
        )
        .unwrap();
        writeln!(
            s,
            "                        let dx = x_d_smem[lt0 + {off}u];"
        )
        .unwrap();
        for r in 0..4u32 {
            let (acc, comp) = if t < 4 {
                (format!("acc{r}_lo"), COMPS[t as usize])
            } else {
                (format!("acc{r}_hi"), COMPS[(t - 4) as usize])
            };
            writeln!(
                s,
                "                        {acc}.{comp} = fma(f32(dot4(w{r}, x)), wd{r} * dx, {acc}.{comp});"
            )
            .unwrap();
        }
        writeln!(s, "                    }}").unwrap();
    }
    s.push_str("                }\n");
}

/// Q6_K prefill GEMM：BM=64 × BT=64，WG=128（4 warp，每线程 4 行 x 8 token =
/// 32 个输出）。BK=64（一个 quarter 的 4 个 16-权重子块），循环顶部直接加载并
/// 解包进 smem，计算相零活 prefetch 寄存器（释放 19 个寄存器抬高 SM 占用率，
/// 靠多驻留 WG 硬件掩盖 LDG 延迟）。压缩 6-bit 用 q6_signed 就地转 [-32..31]，
/// 配合打包 Q8_K 激活直接 dp4a，无 bsum 校正项；scale 在装填时预折叠成 f32
/// （s * d）。Split-K 沿 super-block 分段。
pub fn gemm_q6k_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const Q6K_ACT_VEC4: u32 = 19u;

    // [v4][idx] 布局（stride 66）：每 quarter 4 vec4 x 64 行（token）。
    // w_sc_smem = 64 行 x 4 个预折叠 f32 scale（stride 66 消除 2-way bank conflict）；
    // x_d_smem = 64 token 的 d_x。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_sc_smem: array<f32, 264>;
    var<workgroup> x_d_smem: array<f32, 64>;

    // 没有 early return：空分段（Split-K 尾段）也走到 store（写全 0 部分和给
    // reduce）。分支是 workgroup-uniform 的。
    @compute @workgroup_size(128, 1, 1)
    fn linear_q6k_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let lt0 = lid % 8u;
        let lr0 = row_slot * 4u;
        let warp = lid / 32u;
        let lane = lid % 32u;

        // 协同装填映射：128 线程 = 4 warp，每 warp 装一个 rg16 的一个 quarter
        //（ql 32 个连续 vec4 = 512 B + 每行 1 个 qh vec4）；x 侧每线程 2 个
        // vec4 = 64 token x [低 32 | 高 32]。
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let load_idx = lid >> 1u;
        let load_rg16 = group.y * 4u + warp;
        let padded_rg16s = (params.rows + 15u) / 16u;
        let w_ok = load_rg16 < padded_rg16s;
        let wg_tok = group.x * GEMM_BT;
        let load_tok = wg_tok + load_idx;
        let x_ok = load_tok < params.tokens;
        let w_row = warp * 16u + row_in_wg;
        let act_vec4_stride = params.act_stride / 4u;
        let x_tok_base = load_tok * act_vec4_stride;

        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);
        let q_start = sb_start * 4u;
        let q_end = sb_end * 4u;

        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let mask_2b = vec4<u32>(0x03030303u);
        let shift4 = vec4<u32>(4u);
        let qh_sh_lo = vec4<u32>(half * 2u);
        let qh_sh_hi = vec4<u32>(4u + half * 2u);

        var acc0_lo = vec4<f32>(0.0);
        var acc1_lo = vec4<f32>(0.0);
        var acc2_lo = vec4<f32>(0.0);
        var acc3_lo = vec4<f32>(0.0);
        var acc0_hi = vec4<f32>(0.0);
        var acc1_hi = vec4<f32>(0.0);
        var acc2_hi = vec4<f32>(0.0);
        var acc3_hi = vec4<f32>(0.0);

        // dw/xd 每个 super-block 只读一次；q_start = sb_start * 4u 保证首轮 qq == 0u。
        var dw = 0.0;
        var xd = 0.0;
        for (var qi = q_start; qi < q_end; qi++) {
            let ab = (qi >> 2u) * Q6K_ACT_VEC4;
            let qq = qi & 3u;
            let sc_sb = (load_rg16 * total_sbs + (qi >> 2u)) * 80u;
            var ql = vec4<u32>(0u);
            var qh = vec4<u32>(0u);
            var sc = 0u;
            if (w_ok) {
                ql = weight[(load_rg16 * total_q + qi) * 48u + lane];
                qh = weight[(load_rg16 * total_q + qi) * 48u + 32u + row_in_wg];
                if (half == 0u) {
                    if (qq == 0u) { dw = unpack2x16float(weight_scale[sc_sb + row_in_wg]).x; }
                    sc = weight_scale[sc_sb + 16u + qq * 16u + row_in_wg];
                }
            }
            var xlo = vec4<u32>(0u);
            var xhi = vec4<u32>(0u);
            if (x_ok) {
                xlo = input[x_tok_base + ab + 3u + qq * 4u + half];
                xhi = input[x_tok_base + ab + 5u + qq * 4u + half];
                if (half == 0u && qq == 0u) { xd = bitcast<f32>(input[x_tok_base + ab].x); }
            }
            // 解包：ql 低/高 nibble 流 + qh 2-bit 高位 -> q6_signed 直接得到 [-32..31]。
            w_smem[half * 66u + load_idx] =
                q6_signed((ql & mask_lo) | (((qh >> qh_sh_lo) & mask_2b) << shift4));
            w_smem[(2u + half) * 66u + load_idx] =
                q6_signed(((ql >> shift4) & mask_lo) | (((qh >> qh_sh_hi) & mask_2b) << shift4));
            if (half == 0u) {
                let si = bitcast<i32>(sc);
                for (var j = 0u; j < 4u; j++) {
                    w_sc_smem[j * 66u + w_row] = f32(extractBits(si, j * 8u, 8u)) * dw;
                }
            }
            x_smem[half * 66u + load_idx] = xlo;
            x_smem[(2u + half) * 66u + load_idx] = xhi;
            if (half == 0u) { x_d_smem[load_idx] = xd; }
            workgroupBarrier();
"#,
    );
    push_q6k_gemm_bk64_compute(&mut s);
    s.push_str(
        r#"                workgroupBarrier();
            }

        // stores
"#,
    );
    push_q8_gemm_bk32_stores(&mut s);
    s.push_str("    }\n");
    s
}

// IQ3_S decode：16 行/WG = 一个重排行组 rg16、一行 16 lane（每 lane 1 个 vec4）。
// 自包含 rg16 布局：一个 warp 的 32 lane 恰好读完一个 (rg16, sb, q) 的 32 个
// vec4（512 B，LDG.128 全合并，scale 零额外全局读），8 个 warp 每轮流式读 8 个
// 连续 (rg16, sb, q)（4 KB）。
const IQ3S_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const IQ_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_iq3s_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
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
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    // lane = (row_in_wg, half)：raw = [q_lo, q_hi, signs, meta]，
                    // 覆盖 g = q*2 + half 的 32 个权重（两个 16-权重子块）。
                    let raw = weight[(rg16 * total_q + global_q) * 32u + lane];
                    let w_lo = iq3s_unpack_vec4(raw.x, raw.w & 0xfu, raw.z & 0xffffu);
                    let w_hi = iq3s_unpack_vec4(raw.y, (raw.w >> 4u) & 0xfu, raw.z >> 16u);
                    let ls = f32((raw.w >> 8u) & 0xffu);
                    let d_w = unpack2x16float(raw.w).y;

                    let ab = local_sb * IQ_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let g_sub = q * 2u + half;
                    let x_lo = x_smem[ab + 3u + g_sub * 2u];
                    let x_hi = x_smem[ab + 3u + g_sub * 2u + 1u];
                    acc += f32(dot8(w_lo, w_hi, x_lo, x_hi)) * (ls * d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        // 16 路归约：每行的 16 个部分和（8 warp x 2 half）落在 partial 的连续
        // 16 个 slot，树形求和（stride 8/4/2/1）。
        partial[row_in_wg * 16u + warp * 2u + half] = acc;
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn iq3_s_dp4a_shader(subgroups: bool) -> String {
    decode_reduction(format!("{Q8_COMMON}\n{IQ3S_DECODE}"), subgroups)
}

/// 生成 IQ3_S BK=64 GEMM 的计算相：2 个 32-权重组（每组 2 个 16-权重子块共享
/// 一个预折叠 scale），每组一次 dot8 x 8 个交错 token。行 / 列下标只用 lr0 / lt0
/// 加常数偏移，编译器可全部折叠进立即数。
fn push_iq3s_gemm_bk64_compute(s: &mut String) {
    const COMPS: [&str; 4] = ["x", "y", "z", "w"];
    for sub in 0..2u32 {
        let v_a = sub * 2;
        let v_b = sub * 2 + 1;
        writeln!(
            s,
            "                {{ // sub {sub}：两个 16-权重子块共享 w_sc_smem 的一个 slot。"
        )
        .unwrap();
        for r in 0..4u32 {
            writeln!(
                s,
                "                    let wd{r} = w_sc_smem[{sub}u * 66u + lr0 + {r}u];"
            )
            .unwrap();
            writeln!(
                s,
                "                    let wa{r} = w_smem[{v_a}u * 66u + lr0 + {r}u];"
            )
            .unwrap();
            writeln!(
                s,
                "                    let wb{r} = w_smem[{v_b}u * 66u + lr0 + {r}u];"
            )
            .unwrap();
        }
        for t in 0..8u32 {
            let off = t * 8;
            writeln!(s, "                    {{").unwrap();
            writeln!(
                s,
                "                        let xa = x_smem[{v_a}u * 66u + lt0 + {off}u];"
            )
            .unwrap();
            writeln!(
                s,
                "                        let xb = x_smem[{v_b}u * 66u + lt0 + {off}u];"
            )
            .unwrap();
            writeln!(
                s,
                "                        let dx = x_d_smem[lt0 + {off}u];"
            )
            .unwrap();
            for r in 0..4u32 {
                let (acc, comp) = if t < 4 {
                    (format!("acc{r}_lo"), COMPS[t as usize])
                } else {
                    (format!("acc{r}_hi"), COMPS[(t - 4) as usize])
                };
                writeln!(
                    s,
                    "                        {acc}.{comp} = fma(f32(dot8(wa{r}, wb{r}, xa, xb)), wd{r} * dx, {acc}.{comp});"
                )
                .unwrap();
            }
            writeln!(s, "                    }}").unwrap();
        }
        s.push_str("                }\n");
    }
}

/// IQ3_S prefill GEMM：BM=64 × BT=64，WG=128（4 warp，每线程 4 行 x 8 token =
/// 32 个输出）。BK=64（一个 quarter 的 4 个 16-权重子块，两两共享 32-权重组的
/// ls*d），循环顶部直接加载并解包进 smem（仅保留超块级 xd 跨 quarter），释放
/// 计算相 12 个活 prefetch 寄存器抬高 SM 占用率。自包含 rg16 布局把 scale
/// （qh/ls/d）内联进权重 vec4 的第 4 个 u32，装填时预折叠成 f32；smem 9.0 KiB。
/// Split-K 沿 super-block 分段。
pub fn gemm_iq3s_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const IQ_ACT_VEC4: u32 = 19u;

    // [v4][idx] 布局（stride 66）：每 quarter 4 vec4 x 64 行（token）。
    // w_sc_smem = 64 行 x 2 个预折叠 f32 scale（stride 66 消除 2-way bank conflict；
    // sub=0/1，两个 16-权重子块共享一个 32-权重组的 ls*d）；x_d_smem = 64 token 的 d_x。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_sc_smem: array<f32, 132>;
    var<workgroup> x_d_smem: array<f32, 64>;

    // 没有 early return：空分段（Split-K 尾段）也走到 store（写全 0 部分和给
    // reduce）。分支是 workgroup-uniform 的。
    @compute @workgroup_size(128, 1, 1)
    fn linear_iq3s_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let lt0 = lid % 8u;
        let lr0 = row_slot * 4u;
        let warp = lid / 32u;
        let lane = lid % 32u;

        // 协同装填映射：128 线程 = 4 warp，每 warp 装一个 rg16 的一个 quarter
        //（32 个连续 vec4 = 512 B，LDG.128 全合并）；lane = (row_in_wg, half)。
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let load_idx = lid >> 1u;
        let load_rg16 = group.y * 4u + warp;
        let padded_rg16s = (params.rows + 15u) / 16u;
        let w_ok = load_rg16 < padded_rg16s;
        let wg_tok = group.x * GEMM_BT;
        let load_tok = wg_tok + load_idx;
        let x_ok = load_tok < params.tokens;
        let w_row = warp * 16u + row_in_wg;
        let act_vec4_stride = params.act_stride / 4u;
        let x_tok_base = load_tok * act_vec4_stride;

        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);
        let q_start = sb_start * 4u;
        let q_end = sb_end * 4u;

        var acc0_lo = vec4<f32>(0.0);
        var acc1_lo = vec4<f32>(0.0);
        var acc2_lo = vec4<f32>(0.0);
        var acc3_lo = vec4<f32>(0.0);
        var acc0_hi = vec4<f32>(0.0);
        var acc1_hi = vec4<f32>(0.0);
        var acc2_hi = vec4<f32>(0.0);
        var acc3_hi = vec4<f32>(0.0);

        // xd 每个 super-block 一份：qq == 0u 时更新（q_start = sb_start * 4u 首轮必执行）。
        // 其余 p_raw / p_xlo / p_xhi 在循环顶部直接加载，避免计算相背着 12 个活 prefetch
        // 寄存器打掉 SM 占用率（大矩阵 / Split-K 下靠多驻留 WG 硬件掩盖 LDG 延迟）。
        var xd = 0.0;

        for (var qi = q_start; qi < q_end; qi++) {
            let ab = (qi >> 2u) * IQ_ACT_VEC4;
            let qq = qi & 3u;
            var raw = vec4<u32>(0u);
            if (w_ok) {
                raw = weight[(load_rg16 * total_q + qi) * 32u + lane];
            }
            var xlo = vec4<u32>(0u);
            var xhi = vec4<u32>(0u);
            if (x_ok) {
                xlo = input[x_tok_base + ab + 3u + qq * 4u + half];
                xhi = input[x_tok_base + ab + 5u + qq * 4u + half];
                if (half == 0u && qq == 0u) { xd = bitcast<f32>(input[x_tok_base + ab].x); }
            }
            // 解包：32-权重组 g = q*2 + half 拆成两个 16-权重子块
            //（v4 = 2*half / 2*half+1），meta 的 ls*d 预折叠成 f32。
            w_smem[(half * 2u) * 66u + w_row] =
                iq3s_unpack_vec4(raw.x, raw.w & 0xfu, raw.z & 0xffffu);
            w_smem[(half * 2u + 1u) * 66u + w_row] =
                iq3s_unpack_vec4(raw.y, (raw.w >> 4u) & 0xfu, raw.z >> 16u);
            w_sc_smem[half * 66u + w_row] =
                f32((raw.w >> 8u) & 0xffu) * unpack2x16float(raw.w).y;
            x_smem[half * 66u + load_idx] = xlo;
            x_smem[(2u + half) * 66u + load_idx] = xhi;
            if (half == 0u) { x_d_smem[load_idx] = xd; }
            workgroupBarrier();
"#,
    );
    push_iq3s_gemm_bk64_compute(&mut s);
    s.push_str(
        r#"                workgroupBarrier();
            }

        // stores
"#,
    );
    push_q8_gemm_bk32_stores(&mut s);
    s.push_str("    }\n");
    s
}

// IQ2_S decode：16 行/WG = 一个重排行组 rg16、一行 16 lane（每 lane 1 个 vec4）。
// 零膨胀 rg16 布局：一个 warp 的 32 lane 读完一个 (rg16, sb, q) 的 16 个 vec4
//（每行一个 [qs(2q), qs(2q+1), signs(2q), signs(2q+1)]，同行 2 lane 广播同一
// vec4，LDG.128 全合并）+ weight_scale 里自己的 d/qhsc，8 个 warp 每轮流式读
// 8 个连续 (rg16, sb, q)。
const IQ2S_DECODE: &str = r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const IQ_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 8u;
    var<workgroup> x_smem: array<vec4<u32>, 152>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_iq2s_dp4a(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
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
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    // 每行一个 vec4 = [qs(2q), qs(2q+1), signs(2q), signs(2q+1)]；
                    // half 选中 g = q*2 + half 的 qs/signs。
                    let wv = weight[(rg16 * total_q + global_q) * 16u + row_in_wg];
                    let qw = select(wv.x, wv.y, half != 0u);
                    let sw = select(wv.z, wv.w, half != 0u);
                    let sc_sb = (rg16 * total_sbs + sb) * 80u;
                    // IQ2_S 的 scale 是 d * (0.5 + nibble) * 0.25 = d * 0.125 * (1 + 2 * nibble)
                    let d_w = unpack2x16float(weight_scale[sc_sb + row_in_wg]).x * 0.125;
                    let qhsc = weight_scale[sc_sb + 16u + q * 16u + row_in_wg];
                    let qh_b = (qhsc >> (half * 8u)) & 0xffu;
                    let sc_b = (qhsc >> (16u + half * 8u)) & 0xffu;
                    let ls1 = f32(1u + 2u * (sc_b & 0xfu));
                    let ls2 = f32(1u + 2u * (sc_b >> 4u));
                    let w_lo = iq2s_unpack_vec4(qw & 0xffffu, qh_b & 0xfu, sw & 0xffffu);
                    let w_hi = iq2s_unpack_vec4(qw >> 16u, (qh_b >> 4u) & 0xfu, sw >> 16u);

                    let ab = local_sb * IQ_ACT_VEC4;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let g_sub = q * 2u + half;
                    let x_lo = x_smem[ab + 3u + g_sub * 2u];
                    let x_hi = x_smem[ab + 3u + g_sub * 2u + 1u];
                    acc += (f32(dot4(w_lo, x_lo)) * ls1 + f32(dot4(w_hi, x_hi)) * ls2)
                         * (d_w * d_x);
                }
            }
            workgroupBarrier();
        }

        // 16 路归约：每行的 16 个部分和（8 warp x 2 half）落在 partial 的连续
        // 16 个 slot，树形求和（stride 8/4/2/1）。
        partial[row_in_wg * 16u + warp * 2u + half] = acc;
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(partial[lid]);
        }
    }"#;

fn iq2_s_dp4a_shader(subgroups: bool) -> String {
    decode_reduction(format!("{Q8_COMMON}\n{IQ2S_DECODE}"), subgroups)
}

/// IQ2_S prefill GEMM：BM=64 × BT=64，WG=128（4 warp，每线程 4 行 x 8 token =
/// 32 个输出）。BK=64（一个 quarter 的 4 个 16-权重子块，每子块自己的 ls*d），
/// 循环顶部直接加载并解包进 smem（仅保留超块级 dw/xd 跨 quarter，省 3/4 scale
/// 读并释放 11 个活 prefetch 寄存器）。零膨胀 rg16 布局：每行的
/// [qs(2q), qs(2q+1), signs(2q), signs(2q+1)] vec4 被同行 2 lane 广播读取；
/// scale 预折叠成 f32；smem 9.5 KiB。计算相与 Q6_K 逐字节同构，直接复用
/// push_q6k_gemm_bk64_compute。Split-K 沿 super-block 分段。
pub fn gemm_iq2s_shader_source() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const GEMM_BM: u32 = 64u;
    const GEMM_BT: u32 = 64u;
    const IQ_ACT_VEC4: u32 = 19u;

    // [v4][idx] 布局（stride 66）：每 quarter 4 vec4 x 64 行（token）。
    // w_sc_smem = 64 行 x 4 个预折叠 f32 scale（stride 66 消除 2-way bank conflict；
    // 每 16-权重子块一个 ls*d）；x_d_smem = 64 token 的 d_x。
    var<workgroup> w_smem: array<vec4<u32>, 264>;
    var<workgroup> x_smem: array<vec4<u32>, 264>;
    var<workgroup> w_sc_smem: array<f32, 264>;
    var<workgroup> x_d_smem: array<f32, 64>;

    // 没有 early return：空分段（Split-K 尾段）也走到 store（写全 0 部分和给
    // reduce）。分支是 workgroup-uniform 的。
    @compute @workgroup_size(128, 1, 1)
    fn linear_iq2s_gemm(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let row_slot = lid / 8u;
        let lt0 = lid % 8u;
        let lr0 = row_slot * 4u;
        let warp = lid / 32u;
        let lane = lid % 32u;

        // 协同装填映射：128 线程 = 4 warp，每 warp 装一个 rg16 的一个 quarter
        //（16 个连续 vec4 = 256 B，同行 2 lane 广播同一 vec4）；lane = (row_in_wg, half)。
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let load_idx = lid >> 1u;
        let load_rg16 = group.y * 4u + warp;
        let padded_rg16s = (params.rows + 15u) / 16u;
        let w_ok = load_rg16 < padded_rg16s;
        let wg_tok = group.x * GEMM_BT;
        let load_tok = wg_tok + load_idx;
        let x_ok = load_tok < params.tokens;
        let w_row = warp * 16u + row_in_wg;
        let act_vec4_stride = params.act_stride / 4u;
        let x_tok_base = load_tok * act_vec4_stride;

        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let split_k = max(params.split_k, 1u);
        let split_id = group.z;
        let sbs_per_split = (total_sbs + split_k - 1u) / split_k;
        let sb_start = split_id * sbs_per_split;
        let sb_end = min(sb_start + sbs_per_split, total_sbs);
        let q_start = sb_start * 4u;
        let q_end = sb_end * 4u;

        var acc0_lo = vec4<f32>(0.0);
        var acc1_lo = vec4<f32>(0.0);
        var acc2_lo = vec4<f32>(0.0);
        var acc3_lo = vec4<f32>(0.0);
        var acc0_hi = vec4<f32>(0.0);
        var acc1_hi = vec4<f32>(0.0);
        var acc2_hi = vec4<f32>(0.0);
        var acc3_hi = vec4<f32>(0.0);

        // dw 与 xd 每个 super-block 一份：qq == 0u 时更新（q_start = sb_start * 4u 首轮必执行）。
        // 其余权重与激活在循环顶部直接加载，释放计算相期间的 11 个活 prefetch 寄存器以抬高占用率。
        var dw = 0.0;
        var xd = 0.0;

        for (var qi = q_start; qi < q_end; qi++) {
            let ab = (qi >> 2u) * IQ_ACT_VEC4;
            let qq = qi & 3u;
            let sc_sb = (load_rg16 * total_sbs + (qi >> 2u)) * 80u;
            var qw = 0u;
            var sw = 0u;
            var qhsc = 0u;
            if (w_ok) {
                let wv = weight[(load_rg16 * total_q + qi) * 16u + row_in_wg];
                qw = select(wv.x, wv.y, half != 0u);
                sw = select(wv.z, wv.w, half != 0u);
                if (qq == 0u) { dw = unpack2x16float(weight_scale[sc_sb + row_in_wg]).x * 0.125; }
                qhsc = weight_scale[sc_sb + 16u + qq * 16u + row_in_wg];
            }
            var xlo = vec4<u32>(0u);
            var xhi = vec4<u32>(0u);
            if (x_ok) {
                xlo = input[x_tok_base + ab + 3u + qq * 4u + half];
                xhi = input[x_tok_base + ab + 5u + qq * 4u + half];
                if (half == 0u && qq == 0u) { xd = bitcast<f32>(input[x_tok_base + ab].x); }
            }
            // 解包：每行 vec4 的 qs/signs 按半字拆两个 16-权重子块
            //（v4 = 2*half / 2*half+1），qhsc 的 (qh, scales) 预折叠成 f32 scale。
            let qh_b = (qhsc >> (half * 8u)) & 0xffu;
            let sc_b = (qhsc >> (16u + half * 8u)) & 0xffu;
            w_smem[(half * 2u) * 66u + w_row] =
                iq2s_unpack_vec4(qw & 0xffffu, qh_b & 0xfu, sw & 0xffffu);
            w_smem[(half * 2u + 1u) * 66u + w_row] =
                iq2s_unpack_vec4(qw >> 16u, (qh_b >> 4u) & 0xfu, sw >> 16u);
            w_sc_smem[(half * 2u) * 66u + w_row] = f32(1u + 2u * (sc_b & 0xfu)) * dw;
            w_sc_smem[(half * 2u + 1u) * 66u + w_row] = f32(1u + 2u * (sc_b >> 4u)) * dw;
            x_smem[half * 66u + load_idx] = xlo;
            x_smem[(2u + half) * 66u + load_idx] = xhi;
            if (half == 0u) { x_d_smem[load_idx] = xd; }
            workgroupBarrier();
"#,
    );
    push_q6k_gemm_bk64_compute(&mut s);
    s.push_str(
        r#"                workgroupBarrier();
            }

        // stores
"#,
    );
    push_q8_gemm_bk32_stores(&mut s);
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

/// rg16 MMVQ 的行内归约与写回（5 种 dp4a 格式共用）：每行 16 个 lane 各持有
/// 8 个 token 的部分和（标量寄存器 a0..a7），分两个 pass、每次 4 个 token 打包
/// 成 vec4<f32> 做 16 路归约。写入必须落在行的 16-slot 块上（row_in_wg*16 +
/// warp*2 + half），归约按 r_red = lid/16 取行、t_red = lid%16 取部分和，最后由
/// t_red==0 的 lane 把各 token 的和写到 output[row_offset + tok * out_stride +
/// row]。pass 2 由 workgroup-uniform 的 tok_count 门控（barrier 安全）。
///
/// `subgroups = true` 时两次归约都换成 subgroup XOR shuffle（掩码 8/4/2/1 <
/// 16，对 sg_size = 16/32/64 都正确）：每 lane 只读自己的 partial_v4 slot，
/// 4 次 shuffle 替掉每 pass 4 轮树形屏障；pass 2 的第一个屏障保证 pass 1 的
/// 读全部结束后才散射覆写。
fn push_rg16_mmvq_reduce_and_store(s: &mut String, subgroups: bool) {
    if subgroups {
        s.push_str(
            r#"        // 两次 16 路归约（subgroup XOR shuffle）：先 token 0..3，再 token 4..7。
        partial_v4[row_in_wg * 16u + warp * 2u + half] = vec4<f32>(a0, a1, a2, a3);
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        var v = partial_v4[lid];
        v += subgroupShuffleXor(v, 8u);
        v += subgroupShuffleXor(v, 4u);
        v += subgroupShuffleXor(v, 2u);
        v += subgroupShuffleXor(v, 1u);
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            let dst = base_tok * params.out_stride + params.row_offset + out_row;
            output[dst] = bitcast<u32>(v.x);
            if (tok_count > 1u) { output[dst + params.out_stride] = bitcast<u32>(v.y); }
            if (tok_count > 2u) { output[dst + params.out_stride * 2u] = bitcast<u32>(v.z); }
            if (tok_count > 3u) { output[dst + params.out_stride * 3u] = bitcast<u32>(v.w); }
        }
        // pass 2：token 4..8。tok_count 是 workgroup-uniform，这里的 barrier 安全。
        if (tok_count > 4u) {
            // 先等 pass 1 对 partial_v4[lid] 的读结束，再散射覆写。
            workgroupBarrier();
            partial_v4[row_in_wg * 16u + warp * 2u + half] = vec4<f32>(a4, a5, a6, a7);
            workgroupBarrier();
            var v2 = partial_v4[lid];
            v2 += subgroupShuffleXor(v2, 8u);
            v2 += subgroupShuffleXor(v2, 4u);
            v2 += subgroupShuffleXor(v2, 2u);
            v2 += subgroupShuffleXor(v2, 1u);
            if (t_red == 0u && out_row < params.rows) {
                let dst = (base_tok + 4u) * params.out_stride + params.row_offset + out_row;
                output[dst] = bitcast<u32>(v2.x);
                if (tok_count > 5u) { output[dst + params.out_stride] = bitcast<u32>(v2.y); }
                if (tok_count > 6u) { output[dst + params.out_stride * 2u] = bitcast<u32>(v2.z); }
                if (tok_count > 7u) { output[dst + params.out_stride * 3u] = bitcast<u32>(v2.w); }
            }
        }
"#,
        );
        return;
    }
    s.push_str(
        r#"        // 两次 16 路归约（stride 8/4/2/1）：先 token 0..3，再 token 4..7。
        partial_v4[row_in_wg * 16u + warp * 2u + half] = vec4<f32>(a0, a1, a2, a3);
        workgroupBarrier();
        let r_red = lid / 16u;
        let t_red = lid % 16u;
        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial_v4[lid] += partial_v4[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            let dst = base_tok * params.out_stride + params.row_offset + out_row;
            output[dst] = bitcast<u32>(partial_v4[lid].x);
            if (tok_count > 1u) { output[dst + params.out_stride] = bitcast<u32>(partial_v4[lid].y); }
            if (tok_count > 2u) { output[dst + params.out_stride * 2u] = bitcast<u32>(partial_v4[lid].z); }
            if (tok_count > 3u) { output[dst + params.out_stride * 3u] = bitcast<u32>(partial_v4[lid].w); }
        }
        // pass 2：token 4..8。tok_count 是 workgroup-uniform，这里的 barrier 安全。
        if (tok_count > 4u) {
            workgroupBarrier();
            partial_v4[row_in_wg * 16u + warp * 2u + half] = vec4<f32>(a4, a5, a6, a7);
            workgroupBarrier();
            for (var stride = 8u; stride > 0u; stride >>= 1u) {
                if (t_red < stride) { partial_v4[lid] += partial_v4[lid + stride]; }
                workgroupBarrier();
            }
            if (t_red == 0u && out_row < params.rows) {
                let dst = (base_tok + 4u) * params.out_stride + params.row_offset + out_row;
                output[dst] = bitcast<u32>(partial_v4[lid].x);
                if (tok_count > 5u) { output[dst + params.out_stride] = bitcast<u32>(partial_v4[lid].y); }
                if (tok_count > 6u) { output[dst + params.out_stride * 2u] = bitcast<u32>(partial_v4[lid].z); }
                if (tok_count > 7u) { output[dst + params.out_stride * 3u] = bitcast<u32>(partial_v4[lid].w); }
            }
        }
"#,
    );
}

/// Q8_0 MMVQ：16 行（一个 rg16）x 最多 8 token，8 个 warp 每轮流式读 8 个连续
/// (rg16, blk)（每轮 4 KB 连续，LDG.128 全合并），每 lane 用 1 个 dot4 摊 block
/// 的一半（16 权重），行内 16 路归约（stride 8/4/2/1）。
/// 仅测试使用：非测试构建直接编译掉，避免 dead_code 告警。
#[cfg(test)]
pub fn mmvq_q8_shader_source() -> String {
    mmvq_q8_shader_source_for(false)
}

pub fn mmvq_q8_shader_source_for(subgroups: bool) -> String {
    let mut s = String::with_capacity(10240);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const MMVQ_BT: u32 = 8u;
    const TILE_BLOCKS: u32 = 16u;
    var<workgroup> x_smem: array<vec4<u32>, 384>;
    var<workgroup> partial_v4: array<vec4<f32>, 256>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q8_mmvq(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        // tok_count 是 workgroup-uniform：early return 与后续所有 barrier 都在
        // 统一控制流里。
        let base_tok = params.tok_offset + group.y * MMVQ_BT;
        if (base_tok >= params.tokens) { return; }
        let tok_count = min(MMVQ_BT, params.tokens - base_tok);
        let total_blocks = params.cols / 32u;
        let act_vec4_stride = params.act_stride / 4u;

        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var a4 = 0.0;
        var a5 = 0.0;
        var a6 = 0.0;
        var a7 = 0.0;
        for (var tile_start = 0u; tile_start < total_blocks; tile_start += TILE_BLOCKS) {
            let tile_blocks = min(TILE_BLOCKS, total_blocks - tile_start);
            let tile_vec4 = tile_blocks * ACT_VEC4_PER_BLOCK;
            let total_x = tok_count * tile_vec4;
            for (var idx = lid; idx < total_x; idx += 256u) {
                let lt = idx / tile_vec4;
                let off = idx % tile_vec4;
                x_smem[lt * tile_vec4 + off] = input[(base_tok + lt) * act_vec4_stride + tile_start * ACT_VEC4_PER_BLOCK + off];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_blk = warp; local_blk < tile_blocks; local_blk += 8u) {
                    let global_blk = tile_start + local_blk;
                    let w = weight[(rg16 * total_blocks + global_blk) * 32u + lane];
                    let sc = unpack2x16float(weight_scale[(rg16 * total_blocks + global_blk) * 8u + (row_in_wg >> 1u)]);
                    let d_w = select(sc.x, sc.y, (row_in_wg & 1u) == 1u);
"#,
    );
    push_mmvq_token_accum(&mut s, |s, t| {
        writeln!(
            s,
            "                    let xb = {t}u * tile_vec4 + local_blk * ACT_VEC4_PER_BLOCK;
                    a{t} += f32(dot4(w, x_smem[xb + 1u + half])) * (d_w * bitcast<f32>(x_smem[xb].x));"
        )
        .unwrap();
    });
    s.push_str(
        r#"                }
            }
            workgroupBarrier();
        }

"#,
    );
    push_rg16_mmvq_reduce_and_store(&mut s, subgroups);
    s.push_str("    }\n");
    s
}

/// Q4_K MMVQ：16 行（一个 rg16）x 最多 8 token，8 个 warp 每轮流式读 8 个连续
/// (rg16, sb, q) quarter（每轮 4 KB 连续，LDG.128 全合并），scale/min 权重每
/// tile 只解包一遍，行内 16 路归约（stride 8/4/2/1）。
/// 仅测试使用：非测试构建直接编译掉，避免 dead_code 告警。
#[cfg(test)]
pub fn mmvq_q4k_shader_source() -> String {
    mmvq_q4k_shader_source_for(false)
}

pub fn mmvq_q4k_shader_source_for(subgroups: bool) -> String {
    let mut s = String::with_capacity(10240);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const MMVQ_BT: u32 = 8u;
    const Q4K_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 4u;
    var<workgroup> x_smem: array<vec4<u32>, 608>;
    var<workgroup> partial_v4: array<vec4<f32>, 256>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q4k_mmvq(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        // tok_count 是 workgroup-uniform：early return 与后续所有 barrier 都在
        // 统一控制流里。
        let base_tok = params.tok_offset + group.y * MMVQ_BT;
        if (base_tok >= params.tokens) { return; }
        let tok_count = min(MMVQ_BT, params.tokens - base_tok);
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let act_vec4_stride = params.act_stride / 4u;
        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let shift4 = vec4<u32>(4u);

        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var a4 = 0.0;
        var a5 = 0.0;
        var a6 = 0.0;
        var a7 = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * Q4K_ACT_VEC4;
            let total_x = tok_count * tile_vec4;
            for (var idx = lid; idx < total_x; idx += 256u) {
                let lt = idx / tile_vec4;
                let off = idx % tile_vec4;
                x_smem[lt * tile_vec4 + off] = input[(base_tok + lt) * act_vec4_stride + tile_start * Q4K_ACT_VEC4 + off];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    let raw = weight[(rg16 * total_q + global_q) * 32u + lane];
                    let w_lo = raw & mask_lo;
                    let w_hi = (raw >> shift4) & mask_lo;
                    let sc_sb = (rg16 * total_sbs + sb) * 80u;
                    let dm = unpack2x16float(weight_scale[sc_sb + row_in_wg]);
                    let sm = weight_scale[sc_sb + 16u + q * 16u + row_in_wg];
                    let sc0 = f32(sm & 0xffu);
                    let sc1 = f32((sm >> 8u) & 0xffu);
                    let m0 = f32((sm >> 16u) & 0xffu);
                    let m1 = f32(sm >> 24u);
                    let odd_q = (q & 1u) != 0u;
                    let ab0 = local_sb * Q4K_ACT_VEC4;
"#,
    );
    push_mmvq_token_accum(&mut s, |s, t| {
        writeln!(
            s,
            r#"                    let ab = {t}u * tile_vec4 + ab0;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + q * 4u + half];
                    let x_hi = x_smem[ab + 5u + q * 4u + half];
                    a{t} += (f32(dot4(w_lo, x_lo)) * sc0 + f32(dot4(w_hi, x_hi)) * sc1) * (dm.x * d_x);
                    if (half == 0u) {{
                        let bv = x_smem[ab + 1u + (q >> 1u)];
                        let b0 = bitcast<i32>(select(bv.x, bv.z, odd_q));
                        let b1 = bitcast<i32>(select(bv.y, bv.w, odd_q));
                        a{t} -= (f32(b0) * m0 + f32(b1) * m1) * (dm.y * d_x);
                    }}"#
        )
        .unwrap();
    });
    s.push_str(
        r#"                }
            }
            workgroupBarrier();
        }

"#,
    );
    push_rg16_mmvq_reduce_and_store(&mut s, subgroups);
    s.push_str("    }\n");
    s
}

/// Q6_K MMVQ：16 行（一个 rg16）x 最多 8 token，8 个 warp 每轮流式读 8 个连续
/// (rg16, sb, q) quarter（每轮 6 KB 连续，LDG.128 全合并），压缩 6-bit 用
/// q6_signed 就地转有符号（无 bsum 校正项），权重每 tile 只解包一遍，
/// 行内 16 路归约（stride 8/4/2/1）。
/// 仅测试使用：非测试构建直接编译掉，避免 dead_code 告警。
#[cfg(test)]
pub fn mmvq_q6k_shader_source() -> String {
    mmvq_q6k_shader_source_for(false)
}

pub fn mmvq_q6k_shader_source_for(subgroups: bool) -> String {
    let mut s = String::with_capacity(10240);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const MMVQ_BT: u32 = 8u;
    const Q6K_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 4u;
    var<workgroup> x_smem: array<vec4<u32>, 608>;
    var<workgroup> partial_v4: array<vec4<f32>, 256>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_q6k_mmvq(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        let base_tok = params.tok_offset + group.y * MMVQ_BT;
        if (base_tok >= params.tokens) { return; }
        let tok_count = min(MMVQ_BT, params.tokens - base_tok);
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let act_vec4_stride = params.act_stride / 4u;
        let mask_lo = vec4<u32>(0x0f0f0f0fu);
        let mask_2b = vec4<u32>(0x03030303u);
        let shift4 = vec4<u32>(4u);
        let qh_sh_lo = vec4<u32>(half * 2u);
        let qh_sh_hi = vec4<u32>(4u + half * 2u);

        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var a4 = 0.0;
        var a5 = 0.0;
        var a6 = 0.0;
        var a7 = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * Q6K_ACT_VEC4;
            let total_x = tok_count * tile_vec4;
            for (var idx = lid; idx < total_x; idx += 256u) {
                let lt = idx / tile_vec4;
                let off = idx % tile_vec4;
                x_smem[lt * tile_vec4 + off] = input[(base_tok + lt) * act_vec4_stride + tile_start * Q6K_ACT_VEC4 + off];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    let w_base = (rg16 * total_q + global_q) * 48u;
                    let ql = weight[w_base + lane];
                    let qh = weight[w_base + 32u + row_in_wg];
                    let w_lo = q6_signed((ql & mask_lo) | (((qh >> qh_sh_lo) & mask_2b) << shift4));
                    let w_hi = q6_signed(((ql >> shift4) & mask_lo) | (((qh >> qh_sh_hi) & mask_2b) << shift4));
                    let sc_sb = (rg16 * total_sbs + sb) * 80u;
                    let d_w = unpack2x16float(weight_scale[sc_sb + row_in_wg]).x;
                    let si = bitcast<i32>(weight_scale[sc_sb + 16u + q * 16u + row_in_wg]);
                    let s_lo = f32(extractBits(si, half * 8u, 8u));
                    let s_hi = f32(extractBits(si, (2u + half) * 8u, 8u));
                    let ab0 = local_sb * Q6K_ACT_VEC4;
"#,
    );
    push_mmvq_token_accum(&mut s, |s, t| {
        writeln!(
            s,
            r#"                    let ab = {t}u * tile_vec4 + ab0;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + q * 4u + half];
                    let x_hi = x_smem[ab + 5u + q * 4u + half];
                    a{t} += (f32(dot4(w_lo, x_lo)) * s_lo + f32(dot4(w_hi, x_hi)) * s_hi) * (d_w * d_x);"#
        )
        .unwrap();
    });
    s.push_str(
        r#"                }
            }
            workgroupBarrier();
        }

"#,
    );
    push_rg16_mmvq_reduce_and_store(&mut s, subgroups);
    s.push_str("    }\n");
    s
}

/// IQ3_S MMVQ：16 行（一个 rg16）x 最多 8 token，8 个 warp 每轮流式读 8 个连续
/// (rg16, sb, q) 的自包含 vec4（每轮 4 KB 连续，LDG.128 全合并，scale 零额外
/// 全局读），权重每 tile 只解包一遍，行内 16 路归约（stride 8/4/2/1）。
/// 仅测试使用：非测试构建直接编译掉，避免 dead_code 告警。
#[cfg(test)]
pub fn mmvq_iq3s_shader_source() -> String {
    mmvq_iq3s_shader_source_for(false)
}

pub fn mmvq_iq3s_shader_source_for(subgroups: bool) -> String {
    let mut s = String::with_capacity(10240);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const MMVQ_BT: u32 = 8u;
    const IQ_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 4u;
    var<workgroup> x_smem: array<vec4<u32>, 608>;
    var<workgroup> partial_v4: array<vec4<f32>, 256>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_iq3s_mmvq(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        // tok_count 是 workgroup-uniform：early return 与后续所有 barrier 都在
        // 统一控制流里。
        let base_tok = params.tok_offset + group.y * MMVQ_BT;
        if (base_tok >= params.tokens) { return; }
        let tok_count = min(MMVQ_BT, params.tokens - base_tok);
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let act_vec4_stride = params.act_stride / 4u;

        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var a4 = 0.0;
        var a5 = 0.0;
        var a6 = 0.0;
        var a7 = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * IQ_ACT_VEC4;
            let total_x = tok_count * tile_vec4;
            for (var idx = lid; idx < total_x; idx += 256u) {
                let lt = idx / tile_vec4;
                let off = idx % tile_vec4;
                x_smem[lt * tile_vec4 + off] = input[(base_tok + lt) * act_vec4_stride + tile_start * IQ_ACT_VEC4 + off];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    // lane = (row_in_wg, half)：raw = [q_lo, q_hi, signs, meta]，覆盖
                    // g = q*2 + half 的 32 个权重；scale 每 (rg16, sb, q) 只解包一遍。
                    let raw = weight[(rg16 * total_q + global_q) * 32u + lane];
                    let w_lo = iq3s_unpack_vec4(raw.x, raw.w & 0xfu, raw.z & 0xffffu);
                    let w_hi = iq3s_unpack_vec4(raw.y, (raw.w >> 4u) & 0xfu, raw.z >> 16u);
                    let ls_dw = f32((raw.w >> 8u) & 0xffu) * unpack2x16float(raw.w).y;
                    let g_sub = q * 2u + half;
                    let ab0 = local_sb * IQ_ACT_VEC4;
"#,
    );
    push_mmvq_token_accum(&mut s, |s, t| {
        writeln!(
            s,
            r#"                    let ab = {t}u * tile_vec4 + ab0;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + g_sub * 2u];
                    let x_hi = x_smem[ab + 3u + g_sub * 2u + 1u];
                    a{t} += f32(dot8(w_lo, w_hi, x_lo, x_hi)) * (ls_dw * d_x);"#
        )
        .unwrap();
    });
    s.push_str(
        r#"                }
            }
            workgroupBarrier();
        }
"#,
    );
    push_rg16_mmvq_reduce_and_store(&mut s, subgroups);
    s.push_str("    }\n");
    s
}

/// IQ2_S MMVQ：16 行（一个 rg16）x 最多 8 token，8 个 warp 每轮流式读 8 个连续
/// (rg16, sb, q) 的 16-vec4 行包（同行 2 lane 广播同一 vec4，LDG.128 全合并），
/// scale 每 tile 只解包一遍，行内 16 路归约（stride 8/4/2/1）。
/// 仅测试使用：非测试构建直接编译掉，避免 dead_code 告警。
#[cfg(test)]
pub fn mmvq_iq2s_shader_source() -> String {
    mmvq_iq2s_shader_source_for(false)
}

pub fn mmvq_iq2s_shader_source_for(subgroups: bool) -> String {
    let mut s = String::with_capacity(10240);
    s.push_str(Q8_COMMON);
    s.push_str(
        r#"
    const ROWS_PER_WG: u32 = 16u;
    const LANES_PER_ROW: u32 = 16u;
    const MMVQ_BT: u32 = 8u;
    const IQ_ACT_VEC4: u32 = 19u;
    const TILE_SB: u32 = 4u;
    var<workgroup> x_smem: array<vec4<u32>, 608>;
    var<workgroup> partial_v4: array<vec4<f32>, 256>;

    @compute @workgroup_size(256, 1, 1)
    fn linear_iq2s_mmvq(
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
    ) {
        let warp = lid / 32u;
        let lane = lid % 32u;
        let row_in_wg = lane >> 1u;
        let half = lane & 1u;
        let rg16 = group.x;
        let row = rg16 * ROWS_PER_WG + row_in_wg;
        let valid = row < params.rows;
        // tok_count 是 workgroup-uniform：early return 与后续所有 barrier 都在
        // 统一控制流里。
        let base_tok = params.tok_offset + group.y * MMVQ_BT;
        if (base_tok >= params.tokens) { return; }
        let tok_count = min(MMVQ_BT, params.tokens - base_tok);
        let total_sbs = params.cols / 256u;
        let total_q = total_sbs * 4u;
        let act_vec4_stride = params.act_stride / 4u;

        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var a4 = 0.0;
        var a5 = 0.0;
        var a6 = 0.0;
        var a7 = 0.0;
        for (var tile_start = 0u; tile_start < total_sbs; tile_start += TILE_SB) {
            let tile_sbs = min(TILE_SB, total_sbs - tile_start);
            let tile_vec4 = tile_sbs * IQ_ACT_VEC4;
            let total_x = tok_count * tile_vec4;
            for (var idx = lid; idx < total_x; idx += 256u) {
                let lt = idx / tile_vec4;
                let off = idx % tile_vec4;
                x_smem[lt * tile_vec4 + off] = input[(base_tok + lt) * act_vec4_stride + tile_start * IQ_ACT_VEC4 + off];
            }
            workgroupBarrier();
            if (valid) {
                for (var local_q = warp; local_q < tile_sbs * 4u; local_q += 8u) {
                    let local_sb = local_q >> 2u;
                    let q = local_q & 3u;
                    let sb = tile_start + local_sb;
                    let global_q = sb * 4u + q;
                    // 每行一个 vec4 = [qs(2q), qs(2q+1), signs(2q), signs(2q+1)]；
                    // half 选中 g = q*2 + half 的 qs/signs，scale 每 (rg16, sb, q)
                    // 只解包一遍。
                    let wv = weight[(rg16 * total_q + global_q) * 16u + row_in_wg];
                    let qw = select(wv.x, wv.y, half != 0u);
                    let sw = select(wv.z, wv.w, half != 0u);
                    let sc_sb = (rg16 * total_sbs + sb) * 80u;
                    // IQ2_S 的 scale 是 d * (0.5 + nibble) * 0.25 = d * 0.125 * (1 + 2 * nibble)
                    let d_w = unpack2x16float(weight_scale[sc_sb + row_in_wg]).x * 0.125;
                    let qhsc = weight_scale[sc_sb + 16u + q * 16u + row_in_wg];
                    let qh_b = (qhsc >> (half * 8u)) & 0xffu;
                    let sc_b = (qhsc >> (16u + half * 8u)) & 0xffu;
                    let ls1 = f32(1u + 2u * (sc_b & 0xfu));
                    let ls2 = f32(1u + 2u * (sc_b >> 4u));
                    let w_lo = iq2s_unpack_vec4(qw & 0xffffu, qh_b & 0xfu, sw & 0xffffu);
                    let w_hi = iq2s_unpack_vec4(qw >> 16u, (qh_b >> 4u) & 0xfu, sw >> 16u);
                    let g_sub = q * 2u + half;
                    let ab0 = local_sb * IQ_ACT_VEC4;
"#,
    );
    push_mmvq_token_accum(&mut s, |s, t| {
        writeln!(
            s,
            r#"                    let ab = {t}u * tile_vec4 + ab0;
                    let d_x = bitcast<f32>(x_smem[ab].x);
                    let x_lo = x_smem[ab + 3u + g_sub * 2u];
                    let x_hi = x_smem[ab + 3u + g_sub * 2u + 1u];
                    a{t} += (f32(dot4(w_lo, x_lo)) * ls1 + f32(dot4(w_hi, x_hi)) * ls2) * (d_w * d_x);"#
        )
        .unwrap();
    });
    s.push_str(
        r#"                }
            }
            workgroupBarrier();
        }
"#,
    );
    push_rg16_mmvq_reduce_and_store(&mut s, subgroups);
    s.push_str("    }\n");
    s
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

fn q8_0_dp4a_shader(subgroups: bool) -> String {
    decode_reduction(format!("{Q8_COMMON}\n{Q8_DECODE}"), subgroups)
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

/// 仅测试使用（tests.rs 的 naga 校验 / tiles 探针）：非测试构建直接编译掉，
/// 避免 dead_code 告警。生产路径走 shader_source_for。
#[cfg(test)]
pub fn shader_source(quant: QuantType) -> String {
    shader_source_for(quant, false)
}

/// decode kernel 末尾的 16 路归约（5 种 dp4a 格式共用）：树形求和版本。行内
/// 16 个部分和落在 partial 的连续 16-slot 块上，8 轮屏障（写后 1 + stride
/// 8/4/2/1 的 4 轮 × 2）。替换时必须整段匹配（含 out_row/store）。
const DECODE_REDUCE_SMEM: &str = r"        for (var stride = 8u; stride > 0u; stride >>= 1u) {
            if (t_red < stride) { partial[lid] += partial[lid + stride]; }
            workgroupBarrier();
        }
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(partial[lid]);
        }";

/// subgroup 版 16 路归约：每个 lane 只读自己的 partial slot，XOR shuffle
///（掩码 8/4/2/1 < 16，不跨 16-slot 行块，对 sg_size = 16/32/64 都正确）后
/// 每行全部 lane 持有同一总和，t_red == 0 写回。4 次 shuffle 换掉 4 轮树形
/// 屏障；前面的 partial 写后屏障保留在调用点文本里。
const DECODE_REDUCE_SUBGROUP: &str = r"        var sum = partial[lid];
        sum += subgroupShuffleXor(sum, 8u);
        sum += subgroupShuffleXor(sum, 4u);
        sum += subgroupShuffleXor(sum, 2u);
        sum += subgroupShuffleXor(sum, 1u);
        let out_row = group.x * ROWS_PER_WG + r_red;
        if (t_red == 0u && out_row < params.rows) {
            output[group.y * params.out_stride + params.row_offset + out_row] = bitcast<u32>(sum);
        }";

/// decode shader 生成入口：`subgroups = true` 时把树形归约尾换成 subgroup
/// XOR shuffle 版。注意：不写 `enable subgroups;` —— naga 30 的 WGSL 前端
/// 会直接报 "not yet implemented" 解析错误，而 subgroup builtins / 内建函数
/// 实际由 naga Capabilities::SUBGROUP 门控，wgpu 从设备的 Features::SUBGROUP
/// 推导该 capability（见 device.rs 的 required_features）。
fn decode_reduction(body: String, subgroups: bool) -> String {
    // `HY_TILE_BLOCKS=n` shrinks the per-tile activation staging (n <= 64, the
    // x_smem capacity). The block order, lane map and reduction are untouched,
    // so this only trades barrier count against workgroup residency.
    let body = match std::env::var("HY_TILE_BLOCKS").ok().and_then(|v| v.parse::<u32>().ok()) {
        Some(n) if (8..=64).contains(&n) => body.replace(
            "const TILE_BLOCKS: u32 = 64u;",
            &format!("const TILE_BLOCKS: u32 = {n}u;"),
        ),
        _ => body,
    };
    if !subgroups {
        return body;
    }
    let replaced = body.replace(DECODE_REDUCE_SMEM, DECODE_REDUCE_SUBGROUP);
    assert!(
        replaced != body,
        "decode 16-way reduction tail not found for subgroup replacement"
    );
    replaced
}

pub fn shader_source_for(quant: QuantType, subgroups: bool) -> String {
    match quant {
        QuantType::Q8_0 => q8_0_dp4a_shader(subgroups),
        QuantType::Q4_K => q4_k_dp4a_shader(subgroups),
        QuantType::Q6_K => q6_k_dp4a_shader(subgroups),
        QuantType::IQ2_S => iq2_s_dp4a_shader(subgroups),
        QuantType::IQ3_S => iq3_s_dp4a_shader(subgroups),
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
