use std::borrow::Cow;
use std::cell::Cell;
use std::sync::Arc;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, Buffer, BufferDescriptor, BufferUsages,
    ComputePass, ComputePipeline,
};

use super::device::{storage_buffer, WgpuCore};
use super::tiles::{
    DECODE_ROWS_PER_WG, GEMM_K_ROWS, GEMM_K_TOKENS, GEMM_MIN_TOKENS, GEMM_ROWS, GEMM_TOKENS,
    MAX_SPLIT_K, MIN_PAIRS_PER_SPLIT, MMVQ_MAX_TOKENS, MMVQ_TOKENS, TARGET_SPLIT_K_WGS,
};
use crate::backend::wgpu_activation;
use crate::gguf::QuantType;
use crate::model::{HunyuanDense, QuantTensor};

/// 单个权重 buffer 的字节上限，取设备实际上限（不再写死 64 MiB）。
fn max_weight_chunk(core: &WgpuCore) -> usize {
    let limits = core.device.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size) as usize
}

/// 每个 buffer 最多容纳多少行：既受 buffer 字节上限，也受单维 dispatch 的
/// workgroup 上限约束（通用 kernel 每个 workgroup 一行）。
fn max_rows_per_chunk(core: &WgpuCore, quant: QuantType, row_bytes: usize) -> usize {
    let groups = core.device.limits().max_compute_workgroups_per_dimension as usize;
    let rows_per_group = if is_rg16(quant, core) {
        // 5 种 dp4a 格式的 16 行重排行组：decode / MMVQ 每 workgroup 处理一个 rg16。
        DECODE_ROWS_PER_WG as usize
    } else {
        1
    };
    let by_dispatch = groups.saturating_mul(rows_per_group.max(1)).max(1);
    let raw = (max_weight_chunk(core) / row_bytes.max(1))
        .max(1)
        .min(by_dispatch);
    // rg16 按 16 行组重排：块上限向下取整到 16 的倍数（并至少留出 16 行余量给
    // 尾块补零），避免把本可单块放下的奇数行张量（如 token_embd 120818）误拆成两块。
    if is_rg16(quant, core) && raw >= 32 {
        (raw - 16) & !15
    } else {
        raw
    }
}

/// 走 16 行重排行组（rg16）合并读布局的量化：Q8_0 始终是；Q4_K / Q6_K /
/// IQ2_S / IQ3_S 在 dp4a 探测通过时是（否则上传原始 GGUF 字节走 generic 标量
/// kernel）。
fn is_rg16(quant: QuantType, core: &WgpuCore) -> bool {
    quant == QuantType::Q8_0
        || (quant == QuantType::Q4_K && core.q4k_dp4a)
        || (quant == QuantType::Q6_K && core.q6k_dp4a)
        || (quant == QuantType::IQ2_S && core.iq2s_dp4a)
        || (quant == QuantType::IQ3_S && core.iq3s_dp4a)
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct LinearParams {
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
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct ReduceParams {
    total_vec4: u32,
    split_k: u32,
    split_plane_vec4: u32,
    rows_vec4: u32,
    out_stride_vec4: u32,
    row_offset_vec4: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ActivationParams {
    cols: u32,
    block_len: u32,
}

#[allow(dead_code)]
struct GpuChunk {
    row_start: usize,
    rows: usize,
    quant: QuantType,
    params: Buffer,
    params_data: LinearParams,
    /// MMVQ 尾块的独立 params buffer：queue.write_buffer 在整个 pass 提交前执行，
    /// 同一 pass 里先 GEMM（写 params）再 MMVQ（写同一 params）会让 GEMM 读到
    /// 尾块的 tok_offset——主块与尾块必须各用一份 uniform。
    tail_params: Buffer,
    /// 与 bind_group 相同的 bindings 1..5，仅 binding 0 指向 tail_params。
    tail_bind_group: BindGroup,
    /// 上次写进 params / tail_params 的值：write_buffer 是全 pass 提交前生效的
    /// 全量覆写，值不变时可以整段跳过（省 4 个 CPU 侧 staging 写）。
    last_params: Cell<LinearParams>,
    last_tail_params: Cell<LinearParams>,
    weight: Buffer,
    weight_scale: Buffer,
    bind_group: BindGroup,
    split_bind_group: Option<BindGroup>,
}

struct SplitKReduce {
    params: Buffer,
    last_params: Cell<Option<ReduceParams>>,
    bind_group: BindGroup,
}

/// 一组量化类型相同的张量（fused QKV 里混量化时会拆成多组）。
struct LinearGroup {
    core: Arc<WgpuCore>,
    quant: QuantType,
    chunks: Vec<GpuChunk>,
    split_reduce: Option<SplitKReduce>,
    activation_pipeline: ComputePipeline,
    activation_bind_group: BindGroup,
    activation_blocks: u32,
    /// activation 绑定的是调用方的共享 scratch（而非私有回退 buffer）：
    /// record_prequantized 的前置条件——前序融合算子把打包激活直接写进同一块
    /// scratch，linear 才能读到。
    uses_shared_act: bool,
}

pub(super) struct WgpuLinear {
    groups: Vec<LinearGroup>,
}

/// Q8_0 权重在加载期重排成 16 行一个行组（rg16）的合并读布局，每个
/// `(rg16, blk)` 的 32 个权重 vec4 与 8 个 scale u32 各自连续，kernel 按块
/// 流式读取时每 warp 一次命中 512 B 连续内存：
///
/// ```text
/// qs:    [rg16][blk][r_in_16][2 个 vec4<u32>]  = 每 (rg16, blk) 512 B
/// scale: [rg16][blk][8 个 u32]                 = 每 (rg16, blk) 32 B
///        （u32[r/2] 的低 16 位 = 偶数行 r 的 f16 d，高 16 位 = 奇数行 r+1）
/// ```
///
/// 不足 16 行的尾部行组补零（f16 0.0 / 全零 qs），kernel 的行越界守卫会丢弃。
fn repack_q8_0(data: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 32;
    let src_row_bytes = blocks * 34;
    let row_groups = rows.div_ceil(16);
    let qs_group_words = blocks * 128;
    let scale_group_words = blocks * 8;
    let mut qs = vec![0u32; row_groups * qs_group_words];
    let mut scales = vec![0u32; row_groups * scale_group_words];
    // 逐行组并行：每个 16 行组的输出只依赖自己的输入行，跨组零共享，
    // 结果与串行版逐位一致。
    qs.par_chunks_mut(qs_group_words)
        .zip(scales.par_chunks_mut(scale_group_words))
        .zip(data.par_chunks(src_row_bytes * 16))
        .for_each(|((qs_group, scale_group), src_group)| {
            let group_rows = src_group.len() / src_row_bytes;
            for r in 0..group_rows {
                let src_row = &src_group[r * src_row_bytes..(r + 1) * src_row_bytes];
                for blk in 0..blocks {
                    let block = &src_row[blk * 34..(blk + 1) * 34];
                    for word in 0..8 {
                        let at = block[2 + word * 4..2 + word * 4 + 4].try_into().unwrap();
                        qs_group[blk * 128 + r * 8 + word] = u32::from_le_bytes(at);
                    }
                    let d = u32::from(u16::from_le_bytes([block[0], block[1]]));
                    let slot = blk * 8 + r / 2;
                    if r % 2 == 0 {
                        scale_group[slot] = d;
                    } else {
                        scale_group[slot] |= d << 16;
                    }
                }
            }
        });
    (
        bytemuck::cast_slice(&qs).to_vec(),
        bytemuck::cast_slice(&scales).to_vec(),
    )
}

/// Q4_K 权重在加载期重排成 16 行行组（rg16）的合并读布局，零字节膨胀
/// （144 B -> 128 B / 行 / sb）：
///
/// ```text
/// qs:    [rg16][sb][q][32 个 vec4<u32>]  = 每 (rg16, sb, q) 512 B
///        （quarter q 的 32 字节 nibble 流原样搬运：低 nibble = 子块 2q、
///         高 nibble = 子块 2q+1，一个 warp 的 32 lane 恰好读完）
/// scale: [rg16][sb][16 个 u32 dm][4 x 16 个 u32] = 每 (rg16, sb) 320 B
///        （word 0 = d|dmin<<16 两个 f16；quarter q 的 word = 预解包 u8 的
///         (sc[2q], sc[2q+1], m[2q], m[2q+1])，GPU 端零 6-bit 位运算）
/// ```
///
/// 不足 16 行的尾部行组补零，kernel 的行越界守卫会丢弃。
pub(super) fn repack_q4_k(data: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let sbs = cols / 256;
    let src_row_bytes = sbs * 144;
    let row_groups = rows.div_ceil(16);
    let qs_group_words = sbs * 4 * 128;
    let scale_group_words = sbs * 80;
    let mut qs = vec![0u32; row_groups * qs_group_words];
    let mut scales = vec![0u32; row_groups * scale_group_words];
    // 逐行组并行：输出只依赖自己行组的输入行，结果与串行版逐位一致。
    qs.par_chunks_mut(qs_group_words)
        .zip(scales.par_chunks_mut(scale_group_words))
        .zip(data.par_chunks(src_row_bytes * 16))
        .for_each(|((qs_group, scale_group), src_group)| {
            let group_rows = src_group.len() / src_row_bytes;
            for r in 0..group_rows {
                let src_row = &src_group[r * src_row_bytes..(r + 1) * src_row_bytes];
                for sb in 0..sbs {
                    let block = &src_row[sb * 144..(sb + 1) * 144];
                    for q in 0..4usize {
                        let at = (sb * 4 + q) * 128 + r * 8;
                        for word in 0..8usize {
                            let from = 16 + q * 32 + word * 4;
                            qs_group[at + word] =
                                u32::from_le_bytes(block[from..from + 4].try_into().unwrap());
                        }
                    }
                    scale_group[sb * 80 + r] = u32::from_le_bytes(block[0..4].try_into().unwrap());
                    // 8 组 6-bit scale/min 预解包（与 CPU 参考 scale_min_q4
                    // 逐位一致；旧 GPU kernel 的 s0/s1/s2 位运算同为该公式）。
                    let mut sc = [0u8; 8];
                    let mut m = [0u8; 8];
                    for j in 0..4usize {
                        sc[j] = block[4 + j] & 0x3f;
                        m[j] = block[8 + j] & 0x3f;
                    }
                    for j in 4..8usize {
                        sc[j] = (block[8 + j] & 0x0f) | ((block[j] >> 6) << 4);
                        m[j] = (block[8 + j] >> 4) | ((block[4 + j] >> 6) << 4);
                    }
                    for q in 0..4usize {
                        scale_group[sb * 80 + 16 + q * 16 + r] = u32::from(sc[q * 2])
                            | (u32::from(sc[q * 2 + 1]) << 8)
                            | (u32::from(m[q * 2]) << 16)
                            | (u32::from(m[q * 2 + 1]) << 24);
                    }
                }
            }
        });
    (
        bytemuck::cast_slice(&qs).to_vec(),
        bytemuck::cast_slice(&scales).to_vec(),
    )
}

/// Q6_K 权重压缩成 6-bit 打包（210 B -> 192 B / 行 / sb，-8.6%；旧版展开成
/// 8-bit 是 256 B）的 rg16 合并读布局：
///
/// ```text
/// qs:    [rg16][sb][q][ql: 8 u32][qh: 4 u32] = 每 (rg16, sb, q) 768 B
///        （ql 32 字节 = 低 nibble 流 vals[base+k] / 高 nibble 流 vals[base+32+k]；
///         qh 16 字节 = 4 个 2-bit 高位打包 [base+k][base+16+k][base+32+k][base+48+k]）
/// scale: [rg16][sb][16 个 u32 d][4 x 16 个 u32] = 每 (rg16, sb) 320 B
///        （word 0 = d f16；quarter q 的 word = 4 个 i8 scale 原样打包）
/// ```
///
/// 加载期先按 GGUF 布局解出 256 个 6-bit 值，再按上面的紧凑打包重排；
/// GPU 端用 `q6_signed` 就地把 [0..63] 转成 [-32..31] 的 i8，省掉
/// bsum16 校正项。尾部行组补零。
pub(super) fn repack_q6_k(data: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let sbs = cols / 256;
    let src_row_bytes = sbs * 210;
    let row_groups = rows.div_ceil(16);
    let qs_group_words = sbs * 4 * 192;
    let scale_group_words = sbs * 80;
    let mut qs = vec![0u32; row_groups * qs_group_words];
    let mut scales = vec![0u32; row_groups * scale_group_words];
    qs.par_chunks_mut(qs_group_words)
        .zip(scales.par_chunks_mut(scale_group_words))
        .zip(data.par_chunks(src_row_bytes * 16))
        .for_each(|((qs_group, scale_group), src_group)| {
            let group_rows = src_group.len() / src_row_bytes;
            let mut vals = [0u8; 256];
            for r in 0..group_rows {
                let src_row = &src_group[r * src_row_bytes..(r + 1) * src_row_bytes];
                for sb in 0..sbs {
                    let block = &src_row[sb * 210..(sb + 1) * 210];
                    // GGUF Q6_K 展开（与 CPU 参考 dequantize_block 同一公式）。
                    for (lane, val) in vals.iter_mut().enumerate() {
                        let half = lane / 128;
                        let within = lane % 128;
                        let local = within % 32;
                        let quadrant = within / 32;
                        let ql_idx = half * 64
                            + if (quadrant & 1) != 0 {
                                local + 32
                            } else {
                                local
                            };
                        let qh_idx = 128 + half * 32 + local;
                        let ql = block[ql_idx];
                        let low = if quadrant >= 2 { ql >> 4 } else { ql & 0x0f };
                        let high = (block[qh_idx] >> (quadrant * 2)) & 0x03;
                        *val = low | (high << 4);
                    }
                    for q in 0..4usize {
                        let base = q * 64;
                        let ql_at = (sb * 4 + q) * 192 + r * 8;
                        for word in 0..8usize {
                            let mut packed = 0u32;
                            for b in 0..4usize {
                                let k = word * 4 + b;
                                let byte =
                                    (vals[base + k] & 0x0f) | ((vals[base + 32 + k] & 0x0f) << 4);
                                packed |= u32::from(byte) << (b * 8);
                            }
                            qs_group[ql_at + word] = packed;
                        }
                        let qh_at = (sb * 4 + q) * 192 + 128 + r * 4;
                        for word in 0..4usize {
                            let mut packed = 0u32;
                            for b in 0..4usize {
                                let k = word * 4 + b;
                                let byte = ((vals[base + k] >> 4) & 3)
                                    | (((vals[base + 16 + k] >> 4) & 3) << 2)
                                    | (((vals[base + 32 + k] >> 4) & 3) << 4)
                                    | (((vals[base + 48 + k] >> 4) & 3) << 6);
                                packed |= u32::from(byte) << (b * 8);
                            }
                            qs_group[qh_at + word] = packed;
                        }
                    }
                    let sc_sb = &mut scale_group[sb * 80..(sb + 1) * 80];
                    sc_sb[r] = u32::from(u16::from_le_bytes([block[208], block[209]]));
                    for q in 0..4usize {
                        let at = block[192 + q * 4..192 + q * 4 + 4].try_into().unwrap();
                        sc_sb[16 + q * 16 + r] = u32::from_le_bytes(at);
                    }
                }
            }
        });
    (
        bytemuck::cast_slice(&qs).to_vec(),
        bytemuck::cast_slice(&scales).to_vec(),
    )
}

/// IQ3_S 加载期重排成单 buffer 自包含的 rg16 合并读布局（110 B -> 128 B / 行 /
/// sb，scale 内联进权重 vec4 的第 4 个 u32，kernel 零 weight_scale 全局读，
/// 一个 warp 恰好读完一个 (rg16, sb, q) 的 512 B）：
///
/// ```text
/// qs:    [rg16][sb][q][lane = r*2 + half] = 每 (rg16, sb, q) 32 个 vec4<u32> = 512 B
///        （每个 vec4 = [q_lo, q_hi, signs, meta]，覆盖 g = q*2 + half 的 32 个
///         权重：meta 低字节 = qh、次字节 = ls (1 + 2*nibble)、高半 = d f16）
/// ```
///
/// 不足 16 行的尾部行组补零（meta = 0 -> d/ls 全 0，贡献为零），kernel 的行越界
/// 守卫会丢弃。scale buffer 为空 -> 绑 core.dummy_u32。
pub(super) fn repack_iq3_s(data: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let sbs = cols / 256;
    let src_row_bytes = sbs * 110;
    let row_groups = rows.div_ceil(16);
    let qs_group_words = sbs * 4 * 128;
    let mut qs = vec![0u32; row_groups * qs_group_words];
    // 逐行组并行：输出只依赖自己行组的输入行，结果与串行版逐位一致。
    qs.par_chunks_mut(qs_group_words)
        .zip(data.par_chunks(src_row_bytes * 16))
        .for_each(|(qs_group, src_group)| {
            let group_rows = src_group.len() / src_row_bytes;
            for r in 0..group_rows {
                let src_row = &src_group[r * src_row_bytes..(r + 1) * src_row_bytes];
                for sb in 0..sbs {
                    let block = &src_row[sb * 110..(sb + 1) * 110];
                    let d_f16 = u32::from(u16::from_le_bytes([block[0], block[1]]));
                    for q in 0..4usize {
                        for half in 0..2usize {
                            let g = q * 2 + half;
                            let q_lo = u32::from_le_bytes(
                                block[2 + g * 8..2 + g * 8 + 4].try_into().unwrap(),
                            );
                            let q_hi = u32::from_le_bytes(
                                block[2 + g * 8 + 4..2 + g * 8 + 8].try_into().unwrap(),
                            );
                            let signs = u32::from_le_bytes(
                                block[74 + g * 4..74 + g * 4 + 4].try_into().unwrap(),
                            );
                            let qh_b = u32::from(block[66 + g]);
                            let sc_nibble = (block[106 + (g >> 1)] >> ((g & 1) * 4)) & 0x0f;
                            let ls = 1u32 + 2u32 * u32::from(sc_nibble);
                            let meta = qh_b | (ls << 8) | (d_f16 << 16);
                            let at = (sb * 4 + q) * 128 + (r * 2 + half) * 4;
                            qs_group[at] = q_lo;
                            qs_group[at + 1] = q_hi;
                            qs_group[at + 2] = signs;
                            qs_group[at + 3] = meta;
                        }
                    }
                }
            }
        });
    (bytemuck::cast_slice(&qs).to_vec(), Vec::new())
}

/// IQ2_S 加载期重排成零膨胀的 rg16 合并读布局（82 B -> 84 B / 行 / sb，与旧版
/// 完全同尺寸）：
///
/// ```text
/// weight: [rg16][sb][q][r_in_16] = 每 (rg16, sb, q) 16 个 vec4<u32> = 256 B
///         （每行一个 vec4 = [qs(2q), qs(2q+1), signs(2q), signs(2q+1)]；
///          一个 warp 的 32 lane 读 16 个 vec4，同行 2 lane 广播同一 vec4）
/// scale:  [rg16][sb][16 个 u32 d][4 x 16 个 u32 qhsc] = 每 (rg16, sb) 320 B
///         （word r 低半 = d f16；quarter q 的 word = (qh[2q], qh[2q+1],
///          scales[2q], scales[2q+1]) 四字节打包，GPU 端零字节抽取）
/// ```
///
/// 不足 16 行的尾部行组补零，kernel 的行越界守卫会丢弃。
pub(super) fn repack_iq2_s(data: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let sbs = cols / 256;
    let src_row_bytes = sbs * 82;
    let row_groups = rows.div_ceil(16);
    let qs_group_words = sbs * 4 * 64;
    let scale_group_words = sbs * 80;
    let mut qs = vec![0u32; row_groups * qs_group_words];
    let mut scales = vec![0u32; row_groups * scale_group_words];
    // 逐行组并行：输出只依赖自己行组的输入行，结果与串行版逐位一致。
    qs.par_chunks_mut(qs_group_words)
        .zip(scales.par_chunks_mut(scale_group_words))
        .zip(data.par_chunks(src_row_bytes * 16))
        .for_each(|((qs_group, scale_group), src_group)| {
            let group_rows = src_group.len() / src_row_bytes;
            for r in 0..group_rows {
                let src_row = &src_group[r * src_row_bytes..(r + 1) * src_row_bytes];
                for sb in 0..sbs {
                    let block = &src_row[sb * 82..(sb + 1) * 82];
                    scale_group[sb * 80 + r] =
                        u32::from(u16::from_le_bytes([block[0], block[1]]));
                    for q in 0..4usize {
                        let g0 = q * 2;
                        let g1 = q * 2 + 1;
                        let at = (sb * 4 + q) * 64 + r * 4;
                        qs_group[at] = u32::from_le_bytes(
                            block[2 + g0 * 4..2 + g0 * 4 + 4].try_into().unwrap(),
                        );
                        qs_group[at + 1] = u32::from_le_bytes(
                            block[2 + g1 * 4..2 + g1 * 4 + 4].try_into().unwrap(),
                        );
                        qs_group[at + 2] = u32::from_le_bytes(
                            block[34 + g0 * 4..34 + g0 * 4 + 4].try_into().unwrap(),
                        );
                        qs_group[at + 3] = u32::from_le_bytes(
                            block[34 + g1 * 4..34 + g1 * 4 + 4].try_into().unwrap(),
                        );
                        scale_group[sb * 80 + 16 + q * 16 + r] = u32::from(block[66 + g0])
                            | (u32::from(block[66 + g1]) << 8)
                            | (u32::from(block[74 + g0]) << 16)
                            | (u32::from(block[74 + g1]) << 24);
                    }
                }
            }
        });
    (
        bytemuck::cast_slice(&qs).to_vec(),
        bytemuck::cast_slice(&scales).to_vec(),
    )
}

fn round_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

impl LinearGroup {
    #[allow(clippy::too_many_arguments)]
    fn new(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensors: &[&QuantTensor],
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
        out_stride: usize,
        base_row_offset: usize,
        allow_split_k: bool,
        shared_activation: Option<&Buffer>,
    ) -> Result<Self> {
        let first = tensors
            .first()
            .context("linear group requires at least one tensor")?;
        let cols = first.cols();
        let quant = first.quant();
        let row_bytes = first.info.byte_len / first.rows();
        let mut rows = 0usize;
        for tensor in tensors {
            rows += tensor.rows();
        }
        // 单 tensor group（最常见的 100+ MB FFN 权重）直接借用 GGUF 数据，
        // 免去先把整个张量复制进临时 Vec；只有混量化 / fused 多 tensor 才拼接。
        let data: Cow<'_, [u8]> = if tensors.len() == 1 {
            Cow::Borrowed(model.tensor_data(first))
        } else {
            let total_bytes: usize = tensors
                .iter()
                .map(|tensor| model.tensor_data(tensor).len())
                .sum();
            let mut owned = Vec::with_capacity(total_bytes);
            for tensor in tensors {
                owned.extend_from_slice(model.tensor_data(tensor));
            }
            Cow::Owned(owned)
        };

        let q4k_fast = quant == QuantType::Q4_K && core.q4k_dp4a;
        let q6k_fast = quant == QuantType::Q6_K && core.q6k_dp4a;
        let iq2s_fast = quant == QuantType::IQ2_S && core.iq2s_dp4a;
        let iq3s_fast = quant == QuantType::IQ3_S && core.iq3s_dp4a;
        let (gpu_row_bytes, scales_stride) = if quant == QuantType::Q8_0 {
            let blocks = cols / 32;
            (blocks * 32, blocks)
        } else if q4k_fast {
            let sbs = cols / 256;
            (sbs * 128, sbs * 80)
        } else if q6k_fast {
            let sbs = cols / 256;
            (sbs * 192, sbs * 80)
        } else if iq3s_fast {
            let sbs = cols / 256;
            // 自包含单 buffer：scale 内联进权重 vec4，weight_scale 绑 dummy_u32。
            (sbs * 128, 0)
        } else if iq2s_fast {
            let sbs = cols / 256;
            (sbs * 64, sbs * 80)
        } else {
            (row_bytes, 0)
        };

        let rows_per_chunk = max_rows_per_chunk(&core, quant, gpu_row_bytes).min(rows);
        let single_chunk = rows_per_chunk >= rows;
        let split_k_bytes = rows
            .saturating_mul(tokens)
            .saturating_mul(MAX_SPLIT_K as usize)
            .saturating_mul(4);
        let enable_split_k = allow_split_k
            && (quant == QuantType::Q8_0 || q4k_fast || q6k_fast || iq2s_fast || iq3s_fast)
            && single_chunk
            // 混量化 fused group（如 7B 的 q=Q6_K + k/v=Q8_0）也允许 Split-K：
            // GEMM 先把结果稠密写进 split_k_scratch（[split_id][tok][0..rows)），
            // reduce 再按真实的 row_offset/out_stride 写回 fused 输出，只要求
            // 三者都是 4 的倍数（reduce 以 vec4 为单位读写）。
            && base_row_offset.is_multiple_of(4)
            && out_stride.is_multiple_of(4)
            && rows.is_multiple_of(4)
            && split_k_bytes <= core.split_k_scratch.size() as usize;

        let activation_len = wgpu_activation::activation_words_for(
            quant,
            cols,
            q4k_fast || q6k_fast || iq2s_fast || iq3s_fast,
        );
        // 同一层内所有 linear group 在同一个 compute pass 里顺序执行，可以共用
        // 一块 activation scratch；调用方给的共享 buffer 够大就直接绑它（零新分配），
        // 否则（如测试）退回私有 buffer。
        let needed_bytes = activation_len * tokens * 4;
        let uses_shared_act = matches!(shared_activation, Some(buf) if buf.size() as usize >= needed_bytes);
        let activation = match shared_activation {
            Some(buf) if buf.size() as usize >= needed_bytes => buf.clone(),
            _ => storage_buffer(
                &core.device,
                "hy-mt3-activation",
                needed_bytes,
                BufferUsages::COPY_DST,
            ),
        };
        let activation_params_data = ActivationParams {
            cols: cols as u32,
            block_len: quant.block_len() as u32,
        };
        let activation_params = core.device.create_buffer(&BufferDescriptor {
            label: Some("hy-mt3-activation-params"),
            size: std::mem::size_of::<ActivationParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        core.queue.write_buffer(
            &activation_params,
            0,
            bytemuck::bytes_of(&activation_params_data),
        );
        let activation_bind_group = core.device.create_bind_group(&BindGroupDescriptor {
            label: Some("hy-mt3-activation-bind-group"),
            layout: &core.activation_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: activation_params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: activation.as_entire_binding(),
                },
            ],
        });
        let activation_pipeline = core
            .activation_pipelines
            .get(&quant)
            .expect("activation pipeline")
            .clone();
        let activation_blocks = (cols / quant.block_len()) as u32;
        let act_stride = activation_len as u32;

        let mut chunks = Vec::new();
        for row_start in (0..rows).step_by(rows_per_chunk) {
            let chunk_rows = rows_per_chunk.min(rows - row_start);
            let raw = &data[row_start * row_bytes..(row_start + chunk_rows) * row_bytes];
            let (mut bytes, scale_bytes) = if quant == QuantType::Q8_0 {
                repack_q8_0(raw, chunk_rows, cols)
            } else if q4k_fast {
                repack_q4_k(raw, chunk_rows, cols)
            } else if q6k_fast {
                repack_q6_k(raw, chunk_rows, cols)
            } else if iq3s_fast {
                repack_iq3_s(raw, chunk_rows, cols)
            } else if iq2s_fast {
                repack_iq2_s(raw, chunk_rows, cols)
            } else {
                (raw.to_vec(), Vec::new())
            };
            bytes.resize(round_up(bytes.len(), 16).max(16), 0);
            let weight = storage_buffer(
                &core.device,
                "hy-mt3-linear-weight",
                bytes.len(),
                BufferUsages::COPY_DST,
            );
            core.queue.write_buffer(&weight, 0, &bytes);
            let weight_scale = if scale_bytes.is_empty() {
                core.dummy_u32.clone()
            } else {
                let mut scales = scale_bytes;
                scales.resize(round_up(scales.len(), 16).max(16), 0);
                let buffer = storage_buffer(
                    &core.device,
                    "hy-mt3-linear-weight-scale",
                    scales.len(),
                    BufferUsages::COPY_DST,
                );
                core.queue.write_buffer(&buffer, 0, &scales);
                buffer
            };
            let params_data = LinearParams {
                cols: cols as u32,
                rows: chunk_rows as u32,
                row_offset: (base_row_offset + row_start) as u32,
                block_bytes: quant.block_bytes() as u32,
                act_stride,
                out_stride: out_stride as u32,
                tokens: tokens as u32,
                scales_stride: scales_stride as u32,
                split_k: 1,
                split_plane: 0,
                tok_offset: 0,
                pad1: 0,
            };
            let params = core.device.create_buffer(&BufferDescriptor {
                label: Some("hy-mt3-linear-params"),
                size: std::mem::size_of::<LinearParams>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            core.queue
                .write_buffer(&params, 0, bytemuck::bytes_of(&params_data));
            let tail_params = core.device.create_buffer(&BufferDescriptor {
                label: Some("hy-mt3-linear-tail-params"),
                size: std::mem::size_of::<LinearParams>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            core.queue
                .write_buffer(&tail_params, 0, bytemuck::bytes_of(&params_data));
            let tail_bind_group = core.device.create_bind_group(&BindGroupDescriptor {
                label: Some("hy-mt3-linear-tail-bind-group"),
                layout: &core.linear_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: tail_params.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: activation.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: weight.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: output.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: core.tables.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: weight_scale.as_entire_binding(),
                    },
                ],
            });
            let bind_group = core.device.create_bind_group(&BindGroupDescriptor {
                label: Some("hy-mt3-linear-bind-group"),
                layout: &core.linear_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: activation.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: weight.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: output.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: core.tables.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: weight_scale.as_entire_binding(),
                    },
                ],
            });
            let split_bind_group = if enable_split_k {
                Some(core.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("hy-mt3-linear-splitk-bind-group"),
                    layout: &core.linear_layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: activation.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: weight.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: core.split_k_scratch.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: core.tables.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 5,
                            resource: weight_scale.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };
            chunks.push(GpuChunk {
                row_start,
                rows: chunk_rows,
                quant,
                params,
                params_data,
                tail_params,
                tail_bind_group,
                last_params: Cell::new(params_data),
                last_tail_params: Cell::new(params_data),
                weight,
                weight_scale,
                bind_group,
                split_bind_group,
            });
        }

        let split_reduce = if enable_split_k {
            let reduce_params = core.device.create_buffer(&BufferDescriptor {
                label: Some("hy-mt3-reduce-params"),
                size: std::mem::size_of::<ReduceParams>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = core.device.create_bind_group(&BindGroupDescriptor {
                label: Some("hy-mt3-reduce-bind-group"),
                layout: &core.reduce_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: reduce_params.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: core.split_k_scratch.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: output.as_entire_binding(),
                    },
                ],
            });
            Some(SplitKReduce {
                params: reduce_params,
                last_params: Cell::new(None),
                bind_group,
            })
        } else {
            None
        };

        Ok(Self {
            core,
            quant,
            chunks,
            split_reduce,
            activation_pipeline,
            activation_bind_group,
            activation_blocks,
            uses_shared_act,
        })
    }

    /// 该量化类型对应的 MMVQ pipeline（构建时已按各格式的 dp4a 探测结果门控，
    /// 非 dp4a 量化 / 探测失败返回 None，调用方回退 decode kernel）。
    fn mmvq_pipeline(&self) -> Option<&ComputePipeline> {
        match self.quant {
            QuantType::Q8_0 => self.core.mmvq_q8_pipeline.as_ref(),
            QuantType::Q4_K => self.core.mmvq_q4k_pipeline.as_ref(),
            QuantType::Q6_K => self.core.mmvq_q6k_pipeline.as_ref(),
            QuantType::IQ2_S => self.core.mmvq_iq2s_pipeline.as_ref(),
            QuantType::IQ3_S => self.core.mmvq_iq3s_pipeline.as_ref(),
            _ => None,
        }
    }

    /// 该量化类型对应的主 GEMM pipeline（判定 has_gemm 用）。
    fn gemm_pipeline(&self) -> Option<&ComputePipeline> {
        match self.quant {
            QuantType::Q8_0 => self.core.gemm_pipeline.as_ref(),
            QuantType::Q4_K => self.core.gemm_q4k_pipeline.as_ref(),
            QuantType::Q6_K => self.core.gemm_q6k_pipeline.as_ref(),
            QuantType::IQ2_S => self.core.gemm_iq2s_pipeline.as_ref(),
            QuantType::IQ3_S => self.core.gemm_iq3s_pipeline.as_ref(),
            _ => None,
        }
    }

    /// MMVQ dispatch：写 params（tokens/tok_offset/split 字段）后按 8 行 x
    /// 8-token tile 发射。`params_buf`/`bind_group`/`last_cell` 由调用方选择——
    /// 同一 pass 里 GEMM 主块用 chunk.params（last_params）、MMVQ 尾块必须用
    /// chunk.tail_params（last_tail_params，见 GpuChunk 注释），两个缓存互不污染。
    #[expect(clippy::too_many_arguments)]
    fn dispatch_mmvq(
        &self,
        pass: &mut ComputePass<'_>,
        params_buf: &Buffer,
        bind_group: &BindGroup,
        last_cell: &Cell<LinearParams>,
        mut params: LinearParams,
        rows: u32,
        tok_offset: u32,
        tokens: u32,
    ) {
        let pipeline = self.mmvq_pipeline().expect("mmvq pipeline");
        params.tokens = tokens;
        params.tok_offset = tok_offset;
        params.split_k = 1;
        params.split_plane = 0;
        if last_cell.get() != params {
            self.core
                .queue
                .write_buffer(params_buf, 0, bytemuck::bytes_of(&params));
            last_cell.set(params);
        }
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_pipeline(pipeline);
        // 5 种 dp4a 格式统一 16 行重排行组；generic 回退每 workgroup 一行。
        let rows_per_wg = if is_rg16(self.quant, &self.core) {
            DECODE_ROWS_PER_WG
        } else {
            1
        };
        pass.dispatch_workgroups(
            rows.div_ceil(rows_per_wg),
            (tokens - tok_offset).div_ceil(MMVQ_TOKENS),
            1,
        );
    }

    /// 1-token decode / 回退路径（与改造前语义一致：tok_offset=0、无 Split-K）。
    fn dispatch_decode(&self, pass: &mut ComputePass<'_>, chunk: &GpuChunk, tokens: u32) {
        let rows = chunk.rows as u32;
        let mut params = chunk.params_data;
        params.tokens = tokens;
        params.tok_offset = 0;
        params.split_k = 1;
        params.split_plane = 0;
        if chunk.last_params.get() != params {
            self.core
                .queue
                .write_buffer(&chunk.params, 0, bytemuck::bytes_of(&params));
            chunk.last_params.set(params);
        }
        pass.set_bind_group(0, &chunk.bind_group, &[]);
        pass.set_pipeline(
            self.core
                .linear_pipelines
                .get(&chunk.quant)
                .expect("linear pipeline"),
        );
        let groups = if is_rg16(chunk.quant, &self.core) {
            rows.div_ceil(DECODE_ROWS_PER_WG)
        } else {
            rows
        };
        pass.dispatch_workgroups(groups, tokens, 1);
    }

    /// 主 GEMM dispatch（tile 选择 + Split-K 决策），token 数由调用方决定：整段
    /// prefill 或去掉 MMVQ 尾块后的主块（Split-K 逻辑按传入的 token 数评估）。
    /// 调用方保证 pipeline 已建出且 tokens >= GEMM_MIN_TOKENS。
    fn dispatch_gemm_tokens(&self, pass: &mut ComputePass<'_>, chunk: &GpuChunk, tokens: u32) {
        let rows = chunk.rows as u32;
        let mut params = chunk.params_data;
        params.tokens = tokens;
        params.tok_offset = 0;
        let allow_split_k = tokens >= GEMM_TOKENS * 2 && !self.core.no_splitk;
        if self.quant == QuantType::Q8_0 {
            let blocks = chunk.params_data.cols / 32;
            let max_sk = (blocks / (MIN_PAIRS_PER_SPLIT * 2)).clamp(1, MAX_SPLIT_K);
            let can_split = allow_split_k
                && chunk.split_bind_group.is_some()
                && self.split_reduce.is_some()
                && max_sk > 1;
            // 单一 BK=32 双缓冲 kernel 在所有形状上支配宽窄两版：始终用
            // BM=64 x BT=64，按 workgroup 数决定是否 Split-K。
            let base = rows.div_ceil(GEMM_ROWS) * tokens.div_ceil(GEMM_K_TOKENS);
            let split_k = if can_split && base < TARGET_SPLIT_K_WGS {
                TARGET_SPLIT_K_WGS.div_ceil(base).clamp(1, max_sk)
            } else {
                1u32
            };
            let pipeline = self.core.gemm_pipeline.as_ref().expect("q8 gemm pipeline");
            self.dispatch_gemm(
                pass,
                chunk,
                &mut params,
                pipeline,
                GEMM_ROWS,
                GEMM_K_TOKENS,
                tokens,
                rows,
                split_k,
            );
        } else {
            let sbs = chunk.params_data.cols / 256;
            let (row_tile, token_tile) = (GEMM_K_ROWS, GEMM_K_TOKENS);
            let base = rows.div_ceil(row_tile) * tokens.div_ceil(token_tile);
            // base >= 96 时每分片至少 8 个 sb = 2048 列（允许 7B o/q 4096x4096 走
            // split_k=2 填满高占用率 Q6_K 的 wave，down 14336x4096 走 split_k=3）；
            // 小行张量（base < 96）放宽到每分片 4 sb。
            let min_sbs_per_split = if base >= 96 { 8 } else { 4 };
            let max_sk = (sbs / min_sbs_per_split).clamp(1, MAX_SPLIT_K);
            let can_split = allow_split_k
                && chunk.split_bind_group.is_some()
                && self.split_reduce.is_some()
                && max_sk > 1;
            // 四种 K 量化现在共用 BM=64 x BT=64 的协同装填 kernel。
            let split_k = if can_split && base < TARGET_SPLIT_K_WGS {
                TARGET_SPLIT_K_WGS.div_ceil(base).clamp(1, max_sk)
            } else {
                1u32
            };
            let pipeline = match self.quant {
                QuantType::Q4_K => self
                    .core
                    .gemm_q4k_pipeline
                    .as_ref()
                    .expect("q4k gemm pipeline"),
                QuantType::Q6_K => self
                    .core
                    .gemm_q6k_pipeline
                    .as_ref()
                    .expect("q6k gemm pipeline"),
                QuantType::IQ2_S => self
                    .core
                    .gemm_iq2s_pipeline
                    .as_ref()
                    .expect("iq2s gemm pipeline"),
                QuantType::IQ3_S => self
                    .core
                    .gemm_iq3s_pipeline
                    .as_ref()
                    .expect("iq3s gemm pipeline"),
                _ => unreachable!("dispatch_gemm_tokens requires a dp4a quant"),
            };
            self.dispatch_gemm(
                pass,
                chunk,
                &mut params,
                pipeline,
                row_tile,
                token_tile,
                tokens,
                rows,
                split_k,
            );
        }
    }

    fn record_with_activation(&self, pass: &mut ComputePass<'_>, tokens: u32, quantize_input: bool) {
        if quantize_input {
            pass.set_pipeline(&self.activation_pipeline);
            pass.set_bind_group(0, &self.activation_bind_group, &[]);
            pass.dispatch_workgroups(self.activation_blocks, tokens, 1);
        }

        let no_gemm = self.core.no_gemm;
        let mmvq = if no_gemm { None } else { self.mmvq_pipeline() };
        let gemm = if no_gemm { None } else { self.gemm_pipeline() };
        if std::env::var_os("HY_DEBUG_PATHS").is_some() {
            static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                eprintln!(
                    "hy: linear {} tokens={} gemm={} mmvq={} chunks={}",
                    self.quant, tokens, gemm.is_some(), mmvq.is_some(), self.chunks.len()
                );
            }
        }

        for chunk in &self.chunks {
            let rows = chunk.rows as u32;
            let params = chunk.params_data;
            if tokens == 1 || no_gemm || (gemm.is_none() && mmvq.is_none()) {
                // 1-token decode / 回退路径（HY_NO_GEMM=1 也固定走这里）。
                self.dispatch_decode(pass, chunk, tokens);
            } else if tokens <= MMVQ_MAX_TOKENS {
                if mmvq.is_some() {
                    // 小 prompt 整段走 MMVQ：权重只读一遍，group.y 天然支持
                    // 最多 2 个 8-token tile（如 11 = 8 + 3）。
                    self.dispatch_mmvq(
                        pass,
                        &chunk.params,
                        &chunk.bind_group,
                        &chunk.last_params,
                        params,
                        rows,
                        0,
                        tokens,
                    );
                } else if gemm.is_some() && tokens >= GEMM_MIN_TOKENS {
                    self.dispatch_gemm_tokens(pass, chunk, tokens);
                } else {
                    self.dispatch_decode(pass, chunk, tokens);
                }
            } else if gemm.is_some() {
                let rem = tokens % GEMM_K_TOKENS;
                if rem > 0 && rem <= MMVQ_MAX_TOKENS && mmvq.is_some() {
                    // 尾拆分：主块是 64 的精确倍数，走 GEMM（Split-K 按主块
                    // token 数评估）；尾块用独立的 tail_params / tail_bind_group
                    // 写 MMVQ——同一 pass 内两次写同一 params 会被后一次
                    // write_buffer 覆盖（write_buffer 先于整个 pass 执行）。
                    let main_tokens = tokens - rem;
                    self.dispatch_gemm_tokens(pass, chunk, main_tokens);
                    self.dispatch_mmvq(
                        pass,
                        &chunk.tail_params,
                        &chunk.tail_bind_group,
                        &chunk.last_tail_params,
                        params,
                        rows,
                        main_tokens,
                        tokens,
                    );
                } else {
                    // 尾块太小不值得 MMVQ（>16 个尾 token）或 MMVQ 不可用：
                    // 整段一次 GEMM（无效 token 列照样参与计算但省去二次 dispatch）。
                    self.dispatch_gemm_tokens(pass, chunk, tokens);
                }
            } else if mmvq.is_some() {
                // GEMM pipeline 缺失但 MMVQ 可用的罕见回退：MMVQ 的 group.y
                // 天然支持任意 token 数，单次 dispatch 覆盖整段。
                self.dispatch_mmvq(
                    pass,
                    &chunk.params,
                    &chunk.bind_group,
                    &chunk.last_params,
                    params,
                    rows,
                    0,
                    tokens,
                );
            } else {
                self.dispatch_decode(pass, chunk, tokens);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm(
        &self,
        pass: &mut ComputePass<'_>,
        chunk: &GpuChunk,
        params: &mut LinearParams,
        pipeline: &ComputePipeline,
        row_tile: u32,
        token_tile: u32,
        tokens: u32,
        rows: u32,
        split_k: u32,
    ) {
        let plane = if split_k > 1 { tokens * rows } else { 0 };
        params.split_k = split_k;
        params.split_plane = plane;
        // Split-K 时把 GEMM 输出重定向成 split_k_scratch 里的稠密布局
        // [split_id][token][0..rows)，reduce 再按真实 row_offset/out_stride 写回
        // fused 输出——GEMM shader 本身不需要任何改动。
        let out_row_offset = params.row_offset;
        let out_stride = params.out_stride;
        if split_k > 1 {
            params.row_offset = 0;
            params.out_stride = rows;
        }
        if chunk.last_params.get() != *params {
            self.core
                .queue
                .write_buffer(&chunk.params, 0, bytemuck::bytes_of(params));
            chunk.last_params.set(*params);
        }
        if split_k > 1 {
            pass.set_bind_group(
                0,
                chunk.split_bind_group.as_ref().expect("split bind group"),
                &[],
            );
        } else {
            pass.set_bind_group(0, &chunk.bind_group, &[]);
        }
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(
            tokens.div_ceil(token_tile),
            rows.div_ceil(row_tile),
            split_k,
        );
        if split_k > 1 {
            let reduce = self.split_reduce.as_ref().expect("split reduce");
            let total_vec4 = (tokens * rows) / 4;
            let rparams = ReduceParams {
                total_vec4,
                split_k,
                split_plane_vec4: total_vec4,
                rows_vec4: rows / 4,
                out_stride_vec4: out_stride / 4,
                row_offset_vec4: out_row_offset / 4,
                pad0: 0,
                pad1: 0,
            };
            if reduce.last_params.get() != Some(rparams) {
                self.core
                    .queue
                    .write_buffer(&reduce.params, 0, bytemuck::bytes_of(&rparams));
                reduce.last_params.set(Some(rparams));
            }
            pass.set_pipeline(&self.core.reduce_pipeline);
            pass.set_bind_group(0, &reduce.bind_group, &[]);
            pass.dispatch_workgroups(total_vec4.div_ceil(256), 1, 1);
        }
    }
}

impl WgpuLinear {
    /// 仅测试使用的转发 shim（测试用例固定传 None，保持测试调用点不动）。
    #[cfg(test)]
    pub(super) fn new(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensor: &QuantTensor,
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
    ) -> Result<Self> {
        Self::new_with_scratch(core, model, tensor, input, output, tokens, None)
    }

    /// 与 `new` 相同，但允许复用调用方提供的共享 activation scratch
    /// （容量足够时零新分配）。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_scratch(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensor: &QuantTensor,
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
        shared_activation: Option<&Buffer>,
    ) -> Result<Self> {
        Self::new_fused_with_scratch(
            core,
            model,
            &[tensor],
            input,
            output,
            tokens,
            shared_activation,
        )
    }

    /// 仅测试使用的转发 shim（测试用例固定传 None，保持测试调用点不动）。
    #[cfg(test)]
    pub(super) fn new_fused(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensors: &[&QuantTensor],
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
    ) -> Result<Self> {
        Self::new_fused_with_scratch(core, model, tensors, input, output, tokens, None)
    }

    /// 与 `new_fused` 相同，但允许复用调用方提供的共享 activation
    /// scratch（容量足够时零新分配）。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_fused_with_scratch(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensors: &[&QuantTensor],
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
        shared_activation: Option<&Buffer>,
    ) -> Result<Self> {
        Self::new_fused_with_dual_scratch(
            core,
            model,
            tensors,
            input,
            output,
            tokens,
            shared_activation,
            None,
        )
    }

    /// 融合 QKV 可为 Q8_0 group 额外提供独立的 activation scratch；K/IQ group
    /// 仍使用 `shared_activation`，从而让 dual-quant residual 的一次写入覆盖两组。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_fused_with_dual_scratch(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensors: &[&QuantTensor],
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
        shared_activation: Option<&Buffer>,
        shared_q8_0: Option<&Buffer>,
    ) -> Result<Self> {
        let first = tensors
            .first()
            .context("fused linear requires at least one tensor")?;
        let cols = first.cols();
        let mut total_rows = 0usize;
        for tensor in tensors {
            if tensor.cols() != cols {
                anyhow::bail!("fused linear tensors must share column count");
            }
            total_rows += tensor.rows();
        }

        // 连续相同量化类型归为一个 group：全 Q8_0 仍是单 group（零开销），
        // 混合量化（如 7B-IQ2 的 q/k/v）自动拆成多组，各写自己的 row_offset。
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < tensors.len() {
            let quant = tensors[start].quant();
            let mut end = start + 1;
            while end < tensors.len() && tensors[end].quant() == quant {
                end += 1;
            }
            spans.push((start, end));
            start = end;
        }
        // 所有 group（含混量化 fused 拆出的多组）都允许 Split-K：group 的
        // row_offset/out_stride 由 dispatch_gemm 经 scratch 稠密布局间接处理。
        let allow_split_k = true;
        let mut groups = Vec::with_capacity(spans.len());
        let mut row_offset = 0usize;
        for (s, e) in spans {
            let slice = &tensors[s..e];
            let group_rows: usize = slice.iter().map(|tensor| tensor.rows()).sum();
            let group_shared_activation = if slice[0].quant() == QuantType::Q8_0 {
                shared_q8_0.or(shared_activation)
            } else {
                shared_activation
            };
            groups.push(LinearGroup::new(
                core.clone(),
                model,
                slice,
                input,
                output,
                tokens,
                total_rows,
                row_offset,
                allow_split_k,
                group_shared_activation,
            )?);
            row_offset += group_rows;
        }
        Ok(Self { groups })
    }

    pub(super) fn record(&self, pass: &mut ComputePass<'_>, tokens: usize) {
        let tokens = tokens as u32;
        for group in &self.groups {
            group.record_with_activation(pass, tokens, true);
        }
    }

    /// 跳过 activation 量化 dispatch：前序融合算子（silu_mul_q8_* /
    /// residual_norm_q8_*）已经把打包激活直接写进了本 group 绑定的共享
    /// activation scratch，linear kernel 直接读。混量化 fused QKV（如 q/k=Q4_K
    /// + v=Q6_K）拆出的多 group 共用同一份 76-u32/sb 打包激活（Q6_K/IQ2_S/IQ3_S
    /// 不读 bsum 区），所以每个 group 都直接读同一 scratch。
    pub(super) fn record_prequantized(&self, pass: &mut ComputePass<'_>, tokens: usize) {
        let tokens = tokens as u32;
        for group in &self.groups {
            assert!(
                group.uses_shared_act,
                "prequantized path requires every group to bind the shared activation scratch"
            );
            group.record_with_activation(pass, tokens, false);
        }
    }
}
