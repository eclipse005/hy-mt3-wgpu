//! 分块尺寸的单一来源。
//!
//! 这些常量同时出现在 Rust 的 dispatch 计算和 WGSL 的 `const` 声明里，
//! 两边必须一致，`shader_tiles_match_rust` 测试会解析 shader 源码来锁住这一点。

/// decode kernel：一个 workgroup 处理多少行（shader 里是 `ROWS_PER_WG`）。
pub(super) const DECODE_ROWS_PER_WG: u32 = 8;

/// decode kernel：一行由多少 lane 分摊（shader 里是 `LANES_PER_ROW`）。
#[allow(dead_code)]
pub(super) const DECODE_LANES_PER_ROW: u32 = 32;

/// Q8_0 / Q4_K / Q6_K 共用的 rg16 decode / MMVQ kernel：一个 workgroup 处理
/// 16 行（一个重排行组 rg16），一行由 16 个 lane 摊（每 lane 1 个 vec4 =
/// 16 权重）；8 个 warp 每轮流式读 8 个连续 (rg16, blk/sb/q)，LDG.128 全合并。
pub(super) const RG16_DECODE_ROWS_PER_WG: u32 = 16;
#[allow(dead_code)]
pub(super) const RG16_DECODE_LANES_PER_ROW: u32 = 16;

/// prefill GEMM：一个 workgroup 覆盖多少行 / 多少 token（shader 里是 `GEMM_BM` / `GEMM_BT`）。
/// GEMM_ROWS 仍是窄版 `gemm_shader_source` 的 `GEMM_BM`；GEMM_TOKENS（BT=32 的旧
/// 分块，已无 shader 对应）只剩派生用途：GEMM_TOKENS*2 = 64 是 allow_split_k 的
/// token 门限。backend 的 prefill CHUNK = GEMM_K_TOKENS*4 = 256。
pub(super) const GEMM_ROWS: u32 = 64;
pub(super) const GEMM_TOKENS: u32 = 32;

/// 共享内存协同装填 GEMM（Q8_0 / Q4_K / Q6_K / IQ2_S / IQ3_S）统一用 BM=64 x
/// BT=64（shader 里是 `gemm_shader_source` / `gemm_q4k_shader_source` /
/// `gemm_q6k_shader_source` / `gemm_iq2s_shader_source` / `gemm_iq3s_shader_source`
/// 的 `GEMM_BM` / `GEMM_BT`）：BT=64 让 256 线程的协同装填恰好每线程 1 个 vec4，
/// 且 121~128 token 的 prefill 只做 2 次全量 VRAM 权重扫描（BT=32 要 4 次）。
pub(super) const GEMM_K_ROWS: u32 = 64;
pub(super) const GEMM_K_TOKENS: u32 = 64;

/// BT=64 共享内存 GEMM（Q8_0 与 K 量化）的最低 token 数：每个 64-token tile 的
/// 协同装填与 barrier 成本和有效 token 数基本无关（无效 token 列照样参与计算），
/// prefill 128-token 分块剩下的 2~7 个尾 token 走 decode kernel（按 token 线性扩展）
/// 反而更快。
pub(super) const GEMM_MIN_TOKENS: u32 = 8;

/// 小批量多 token kernel（MMVQ）：每 workgroup 8 行 x 最多 8 token，权重只读一遍。
pub(super) const MMVQ_TOKENS: u32 = 8;
/// 小于等于该 token 数（或 GEMM 主块之后剩余 1..=MMVQ_MAX_TOKENS 个尾 token）走 MMVQ。
pub(super) const MMVQ_MAX_TOKENS: u32 = 16;

/// Split-K 参数：当单次 GEMM 的 workgroup 数低于目标并发度时，按 K 维切分
/// （最多 MAX_SPLIT_K 段，每段至少 MIN_PAIRS_PER_SPLIT 对块 = 1024 列），再用轻量
/// vec4 reduce pass 合并，消除小行张量（down/o/qkv）的 wave tail。
pub(super) const MAX_SPLIT_K: u32 = 4;
pub(super) const TARGET_SPLIT_K_WGS: u32 = 192;
pub(super) const MIN_PAIRS_PER_SPLIT: u32 = 16;
