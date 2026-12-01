//! 分块尺寸的单一来源。
//!
//! 这些常量同时出现在 Rust 的 dispatch 计算和 WGSL 的 `const` 声明里，
//! 两边必须一致，`shader_tiles_match_rust` 测试会解析 shader 源码来锁住这一点。

/// decode kernel：一个 workgroup 处理多少行（shader 里是 `ROWS_PER_WG`）。
pub(super) const DECODE_ROWS_PER_WG: u32 = 8;

/// decode kernel：一行由多少 lane 分摊（shader 里是 `LANES_PER_ROW`）。
pub(super) const DECODE_LANES_PER_ROW: u32 = 32;

/// prefill GEMM：一个 workgroup 覆盖多少行 / 多少 token（shader 里是 `GEMM_BM` / `GEMM_BT`）。
pub(super) const GEMM_ROWS: u32 = 64;
pub(super) const GEMM_TOKENS: u32 = 32;

/// 宽变体 GEMM 的行数（shader 里是 `WIDE_BM`）。
pub(super) const GEMM_WIDE_ROWS: u32 = 128;

/// 期望至少凑出这么多 workgroup 才值得用大行块，
/// 否则大行块会把并发度压到低于一波（与具体 GPU 的 SM 数无关的保守下限）。
pub(super) const MIN_WORKGROUPS: u32 = 64;
