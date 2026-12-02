mod cpu;
mod cpu_simd;
mod quant;
mod wgpu;
mod wgpu_activation;
mod wgpu_ops;
mod wgpu_shader;
mod wgsl_common;

pub use cpu::CpuBackend;
pub(crate) use wgpu::WgpuBackend;

use anyhow::Result;

use crate::model::HunyuanDense;

pub trait Backend: Send {
    fn name(&self) -> &str;
    fn reset(&mut self);
    fn forward_token(
        &mut self,
        model: &HunyuanDense,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>>;

    /// 一次 forward_chunk 最多接受的 token 数（默认 1，即逐 token）。
    fn chunk_size(&self) -> usize {
        1
    }

    /// 处理连续 tokens，返回最后一个 token 的 logits。
    fn forward_chunk(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
    ) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for (index, token) in tokens.iter().enumerate() {
            logits = self.forward_token(model, *token, position + index)?;
        }
        if logits.is_empty() {
            anyhow::bail!("cannot forward an empty chunk");
        }
        Ok(logits)
    }

    /// 处理连续 tokens 但不返回 logits（多 chunk prefill 的非尾块可跳过 LM head
    /// 与回读）。默认实现退化为 [`Backend::forward_chunk`] 并丢弃结果。
    fn forward_chunk_no_logits(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
    ) -> Result<()> {
        let _ = self.forward_chunk(model, tokens, position)?;
        Ok(())
    }
}

pub(crate) use cpu_simd::{
    add_assign_f32, axpy_f32, dot_activated, dot_activated_2x1, dot_activated_gate_up_silu_all,
    dot_activated_rows_all, dot_f32_slices, quantize_activation, quantize_q8_0_block_into,
    quantize_q8_k_block_into, rms_norm_f32, rms_norm_in_place_f32, rope_apply_lut,
    silu_mul_in_place, transpose_4x_f32_to_blocks,
};
pub(crate) use quant::{dequantize_row, Q8_0Block, Q8_KBlock, QuantActivation};
