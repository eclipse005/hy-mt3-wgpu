mod cpu;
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

pub(crate) use quant::{dequantize_row, dot_activated, quantize_activation};
