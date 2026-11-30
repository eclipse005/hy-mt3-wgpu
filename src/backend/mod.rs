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
}

pub(crate) use quant::{dequantize_row, dot_activated, quantize_activation};
