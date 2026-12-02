use anyhow::Result;
use wgpu::{Buffer, BufferUsages, ComputePass};

use super::device::{GpuOp, WgpuCore};
use crate::model::ModelConfig;

pub(super) struct KvCache {
    buffer: Buffer,
    attention: GpuOp,
    attention_prefill: GpuOp,
    head_count: u32,
}

impl KvCache {
    pub(super) fn new(
        core: &WgpuCore,
        config: &ModelConfig,
        capacity: usize,
        query: &Buffer,
        attn_decode_params: &Buffer,
        attn_prefill_params: &Buffer,
        output: &Buffer,
    ) -> Result<Self> {
        let bytes = config.kv_head_count * capacity * config.head_dim * 2 * 2;
        let buffer = storage_buffer(&core.device, "hy-mt3-kv-f16", bytes, BufferUsages::COPY_DST);
        // attention 的 params（position / tokens）在每块 forward 前由调用方写一次
        // 共享的 uniform buffer，所有层共用，KvCache::record 里零 write_buffer。
        let attention = core.op_with_params(
            "attention",
            attn_decode_params.clone(),
            query,
            &buffer,
            &core.scratch,
            output,
            &core.scratch_rw,
        );
        // prefill 的 g（tokens）在 forward 前随共享 params 一起写入。
        let attention_prefill = core.op_with_params(
            "attention_prefill",
            attn_prefill_params.clone(),
            query,
            &buffer,
            &core.scratch,
            output,
            &core.scratch_rw,
        );
        Ok(Self {
            buffer,
            attention,
            attention_prefill,
            head_count: config.head_count as u32,
        })
    }

    pub(super) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// 只 dispatch attention / attention_prefill；params 由调用方在层循环前写进
    /// 共享 uniform（见 WgpuBackend::forward_chunk_inner）。
    pub(super) fn record(&self, pass: &mut ComputePass<'_>, tokens: usize) {
        let tokens = tokens as u32;
        if tokens > 1 {
            // prefill：BQ=16 个 query token 一个 workgroup，复用 coalesced 装载的 K/V tile。
            self.attention_prefill
                .record_xy(pass, self.head_count, tokens.div_ceil(16));
        } else {
            self.attention.record_xy(pass, self.head_count, tokens);
        }
    }
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    extra: BufferUsages,
) -> Buffer {
    super::device::storage_buffer(device, label, size, extra)
}
