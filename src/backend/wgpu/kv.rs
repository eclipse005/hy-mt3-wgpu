use anyhow::Result;
use wgpu::{Buffer, BufferUsages, ComputePass};

use super::device::{storage_buffer, GpuOp, OpParams, WgpuCore};
use crate::model::ModelConfig;

pub(super) struct KvCache {
    _buffer: Buffer,
    write: GpuOp,
    attention: GpuOp,
    attention_prefill: GpuOp,
    capacity: usize,
    config: ModelConfig,
    query_size: usize,
    kvkv: usize,
}

impl KvCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        core: &WgpuCore,
        config: &ModelConfig,
        capacity: usize,
        query: &Buffer,
        key: &Buffer,
        value: &Buffer,
        output: &Buffer,
    ) -> Result<Self> {
        let bytes = config.kv_head_count * capacity * config.head_dim * 2 * 2;
        let buffer = storage_buffer(&core.device, "hy-mt3-kv-f16", bytes, BufferUsages::COPY_DST);
        let query_size = config.query_size();
        let kv_size = config.kv_size();
        let qkv_size = query_size + kv_size * 2;
        let write = core.op(
            "kv_write",
            OpParams::full(
                config.head_dim as u32,
                config.kv_head_count as u32,
                capacity as u32,
                0,
                kv_size as u32,
                (query_size + kv_size) as u32,
                qkv_size as u32,
                0,
            ),
            key,
            value,
            &core.scratch,
            &buffer,
            &core.scratch_rw,
        );
        let attention = core.op(
            "attention",
            OpParams::full(
                config.head_dim as u32,
                config.head_count as u32,
                config.kv_head_count as u32,
                capacity as u32,
                0,
                query_size as u32,
                (config.head_count * capacity) as u32,
                0,
            ),
            query,
            &buffer,
            &core.scratch,
            output,
            &core.scratch_rw,
        );
        // prefill 的 g（tokens）在 record 时才确定，这里先置 0 占位。
        let attention_prefill = core.op(
            "attention_prefill",
            OpParams::full(
                config.head_dim as u32,
                config.head_count as u32,
                config.kv_head_count as u32,
                capacity as u32,
                0,
                query_size as u32,
                0,
                0,
            ),
            query,
            &buffer,
            &core.scratch,
            output,
            &core.scratch_rw,
        );
        Ok(Self {
            _buffer: buffer,
            write,
            attention,
            attention_prefill,
            capacity,
            config: config.clone(),
            query_size,
            kvkv: qkv_size,
        })
    }

    pub(super) fn record(
        &self,
        pass: &mut ComputePass<'_>,
        core: &WgpuCore,
        position: usize,
        tokens: usize,
    ) {
        let tokens = tokens as u32;
        let kv_size = self.config.kv_size();
        self.write.set_params(
            core,
            OpParams::full(
                self.config.head_dim as u32,
                self.config.kv_head_count as u32,
                self.capacity as u32,
                position as u32,
                kv_size as u32,
                self.query_size as u32 + kv_size as u32,
                self.kvkv as u32,
                0,
            ),
        );
        self.write.record_xy(
            pass,
            ((self.config.kv_head_count * self.config.head_dim / 2) as u32).div_ceil(64),
            tokens,
        );
        if tokens > 1 {
            // prefill：BQ=16 个 query token 一个 workgroup，复用 coalesced 装载的 K/V tile。
            self.attention_prefill.set_params(
                core,
                OpParams::full(
                    self.config.head_dim as u32,
                    self.config.head_count as u32,
                    self.config.kv_head_count as u32,
                    self.capacity as u32,
                    position as u32,
                    self.query_size as u32,
                    tokens,
                    0,
                ),
            );
            self.attention_prefill.record_xy(
                pass,
                self.config.head_count as u32,
                tokens.div_ceil(16),
            );
        } else {
            self.attention.set_params(
                core,
                OpParams::full(
                    self.config.head_dim as u32,
                    self.config.head_count as u32,
                    self.config.kv_head_count as u32,
                    self.capacity as u32,
                    position as u32,
                    self.query_size as u32,
                    (self.config.head_count * self.capacity) as u32,
                    0,
                ),
            );
            self.attention
                .record_xy(pass, self.config.head_count as u32, tokens);
        }
    }
}
