use anyhow::Result;
use wgpu::{BindingResource, Buffer, BufferUsages, ComputePass};

use super::device::{storage_buffer, GpuOp, OpParams, WgpuCore};
use crate::model::ModelConfig;

pub(super) struct KvCache {
    _buffer: Buffer,
    write: GpuOp,
    attention: GpuOp,
    capacity: usize,
    config: ModelConfig,
}

impl KvCache {
    pub(super) fn new(
        core: &WgpuCore,
        config: &ModelConfig,
        capacity: usize,
        query: &Buffer,
        key: &Buffer,
        value: BindingResource,
        output: &Buffer,
    ) -> Result<Self> {
        let bytes = config.kv_head_count * capacity * config.head_dim * 2 * 2;
        let buffer = storage_buffer(&core.device, "hy-mt3-kv-f16", bytes, BufferUsages::COPY_DST);
        let write = core.op_bound(
            "kv_write",
            OpParams::new(
                config.head_dim as u32,
                config.kv_head_count as u32,
                capacity as u32,
                0,
                0,
            ),
            [
                key.as_entire_binding(),
                value,
                core.scratch.as_entire_binding(),
                buffer.as_entire_binding(),
                core.scratch_rw.as_entire_binding(),
            ],
        );
        let attention = core.op(
            "attention",
            OpParams::new(
                config.head_dim as u32,
                config.head_count as u32,
                config.kv_head_count as u32,
                capacity as u32,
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
            capacity,
            config: config.clone(),
        })
    }

    pub(super) fn record(&self, pass: &mut ComputePass<'_>, core: &WgpuCore, position: usize) {
        self.write.set_params(
            core,
            OpParams::new(
                self.config.head_dim as u32,
                self.config.kv_head_count as u32,
                self.capacity as u32,
                position as u32,
                0,
            ),
        );
        self.write.record(
            pass,
            ((self.config.kv_head_count * self.config.head_dim / 2) as u32).div_ceil(64),
        );
        self.attention.set_params(
            core,
            OpParams::new(
                self.config.head_dim as u32,
                self.config.head_count as u32,
                self.config.kv_head_count as u32,
                self.capacity as u32,
                position as u32,
            ),
        );
        self.attention.record(pass, self.config.head_count as u32);
    }
}
