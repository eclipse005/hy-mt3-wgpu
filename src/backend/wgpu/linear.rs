use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, Buffer, BufferDescriptor, BufferUsages,
    ComputePass, ComputePipeline,
};

use super::device::{storage_buffer, WgpuCore};
use crate::gguf::QuantType;
use crate::model::{HunyuanDense, QuantTensor};

const MAX_WEIGHT_CHUNK: usize = 64 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearParams {
    cols: u32,
    rows: u32,
    row_offset: u32,
    block_bytes: u32,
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
    weight: Buffer,
    bind_group: BindGroup,
}

pub(super) struct WgpuLinear {
    core: Arc<WgpuCore>,
    chunks: Vec<GpuChunk>,
    activation_pipeline: ComputePipeline,
    activation_bind_group: BindGroup,
    activation_blocks: u32,
}

impl WgpuLinear {
    pub(super) fn new(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensor: &QuantTensor,
        input: &Buffer,
        output: &Buffer,
    ) -> Result<Self> {
        let rows = tensor.rows();
        let cols = tensor.cols();
        let row_bytes = tensor.info.byte_len / rows;
        let rows_per_chunk = (MAX_WEIGHT_CHUNK / row_bytes).max(1).min(rows);
        let data = model.tensor_data(tensor);
        let activation = storage_buffer(
            &core.device,
            "hy-mt3-activation",
            cols * 4,
            BufferUsages::COPY_DST,
        );
        let activation_params_data = ActivationParams {
            cols: cols as u32,
            block_len: tensor.quant().block_len() as u32,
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
            .get(&tensor.quant())
            .expect("activation pipeline")
            .clone();
        let activation_blocks = (cols / tensor.quant().block_len()) as u32;
        let mut chunks = Vec::new();
        for row_start in (0..rows).step_by(rows_per_chunk) {
            let chunk_rows = rows_per_chunk.min(rows - row_start);
            let mut bytes =
                data[row_start * row_bytes..(row_start + chunk_rows) * row_bytes].to_vec();
            bytes.resize(bytes.len().div_ceil(4) * 4, 0);
            let weight = storage_buffer(
                &core.device,
                "hy-mt3-linear-weight",
                bytes.len(),
                BufferUsages::COPY_DST,
            );
            core.queue.write_buffer(&weight, 0, &bytes);
            let params_data = LinearParams {
                cols: cols as u32,
                rows: chunk_rows as u32,
                row_offset: row_start as u32,
                block_bytes: tensor.quant().block_bytes() as u32,
            };
            let params = core.device.create_buffer(&BufferDescriptor {
                label: Some("hy-mt3-linear-params"),
                size: std::mem::size_of::<LinearParams>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            core.queue
                .write_buffer(&params, 0, bytemuck::bytes_of(&params_data));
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
                ],
            });
            chunks.push(GpuChunk {
                row_start,
                rows: chunk_rows,
                quant: tensor.quant(),
                params,
                weight,
                bind_group,
            });
        }
        Ok(Self {
            core,
            chunks,
            activation_pipeline,
            activation_bind_group,
            activation_blocks,
        })
    }

    pub(super) fn record(&self, pass: &mut ComputePass<'_>) {
        pass.set_pipeline(&self.activation_pipeline);
        pass.set_bind_group(0, &self.activation_bind_group, &[]);
        pass.dispatch_workgroups(self.activation_blocks, 1, 1);
        for chunk in &self.chunks {
            pass.set_pipeline(
                self.core
                    .linear_pipelines
                    .get(&chunk.quant)
                    .expect("linear pipeline"),
            );
            pass.set_bind_group(0, &chunk.bind_group, &[]);
            pass.dispatch_workgroups(chunk.rows as u32, 1, 1);
        }
    }
}
