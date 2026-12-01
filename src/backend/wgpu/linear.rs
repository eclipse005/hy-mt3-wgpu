use std::sync::Arc;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, Buffer, BufferDescriptor, BufferUsages,
    ComputePass, ComputePipeline,
};

use super::device::{storage_buffer, WgpuCore};
use crate::backend::wgpu_activation;
use crate::gguf::QuantType;
use crate::model::{HunyuanDense, QuantTensor};

const MAX_WEIGHT_CHUNK: usize = 64 * 1024 * 1024;
const Q8_ROWS_PER_WG: u32 = 8;
const GEMM_BM: u32 = 64;
const GEMM_WIDE_BM: u32 = 128;
const GEMM_BT: u32 = 32;
/// 行数达到这个量级才用 BM=128 的宽变体，否则 workgroup 数太少撑不满 GPU。
const GEMM_WIDE_MIN_ROWS: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearParams {
    cols: u32,
    rows: u32,
    row_offset: u32,
    block_bytes: u32,
    act_stride: u32,
    out_stride: u32,
    tokens: u32,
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
    weight: Buffer,
    bind_group: BindGroup,
}

pub(super) struct WgpuLinear {
    core: Arc<WgpuCore>,
    quant: QuantType,
    chunks: Vec<GpuChunk>,
    activation_pipeline: ComputePipeline,
    activation_bind_group: BindGroup,
    activation_blocks: u32,
}

// Q8_0 权重在加载期重排：每两个相邻 block（68 B）排成
// word[0] = d0 | d1 << 16，word[1..8] = qs0，word[9..16] = qs1，
// 使 qs 全程 4 字节对齐，字节数与 GGUF 原始布局完全一致。
fn repack_q8_0(data: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let blocks = cols / 32;
    let num_pairs = blocks.div_ceil(2);
    let src_row_bytes = blocks * 34;
    let mut dst = vec![0u8; rows * num_pairs * 68];
    for row in 0..rows {
        let src_row = &data[row * src_row_bytes..(row + 1) * src_row_bytes];
        let dst_row = &mut dst[row * num_pairs * 68..(row + 1) * num_pairs * 68];
        for pair in 0..num_pairs {
            let lo = pair * 2;
            let dst_pair = &mut dst_row[pair * 68..(pair + 1) * 68];
            let src_lo = &src_row[lo * 34..(lo + 1) * 34];
            dst_pair[0..2].copy_from_slice(&src_lo[0..2]);
            dst_pair[4..36].copy_from_slice(&src_lo[2..34]);
            if lo + 1 < blocks {
                let src_hi = &src_row[(lo + 1) * 34..(lo + 2) * 34];
                dst_pair[2..4].copy_from_slice(&src_hi[0..2]);
                dst_pair[36..68].copy_from_slice(&src_hi[2..34]);
            }
        }
    }
    dst
}

impl WgpuLinear {
    pub(super) fn new(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensor: &QuantTensor,
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
    ) -> Result<Self> {
        Self::new_fused(core, model, &[tensor], input, output, tokens)
    }

    pub(super) fn new_fused(
        core: Arc<WgpuCore>,
        model: &HunyuanDense,
        tensors: &[&QuantTensor],
        input: &Buffer,
        output: &Buffer,
        tokens: usize,
    ) -> Result<Self> {
        let first = tensors
            .first()
            .context("fused linear requires at least one tensor")?;
        let cols = first.cols();
        let quant = first.quant();
        let row_bytes = first.info.byte_len / first.rows();
        let mut rows = 0usize;
        let mut data = Vec::new();
        for tensor in tensors {
            if tensor.cols() != cols
                || tensor.quant() != quant
                || tensor.info.byte_len / tensor.rows() != row_bytes
            {
                anyhow::bail!("fused linear tensors must share shape and quantization");
            }
            rows += tensor.rows();
            data.extend_from_slice(model.tensor_data(tensor));
        }
        let gpu_row_bytes = if quant == QuantType::Q8_0 {
            (cols / 32).div_ceil(2) * 68
        } else {
            row_bytes
        };
        let rows_per_chunk = (MAX_WEIGHT_CHUNK / gpu_row_bytes).max(1).min(rows);
        let activation_len = wgpu_activation::activation_words(quant, cols);
        let activation = storage_buffer(
            &core.device,
            "hy-mt3-activation",
            activation_len * tokens * 4,
            BufferUsages::COPY_DST,
        );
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
            let mut bytes = if quant == QuantType::Q8_0 {
                repack_q8_0(raw, chunk_rows, cols)
            } else {
                raw.to_vec()
            };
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
                block_bytes: quant.block_bytes() as u32,
                act_stride,
                out_stride: rows as u32,
                tokens: tokens as u32,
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
                quant,
                params,
                params_data,
                weight,
                bind_group,
            });
        }
        Ok(Self {
            core,
            quant,
            chunks,
            activation_pipeline,
            activation_bind_group,
            activation_blocks,
        })
    }

    pub(super) fn record(&self, pass: &mut ComputePass<'_>, tokens: usize) {
        let tokens = tokens as u32;
        pass.set_pipeline(&self.activation_pipeline);
        pass.set_bind_group(0, &self.activation_bind_group, &[]);
        pass.dispatch_workgroups(self.activation_blocks, tokens, 1);
        let gemm = tokens > 1
            && self.quant == QuantType::Q8_0
            && std::env::var_os("HY_NO_GEMM").is_none();
        for chunk in &self.chunks {
            pass.set_bind_group(0, &chunk.bind_group, &[]);
            if gemm && chunk.rows >= GEMM_WIDE_MIN_ROWS {
                pass.set_pipeline(&self.core.gemm_wide_pipeline);
                pass.dispatch_workgroups(
                    (chunk.rows as u32).div_ceil(GEMM_WIDE_BM),
                    tokens.div_ceil(GEMM_BT),
                    1,
                );
            } else if gemm {
                pass.set_pipeline(&self.core.gemm_pipeline);
                pass.dispatch_workgroups(
                    (chunk.rows as u32).div_ceil(GEMM_BM),
                    tokens.div_ceil(GEMM_BT),
                    1,
                );
            } else {
                pass.set_pipeline(
                    self.core
                        .linear_pipelines
                        .get(&chunk.quant)
                        .expect("linear pipeline"),
                );
                let groups = if chunk.quant == QuantType::Q8_0 {
                    (chunk.rows as u32).div_ceil(Q8_ROWS_PER_WG)
                } else {
                    chunk.rows as u32
                };
                pass.dispatch_workgroups(groups, tokens, 1);
            }
        }
    }
}
