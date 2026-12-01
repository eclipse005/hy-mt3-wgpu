use std::sync::Arc;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, Buffer, BufferDescriptor, BufferUsages,
    ComputePass, ComputePipeline,
};

use super::device::{storage_buffer, WgpuCore};
use super::tiles::{
    DECODE_ROWS_PER_WG, GEMM_ROWS, GEMM_TOKENS, GEMM_WIDE_ROWS, MAX_SPLIT_K,
    MIN_PAIRS_PER_SPLIT, MIN_WORKGROUPS, TARGET_SPLIT_K_WGS,
};
use crate::backend::wgpu_activation;
use crate::gguf::QuantType;
use crate::model::{HunyuanDense, QuantTensor};

/// 单个权重 buffer 的字节上限，取设备实际上限（不再写死 64 MiB）。
fn max_weight_chunk(core: &WgpuCore) -> usize {
    let limits = core.device.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size) as usize
}

/// 每个 buffer 最多容纳多少行：既受 buffer 字节上限，也受单维 dispatch 的
/// workgroup 上限约束（generic kernel 每个 workgroup 一行）。
fn max_rows_per_chunk(core: &WgpuCore, quant: QuantType, row_bytes: usize) -> usize {
    let groups = core.device.limits().max_compute_workgroups_per_dimension as usize;
    let rows_per_group = if quant == QuantType::Q8_0 {
        DECODE_ROWS_PER_WG as usize
    } else {
        1
    };
    let by_dispatch = groups.saturating_mul(rows_per_group.max(1)).max(1);
    (max_weight_chunk(core) / row_bytes.max(1))
        .max(1)
        .min(by_dispatch)
}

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
    scales_stride: u32,
    split_k: u32,
    split_plane: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReduceParams {
    total_vec4: u32,
    split_k: u32,
    split_plane_vec4: u32,
    pad: u32,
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
    weight_scale: Buffer,
    bind_group: BindGroup,
    split_bind_group: Option<BindGroup>,
}

struct SplitKReduce {
    params: Buffer,
    bind_group: BindGroup,
}

pub(super) struct WgpuLinear {
    core: Arc<WgpuCore>,
    quant: QuantType,
    chunks: Vec<GpuChunk>,
    split_reduce: Option<SplitKReduce>,
    activation_pipeline: ComputePipeline,
    activation_bind_group: BindGroup,
    activation_blocks: u32,
}

/// Q8_0 权重在加载期重排成「每行三段、每段 4 字（16 字节）对齐」：
///
/// ```text
/// 行 r 的 qs：   [pair 0..num_pairs) 的 block 2p   (8 字)
///                [pair 0..num_pairs) 的 block 2p+1 (8 字)
/// 行 r 的 scale：[pair 0..num_pairs) 的 d0|d1<<16,  补齐到 4 的倍数
/// ```
///
/// 这样 kernel 用 `vec4<u32>` 一次 load 取回 16 个权重，而不是 4 次标量 load。
fn repack_q8_0(data: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 32;
    let num_pairs = blocks.div_ceil(2);
    let scales_stride = num_pairs.div_ceil(4) * 4;
    let src_row_bytes = blocks * 34;
    let qs_row_words = num_pairs * 16;
    let mut qs = vec![0u32; rows * qs_row_words];
    let mut scales = vec![0u32; rows * scales_stride];
    for row in 0..rows {
        let src_row = &data[row * src_row_bytes..(row + 1) * src_row_bytes];
        let qs_row = &mut qs[row * qs_row_words..(row + 1) * qs_row_words];
        let scale_row = &mut scales[row * scales_stride..(row + 1) * scales_stride];
        for pair in 0..num_pairs {
            let lo = pair * 2;
            let hi = lo + 1;
            let lo_block = &src_row[lo * 34..(lo + 1) * 34];
            let mut scale_word = u32::from(u16::from_le_bytes([lo_block[0], lo_block[1]]));
            if hi < blocks {
                let hi_block = &src_row[hi * 34..(hi + 1) * 34];
                scale_word |= u32::from(u16::from_le_bytes([hi_block[0], hi_block[1]])) << 16;
                for word in 0..8 {
                    let at = hi_block[2 + word * 4..2 + word * 4 + 4].try_into().unwrap();
                    qs_row[num_pairs * 8 + pair * 8 + word] = u32::from_le_bytes(at);
                }
            }
            for word in 0..8 {
                let at = lo_block[2 + word * 4..2 + word * 4 + 4].try_into().unwrap();
                qs_row[pair * 8 + word] = u32::from_le_bytes(at);
            }
            scale_row[pair] = scale_word;
        }
    }
    (
        bytemuck::cast_slice(&qs).to_vec(),
        bytemuck::cast_slice(&scales).to_vec(),
    )
}

fn round_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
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
        let num_pairs = (cols / 32).div_ceil(2);
        let scales_stride = round_up(num_pairs, 4);
        let gpu_row_bytes = if quant == QuantType::Q8_0 {
            num_pairs * 16 * 4
        } else {
            row_bytes
        };
        let rows_per_chunk = max_rows_per_chunk(&core, quant, gpu_row_bytes).min(rows);
        let single_chunk = rows_per_chunk >= rows;
        let split_k_bytes = rows
            .saturating_mul(tokens)
            .saturating_mul(MAX_SPLIT_K as usize)
            .saturating_mul(4);
        let enable_split_k = quant == QuantType::Q8_0
            && single_chunk
            && rows.is_multiple_of(4)
            && split_k_bytes <= core.split_k_scratch.size() as usize;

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
            let (mut bytes, scale_bytes) = if quant == QuantType::Q8_0 {
                repack_q8_0(raw, chunk_rows, cols)
            } else {
                (raw.to_vec(), Vec::new())
            };
            bytes.resize(round_up(bytes.len(), 16).max(16), 0);
            let weight = storage_buffer(
                &core.device,
                "hy-mt3-linear-weight",
                bytes.len(),
                BufferUsages::COPY_DST,
            );
            core.queue.write_buffer(&weight, 0, &bytes);
            let weight_scale = if quant == QuantType::Q8_0 {
                let mut scales = scale_bytes;
                scales.resize(round_up(scales.len(), 16).max(16), 0);
                let buffer = storage_buffer(
                    &core.device,
                    "hy-mt3-linear-weight-scale",
                    scales.len(),
                    BufferUsages::COPY_DST,
                );
                core.queue.write_buffer(&buffer, 0, &scales);
                buffer
            } else {
                core.dummy_u32.clone()
            };
            let params_data = LinearParams {
                cols: cols as u32,
                rows: chunk_rows as u32,
                row_offset: row_start as u32,
                block_bytes: quant.block_bytes() as u32,
                act_stride,
                out_stride: rows as u32,
                tokens: tokens as u32,
                scales_stride: scales_stride as u32,
                split_k: 1,
                split_plane: 0,
                pad0: 0,
                pad1: 0,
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
                    BindGroupEntry {
                        binding: 5,
                        resource: weight_scale.as_entire_binding(),
                    },
                ],
            });
            let split_bind_group = if enable_split_k {
                Some(core.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("hy-mt3-linear-splitk-bind-group"),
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
                            resource: core.split_k_scratch.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: core.tables.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 5,
                            resource: weight_scale.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };
            chunks.push(GpuChunk {
                row_start,
                rows: chunk_rows,
                quant,
                params,
                params_data,
                weight,
                weight_scale,
                bind_group,
                split_bind_group,
            });
        }

        let split_reduce = if enable_split_k {
            let reduce_params = core.device.create_buffer(&BufferDescriptor {
                label: Some("hy-mt3-reduce-params"),
                size: std::mem::size_of::<ReduceParams>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = core.device.create_bind_group(&BindGroupDescriptor {
                label: Some("hy-mt3-reduce-bind-group"),
                layout: &core.reduce_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: reduce_params.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: core.split_k_scratch.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: output.as_entire_binding(),
                    },
                ],
            });
            Some(SplitKReduce {
                params: reduce_params,
                bind_group,
            })
        } else {
            None
        };

        Ok(Self {
            core,
            quant,
            chunks,
            split_reduce,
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
            && self.core.gemm_pipeline.is_some()
            && std::env::var_os("HY_NO_GEMM").is_none();
        // token 太少时切 K 会让 reduce 与缩短的复用吃掉并行度收益（实测 31 token 负收益）。
        let allow_split_k =
            tokens >= GEMM_TOKENS * 2 && std::env::var_os("HY_NO_SPLITK").is_none();

        for chunk in &self.chunks {
            let rows = chunk.rows as u32;
            let pairs = (chunk.params_data.cols / 32).div_ceil(2);
            let max_sk = (pairs / MIN_PAIRS_PER_SPLIT).clamp(1, MAX_SPLIT_K);
            let can_split = allow_split_k
                && chunk.split_bind_group.is_some()
                && self.split_reduce.is_some()
                && max_sk > 1;
            let use_wide = self.core.gemm_wide_pipeline.is_some();
            let wide_base = rows.div_ceil(GEMM_WIDE_ROWS) * tokens.div_ceil(GEMM_TOKENS);
            let narrow_base = rows.div_ceil(GEMM_ROWS) * tokens.div_ceil(GEMM_TOKENS);

            let picked = if gemm {
                if use_wide && wide_base >= TARGET_SPLIT_K_WGS {
                    Some((&self.core.gemm_wide_pipeline, GEMM_WIDE_ROWS, GEMM_TOKENS, 1u32))
                } else if use_wide && can_split && wide_base * max_sk >= MIN_WORKGROUPS {
                    let sk = TARGET_SPLIT_K_WGS.div_ceil(wide_base).clamp(1, max_sk);
                    Some((&self.core.gemm_wide_pipeline, GEMM_WIDE_ROWS, GEMM_TOKENS, sk))
                } else if use_wide && wide_base >= MIN_WORKGROUPS {
                    Some((&self.core.gemm_wide_pipeline, GEMM_WIDE_ROWS, GEMM_TOKENS, 1u32))
                } else if can_split {
                    let sk = TARGET_SPLIT_K_WGS.div_ceil(narrow_base).clamp(1, max_sk);
                    Some((&self.core.gemm_pipeline, GEMM_ROWS, GEMM_TOKENS, sk))
                } else {
                    Some((&self.core.gemm_pipeline, GEMM_ROWS, GEMM_TOKENS, 1u32))
                }
            } else {
                None
            };

            let mut params = chunk.params_data;
            params.tokens = tokens;
            match picked {
                Some((pipeline, row_tile, token_tile, split_k)) => {
                    let plane = if split_k > 1 { tokens * rows } else { 0 };
                    params.split_k = split_k;
                    params.split_plane = plane;
                    self.core
                        .queue
                        .write_buffer(&chunk.params, 0, bytemuck::bytes_of(&params));
                    if split_k > 1 {
                        pass.set_bind_group(
                            0,
                            chunk.split_bind_group.as_ref().expect("split bind group"),
                            &[],
                        );
                    } else {
                        pass.set_bind_group(0, &chunk.bind_group, &[]);
                    }
                    pass.set_pipeline(pipeline.as_ref().expect("gemm pipeline"));
                    pass.dispatch_workgroups(
                        tokens.div_ceil(token_tile),
                        rows.div_ceil(row_tile),
                        split_k,
                    );
                    if split_k > 1 {
                        let reduce = self.split_reduce.as_ref().expect("split reduce");
                        let total_vec4 = (tokens * rows) / 4;
                        let rparams = ReduceParams {
                            total_vec4,
                            split_k,
                            split_plane_vec4: total_vec4,
                            pad: 0,
                        };
                        self.core
                            .queue
                            .write_buffer(&reduce.params, 0, bytemuck::bytes_of(&rparams));
                        pass.set_pipeline(&self.core.reduce_pipeline);
                        pass.set_bind_group(0, &reduce.bind_group, &[]);
                        pass.dispatch_workgroups(total_vec4.div_ceil(256), 1, 1);
                    }
                }
                None => {
                    params.split_k = 1;
                    params.split_plane = 0;
                    self.core
                        .queue
                        .write_buffer(&chunk.params, 0, bytemuck::bytes_of(&params));
                    pass.set_bind_group(0, &chunk.bind_group, &[]);
                    pass.set_pipeline(
                        self.core
                            .linear_pipelines
                            .get(&chunk.quant)
                            .expect("linear pipeline"),
                    );
                    let groups = if chunk.quant == QuantType::Q8_0 {
                        rows.div_ceil(DECODE_ROWS_PER_WG)
                    } else {
                        rows
                    };
                    pass.dispatch_workgroups(groups, tokens, 1);
                }
            }
        }
    }
}
