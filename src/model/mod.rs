use std::path::Path;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::backend::{
    dequantize_row, dot_activated, dot_activated_2x1, dot_activated_gate_up_silu_all,
    dot_activated_rows_all, quantize_activation, silu_mul_in_place, QuantActivation,
};
use crate::gguf::{GgufReader, QuantType, TensorInfo, Value};

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub block_count: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub feed_forward_size: usize,
    pub head_count: usize,
    pub kv_head_count: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
}

impl ModelConfig {
    pub fn query_size(&self) -> usize {
        self.head_count * self.head_dim
    }

    pub fn kv_size(&self) -> usize {
        self.kv_head_count * self.head_dim
    }
}

#[derive(Debug, Clone)]
pub struct QuantTensor {
    pub info: TensorInfo,
}

impl QuantTensor {
    pub fn rows(&self) -> usize {
        self.info.rows
    }

    pub fn cols(&self) -> usize {
        self.info.cols
    }

    pub fn quant(&self) -> QuantType {
        self.info.quant
    }
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub q: QuantTensor,
    pub k: QuantTensor,
    pub v: QuantTensor,
    pub o: QuantTensor,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate: QuantTensor,
    pub up: QuantTensor,
    pub down: QuantTensor,
}

pub struct HunyuanDense {
    pub reader: GgufReader,
    pub config: ModelConfig,
    pub token_embd: QuantTensor,
    pub output: Option<QuantTensor>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer>,
}

impl HunyuanDense {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let reader = GgufReader::open(path)?;
        Self::from_reader(reader)
    }

    pub fn from_reader(reader: GgufReader) -> Result<Self> {
        if reader
            .metadata
            .get("general.architecture")
            .and_then(Value::as_str)
            != Some("hunyuan-dense")
        {
            bail!("expected a hunyuan-dense GGUF model");
        }
        let prefix = "hunyuan-dense";
        let block_count = meta_usize(&reader, &format!("{prefix}.block_count"))?;
        let context_length = meta_usize(&reader, &format!("{prefix}.context_length"))?;
        let hidden_size = meta_usize(&reader, &format!("{prefix}.embedding_length"))?;
        let feed_forward_size = meta_usize(&reader, &format!("{prefix}.feed_forward_length"))?;
        let head_count = meta_usize(&reader, &format!("{prefix}.attention.head_count"))?;
        let kv_head_count = meta_usize(&reader, &format!("{prefix}.attention.head_count_kv"))?;
        let head_dim = meta_usize(&reader, &format!("{prefix}.attention.key_length"))?;
        let value_dim = meta_usize(&reader, &format!("{prefix}.attention.value_length"))?;
        let rms_norm_eps = meta_f32(
            &reader,
            &format!("{prefix}.attention.layer_norm_rms_epsilon"),
        )?;
        let rope_theta = meta_f32(&reader, &format!("{prefix}.rope.freq_base"))?;
        if head_dim != value_dim || head_dim % 2 != 0 || head_count % kv_head_count != 0 {
            bail!("invalid Hunyuan-Dense attention dimensions");
        }
        if reader
            .metadata
            .get(&format!("{prefix}.rope.scaling.type"))
            .and_then(Value::as_str)
            != Some("none")
        {
            bail!("only unscaled Hunyuan-Dense RoPE metadata is supported");
        }

        let token_embd = tensor(&reader, "token_embd.weight")?;
        if token_embd.cols() != hidden_size {
            bail!(
                "token_embd has {} columns, expected {hidden_size}",
                token_embd.cols()
            );
        }
        let vocab_size = token_embd.rows();
        let output_norm = vector(&reader, "output_norm.weight", hidden_size)?;
        let output = match reader.tensor("output.weight") {
            Some(_) => Some(tensor(&reader, "output.weight")?),
            None => None,
        };

        let mut layers = Vec::with_capacity(block_count);
        for index in 0..block_count {
            let name = format!("blk.{index}");
            let q = tensor(&reader, &format!("{name}.attn_q.weight"))?;
            let k = tensor(&reader, &format!("{name}.attn_k.weight"))?;
            let v = tensor(&reader, &format!("{name}.attn_v.weight"))?;
            let o = tensor(&reader, &format!("{name}.attn_output.weight"))?;
            let gate = tensor(&reader, &format!("{name}.ffn_gate.weight"))?;
            let up = tensor(&reader, &format!("{name}.ffn_up.weight"))?;
            let down = tensor(&reader, &format!("{name}.ffn_down.weight"))?;
            for (tensor, rows, cols, label) in [
                (&q, head_count * head_dim, hidden_size, "q"),
                (&k, kv_head_count * head_dim, hidden_size, "k"),
                (&v, kv_head_count * head_dim, hidden_size, "v"),
                (&o, hidden_size, head_count * head_dim, "o"),
                (&gate, feed_forward_size, hidden_size, "gate"),
                (&up, feed_forward_size, hidden_size, "up"),
                (&down, hidden_size, feed_forward_size, "down"),
            ] {
                if tensor.rows() != rows || tensor.cols() != cols {
                    bail!(
                        "{name}.{label}: {}x{}, expected {rows}x{cols}",
                        tensor.rows(),
                        tensor.cols()
                    );
                }
            }
            layers.push(Layer {
                attn_norm: vector(&reader, &format!("{name}.attn_norm.weight"), hidden_size)?,
                q,
                k,
                v,
                o,
                q_norm: vector(&reader, &format!("{name}.attn_q_norm.weight"), head_dim)?,
                k_norm: vector(&reader, &format!("{name}.attn_k_norm.weight"), head_dim)?,
                ffn_norm: vector(&reader, &format!("{name}.ffn_norm.weight"), hidden_size)?,
                gate,
                up,
                down,
            });
        }

        let config = ModelConfig {
            block_count,
            context_length,
            hidden_size,
            feed_forward_size,
            head_count,
            kv_head_count,
            head_dim,
            rms_norm_eps,
            rope_theta,
            vocab_size,
        };
        Ok(Self {
            reader,
            config,
            token_embd,
            output,
            output_norm,
            layers,
        })
    }

    pub fn tensor_data(&self, tensor: &QuantTensor) -> &[u8] {
        let start = self.reader.data_offset + tensor.info.offset as usize;
        &self.reader.mmap[start..start + tensor.info.byte_len]
    }

    pub fn tensor_row(&self, tensor: &QuantTensor, row: usize) -> &[u8] {
        self.reader
            .row_data_for(&tensor.info, row)
            .expect("validated tensor row")
    }

    pub fn embedding(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let row = token as usize;
        if row >= self.config.vocab_size {
            bail!(
                "token {token} exceeds vocabulary {}",
                self.config.vocab_size
            );
        }
        dequantize_row(
            self.token_embd.quant(),
            self.tensor_row(&self.token_embd, row),
            out,
        )
    }

    pub fn linear(&self, tensor: &QuantTensor, input: &[f32], out: &mut [f32]) {
        let activation = quantize_activation(input, tensor.quant())
            .expect("supported quantization validated at load");
        self.linear_prequantized(tensor, input, &activation, out);
    }

    pub(crate) fn linear_prequantized(
        &self,
        tensor: &QuantTensor,
        input: &[f32],
        activation: &QuantActivation,
        out: &mut [f32],
    ) {
        debug_assert_eq!(input.len(), tensor.cols());
        debug_assert_eq!(out.len(), tensor.rows());
        let rows = tensor.rows();
        let quant = tensor.quant();
        let threads = rayon::current_num_threads().max(1);
        let chunk = ((rows / (threads * 8)).clamp(4, 128) + 1) & !1;
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(chunk_index, output)| {
                let row_start = chunk_index * chunk;
                let len = output.len();
                let mut off = 0;
                while off + 2 <= len {
                    let r0 = row_start + off;
                    let vals = dot_activated_2x1(
                        quant,
                        self.tensor_row(tensor, r0),
                        self.tensor_row(tensor, r0 + 1),
                        input,
                        activation,
                    )
                    .expect("supported quantization validated at load");
                    output[off] = vals[0];
                    output[off + 1] = vals[1];
                    off += 2;
                }
                if off < len {
                    output[off] = dot_activated(
                        quant,
                        self.tensor_row(tensor, row_start + off),
                        input,
                        activation,
                    )
                    .expect("supported quantization validated at load");
                }
            });
    }

    /// Batched linear projection writing row-major `[rows][t_count]` into `out_rm`.
    /// Uses 2D cache-tiled `BM=16 x KB` unpacking so 4 activations stay L1D-hot across 16 rows.
    pub(crate) fn linear_batch_rm(
        &self,
        tensor: &QuantTensor,
        inputs: &[f32],
        activations: &[QuantActivation],
        out_rm: &mut [f32],
    ) {
        let t_count = activations.len();
        let rows = tensor.rows();
        let cols = tensor.cols();
        let quant = tensor.quant();
        let data = self.tensor_data(tensor);
        let row_stride = tensor.info.byte_len / rows.max(1);
        debug_assert_eq!(inputs.len(), t_count * cols);
        debug_assert_eq!(out_rm.len(), rows * t_count);
        let chunk_rows = l2_chunk_rows(rows, row_stride);
        out_rm
            .par_chunks_mut(chunk_rows * t_count)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_rows;
                let local_rows = out_chunk.len() / t_count;
                dot_activated_rows_all(
                    quant,
                    data,
                    row_stride,
                    row_start,
                    local_rows,
                    inputs,
                    cols,
                    activations,
                    out_chunk,
                )
                .expect("supported quantization validated at load");
            });
    }

    /// Single-token fused Q/K/V projection in one Rayon dispatch (dual-row `2x1`).
    pub(crate) fn linear_qkv_prequantized(
        &self,
        layer: &Layer,
        input: &[f32],
        act_q: &QuantActivation,
        act_k: &QuantActivation,
        act_v: &QuantActivation,
        out_qkv: &mut [f32],
    ) {
        let q_rows = layer.q.rows();
        let k_rows = layer.k.rows();
        let qk_rows = q_rows + k_rows;
        let total_rows = qk_rows + layer.v.rows();
        debug_assert_eq!(out_qkv.len(), total_rows);
        let threads = rayon::current_num_threads().max(1);
        let chunk = ((total_rows / (threads * 8)).clamp(4, 64) + 1) & !1;
        out_qkv
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(chunk_idx, output)| {
                let row_start = chunk_idx * chunk;
                let len = output.len();
                let mut off = 0;
                while off < len {
                    let r0 = row_start + off;
                    let (t0, base0, act0) = if r0 < q_rows {
                        (&layer.q, 0, act_q)
                    } else if r0 < qk_rows {
                        (&layer.k, q_rows, act_k)
                    } else {
                        (&layer.v, qk_rows, act_v)
                    };
                    let seg_end = if r0 < q_rows {
                        q_rows
                    } else if r0 < qk_rows {
                        qk_rows
                    } else {
                        total_rows
                    };
                    if off + 2 <= len && r0 + 1 < seg_end {
                        let vals = dot_activated_2x1(
                            t0.quant(),
                            self.tensor_row(t0, r0 - base0),
                            self.tensor_row(t0, r0 + 1 - base0),
                            input,
                            act0,
                        )
                        .expect("supported quantization validated at load");
                        output[off] = vals[0];
                        output[off + 1] = vals[1];
                        off += 2;
                    } else {
                        output[off] = dot_activated(
                            t0.quant(),
                            self.tensor_row(t0, r0 - base0),
                            input,
                            act0,
                        )
                        .expect("supported quantization validated at load");
                        off += 1;
                    }
                }
            });
    }

    /// Batched fused Q/K/V projection writing row-major `[q+k+v][t_count]` in one Rayon dispatch.
    pub(crate) fn linear_qkv_batch_rm(
        &self,
        layer: &Layer,
        inputs: &[f32],
        acts_q: &[QuantActivation],
        acts_k: &[QuantActivation],
        acts_v: &[QuantActivation],
        out_rm: &mut [f32],
    ) {
        let t_count = acts_q.len();
        let cols = layer.q.cols();
        let q_rows = layer.q.rows();
        let k_rows = layer.k.rows();
        let qk_rows = q_rows + k_rows;
        let total_rows = qk_rows + layer.v.rows();
        let q_data = self.tensor_data(&layer.q);
        let k_data = self.tensor_data(&layer.k);
        let v_data = self.tensor_data(&layer.v);
        let q_stride = layer.q.info.byte_len / q_rows.max(1);
        let k_stride = layer.k.info.byte_len / k_rows.max(1);
        let v_stride = layer.v.info.byte_len / layer.v.rows().max(1);
        debug_assert_eq!(inputs.len(), t_count * cols);
        debug_assert_eq!(out_rm.len(), total_rows * t_count);
        let chunk_rows = l2_chunk_rows(total_rows, q_stride);
        out_rm
            .par_chunks_mut(chunk_rows * t_count)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_rows;
                let local_rows = out_chunk.len() / t_count;
                let mut off = 0;
                while off < local_rows {
                    let r0 = row_start + off;
                    let (quant, data, stride, base, acts, seg_end) = if r0 < q_rows {
                        (layer.q.quant(), q_data, q_stride, 0, acts_q, q_rows)
                    } else if r0 < qk_rows {
                        (layer.k.quant(), k_data, k_stride, q_rows, acts_k, qk_rows)
                    } else {
                        (layer.v.quant(), v_data, v_stride, qk_rows, acts_v, total_rows)
                    };
                    let seg_count = (local_rows - off).min(seg_end - r0);
                    dot_activated_rows_all(
                        quant,
                        data,
                        stride,
                        r0 - base,
                        seg_count,
                        inputs,
                        cols,
                        acts,
                        &mut out_chunk[off * t_count..(off + seg_count) * t_count],
                    )
                    .expect("supported quantization validated at load");
                    off += seg_count;
                }
            });
    }

    /// Single-token fused `silu(gate(x)) * up(x)` in one Rayon dispatch (dual-row `2x1`).
    pub(crate) fn ffn_gate_up_silu_prequantized(
        &self,
        layer: &Layer,
        input: &[f32],
        act_gate: &QuantActivation,
        act_up: &QuantActivation,
        out_act: &mut [f32],
    ) {
        let rows = layer.gate.rows();
        debug_assert_eq!(out_act.len(), rows);
        let gq = layer.gate.quant();
        let uq = layer.up.quant();
        let threads = rayon::current_num_threads().max(1);
        let chunk = ((rows / (threads * 8)).clamp(8, 64) + 7) & !7;
        out_act
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(chunk_idx, output)| {
                let row_start = chunk_idx * chunk;
                let len = output.len();
                let mut up_buf = [0.0f32; 64];
                let mut off = 0;
                while off + 2 <= len {
                    let r0 = row_start + off;
                    let g = dot_activated_2x1(
                        gq,
                        self.tensor_row(&layer.gate, r0),
                        self.tensor_row(&layer.gate, r0 + 1),
                        input,
                        act_gate,
                    )
                    .expect("supported quantization validated at load");
                    let u = dot_activated_2x1(
                        uq,
                        self.tensor_row(&layer.up, r0),
                        self.tensor_row(&layer.up, r0 + 1),
                        input,
                        act_up,
                    )
                    .expect("supported quantization validated at load");
                    output[off] = g[0];
                    output[off + 1] = g[1];
                    up_buf[off] = u[0];
                    up_buf[off + 1] = u[1];
                    off += 2;
                }
                if off < len {
                    let row = row_start + off;
                    output[off] = dot_activated(gq, self.tensor_row(&layer.gate, row), input, act_gate)
                        .expect("supported quantization validated at load");
                    up_buf[off] = dot_activated(uq, self.tensor_row(&layer.up, row), input, act_up)
                        .expect("supported quantization validated at load");
                }
                silu_mul_in_place(output, &up_buf[..len]);
            });
    }

    /// Batched fused `silu(gate(x)) * up(x)` writing row-major `[ffn][t_count]`.
    pub(crate) fn ffn_gate_up_silu_batch_rm(
        &self,
        layer: &Layer,
        inputs: &[f32],
        acts_gate: &[QuantActivation],
        acts_up: &[QuantActivation],
        out_rm: &mut [f32],
    ) {
        let t_count = acts_gate.len();
        let rows = layer.gate.rows();
        let cols = layer.gate.cols();
        let gq = layer.gate.quant();
        let uq = layer.up.quant();
        let g_data = self.tensor_data(&layer.gate);
        let u_data = self.tensor_data(&layer.up);
        let g_stride = layer.gate.info.byte_len / rows.max(1);
        let u_stride = layer.up.info.byte_len / rows.max(1);
        debug_assert_eq!(inputs.len(), t_count * cols);
        debug_assert_eq!(out_rm.len(), rows * t_count);
        let chunk_rows = l2_chunk_rows(rows, g_stride);
        out_rm
            .par_chunks_mut(chunk_rows * t_count)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_rows;
                let local_rows = out_chunk.len() / t_count;
                dot_activated_gate_up_silu_all(
                    gq,
                    g_data,
                    g_stride,
                    uq,
                    u_data,
                    u_stride,
                    row_start,
                    local_rows,
                    inputs,
                    cols,
                    acts_gate,
                    acts_up,
                    out_chunk,
                )
                .expect("supported quantization validated at load");
            });
    }

    pub fn output_linear(&self, hidden: &[f32], logits: &mut [f32]) {
        if let Some(output) = &self.output {
            self.linear(output, hidden, logits);
        } else {
            self.linear(&self.token_embd, hidden, logits);
        }
    }
}

/// Chooses a multiple-of-16 (or even) row chunk size aligned with `UNPACK_BM=16`
/// so dynamic work-stealing stays balanced across heterogeneous P/E cores.
fn l2_chunk_rows(rows: usize, _row_bytes: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let target = rows / (threads * 8);
    if target >= 32 {
        32
    } else if target >= 16 {
        16
    } else {
        (target.max(4) + 1) & !1
    }
}

fn tensor(reader: &GgufReader, name: &str) -> Result<QuantTensor> {
    let info = reader
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?
        .clone();
    if !info.quant.is_supported() {
        bail!("tensor {name}: {} is not supported", info.quant);
    }
    Ok(QuantTensor { info })
}

fn vector(reader: &GgufReader, name: &str, expected: usize) -> Result<Vec<f32>> {
    let info = reader
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    if info.rows != 1
        || info.cols != expected
        || !matches!(info.quant, QuantType::F32 | QuantType::F16)
    {
        bail!("tensor {name}: expected {expected} F32/F16 values");
    }
    let mut output = vec![0.0; expected];
    dequantize_row(info.quant, reader.tensor_data(name)?, &mut output)?;
    Ok(output)
}

fn meta_usize(reader: &GgufReader, key: &str) -> Result<usize> {
    reader
        .metadata
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
        .with_context(|| format!("missing or invalid {key}"))
}

fn meta_f32(reader: &GgufReader, key: &str) -> Result<f32> {
    reader
        .metadata
        .get(key)
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .with_context(|| format!("missing or invalid {key}"))
}
