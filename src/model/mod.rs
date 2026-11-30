use std::path::Path;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::backend::{dequantize_row, dot_activated, quantize_activation};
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
        debug_assert_eq!(input.len(), tensor.cols());
        debug_assert_eq!(out.len(), tensor.rows());
        let activation = quantize_activation(input, tensor.quant())
            .expect("supported quantization validated at load");
        let threads = rayon::current_num_threads().max(1);
        let chunk = (tensor.rows() / (threads * 4)).clamp(1, 512);
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(chunk_index, output)| {
                let row_start = chunk_index * chunk;
                for (offset, value) in output.iter_mut().enumerate() {
                    let row = row_start + offset;
                    *value = dot_activated(
                        tensor.quant(),
                        self.tensor_row(tensor, row),
                        input,
                        &activation,
                    )
                    .expect("supported quantization validated at load");
                }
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
