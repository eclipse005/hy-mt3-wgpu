use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::backend::{
    add_assign_f32, axpy_f32, dot_f32_slices, quantize_activation, quantize_q8_0_block_into,
    quantize_q8_k_block_into, rms_norm_f32, rms_norm_in_place_f32, rope_apply_lut,
    transpose_4x_f32_to_blocks, Backend, Q8_0Block, Q8_KBlock, QuantActivation,
};
use crate::gguf::QuantType;
use crate::model::HunyuanDense;

const CPU_CHUNK_SIZE: usize = 128;

fn cpu_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY_PROFILE").is_some())
}

thread_local! {
    static ATTN_SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static TRANSPOSE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn activation_kind(quant: QuantType) -> u8 {
    match quant {
        QuantType::F32 | QuantType::F16 => 0,
        QuantType::Q8_0 => 1,
        _ => 2,
    }
}

pub struct CpuBackend {
    capacity: usize,
    position: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    // Single-token decode scratch (also exposed to parity tests)
    hidden: Vec<f32>,
    norm: Vec<f32>,
    qkv: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    activated: Vec<f32>,
    // Lazily sized multi-token prefill scratch
    batch_hidden: Vec<f32>,
    batch_norm: Vec<f32>,
    batch_qkv_rm: Vec<f32>,
    batch_q: Vec<f32>,
    batch_k: Vec<f32>,
    batch_v: Vec<f32>,
    batch_attn: Vec<f32>,
    batch_proj_rm: Vec<f32>,
    batch_act_rm: Vec<f32>,
    batch_act: Vec<f32>,
}

impl CpuBackend {
    pub fn new(model: &HunyuanDense, capacity: usize) -> Result<Self> {
        if capacity == 0 || capacity > model.config.context_length {
            bail!("KV capacity must be in 1..={}", model.config.context_length);
        }
        let cfg = &model.config;
        let cache_len = cfg.kv_head_count * capacity * cfg.head_dim;
        let half = cfg.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|index| {
                1.0 / cfg
                    .rope_theta
                    .powf(2.0 * index as f32 / cfg.head_dim as f32)
            })
            .collect();
        let mut rope_cos = vec![0.0f32; capacity * half];
        let mut rope_sin = vec![0.0f32; capacity * half];
        for pos in 0..capacity {
            let p = pos as f32;
            let base = pos * half;
            for (i, freq) in inv_freq.iter().enumerate() {
                let (s, c) = (p * *freq).sin_cos();
                rope_sin[base + i] = s;
                rope_cos[base + i] = c;
            }
        }
        Ok(Self {
            capacity,
            position: 0,
            k_cache: vec![vec![0.0; cache_len]; cfg.block_count],
            v_cache: vec![vec![0.0; cache_len]; cfg.block_count],
            rope_cos,
            rope_sin,
            hidden: vec![0.0; cfg.hidden_size],
            norm: vec![0.0; cfg.hidden_size],
            qkv: vec![0.0; cfg.query_size() + 2 * cfg.kv_size()],
            attention: vec![0.0; cfg.query_size()],
            projected: vec![0.0; cfg.hidden_size],
            activated: vec![0.0; cfg.feed_forward_size],
            batch_hidden: Vec::new(),
            batch_norm: Vec::new(),
            batch_qkv_rm: Vec::new(),
            batch_q: Vec::new(),
            batch_k: Vec::new(),
            batch_v: Vec::new(),
            batch_attn: Vec::new(),
            batch_proj_rm: Vec::new(),
            batch_act_rm: Vec::new(),
            batch_act: Vec::new(),
        })
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(crate) fn debug_hidden(&self) -> &[f32] {
        &self.hidden
    }

    #[cfg(test)]
    pub(crate) fn debug_norm(&self) -> &[f32] {
        &self.norm
    }

    #[cfg(test)]
    pub(crate) fn debug_attention(&self) -> &[f32] {
        &self.attention
    }

    fn ensure_batch_buffers(&mut self, model: &HunyuanDense, t_count: usize) {
        let cfg = &model.config;
        let q_size = cfg.query_size();
        let kv_size = cfg.kv_size();
        let ensure = |buf: &mut Vec<f32>, len: usize| {
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
        };
        ensure(&mut self.batch_hidden, t_count * cfg.hidden_size);
        ensure(&mut self.batch_norm, t_count * cfg.hidden_size);
        ensure(&mut self.batch_qkv_rm, (q_size + 2 * kv_size) * t_count);
        ensure(&mut self.batch_q, t_count * q_size);
        ensure(&mut self.batch_k, t_count * kv_size);
        ensure(&mut self.batch_v, t_count * kv_size);
        ensure(&mut self.batch_attn, t_count * q_size);
        ensure(&mut self.batch_proj_rm, cfg.hidden_size * t_count);
        ensure(&mut self.batch_act_rm, cfg.feed_forward_size * t_count);
        ensure(&mut self.batch_act, t_count * cfg.feed_forward_size);
    }

    fn forward_token_inner(
        &mut self,
        model: &HunyuanDense,
        token: u32,
        position: usize,
        need_logits: bool,
    ) -> Result<Vec<f32>> {
        if position != self.position {
            bail!(
                "CPU backend expected position {}, got {position}",
                self.position
            );
        }
        if position >= self.capacity {
            bail!("KV capacity {} exhausted", self.capacity);
        }
        let cfg = &model.config;
        let q_size = cfg.query_size();
        let kv_size = cfg.kv_size();
        let half = cfg.head_dim / 2;
        let cos = &self.rope_cos[position * half..(position + 1) * half];
        let sin = &self.rope_sin[position * half..(position + 1) * half];
        let cache_stride = self.capacity * cfg.head_dim;

        model.embedding(token, &mut self.hidden)?;

        for (layer_index, layer) in model.layers.iter().enumerate() {
            rms_norm_f32(&self.hidden, &layer.attn_norm, cfg.rms_norm_eps, &mut self.norm);

            let q_kind = activation_kind(layer.q.quant());
            let k_kind = activation_kind(layer.k.quant());
            let v_kind = activation_kind(layer.v.quant());
            let act_q = quantize_activation(&self.norm, layer.q.quant())?;
            let act_k_owned = if k_kind == q_kind {
                None
            } else {
                Some(quantize_activation(&self.norm, layer.k.quant())?)
            };
            let act_k = act_k_owned.as_ref().unwrap_or(&act_q);
            let act_v_owned = if v_kind == q_kind || v_kind == k_kind {
                None
            } else {
                Some(quantize_activation(&self.norm, layer.v.quant())?)
            };
            let act_v = if v_kind == q_kind {
                &act_q
            } else if v_kind == k_kind {
                act_k
            } else {
                act_v_owned.as_ref().unwrap()
            };

            model.linear_qkv_prequantized(layer, &self.norm, &act_q, act_k, act_v, &mut self.qkv);
            let (query, kv_rest) = self.qkv.split_at_mut(q_size);
            let (key, value) = kv_rest.split_at_mut(kv_size);

            rope_apply_lut(query, cfg.head_count, cfg.head_dim, cos, sin);
            rope_apply_lut(key, cfg.kv_head_count, cfg.head_dim, cos, sin);
            for head in 0..cfg.head_count {
                let base = head * cfg.head_dim;
                rms_norm_in_place_f32(
                    &mut query[base..base + cfg.head_dim],
                    &layer.q_norm,
                    cfg.rms_norm_eps,
                );
            }
            for head in 0..cfg.kv_head_count {
                let base = head * cfg.head_dim;
                rms_norm_in_place_f32(
                    &mut key[base..base + cfg.head_dim],
                    &layer.k_norm,
                    cfg.rms_norm_eps,
                );
            }

            let k_layer = &mut self.k_cache[layer_index];
            let v_layer = &mut self.v_cache[layer_index];
            for head in 0..cfg.kv_head_count {
                let src = head * cfg.head_dim;
                let dst = head * cache_stride + position * cfg.head_dim;
                k_layer[dst..dst + cfg.head_dim].copy_from_slice(&key[src..src + cfg.head_dim]);
                v_layer[dst..dst + cfg.head_dim].copy_from_slice(&value[src..src + cfg.head_dim]);
            }

            attention(
                query,
                k_layer,
                v_layer,
                cfg.head_count,
                cfg.kv_head_count,
                cfg.head_dim,
                cache_stride,
                position,
                &mut self.attention,
            );

            let act_o = quantize_activation(&self.attention, layer.o.quant())?;
            model.linear_prequantized(&layer.o, &self.attention, &act_o, &mut self.projected);
            add_assign_f32(&mut self.hidden, &self.projected);

            rms_norm_f32(&self.hidden, &layer.ffn_norm, cfg.rms_norm_eps, &mut self.norm);
            let g_kind = activation_kind(layer.gate.quant());
            let u_kind = activation_kind(layer.up.quant());
            let act_gate = quantize_activation(&self.norm, layer.gate.quant())?;
            let act_up_owned = if u_kind == g_kind {
                None
            } else {
                Some(quantize_activation(&self.norm, layer.up.quant())?)
            };
            let act_up = act_up_owned.as_ref().unwrap_or(&act_gate);
            model.ffn_gate_up_silu_prequantized(
                layer,
                &self.norm,
                &act_gate,
                act_up,
                &mut self.activated,
            );

            let act_down = quantize_activation(&self.activated, layer.down.quant())?;
            model.linear_prequantized(&layer.down, &self.activated, &act_down, &mut self.projected);
            add_assign_f32(&mut self.hidden, &self.projected);
        }

        self.position += 1;
        if !need_logits {
            return Ok(Vec::new());
        }
        rms_norm_f32(&self.hidden, &model.output_norm, cfg.rms_norm_eps, &mut self.norm);
        let mut logits = vec![0.0; cfg.vocab_size];
        model.output_linear(&self.norm, &mut logits);
        Ok(logits)
    }

    fn forward_batch_subchunk(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
        need_logits: bool,
    ) -> Result<Vec<f32>> {
        let t_count = tokens.len();
        debug_assert!(t_count > 1 && t_count <= CPU_CHUNK_SIZE);
        let cfg = &model.config;
        let hidden = cfg.hidden_size;
        let ffn = cfg.feed_forward_size;
        let q_size = cfg.query_size();
        let kv_size = cfg.kv_size();
        let head_dim = cfg.head_dim;
        let half = head_dim / 2;
        let cache_stride = self.capacity * head_dim;

        self.ensure_batch_buffers(model, t_count);

        let profile = cpu_profile_enabled();
        let mut t_emb = 0.0f64;
        let mut t_qkv_q = 0.0f64;
        let mut t_qkv = 0.0f64;
        let mut t_qkv_post = 0.0f64;
        let mut t_attn = 0.0f64;
        let mut t_o_q = 0.0f64;
        let mut t_o = 0.0f64;
        let mut t_res_ffn = 0.0f64;
        let mut t_gate_up = 0.0f64;
        let mut t_act_tr = 0.0f64;
        let mut t_down = 0.0f64;
        let mut t_res_down = 0.0f64;
        let mut t_output = 0.0f64;

        let mark = || if profile { Some(Instant::now()) } else { None };
        let elapsed_ms = |s: Option<Instant>| s.map_or(0.0, |i| i.elapsed().as_secs_f64() * 1000.0);

        let s0 = mark();
        for (t, &token) in tokens.iter().enumerate() {
            model.embedding(token, &mut self.batch_hidden[t * hidden..(t + 1) * hidden])?;
        }
        t_emb += elapsed_ms(s0);

        for (layer_index, layer) in model.layers.iter().enumerate() {
            let b_hidden = &mut self.batch_hidden[..t_count * hidden];
            let b_norm = &mut self.batch_norm[..t_count * hidden];
            let b_qkv_rm = &mut self.batch_qkv_rm[..(q_size + 2 * kv_size) * t_count];
            let b_q = &mut self.batch_q[..t_count * q_size];
            let b_k = &mut self.batch_k[..t_count * kv_size];
            let b_v = &mut self.batch_v[..t_count * kv_size];
            let b_attn = &mut self.batch_attn[..t_count * q_size];
            let b_proj_rm = &mut self.batch_proj_rm[..hidden * t_count];
            let b_act_rm = &mut self.batch_act_rm[..ffn * t_count];
            let b_act = &mut self.batch_act[..t_count * ffn];

            // RMSNorm + quantize activations for QKV across all T tokens in parallel.
            let s = mark();
            let q_kind = activation_kind(layer.q.quant());
            let k_kind = activation_kind(layer.k.quant());
            let v_kind = activation_kind(layer.v.quant());
            let acts_q: Vec<QuantActivation> = b_hidden
                .par_chunks(hidden)
                .zip(b_norm.par_chunks_mut(hidden))
                .map(|(h, n)| {
                    rms_norm_f32(h, &layer.attn_norm, cfg.rms_norm_eps, n);
                    quantize_activation(n, layer.q.quant())
                        .expect("supported quantization validated at load")
                })
                .collect();
            let acts_k_owned = if k_kind == q_kind {
                None
            } else {
                Some(quantize_batch(b_norm, hidden, layer.k.quant()))
            };
            let acts_k = acts_k_owned.as_deref().unwrap_or(&acts_q);
            let acts_v_owned = if v_kind == q_kind || v_kind == k_kind {
                None
            } else {
                Some(quantize_batch(b_norm, hidden, layer.v.quant()))
            };
            let acts_v = if v_kind == q_kind {
                acts_q.as_slice()
            } else if v_kind == k_kind {
                acts_k
            } else {
                acts_v_owned.as_deref().unwrap()
            };
            t_qkv_q += elapsed_ms(s);

            // Fused batched QKV projection (1 Rayon dispatch, 8-token SIMD microkernel).
            let s = mark();
            model.linear_qkv_batch_rm(layer, b_norm, &acts_q, acts_k, acts_v, b_qkv_rm);
            t_qkv += elapsed_ms(s);

            // Transpose Q/K/V from row-major to token-major + apply RoPE + QK-norm in 1 pass.
            let s = mark();
            let q_rm = &b_qkv_rm[..q_size * t_count];
            let k_rm = &b_qkv_rm[q_size * t_count..(q_size + kv_size) * t_count];
            let v_rm = &b_qkv_rm[(q_size + kv_size) * t_count..];
            let rope_cos = &self.rope_cos;
            let rope_sin = &self.rope_sin;
            let threads = rayon::current_num_threads().max(1);
            let t_tile = (t_count / threads).clamp(1, 8);
            b_q.par_chunks_mut(t_tile * q_size)
                .zip(b_k.par_chunks_mut(t_tile * kv_size))
                .zip(b_v.par_chunks_mut(t_tile * kv_size))
                .enumerate()
                .for_each(|(tile_idx, ((q_chunk, k_chunk), v_chunk))| {
                    let t0 = tile_idx * t_tile;
                    let local_t = q_chunk.len() / q_size;
                    for r in 0..q_size {
                        let src = &q_rm[r * t_count + t0..r * t_count + t0 + local_t];
                        for k in 0..local_t {
                            q_chunk[k * q_size + r] = src[k];
                        }
                    }
                    for r in 0..kv_size {
                        let src_k = &k_rm[r * t_count + t0..r * t_count + t0 + local_t];
                        let src_v = &v_rm[r * t_count + t0..r * t_count + t0 + local_t];
                        for k in 0..local_t {
                            k_chunk[k * kv_size + r] = src_k[k];
                            v_chunk[k * kv_size + r] = src_v[k];
                        }
                    }
                    for k in 0..local_t {
                        let pos = position + t0 + k;
                        let cos = &rope_cos[pos * half..(pos + 1) * half];
                        let sin = &rope_sin[pos * half..(pos + 1) * half];
                        let qt = &mut q_chunk[k * q_size..(k + 1) * q_size];
                        let kt = &mut k_chunk[k * kv_size..(k + 1) * kv_size];
                        rope_apply_lut(qt, cfg.head_count, head_dim, cos, sin);
                        rope_apply_lut(kt, cfg.kv_head_count, head_dim, cos, sin);
                        for head in 0..cfg.head_count {
                            let base = head * head_dim;
                            rms_norm_in_place_f32(
                                &mut qt[base..base + head_dim],
                                &layer.q_norm,
                                cfg.rms_norm_eps,
                            );
                        }
                        for head in 0..cfg.kv_head_count {
                            let base = head * head_dim;
                            rms_norm_in_place_f32(
                                &mut kt[base..base + head_dim],
                                &layer.k_norm,
                                cfg.rms_norm_eps,
                            );
                        }
                    }
                });

            // Write K and V for all T tokens into KV cache (parallel across KV heads).
            let k_layer = &mut self.k_cache[layer_index];
            let v_layer = &mut self.v_cache[layer_index];
            k_layer
                .par_chunks_mut(cache_stride)
                .zip(v_layer.par_chunks_mut(cache_stride))
                .enumerate()
                .for_each(|(head, (kh, vh))| {
                    let dst_base = position * head_dim;
                    for t in 0..t_count {
                        let src = t * kv_size + head * head_dim;
                        let dst = dst_base + t * head_dim;
                        kh[dst..dst + head_dim].copy_from_slice(&b_k[src..src + head_dim]);
                        vh[dst..dst + head_dim].copy_from_slice(&b_v[src..src + head_dim]);
                    }
                });
            t_qkv_post += elapsed_ms(s);

            // Batched causal attention across T tokens.
            let s = mark();
            attention_batch(
                b_q,
                k_layer,
                v_layer,
                cfg.head_count,
                cfg.kv_head_count,
                head_dim,
                cache_stride,
                position,
                t_count,
                b_attn,
            );
            t_attn += elapsed_ms(s);

            // O projection + fused transpose-residual-add + FFN norm + quantize.
            let s = mark();
            let acts_o = quantize_batch(b_attn, q_size, layer.o.quant());
            t_o_q += elapsed_ms(s);

            let s = mark();
            model.linear_batch_rm(&layer.o, b_attn, &acts_o, b_proj_rm);
            t_o += elapsed_ms(s);

            let s = mark();
            let g_kind = activation_kind(layer.gate.quant());
            let u_kind = activation_kind(layer.up.quant());
            let acts_gate = add_residual_norm_quantize_batch(
                b_proj_rm,
                b_hidden,
                b_norm,
                hidden,
                t_count,
                &layer.ffn_norm,
                cfg.rms_norm_eps,
                layer.gate.quant(),
            );
            let acts_up_owned = if u_kind == g_kind {
                None
            } else {
                Some(quantize_batch(b_norm, hidden, layer.up.quant()))
            };
            let acts_up = acts_up_owned.as_deref().unwrap_or(&acts_gate);
            t_res_ffn += elapsed_ms(s);

            // Fused batched gate_up + silu_mul (1 Rayon dispatch, zero gate/up buffers).
            let s = mark();
            model.ffn_gate_up_silu_batch_rm(layer, b_norm, &acts_gate, acts_up, b_act_rm);
            t_gate_up += elapsed_ms(s);

            // Fused transpose + quantize for down projection (1 pass, L2-hot).
            let s = mark();
            let acts_down = if activation_kind(layer.down.quant()) == 0 {
                transpose_row_to_token(b_act_rm, b_act, ffn, t_count);
                quantize_batch(b_act, ffn, layer.down.quant())
            } else {
                transpose_and_quantize_batch(b_act_rm, ffn, t_count, layer.down.quant())
            };
            t_act_tr += elapsed_ms(s);

            // Down projection + transpose-residual-add.
            let s = mark();
            model.linear_batch_rm(&layer.down, b_act, &acts_down, b_proj_rm);
            t_down += elapsed_ms(s);

            let s = mark();
            add_transpose_rm_to_tm(b_proj_rm, b_hidden, hidden, t_count);
            t_res_down += elapsed_ms(s);
        }

        self.position += t_count;
        let logits = if need_logits {
            let s = mark();
            let last_hidden = &self.batch_hidden[(t_count - 1) * hidden..t_count * hidden];
            rms_norm_f32(last_hidden, &model.output_norm, cfg.rms_norm_eps, &mut self.norm);
            let mut logits = vec![0.0; cfg.vocab_size];
            model.output_linear(&self.norm, &mut logits);
            t_output += elapsed_ms(s);
            logits
        } else {
            Vec::new()
        };

        if profile {
            let total = t_emb
                + t_qkv_q
                + t_qkv
                + t_qkv_post
                + t_attn
                + t_o_q
                + t_o
                + t_res_ffn
                + t_gate_up
                + t_act_tr
                + t_down
                + t_res_down
                + t_output;
            eprintln!(
                "--- HY_PROFILE(cpu chunk={t_count}, pos={position}): {total:.1} ms ---\n  gate_up={t_gate_up:.1} down={t_down:.1} qkv={t_qkv:.1} o={t_o:.1} attn={t_attn:.1} output={t_output:.1}\n  qkv_q={t_qkv_q:.1} qkv_post={t_qkv_post:.1} o_q={t_o_q:.1} res_ffn={t_res_ffn:.1} act_tr_q={t_act_tr:.1} res_down={t_res_down:.1} emb={t_emb:.1}"
            );
        }
        Ok(logits)
    }

    fn forward_chunk_inner(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
        need_logits: bool,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("cannot forward an empty chunk");
        }
        if position != self.position {
            bail!(
                "CPU backend expected position {}, got {position}",
                self.position
            );
        }
        if position + tokens.len() > self.capacity {
            bail!("KV capacity {} exhausted", self.capacity);
        }

        let mut logits = Vec::new();
        let mut offset = 0;
        while offset < tokens.len() {
            let end = (offset + CPU_CHUNK_SIZE).min(tokens.len());
            let sub = &tokens[offset..end];
            let is_last = end == tokens.len();
            let want = need_logits && is_last;
            if sub.len() == 1 {
                logits = self.forward_token_inner(model, sub[0], position + offset, want)?;
            } else {
                logits = self.forward_batch_subchunk(model, sub, position + offset, want)?;
            }
            offset = end;
        }
        Ok(logits)
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn reset(&mut self) {
        // Every token overwrites its own KV slot before `attention`/`attention_batch`
        // reads `0..=position`, so zeroing the full KV buffer on reset is unnecessary.
        self.position = 0;
    }

    fn chunk_size(&self) -> usize {
        CPU_CHUNK_SIZE
    }

    fn forward_chunk(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
    ) -> Result<Vec<f32>> {
        self.forward_chunk_inner(model, tokens, position, true)
    }

    fn forward_chunk_no_logits(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
    ) -> Result<()> {
        let _ = self.forward_chunk_inner(model, tokens, position, false)?;
        Ok(())
    }

    fn forward_token(
        &mut self,
        model: &HunyuanDense,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>> {
        self.forward_token_inner(model, token, position, true)
    }
}

fn quantize_batch(inputs: &[f32], cols: usize, quant: QuantType) -> Vec<QuantActivation> {
    inputs
        .par_chunks(cols)
        .map(|row| {
            quantize_activation(row, quant).expect("supported quantization validated at load")
        })
        .collect()
}

fn transpose_and_quantize_batch(
    src_rm: &[f32],
    rows: usize,
    t_count: usize,
    quant: QuantType,
) -> Vec<QuantActivation> {
    debug_assert_eq!(src_rm.len(), rows * t_count);
    let t_tile = if t_count >= 16 { 4 } else { 1 };
    let tiles = t_count.div_ceil(t_tile);
    let block_len = quant.block_len();
    // Quantize block-by-block (256 floats for Q8_K, 32 for Q8_0) so the transposed
    // buffer stays 4 KiB (100% L1D-hot) instead of spilling 224 KiB to L2.
    if block_len == 256 || block_len == 32 {
        return (0..tiles)
            .into_par_iter()
            .flat_map(|tile_idx| {
                let t0 = tile_idx * t_tile;
                let local_t = (t_count - t0).min(t_tile);
                let n_blocks = rows / block_len;
                let mut tmp = [[0.0f32; 256]; 4];
                if block_len == 256 {
                    let mut outs: Vec<Vec<Q8_KBlock>> =
                        (0..local_t).map(|_| vec![Q8_KBlock::ZERO; n_blocks]).collect();
                    for b in 0..n_blocks {
                        let r0 = b * 256;
                        if local_t == 4 {
                            transpose_4x_f32_to_blocks(src_rm, r0, t_count, t0, 256, &mut tmp);
                        } else {
                            for j in 0..256 {
                                let base = (r0 + j) * t_count + t0;
                                for k in 0..local_t {
                                    tmp[k][j] = src_rm[base + k];
                                }
                            }
                        }
                        for k in 0..local_t {
                            quantize_q8_k_block_into(&tmp[k], &mut outs[k][b]);
                        }
                    }
                    outs.into_iter().map(QuantActivation::Q8_K).collect::<Vec<_>>()
                } else {
                    let mut outs: Vec<Vec<Q8_0Block>> =
                        (0..local_t).map(|_| vec![Q8_0Block::ZERO; n_blocks]).collect();
                    for b in 0..n_blocks {
                        let r0 = b * 32;
                        if local_t == 4 {
                            transpose_4x_f32_to_blocks(src_rm, r0, t_count, t0, 32, &mut tmp);
                        } else {
                            for j in 0..32 {
                                let base = (r0 + j) * t_count + t0;
                                for k in 0..local_t {
                                    tmp[k][j] = src_rm[base + k];
                                }
                            }
                        }
                        for k in 0..local_t {
                            let block32: &[f32; 32] = (&tmp[k][..32]).try_into().unwrap();
                            quantize_q8_0_block_into(block32, &mut outs[k][b]);
                        }
                    }
                    outs.into_iter().map(QuantActivation::Q8_0).collect::<Vec<_>>()
                }
            })
            .collect();
    }
    (0..tiles)
        .into_par_iter()
        .flat_map(|tile_idx| {
            let t0 = tile_idx * t_tile;
            let local_t = (t_count - t0).min(t_tile);
            let need = local_t * rows;
            TRANSPOSE_SCRATCH.with(|cell| {
                let mut local_tm = cell.borrow_mut();
                if local_tm.len() < need {
                    local_tm.resize(need, 0.0);
                }
                let buf = &mut local_tm[..need];
                for r in 0..rows {
                    let src_row = &src_rm[r * t_count + t0..r * t_count + t0 + local_t];
                    for k in 0..local_t {
                        buf[k * rows + r] = src_row[k];
                    }
                }
                let mut acts = Vec::with_capacity(local_t);
                for k in 0..local_t {
                    acts.push(
                        quantize_activation(&buf[k * rows..(k + 1) * rows], quant)
                            .expect("supported quantization validated at load"),
                    );
                }
                acts
            })
        })
        .collect()
}

fn transpose_row_to_token(src_rm: &[f32], dst_tm: &mut [f32], rows: usize, t_count: usize) {
    debug_assert_eq!(src_rm.len(), rows * t_count);
    debug_assert_eq!(dst_tm.len(), t_count * rows);
    let threads = rayon::current_num_threads().max(1);
    let t_tile = (t_count / threads).clamp(1, 8);
    dst_tm
        .par_chunks_mut(t_tile * rows)
        .enumerate()
        .for_each(|(tile_idx, dst_chunk)| {
            let t0 = tile_idx * t_tile;
            let local_t = dst_chunk.len() / rows;
            for r in 0..rows {
                let src_row = &src_rm[r * t_count + t0..r * t_count + t0 + local_t];
                for k in 0..local_t {
                    dst_chunk[k * rows + r] = src_row[k];
                }
            }
        });
}

fn add_transpose_rm_to_tm(src_rm: &[f32], dst_tm: &mut [f32], rows: usize, t_count: usize) {
    debug_assert_eq!(src_rm.len(), rows * t_count);
    debug_assert_eq!(dst_tm.len(), t_count * rows);
    let threads = rayon::current_num_threads().max(1);
    let t_tile = (t_count / threads).clamp(1, 8);
    dst_tm
        .par_chunks_mut(t_tile * rows)
        .enumerate()
        .for_each(|(tile_idx, dst_chunk)| {
            let t0 = tile_idx * t_tile;
            let local_t = dst_chunk.len() / rows;
            for r in 0..rows {
                let src_row = &src_rm[r * t_count + t0..r * t_count + t0 + local_t];
                for k in 0..local_t {
                    dst_chunk[k * rows + r] += src_row[k];
                }
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn add_residual_norm_quantize_batch(
    proj_rm: &[f32],
    hidden_tm: &mut [f32],
    norm_tm: &mut [f32],
    hidden: usize,
    t_count: usize,
    weight: &[f32],
    eps: f32,
    quant: QuantType,
) -> Vec<QuantActivation> {
    debug_assert_eq!(proj_rm.len(), hidden * t_count);
    debug_assert_eq!(hidden_tm.len(), t_count * hidden);
    debug_assert_eq!(norm_tm.len(), t_count * hidden);
    let threads = rayon::current_num_threads().max(1);
    let t_tile = (t_count / threads).clamp(1, 8);
    hidden_tm
        .par_chunks_mut(t_tile * hidden)
        .zip(norm_tm.par_chunks_mut(t_tile * hidden))
        .enumerate()
        .flat_map(|(tile_idx, (h_chunk, n_chunk))| {
            let t0 = tile_idx * t_tile;
            let local_t = h_chunk.len() / hidden;
            for r in 0..hidden {
                let src_row = &proj_rm[r * t_count + t0..r * t_count + t0 + local_t];
                for k in 0..local_t {
                    h_chunk[k * hidden + r] += src_row[k];
                }
            }
            let mut acts = Vec::with_capacity(local_t);
            for k in 0..local_t {
                let h = &h_chunk[k * hidden..(k + 1) * hidden];
                let n = &mut n_chunk[k * hidden..(k + 1) * hidden];
                rms_norm_f32(h, weight, eps, n);
                acts.push(
                    quantize_activation(n, quant)
                        .expect("supported quantization validated at load"),
                );
            }
            acts
        })
        .collect()
}

#[inline]
#[allow(dead_code)]
pub(super) fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

#[allow(dead_code)]
pub(super) fn rms_norm(input: &[f32], weight: &[f32], eps: f32, output: &mut [f32]) {
    rms_norm_f32(input, weight, eps, output);
}

#[allow(dead_code)]
pub(super) fn rms_norm_in_place(input: &mut [f32], weight: &[f32], eps: f32) {
    rms_norm_in_place_f32(input, weight, eps);
}

#[allow(dead_code)]
pub(super) fn rope(
    input: &mut [f32],
    heads: usize,
    head_dim: usize,
    position: usize,
    inv_freq: &[f32],
) {
    let half = head_dim / 2;
    let pos = position as f32;
    for head in 0..heads {
        let base = head * head_dim;
        for index in 0..half {
            let angle = pos * inv_freq[index];
            let (sin, cos) = angle.sin_cos();
            let left = input[base + index];
            let right = input[base + index + half];
            input[base + index] = left * cos - right * sin;
            input[base + index + half] = right * cos + left * sin;
        }
    }
}

#[inline]
fn attend_head(
    q_head: &[f32],
    k_head_cache: &[f32],
    v_head_cache: &[f32],
    head_dim: usize,
    seq_len: usize,
    scale: f32,
    out: &mut [f32],
) {
    ATTN_SCORES.with(|cell| {
        let mut scores = cell.borrow_mut();
        if scores.len() < seq_len {
            scores.resize(seq_len, 0.0);
        }
        let scores_slice = &mut scores[..seq_len];
        let mut max = f32::NEG_INFINITY;
        for (index, score) in scores_slice.iter_mut().enumerate() {
            let key_base = index * head_dim;
            let s = dot_f32_slices(q_head, &k_head_cache[key_base..key_base + head_dim]) * scale;
            *score = s;
            if s > max {
                max = s;
            }
        }
        let mut sum = 0.0f32;
        for score in scores_slice.iter_mut() {
            let e = (*score - max).exp();
            *score = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        out.fill(0.0);
        for (index, &score) in scores_slice.iter().enumerate() {
            let weight = score * inv;
            let value_base = index * head_dim;
            axpy_f32(out, weight, &v_head_cache[value_base..value_base + head_dim]);
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    query: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    head_count: usize,
    kv_head_count: usize,
    head_dim: usize,
    cache_stride: usize,
    position: usize,
    output: &mut [f32],
) {
    let group = head_count / kv_head_count;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let seq_len = position + 1;
    output
        .par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(head, out)| {
            let kv_head = head / group;
            let query_base = head * head_dim;
            let cache_base = kv_head * cache_stride;
            let cache_len = seq_len * head_dim;
            attend_head(
                &query[query_base..query_base + head_dim],
                &key_cache[cache_base..cache_base + cache_len],
                &value_cache[cache_base..cache_base + cache_len],
                head_dim,
                seq_len,
                scale,
                out,
            );
        });
}

#[allow(clippy::too_many_arguments)]
fn attention_batch(
    queries: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    head_count: usize,
    kv_head_count: usize,
    head_dim: usize,
    cache_stride: usize,
    start_position: usize,
    t_count: usize,
    output: &mut [f32],
) {
    let group = head_count / kv_head_count;
    let query_size = head_count * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let threads = rayon::current_num_threads().max(1);

    if t_count >= threads {
        // One task per token: iterates GQA heads together so each KV head slice
        // stays L1/L2-hot across all `group` query heads.
        output
            .par_chunks_mut(query_size)
            .enumerate()
            .for_each(|(t, out_t)| {
                let seq_len = start_position + t + 1;
                let cache_len = seq_len * head_dim;
                let q_t = &queries[t * query_size..(t + 1) * query_size];
                for kv_head in 0..kv_head_count {
                    let cache_base = kv_head * cache_stride;
                    let k_slice = &key_cache[cache_base..cache_base + cache_len];
                    let v_slice = &value_cache[cache_base..cache_base + cache_len];
                    for g in 0..group {
                        let head = kv_head * group + g;
                        let hbase = head * head_dim;
                        attend_head(
                            &q_t[hbase..hbase + head_dim],
                            k_slice,
                            v_slice,
                            head_dim,
                            seq_len,
                            scale,
                            &mut out_t[hbase..hbase + head_dim],
                        );
                    }
                }
            });
    } else {
        // Small batch: parallelize across every `(token, head)` pair.
        output
            .par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(idx, out)| {
                let t = idx / head_count;
                let head = idx % head_count;
                let kv_head = head / group;
                let seq_len = start_position + t + 1;
                let cache_base = kv_head * cache_stride;
                let cache_len = seq_len * head_dim;
                let q_base = t * query_size + head * head_dim;
                attend_head(
                    &queries[q_base..q_base + head_dim],
                    &key_cache[cache_base..cache_base + cache_len],
                    &value_cache[cache_base..cache_base + cache_len],
                    head_dim,
                    seq_len,
                    scale,
                    out,
                );
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_and_add_transpose_are_exact() {
        let rows = 37;
        let t_count = 13;
        let src: Vec<f32> = (0..rows * t_count)
            .map(|i| ((i * 29) % 101) as f32 - 50.0)
            .collect();
        let mut dst = vec![0.0f32; t_count * rows];
        transpose_row_to_token(&src, &mut dst, rows, t_count);
        for t in 0..t_count {
            for r in 0..rows {
                assert_eq!(dst[t * rows + r], src[r * t_count + t]);
            }
        }
        let mut acc = vec![2.5f32; t_count * rows];
        add_transpose_rm_to_tm(&src, &mut acc, rows, t_count);
        for t in 0..t_count {
            for r in 0..rows {
                assert_eq!(acc[t * rows + r], 2.5 + src[r * t_count + t]);
            }
        }
    }

    #[test]
    #[ignore = "requires local Hy-MT3 GGUF models"]
    fn forward_chunk_matches_forward_token() {
        let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf").unwrap();
        let tokens = [1u32, 234, 5678, 910, 42, 777, 1024, 33, 8888, 15, 99, 300, 12];
        let mut single = CpuBackend::new(&model, 64).unwrap();
        let mut expected = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            expected = single.forward_token(&model, tok, pos).unwrap();
        }

        // Also test multi-chunk (no_logits + final chunk)
        let mut chunked = CpuBackend::new(&model, 64).unwrap();
        chunked
            .forward_chunk_no_logits(&model, &tokens[..5], 0)
            .unwrap();
        let actual = chunked.forward_chunk(&model, &tokens[5..], 5).unwrap();
        assert_eq!(expected.len(), actual.len());
        let mut max_diff = 0.0f32;
        for (e, a) in expected.iter().zip(&actual) {
            max_diff = max_diff.max((e - a).abs());
        }
        assert!(
            max_diff < 2e-3,
            "forward_chunk vs forward_token max logit diff = {max_diff}"
        );
        // Verify subsequent decode token after chunked prefill also matches!
        let next_expected = single.forward_token(&model, 555, tokens.len()).unwrap();
        let next_actual = chunked.forward_token(&model, 555, tokens.len()).unwrap();
        let mut next_diff = 0.0f32;
        for (e, a) in next_expected.iter().zip(&next_actual) {
            next_diff = next_diff.max((e - a).abs());
        }
        assert!(
            next_diff < 2e-3,
            "post-chunk decode max logit diff = {next_diff}"
        );
    }
}
