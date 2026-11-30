use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::backend::Backend;
use crate::model::HunyuanDense;

pub struct CpuBackend {
    capacity: usize,
    position: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    inv_freq: Vec<f32>,
    hidden: Vec<f32>,
    norm: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    activated: Vec<f32>,
}

impl CpuBackend {
    pub fn new(model: &HunyuanDense, capacity: usize) -> Result<Self> {
        if capacity == 0 || capacity > model.config.context_length {
            bail!("KV capacity must be in 1..={}", model.config.context_length);
        }
        let cfg = &model.config;
        let cache_len = cfg.kv_head_count * capacity * cfg.head_dim;
        let inv_freq = (0..cfg.head_dim / 2)
            .map(|index| {
                1.0 / cfg
                    .rope_theta
                    .powf(2.0 * index as f32 / cfg.head_dim as f32)
            })
            .collect();
        Ok(Self {
            capacity,
            position: 0,
            k_cache: vec![vec![0.0; cache_len]; cfg.block_count],
            v_cache: vec![vec![0.0; cache_len]; cfg.block_count],
            inv_freq,
            hidden: vec![0.0; cfg.hidden_size],
            norm: vec![0.0; cfg.hidden_size],
            query: vec![0.0; cfg.query_size()],
            key: vec![0.0; cfg.kv_size()],
            value: vec![0.0; cfg.kv_size()],
            attention: vec![0.0; cfg.query_size()],
            projected: vec![0.0; cfg.hidden_size],
            gate: vec![0.0; cfg.feed_forward_size],
            up: vec![0.0; cfg.feed_forward_size],
            activated: vec![0.0; cfg.feed_forward_size],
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
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn reset(&mut self) {
        self.position = 0;
        for cache in self.k_cache.iter_mut().chain(self.v_cache.iter_mut()) {
            cache.fill(0.0);
        }
    }

    fn forward_token(
        &mut self,
        model: &HunyuanDense,
        token: u32,
        position: usize,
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
        model.embedding(token, &mut self.hidden)?;

        for (layer_index, layer) in model.layers.iter().enumerate() {
            rms_norm(
                &self.hidden,
                &layer.attn_norm,
                cfg.rms_norm_eps,
                &mut self.norm,
            );
            model.linear(&layer.q, &self.norm, &mut self.query);
            model.linear(&layer.k, &self.norm, &mut self.key);
            model.linear(&layer.v, &self.norm, &mut self.value);

            rope(
                &mut self.query,
                cfg.head_count,
                cfg.head_dim,
                position,
                &self.inv_freq,
            );
            rope(
                &mut self.key,
                cfg.kv_head_count,
                cfg.head_dim,
                position,
                &self.inv_freq,
            );
            for head in 0..cfg.head_count {
                let base = head * cfg.head_dim;
                rms_norm_in_place(
                    &mut self.query[base..base + cfg.head_dim],
                    &layer.q_norm,
                    cfg.rms_norm_eps,
                );
            }
            for head in 0..cfg.kv_head_count {
                let base = head * cfg.head_dim;
                rms_norm_in_place(
                    &mut self.key[base..base + cfg.head_dim],
                    &layer.k_norm,
                    cfg.rms_norm_eps,
                );
            }

            let cache_stride = self.capacity * cfg.head_dim;
            for head in 0..cfg.kv_head_count {
                let src = head * cfg.head_dim;
                let dst = head * cache_stride + position * cfg.head_dim;
                self.k_cache[layer_index][dst..dst + cfg.head_dim]
                    .copy_from_slice(&self.key[src..src + cfg.head_dim]);
                self.v_cache[layer_index][dst..dst + cfg.head_dim]
                    .copy_from_slice(&self.value[src..src + cfg.head_dim]);
            }
            attention(
                &self.query,
                &self.k_cache[layer_index],
                &self.v_cache[layer_index],
                cfg.head_count,
                cfg.kv_head_count,
                cfg.head_dim,
                cache_stride,
                position,
                &mut self.attention,
            );

            model.linear(&layer.o, &self.attention, &mut self.projected);
            for (hidden, projected) in self.hidden.iter_mut().zip(&self.projected) {
                *hidden += *projected;
            }

            rms_norm(
                &self.hidden,
                &layer.ffn_norm,
                cfg.rms_norm_eps,
                &mut self.norm,
            );
            model.linear(&layer.gate, &self.norm, &mut self.gate);
            model.linear(&layer.up, &self.norm, &mut self.up);
            self.activated
                .par_iter_mut()
                .zip(&self.gate)
                .zip(&self.up)
                .for_each(|((out, gate), up)| {
                    *out = silu(*gate) * *up;
                });
            model.linear(&layer.down, &self.activated, &mut self.projected);
            for (hidden, projected) in self.hidden.iter_mut().zip(&self.projected) {
                *hidden += *projected;
            }
        }

        rms_norm(
            &self.hidden,
            &model.output_norm,
            cfg.rms_norm_eps,
            &mut self.norm,
        );
        let mut logits = vec![0.0; cfg.vocab_size];
        model.output_linear(&self.norm, &mut logits);
        self.position += 1;
        Ok(logits)
    }
}

#[inline]
pub(super) fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

pub(super) fn rms_norm(input: &[f32], weight: &[f32], eps: f32, output: &mut [f32]) {
    let sum: f32 = input.iter().map(|value| value * value).sum();
    let inv = 1.0 / (sum / input.len() as f32 + eps).sqrt();
    for ((out, value), weight) in output.iter_mut().zip(input).zip(weight) {
        *out = *value * inv * *weight;
    }
}

pub(super) fn rms_norm_in_place(input: &mut [f32], weight: &[f32], eps: f32) {
    let sum: f32 = input.iter().map(|value| value * value).sum();
    let inv = 1.0 / (sum / input.len() as f32 + eps).sqrt();
    for (value, weight) in input.iter_mut().zip(weight) {
        *value *= inv * *weight;
    }
}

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
    output
        .par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(head, out)| {
            let kv_head = head / group;
            let query_base = head * head_dim;
            let cache_base = kv_head * cache_stride;
            let mut scores = vec![0.0f32; position + 1];
            let mut max = f32::NEG_INFINITY;
            for (index, score) in scores.iter_mut().enumerate() {
                let key_base = cache_base + index * head_dim;
                let mut dot = 0.0;
                for dim in 0..head_dim {
                    dot += query[query_base + dim] * key_cache[key_base + dim];
                }
                *score = dot * scale;
                max = max.max(*score);
            }
            let mut sum = 0.0;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            let inv = 1.0 / sum;
            out.fill(0.0);
            for (index, score) in scores.iter().enumerate() {
                let weight = *score * inv;
                let value_base = cache_base + index * head_dim;
                for dim in 0..head_dim {
                    out[dim] += weight * value_cache[value_base + dim];
                }
            }
        });
}
