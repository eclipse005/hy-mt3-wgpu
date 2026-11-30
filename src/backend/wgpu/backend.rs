use std::sync::{mpsc, Arc};

use anyhow::{bail, Context, Result};
use wgpu::{BindingResource, Buffer, BufferDescriptor, BufferUsages, MapMode};

use super::device::{storage_buffer, GpuOp, OpParams, WgpuCore};
use super::kv::KvCache;
use super::linear::WgpuLinear;
use crate::backend::Backend;
use crate::model::HunyuanDense;

struct GpuLayer {
    qkv: WgpuLinear,
    o: WgpuLinear,
    gate_up: WgpuLinear,
    down: WgpuLinear,
    kv: KvCache,
    rope_q: GpuOp,
    rope_k: GpuOp,
    residual_ffn: GpuOp,
    residual_next: GpuOp,
    silu: GpuOp,
}

#[allow(dead_code)]
pub(crate) struct WgpuBackend {
    pub(super) core: Arc<WgpuCore>,
    output: WgpuLinear,
    layers: Vec<GpuLayer>,
    initial_norm: GpuOp,
    pub(super) hidden: [Buffer; 2],
    pub(super) norm: Buffer,
    qkv: Buffer,
    query: Buffer,
    key: Buffer,
    pub(super) attention: Buffer,
    projected: Buffer,
    gate_up: Buffer,
    activated: Buffer,
    logits: Buffer,
    readback: Buffer,
    capacity: usize,
    position: usize,
}

impl WgpuBackend {
    pub(crate) fn new(
        model: &HunyuanDense,
        capacity: usize,
        adapter_name: Option<&str>,
    ) -> Result<Self> {
        if capacity == 0 || capacity > model.config.context_length {
            bail!("KV capacity must be in 1..={}", model.config.context_length);
        }
        let core = Arc::new(WgpuCore::new(
            adapter_name,
            capacity,
            model.config.head_dim,
            model.config.head_count,
            model.config.rope_theta,
        )?);
        let cfg = &model.config;
        let hidden = [
            storage_buffer(
                &core.device,
                "hy-mt3-hidden-0",
                cfg.hidden_size * 4,
                BufferUsages::COPY_DST,
            ),
            storage_buffer(
                &core.device,
                "hy-mt3-hidden-1",
                cfg.hidden_size * 4,
                BufferUsages::COPY_DST,
            ),
        ];
        let norm = storage_buffer(
            &core.device,
            "hy-mt3-norm",
            cfg.hidden_size * 4,
            BufferUsages::COPY_DST,
        );
        let qkv = storage_buffer(
            &core.device,
            "hy-mt3-qkv",
            (cfg.query_size() + cfg.kv_size() * 2) * 4,
            BufferUsages::COPY_DST,
        );
        let query = storage_buffer(
            &core.device,
            "hy-mt3-query",
            cfg.query_size() * 4,
            BufferUsages::COPY_DST,
        );
        let key = storage_buffer(
            &core.device,
            "hy-mt3-key",
            cfg.kv_size() * 4,
            BufferUsages::COPY_DST,
        );
        let attention = storage_buffer(
            &core.device,
            "hy-mt3-attention",
            cfg.query_size() * 4,
            BufferUsages::COPY_DST,
        );
        let projected = storage_buffer(
            &core.device,
            "hy-mt3-projected",
            cfg.hidden_size * 4,
            BufferUsages::COPY_DST,
        );
        let gate_up = storage_buffer(
            &core.device,
            "hy-mt3-gate-up",
            cfg.feed_forward_size * 2 * 4,
            BufferUsages::COPY_DST,
        );
        let activated = storage_buffer(
            &core.device,
            "hy-mt3-activated",
            cfg.feed_forward_size * 4,
            BufferUsages::COPY_DST,
        );
        let logits = storage_buffer(
            &core.device,
            "hy-mt3-logits",
            cfg.vocab_size * 4,
            BufferUsages::COPY_SRC,
        );
        let readback = core.device.create_buffer(&BufferDescriptor {
            label: Some("hy-mt3-logits-readback"),
            size: (cfg.vocab_size * 4) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let output_tensor = model.output.as_ref().unwrap_or(&model.token_embd);
        let output = WgpuLinear::new(core.clone(), model, output_tensor, &norm, &logits)?;
        core.device.poll(wgpu::PollType::wait_indefinitely())?;
        let attn_norm = weight_buffer(&core, &model.layers[0].attn_norm);
        let initial_norm = core.op(
            "rms_norm",
            OpParams::new(cfg.hidden_size as u32, cfg.rms_norm_eps.to_bits(), 0, 0, 0),
            &hidden[0],
            &core.scratch,
            &attn_norm,
            &norm,
            &core.scratch_rw,
        );

        let mut layers = Vec::with_capacity(model.layers.len());
        for (index, layer) in model.layers.iter().enumerate() {
            let current = 0;
            let next = 1;
            let qkv_linear = WgpuLinear::new_fused(
                core.clone(),
                model,
                &[&layer.q, &layer.k, &layer.v],
                &norm,
                &qkv,
            )?;
            let o = WgpuLinear::new(core.clone(), model, &layer.o, &attention, &projected)?;
            let gate_up_linear = WgpuLinear::new_fused(
                core.clone(),
                model,
                &[&layer.gate, &layer.up],
                &norm,
                &gate_up,
            )?;
            let down = WgpuLinear::new(core.clone(), model, &layer.down, &activated, &projected)?;
            let q_norm = weight_buffer(&core, &layer.q_norm);
            let k_norm = weight_buffer(&core, &layer.k_norm);
            let ffn_norm = weight_buffer(&core, &layer.ffn_norm);
            let next_norm_data = model
                .layers
                .get(index + 1)
                .map(|next| &next.attn_norm)
                .unwrap_or(&model.output_norm);
            let next_norm = weight_buffer(&core, next_norm_data);
            let q_bytes = cfg.query_size() * 4;
            let kv_bytes = cfg.kv_size() * 4;
            let rope_q = core.op_bound(
                "rope_norm",
                OpParams::new(
                    cfg.head_dim as u32 | ((cfg.head_count as u32) << 16),
                    0,
                    0,
                    cfg.rope_theta.to_bits(),
                    cfg.rms_norm_eps.to_bits(),
                ),
                [
                    buffer_slice(&qkv, 0, q_bytes as u64),
                    core.scratch.as_entire_binding(),
                    q_norm.as_entire_binding(),
                    query.as_entire_binding(),
                    core.scratch_rw.as_entire_binding(),
                ],
            );
            let rope_k = core.op_bound(
                "rope_norm",
                OpParams::new(
                    cfg.head_dim as u32 | ((cfg.kv_head_count as u32) << 16),
                    0,
                    0,
                    cfg.rope_theta.to_bits(),
                    cfg.rms_norm_eps.to_bits(),
                ),
                [
                    buffer_slice(&qkv, q_bytes as u64, kv_bytes as u64),
                    core.scratch.as_entire_binding(),
                    k_norm.as_entire_binding(),
                    key.as_entire_binding(),
                    core.scratch_rw.as_entire_binding(),
                ],
            );
            let kv = KvCache::new(
                &core,
                cfg,
                capacity,
                &query,
                &key,
                buffer_slice(&qkv, (q_bytes + kv_bytes) as u64, kv_bytes as u64),
                &attention,
            )?;
            let residual_ffn = core.op(
                "residual_norm",
                OpParams::new(cfg.hidden_size as u32, cfg.rms_norm_eps.to_bits(), 0, 0, 0),
                &hidden[current],
                &projected,
                &ffn_norm,
                &hidden[next],
                &norm,
            );
            let residual_next = core.op(
                "residual_norm",
                OpParams::new(cfg.hidden_size as u32, cfg.rms_norm_eps.to_bits(), 0, 0, 0),
                &hidden[next],
                &projected,
                &next_norm,
                &hidden[current],
                &norm,
            );
            let silu = core.op(
                "silu_mul",
                OpParams::new(
                    cfg.feed_forward_size as u32,
                    cfg.feed_forward_size as u32,
                    0,
                    0,
                    0,
                ),
                &gate_up,
                &core.scratch,
                &core.scratch,
                &activated,
                &core.scratch_rw,
            );
            layers.push(GpuLayer {
                qkv: qkv_linear,
                o,
                gate_up: gate_up_linear,
                down,
                kv,
                rope_q,
                rope_k,
                residual_ffn,
                residual_next,
                silu,
            });
            core.device.poll(wgpu::PollType::wait_indefinitely())?;
        }

        Ok(Self {
            core,
            output,
            layers,
            initial_norm,
            hidden,
            norm,
            qkv,
            query,
            key,
            attention,
            projected,
            gate_up,
            activated,
            logits,
            readback,
            capacity,
            position: 0,
        })
    }
}

fn buffer_slice(buffer: &Buffer, offset: u64, size: u64) -> BindingResource<'_> {
    BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset,
        size: std::num::NonZero::new(size),
    })
}

fn weight_buffer(core: &WgpuCore, values: &[f32]) -> Buffer {
    let buffer = storage_buffer(
        &core.device,
        "hy-mt3-weight-vector",
        values.len() * 4,
        BufferUsages::COPY_DST,
    );
    core.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(values));
    buffer
}

impl Backend for WgpuBackend {
    fn name(&self) -> &str {
        &self.core.adapter_name
    }

    fn reset(&mut self) {
        self.position = 0;
    }

    fn forward_token(
        &mut self,
        model: &HunyuanDense,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>> {
        if position != self.position {
            bail!(
                "WGPU backend expected position {}, got {position}",
                self.position
            );
        }
        if position >= self.capacity {
            bail!("KV capacity {} exhausted", self.capacity);
        }
        let cfg = &model.config;
        let mut embedding = vec![0.0; cfg.hidden_size];
        model.embedding(token, &mut embedding)?;
        self.core
            .queue
            .write_buffer(&self.hidden[0], 0, bytemuck::cast_slice(&embedding));
        let mut encoder =
            self.core
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hy-mt3-token-encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hy-mt3-token-pass"),
                timestamp_writes: None,
            });
            self.initial_norm.record(&mut pass, 1);
            for layer in &self.layers {
                layer.qkv.record(&mut pass);
                layer.rope_q.set_params(
                    &self.core,
                    OpParams::new(
                        cfg.head_dim as u32 | ((cfg.head_count as u32) << 16),
                        0,
                        position as u32,
                        cfg.rope_theta.to_bits(),
                        cfg.rms_norm_eps.to_bits(),
                    ),
                );
                layer.rope_k.set_params(
                    &self.core,
                    OpParams::new(
                        cfg.head_dim as u32 | ((cfg.kv_head_count as u32) << 16),
                        0,
                        position as u32,
                        cfg.rope_theta.to_bits(),
                        cfg.rms_norm_eps.to_bits(),
                    ),
                );
                layer.rope_q.record(&mut pass, cfg.head_count as u32);
                layer.rope_k.record(&mut pass, cfg.kv_head_count as u32);
                layer.kv.record(&mut pass, &self.core, position);
                layer.o.record(&mut pass);
                layer.residual_ffn.record(&mut pass, 1);
                layer.gate_up.record(&mut pass);
                layer
                    .silu
                    .record(&mut pass, (cfg.feed_forward_size as u32).div_ceil(64));
                layer.down.record(&mut pass);
                layer.residual_next.record(&mut pass, 1);
            }
            self.output.record(&mut pass);
        }
        encoder.copy_buffer_to_buffer(
            &self.logits,
            0,
            &self.readback,
            0,
            (cfg.vocab_size * 4) as u64,
        );
        self.core.queue.submit(Some(encoder.finish()));
        let readback = self.readback.clone();
        let (sender, receiver) = mpsc::channel();
        readback.slice(..).map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.core.device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver
            .recv()
            .context("WGPU readback callback was dropped")??;
        let mapped = readback.slice(..).get_mapped_range()?;
        let logits = bytemuck::cast_slice(&mapped[..]).to_vec();
        drop(mapped);
        readback.unmap();
        self.position += 1;
        Ok(logits)
    }
}
