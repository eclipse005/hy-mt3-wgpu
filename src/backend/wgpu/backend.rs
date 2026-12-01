use std::sync::{mpsc, Arc};

use anyhow::{bail, Context, Result};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, MapMode};

use super::device::{storage_buffer, GpuOp, OpParams, WgpuCore};
use super::kv::KvCache;
use super::linear::WgpuLinear;
use crate::backend::Backend;
use crate::model::HunyuanDense;

/// 一次 forward_chunk 最多处理的 token 数：与 prefill GEMM 的 token tile 一致，
/// 这样一块正好一次 dispatch，不需要在 kernel 里再切 token。
/// 一次 forward_chunk 最多处理的 token 数。等于 4 个 GEMM token tile：
/// 每多一点都要重读全部权重，所以块越大越省带宽（L2 还能接住同一行块的重读）。
pub(super) const CHUNK: usize = (super::tiles::GEMM_TOKENS as usize) * 4;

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
    last_norm: Buffer,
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
    chunk: usize,
    step: usize,
    qkv_stride: usize,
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
        let cfg = &model.config;
        let chunk = CHUNK.min(capacity).max(1);
        let core = Arc::new(WgpuCore::new(
            adapter_name,
            capacity,
            cfg.head_dim,
            cfg.head_count,
            cfg.rope_theta,
            chunk,
        )?);
        // 走通用 kernel 的量化类型，单 token 成本高一个数量级：一块太大就会撞上
        // Windows 的 2 秒 TDR。判据必须看**模型里最慢的那份张量**——例如
        // 1.8B-Q4_K_M 的 attention 是 Q8_0（快），但 FFN 的 down 是 Q6_K（慢）。
        let fast_quant = |quant| match quant {
            crate::gguf::QuantType::Q8_0 => true,
            crate::gguf::QuantType::Q4_K => core.q4k_dp4a,
            crate::gguf::QuantType::Q6_K => core.q6k_dp4a,
            crate::gguf::QuantType::IQ2_S => core.iq2s_dp4a,
            crate::gguf::QuantType::IQ3_S => core.iq3s_dp4a,
            _ => false,
        };
        let all_fast = fast_quant(model.token_embd.quant())
            && model
                .output
                .as_ref()
                .map(|tensor| fast_quant(tensor.quant()))
                .unwrap_or(true)
            && model.layers.iter().all(|layer| {
                fast_quant(layer.q.quant())
                    && fast_quant(layer.k.quant())
                    && fast_quant(layer.v.quant())
                    && fast_quant(layer.o.quant())
                    && fast_quant(layer.gate.quant())
                    && fast_quant(layer.up.quant())
                    && fast_quant(layer.down.quant())
            });
        let step = if all_fast { chunk } else { chunk.min(16) };
        let hidden_stride = cfg.hidden_size * chunk;
        let hidden = [
            storage_buffer(
                &core.device,
                "hy-mt3-hidden-0",
                hidden_stride * 4,
                BufferUsages::COPY_DST,
            ),
            storage_buffer(
                &core.device,
                "hy-mt3-hidden-1",
                hidden_stride * 4,
                BufferUsages::COPY_DST,
            ),
        ];
        let norm = storage_buffer(
            &core.device,
            "hy-mt3-norm",
            hidden_stride * 4,
            BufferUsages::COPY_DST,
        );
        let last_norm = storage_buffer(
            &core.device,
            "hy-mt3-last-norm",
            cfg.hidden_size * 4,
            BufferUsages::COPY_DST,
        );
        let qkv_stride = (cfg.query_size() + cfg.kv_size() * 2) * chunk;
        let qkv = storage_buffer(
            &core.device,
            "hy-mt3-qkv",
            qkv_stride * 4,
            BufferUsages::COPY_DST,
        );
        let query = storage_buffer(
            &core.device,
            "hy-mt3-query",
            cfg.query_size() * chunk * 4,
            BufferUsages::COPY_DST,
        );
        let key = storage_buffer(
            &core.device,
            "hy-mt3-key",
            cfg.kv_size() * chunk * 4,
            BufferUsages::COPY_DST,
        );
        let attention = storage_buffer(
            &core.device,
            "hy-mt3-attention",
            cfg.query_size() * chunk * 4,
            BufferUsages::COPY_DST,
        );
        let projected = storage_buffer(
            &core.device,
            "hy-mt3-projected",
            hidden_stride * 4,
            BufferUsages::COPY_DST,
        );
        let gate_up = storage_buffer(
            &core.device,
            "hy-mt3-gate-up",
            cfg.feed_forward_size * 2 * chunk * 4,
            BufferUsages::COPY_DST,
        );
        let activated = storage_buffer(
            &core.device,
            "hy-mt3-activated",
            cfg.feed_forward_size * chunk * 4,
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
        let output = WgpuLinear::new(core.clone(), model, output_tensor, &last_norm, &logits, 1)?;
        // 流水线起点：output/token_embd 的 staging 写入已入队，立即 submit 让它开始
        // 上传，与 layer 0 的 CPU repack 重叠；不再阻塞等待。
        // prev_submit 记录“上一次 submit”的索引：任意时刻最多 1 层的上传在飞。
        let mut prev_submit: Option<wgpu::SubmissionIndex> = Some(core.queue.submit([]));
        let attn_norm = weight_buffer(&core, &model.layers[0].attn_norm);
        let initial_norm = core.op(
            "rms_norm",
            OpParams::full(
                cfg.hidden_size as u32,
                cfg.rms_norm_eps.to_bits(),
                0,
                0,
                0,
                0,
                cfg.hidden_size as u32,
                0,
            ),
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
                chunk,
            )?;
            let o = WgpuLinear::new(core.clone(), model, &layer.o, &attention, &projected, chunk)?;
            let gate_up_linear = WgpuLinear::new_fused(
                core.clone(),
                model,
                &[&layer.gate, &layer.up],
                &norm,
                &gate_up,
                chunk,
            )?;
            let down = WgpuLinear::new(
                core.clone(),
                model,
                &layer.down,
                &activated,
                &projected,
                chunk,
            )?;
            let q_norm = weight_buffer(&core, &layer.q_norm);
            let k_norm = weight_buffer(&core, &layer.k_norm);
            let ffn_norm = weight_buffer(&core, &layer.ffn_norm);
            let next_norm_data = model
                .layers
                .get(index + 1)
                .map(|next| &next.attn_norm)
                .unwrap_or(&model.output_norm);
            let next_norm = weight_buffer(&core, next_norm_data);
            let rope_q = core.op(
                "rope_norm",
                OpParams::full(
                    cfg.head_dim as u32 | ((cfg.head_count as u32) << 16),
                    0,
                    0,
                    cfg.rope_theta.to_bits(),
                    cfg.rms_norm_eps.to_bits(),
                    0,
                    qkv_stride as u32,
                    cfg.query_size() as u32,
                ),
                &qkv,
                &core.scratch,
                &q_norm,
                &query,
                &core.scratch_rw,
            );
            let rope_k = core.op(
                "rope_norm",
                OpParams::full(
                    cfg.head_dim as u32 | ((cfg.kv_head_count as u32) << 16),
                    0,
                    0,
                    cfg.rope_theta.to_bits(),
                    cfg.rms_norm_eps.to_bits(),
                    cfg.query_size() as u32,
                    qkv_stride as u32,
                    cfg.kv_size() as u32,
                ),
                &qkv,
                &core.scratch,
                &k_norm,
                &key,
                &core.scratch_rw,
            );
            let kv = KvCache::new(&core, cfg, capacity, &query, &key, &qkv, &attention)?;
            let residual_ffn = core.op(
                "residual_norm",
                OpParams::full(
                    cfg.hidden_size as u32,
                    cfg.rms_norm_eps.to_bits(),
                    0,
                    0,
                    0,
                    0,
                    cfg.hidden_size as u32,
                    0,
                ),
                &hidden[current],
                &projected,
                &ffn_norm,
                &hidden[next],
                &norm,
            );
            let residual_next = core.op(
                "residual_norm",
                OpParams::full(
                    cfg.hidden_size as u32,
                    cfg.rms_norm_eps.to_bits(),
                    0,
                    0,
                    0,
                    0,
                    cfg.hidden_size as u32,
                    0,
                ),
                &hidden[next],
                &projected,
                &next_norm,
                &hidden[current],
                &norm,
            );
            let silu = core.op(
                "silu_mul",
                OpParams::full(
                    cfg.feed_forward_size as u32,
                    0,
                    0,
                    0,
                    0,
                    cfg.feed_forward_size as u32,
                    cfg.feed_forward_size as u32,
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
            // 加载期 write_buffer 只进 staging，真正上传发生在下一次 submit。按层 submit
            // 一次，把 5 GB 权重拆成 32 份，避免单个 submit 卡住几秒撞上 Windows 2 秒
            // TDR（7B 模型此前就是被这一个提交打死的）。
            // 流水线：先等上一次 submit 完成（保证最多 1 层 staging 在飞，同时封顶
            // host 内存与 PCIe 队列深度），再 submit 本层——本层的 CPU repack 刚刚
            // 已经和上一层的 PCIe 上传重叠过了。
            if let Some(submission) = prev_submit.take() {
                core.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })?;
            }
            prev_submit = Some(core.queue.submit([]));
        }

        // 尾批（output / norm 等）仍需一次最终冲刷：先等最后一层的 submit 完成，
        // 再冲一次剩余 write_buffer 并等 GPU 空闲。
        if let Some(submission) = prev_submit.take() {
            core.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })?;
        }
        core.queue.submit([]);
        core.device.poll(wgpu::PollType::wait_indefinitely())?;

        Ok(Self {
            core,
            output,
            layers,
            initial_norm,
            hidden,
            norm,
            last_norm,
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
            chunk,
            step,
            qkv_stride: qkv_stride / chunk,
            position: 0,
        })
    }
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

impl WgpuBackend {
    fn report_profile(&self, labels: &[&'static str]) {
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let Some(profiler) = self.core.profiler.as_ref() else {
            return;
        };
        let readback = profiler.readback.clone();
        let (sender, receiver) = mpsc::channel();
        readback.slice(..).map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        if self
            .core
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .is_err()
        {
            return;
        }
        if !receiver.recv().map(|r| r.is_ok()).unwrap_or(false) {
            return;
        }
        let mapped = match readback.slice(..).get_mapped_range() {
            Ok(mapped) => mapped,
            Err(_) => return,
        };
        let stamps: Vec<u64> = bytemuck::cast_slice(&mapped[..]).to_vec();
        drop(mapped);
        readback.unmap();
        if ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut totals: Vec<(&'static str, f64)> = Vec::new();
        for (index, label) in labels.iter().enumerate() {
            let delta = stamps[index + 1].saturating_sub(stamps[index]) as f64 / 1e6;
            match totals.iter_mut().find(|(name, _)| name == label) {
                Some(entry) => entry.1 += delta,
                None => totals.push((label, delta)),
            }
        }
        let pass_ms = stamps[labels.len()].saturating_sub(stamps[0]) as f64 / 1e6;
        let sum: f64 = totals.iter().map(|(_, ms)| *ms).sum();
        println!(
            "--- HY_PROFILE: token pass {pass_ms:.3} ms (gaps {:.3} ms) ---",
            pass_ms - sum
        );
        totals.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (label, ms) in &totals {
            println!(
                "{label:>10}: {ms:8.3} ms  {:5.1}%  per_layer={:.3} ms",
                ms / pass_ms * 100.0,
                ms / self.layers.len() as f64
            );
        }
    }
}

impl Backend for WgpuBackend {
    fn name(&self) -> &str {
        &self.core.adapter_name
    }

    fn reset(&mut self) {
        self.position = 0;
    }

    fn chunk_size(&self) -> usize {
        self.step
    }

    fn forward_chunk(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
    ) -> Result<Vec<f32>> {
        if position != self.position {
            bail!(
                "WGPU backend expected position {}, got {position}",
                self.position
            );
        }
        if tokens.is_empty() || tokens.len() > self.chunk {
            bail!(
                "WGPU backend chunk must be in 1..={}, got {}",
                self.chunk,
                tokens.len()
            );
        }
        if position + tokens.len() > self.capacity {
            bail!("KV capacity {} exhausted", self.capacity);
        }
        let cfg = &model.config;
        let count = tokens.len();
        let hidden = cfg.hidden_size;
        let mut embeddings = vec![0.0f32; count * hidden];
        for (index, token) in tokens.iter().enumerate() {
            model.embedding(
                *token,
                &mut embeddings[index * hidden..(index + 1) * hidden],
            )?;
        }
        self.core
            .queue
            .write_buffer(&self.hidden[0], 0, bytemuck::cast_slice(&embeddings));

        const LAYER_LABELS: [&str; 10] = [
            "qkv", "rope_q", "rope_k", "kv", "o", "res_ffn", "gate_up", "silu", "down", "res_next",
        ];
        let mut labels: Vec<&'static str> = Vec::new();
        if self.core.profiler.is_some() {
            labels.push("init_norm");
            for _ in 0..self.layers.len() {
                labels.extend(LAYER_LABELS);
            }
            labels.push("output");
        }
        let mut tick = 0u32;
        let mut encoder =
            self.core
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hy-mt3-chunk-encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hy-mt3-chunk-pass"),
                timestamp_writes: None,
            });
            macro_rules! mark {
                () => {
                    if let Some(profiler) = self.core.profiler.as_ref() {
                        pass.write_timestamp(&profiler.queries, tick);
                        tick += 1;
                    }
                };
            }
            mark!();
            self.initial_norm.record_xy(&mut pass, 1, count as u32);
            for layer in &self.layers {
                mark!();
                layer.qkv.record(&mut pass, count);
                layer.rope_q.set_params(
                    &self.core,
                    OpParams::full(
                        cfg.head_dim as u32 | ((cfg.head_count as u32) << 16),
                        0,
                        position as u32,
                        cfg.rope_theta.to_bits(),
                        cfg.rms_norm_eps.to_bits(),
                        0,
                        self.qkv_stride as u32,
                        cfg.query_size() as u32,
                    ),
                );
                layer.rope_k.set_params(
                    &self.core,
                    OpParams::full(
                        cfg.head_dim as u32 | ((cfg.kv_head_count as u32) << 16),
                        0,
                        position as u32,
                        cfg.rope_theta.to_bits(),
                        cfg.rms_norm_eps.to_bits(),
                        cfg.query_size() as u32,
                        self.qkv_stride as u32,
                        cfg.kv_size() as u32,
                    ),
                );
                mark!();
                layer
                    .rope_q
                    .record_xy(&mut pass, cfg.head_count as u32, count as u32);
                mark!();
                layer
                    .rope_k
                    .record_xy(&mut pass, cfg.kv_head_count as u32, count as u32);
                mark!();
                layer.kv.record(&mut pass, &self.core, position, count);
                mark!();
                layer.o.record(&mut pass, count);
                mark!();
                layer.residual_ffn.record_xy(&mut pass, 1, count as u32);
                mark!();
                layer.gate_up.record(&mut pass, count);
                mark!();
                layer.silu.record_xy(
                    &mut pass,
                    (cfg.feed_forward_size as u32).div_ceil(64),
                    count as u32,
                );
                mark!();
                layer.down.record(&mut pass, count);
                mark!();
                layer.residual_next.record_xy(&mut pass, 1, count as u32);
            }
        }
        encoder.copy_buffer_to_buffer(
            &self.norm,
            ((count - 1) * hidden * 4) as u64,
            &self.last_norm,
            0,
            (hidden * 4) as u64,
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hy-mt3-output-pass"),
                timestamp_writes: None,
            });
            if let Some(profiler) = self.core.profiler.as_ref() {
                pass.write_timestamp(&profiler.queries, tick);
            }
            self.output.record(&mut pass, 1);
            if let Some(profiler) = self.core.profiler.as_ref() {
                pass.write_timestamp(&profiler.queries, tick + 1);
            }
        }
        let _ = tick;
        let profile_len = labels.len() as u32;
        if let Some(profiler) = self.core.profiler.as_ref() {
            encoder.resolve_query_set(&profiler.queries, 0..profile_len + 1, &profiler.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &profiler.resolve,
                0,
                &profiler.readback,
                0,
                (profile_len as u64 + 1) * 8,
            );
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
        self.position += count;
        if profile_len > 0 {
            self.report_profile(&labels);
        }
        Ok(logits)
    }

    fn forward_token(
        &mut self,
        model: &HunyuanDense,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>> {
        self.forward_chunk(model, &[token], position)
    }
}
