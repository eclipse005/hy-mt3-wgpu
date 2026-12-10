use std::sync::{mpsc, Arc};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, MapMode};

use super::device::{storage_buffer, GpuOp, OpParams, WgpuCore};
use super::kv::KvCache;
use super::linear::WgpuLinear;
use crate::backend::Backend;
use crate::gguf::QuantType;
use crate::model::{HunyuanDense, QuantTensor};

/// 一次 forward_chunk 最多处理的 token 数。等于 4 个 GEMM token tile（BT=64）：
/// 每多一点都要重读全部权重，所以块越大越省带宽（L2 还能接住同一行块的重读）。
/// 256 也让 132 token 级别的 7B prompt 不再切出 128+4 的尾块。
pub(super) const CHUNK: usize = (super::tiles::GEMM_K_TOKENS as usize) * 4;

/// silu→down / residual→gate_up・qkv 融合路径写入 activation_scratch 的激活格式。
#[derive(Clone, Copy, PartialEq, Eq)]
enum FusedAct {
    /// `silu_mul_q8_0` / `residual_norm_q8_0`（每 32 元素 12 u32）。
    Q8_0,
    /// `silu_mul_q8_k_q4k` / `residual_norm_q8_k_q4k`（Q4_K kernel 读 i32 bsum）。
    Q8KQ4K,
    /// `silu_mul_q8_k_nobsum` / `residual_norm_q8_k_nobsum`（Q6_K/IQ2_S/IQ3_S
    /// 的 dp4a kernel 不读 bsum）。
    Q8KNoBsum,
    /// dual-quant residual：K/IQ group 读 Q8_K，Q8_0 group 读独立 Q8_0 scratch。
    DualQ8KNoBsumQ8_0,
    DualQ8KQ4KQ8_0,
}

impl FusedAct {
    fn silu_entry(self) -> &'static str {
        match self {
            FusedAct::Q8_0 => "silu_mul_q8_0",
            FusedAct::Q8KQ4K => "silu_mul_q8_k_q4k",
            FusedAct::Q8KNoBsum => "silu_mul_q8_k_nobsum",
            FusedAct::DualQ8KNoBsumQ8_0 | FusedAct::DualQ8KQ4KQ8_0 => {
                unreachable!("dual-quant fusion is residual-only")
            }
        }
    }

    fn residual_entry(self) -> &'static str {
        match self {
            FusedAct::Q8_0 => "residual_norm_q8_0",
            FusedAct::Q8KQ4K => "residual_norm_q8_k_q4k",
            FusedAct::Q8KNoBsum => "residual_norm_q8_k_nobsum",
            FusedAct::DualQ8KNoBsumQ8_0 => "residual_norm_dual_q8_k_nobsum_q8_0",
            FusedAct::DualQ8KQ4KQ8_0 => "residual_norm_dual_q8_k_q4k_q8_0",
        }
    }

    /// silu 融合 kernel 的 x 维 workgroup 数。
    fn silu_blocks(self, ffn: u32) -> u32 {
        match self {
            FusedAct::Q8_0 => (ffn / 32).div_ceil(8),
            FusedAct::Q8KQ4K | FusedAct::Q8KNoBsum => ffn / 256,
            FusedAct::DualQ8KNoBsumQ8_0 | FusedAct::DualQ8KQ4KQ8_0 => {
                unreachable!("dual-quant fusion is residual-only")
            }
        }
    }
}

/// 该组张量能否走融合激活路径：全部张量共用同一种打包激活格式、列数满足
/// 打包对齐、设备支持对应 dp4a kernel（HY_NO_DP4A=1 / F32 / F16 / 混入
/// Q8_0 的混量化都返回 None）。Q8_K 家族（Q4_K/Q6_K/IQ2_S/IQ3_S）内部允许
/// 混合：打包布局同为 76 u32/sb（d + bsum 区 + qs），Q4_K 消费者读 bsum，
/// Q6_K/IQ2_S/IQ3_S 的 dp4a kernel 不读 bsum（忽略即可），所以只要任一张量
/// 是 Q4_K 就用写 bsum 的 Q8KQ4K 格式（如 7B-Q4_K_M 的 q/k=Q4_K + v=Q6_K）。
fn fused_act_kind(
    core: &WgpuCore,
    tensors: &[&QuantTensor],
    cols: usize,
    max_dim: Option<usize>,
    allow_dual: bool,
) -> Option<FusedAct> {
    // 空组退回未融合路径（all/any 对空切片的语义会误判为 NoBsum）。
    tensors.first()?;
    if max_dim.is_some_and(|max| cols > max) {
        return None;
    }
    let dp4a_enabled = |tensor: &QuantTensor| match tensor.quant() {
        QuantType::Q4_K => core.q4k_dp4a,
        QuantType::Q6_K => core.q6k_dp4a,
        QuantType::IQ2_S => core.iq2s_dp4a,
        QuantType::IQ3_S => core.iq3s_dp4a,
        _ => false,
    };
    if allow_dual && cols.is_multiple_of(256) {
        let has_q8_0 = tensors
            .iter()
            .any(|tensor| tensor.quant() == QuantType::Q8_0);
        let has_k = tensors.iter().any(|tensor| dp4a_enabled(tensor));
        let all_supported = tensors
            .iter()
            .all(|tensor| tensor.quant() == QuantType::Q8_0 || dp4a_enabled(tensor));
        if has_q8_0 && has_k && all_supported {
            return Some(
                if tensors
                    .iter()
                    .any(|tensor| tensor.quant() == QuantType::Q4_K)
                {
                    FusedAct::DualQ8KQ4KQ8_0
                } else {
                    FusedAct::DualQ8KNoBsumQ8_0
                },
            );
        }
    }
    if tensors
        .iter()
        .all(|tensor| tensor.quant() == QuantType::Q8_0)
    {
        return cols.is_multiple_of(32).then_some(FusedAct::Q8_0);
    }
    let dp4a_ok = tensors.iter().all(|tensor| dp4a_enabled(tensor));
    if !dp4a_ok || !cols.is_multiple_of(256) {
        return None;
    }
    let any_q4k = tensors
        .iter()
        .any(|tensor| tensor.quant() == QuantType::Q4_K);
    Some(if any_q4k {
        FusedAct::Q8KQ4K
    } else {
        FusedAct::Q8KNoBsum
    })
}

/// 与 `LinearGroup::new` 的共享 activation scratch 判定同一公式：容量装不下时
/// group 会退回私有 buffer，融合路径必须退回未融合（否则读到垃圾）。
fn fits_shared_scratch(
    core: &WgpuCore,
    tensors: &[&QuantTensor],
    scratch_bytes: usize,
    tokens: usize,
) -> bool {
    tensors
        .iter()
        .all(|tensor| activation_words(core, tensor, tokens) * 4 <= scratch_bytes)
}

struct GpuLayer {
    qkv: WgpuLinear,
    o: WgpuLinear,
    gate_up: WgpuLinear,
    down: WgpuLinear,
    kv: KvCache,
    rope_q: GpuOp,
    rope_kv: GpuOp,
    residual_ffn: GpuOp,
    residual_next: GpuOp,
    silu: GpuOp,
    /// 本层 qkv 直接读上一层 residual_next 写进 scratch 的打包激活。
    qkv_prequantized: bool,
    /// 本层 gate_up 直接读 residual_ffn（融合版）写进 scratch 的打包激活。
    gate_up_prequantized: bool,
    /// 本层 down 直接读 silu（融合版）写进 scratch 的打包激活。
    down_prequantized: bool,
    /// None = 未融合的 silu_mul（写 activated F32）。
    silu_fused: Option<FusedAct>,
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
    pub(super) attention: Buffer,
    projected: Buffer,
    gate_up: Buffer,
    activated: Buffer,
    _activation_scratch: Buffer,
    _q8_0_scratch: Buffer,
    logits: Buffer,
    readback: Buffer,
    /// 每块 forward 只写一次的共享 per-pass OpParams（所有层共用）。
    rope_q_params: Buffer,
    rope_kv_params: Buffer,
    attn_decode_params: Buffer,
    attn_prefill_params: Buffer,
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
        // `HY_DEBUG_PATHS=1` prints the prefill chunking this adapter got and
        // which dp4a pipelines were built — the numbers behind
        // `docs/macos-apple-silicon.md`.
        if std::env::var_os("HY_DEBUG_PATHS").is_some() {
            eprintln!(
                "hy: chunk={chunk} step={step} all_fast={all_fast} \
                 q4k_dp4a={} q6k_dp4a={}",
                core.q4k_dp4a, core.q6k_dp4a
            );
        }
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

        // 同一层内所有 linear group 在同一 compute pass 里顺序执行，全部共用
        // 一块 activation scratch：按「层张量 × chunk tokens」与「output × 1 token」
        // 的最大激活字数分配一次，免去每层每 group 一块（160+ 块、几百 MiB）。
        let output_tensor = model.output.as_ref().unwrap_or(&model.token_embd);
        let output_act_words = activation_words(&core, output_tensor, 1);
        let mut max_layer_act_words = 0usize;
        for layer in &model.layers {
            for tensor in [
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.o,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                max_layer_act_words = max_layer_act_words.max(activation_words(&core, tensor, 1));
            }
        }
        // output 以 tokens=1 运行，层张量以 tokens=chunk 运行。
        let act_scratch_bytes = (max_layer_act_words * chunk).max(output_act_words) * 4;
        let activation_scratch = storage_buffer(
            &core.device,
            "hy-mt3-activation-scratch",
            act_scratch_bytes,
            BufferUsages::COPY_DST,
        );

        // 逐层判定三处融合（与 LinearGroup::new 的共享 scratch 判定同一公式，
        // 容量不够时退回未融合路径）：silu→down、residual→gate_up、
        // residual→下一层 qkv。全部在构建层图之前一次性算出。
        let down_fused: Vec<Option<FusedAct>> = model
            .layers
            .iter()
            .map(|layer| {
                fused_act_kind(&core, &[&layer.down], cfg.feed_forward_size, None, false).filter(
                    |_| fits_shared_scratch(&core, &[&layer.down], act_scratch_bytes, chunk),
                )
            })
            .collect();
        let gate_up_fused: Vec<Option<FusedAct>> = model
            .layers
            .iter()
            .map(|layer| {
                if !cfg.hidden_size.is_multiple_of(256) {
                    return None;
                }
                fused_act_kind(
                    &core,
                    &[&layer.gate, &layer.up],
                    cfg.hidden_size,
                    Some(4096),
                    false,
                )
                .filter(|_| {
                    fits_shared_scratch(&core, &[&layer.gate, &layer.up], act_scratch_bytes, chunk)
                })
            })
            .collect();
        // next_qkv_fused[index] = Some(kind)：第 index 层的 residual_next 用融合版
        // 把打包激活写进 scratch，第 index+1 层的 qkv 直接读（record_prequantized）。
        // 最后一层永远是 None：residual_next 写 norm，喂 last_norm → output。
        let mut next_qkv_fused: Vec<Option<FusedAct>> = (0..model.layers.len())
            .map(|index| {
                let next = model.layers.get(index + 1)?;
                if !cfg.hidden_size.is_multiple_of(256) {
                    return None;
                }
                fused_act_kind(
                    &core,
                    &[&next.q, &next.k, &next.v],
                    cfg.hidden_size,
                    Some(4096),
                    true,
                )
            })
            .collect();
        let needs_q8_0_scratch = next_qkv_fused.iter().any(|kind| {
            matches!(
                kind,
                Some(FusedAct::DualQ8KNoBsumQ8_0 | FusedAct::DualQ8KQ4KQ8_0)
            )
        });
        let q8_0_scratch_bytes = if needs_q8_0_scratch {
            (cfg.hidden_size / 32 * 12) * chunk * 4
        } else {
            16
        };
        let q8_0_scratch = storage_buffer(
            &core.device,
            "hy-mt3-q8-0-scratch",
            q8_0_scratch_bytes,
            BufferUsages::COPY_DST,
        );
        for (index, kind) in next_qkv_fused.iter_mut().enumerate() {
            let Some(selected) = *kind else {
                continue;
            };
            let fits = match selected {
                FusedAct::DualQ8KNoBsumQ8_0 | FusedAct::DualQ8KQ4KQ8_0 => {
                    let next = &model.layers[index + 1];
                    let tensors = [&next.q, &next.k, &next.v];
                    let q8_0_fits = tensors.iter().all(|tensor| {
                        tensor.quant() != QuantType::Q8_0
                            || fits_shared_scratch(&core, &[*tensor], q8_0_scratch_bytes, chunk)
                    });
                    let k_fits = tensors.iter().all(|tensor| {
                        tensor.quant() == QuantType::Q8_0
                            || fits_shared_scratch(&core, &[*tensor], act_scratch_bytes, chunk)
                    });
                    q8_0_fits && k_fits
                }
                _ => fits_shared_scratch(
                    &core,
                    &[
                        &model.layers[index + 1].q,
                        &model.layers[index + 1].k,
                        &model.layers[index + 1].v,
                    ],
                    act_scratch_bytes,
                    chunk,
                ),
            };
            if !fits {
                *kind = None;
            }
        }

        // 全部层都融合 silu→down 时 activated 无人绑定，只留 16 字节占位
        //（7B 省 ~7-14 MiB VRAM）。
        let activated = if down_fused.iter().any(Option::is_none) {
            storage_buffer(
                &core.device,
                "hy-mt3-activated",
                cfg.feed_forward_size * chunk * 4,
                BufferUsages::COPY_DST,
            )
        } else {
            storage_buffer(&core.device, "hy-mt3-activated", 16, BufferUsages::COPY_DST)
        };

        let output = WgpuLinear::new_with_scratch(
            core.clone(),
            model,
            output_tensor,
            &last_norm,
            &logits,
            1,
            Some(&activation_scratch),
        )?;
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

        // 共享 per-pass OpParams：rope_q / rope_kv / attention(decode+prefill) 的
        // 参数在所有层完全相同（除 position / tokens，逐块只写一次），4 份 uniform
        // 让 32 层的 rope_q + rope_kv + kv.attention 全部共享。
        let qkv_token_stride = qkv_stride / chunk;
        let rope_q_params = core.create_op_params(OpParams::full(
            cfg.head_dim as u32 | ((cfg.head_count as u32) << 16),
            0,
            0,
            cfg.rope_theta.to_bits(),
            cfg.rms_norm_eps.to_bits(),
            0,
            qkv_token_stride as u32,
            cfg.query_size() as u32,
        ));
        let rope_kv_params = core.create_op_params(OpParams::full(
            cfg.head_dim as u32 | ((cfg.kv_head_count as u32) << 16),
            capacity as u32,
            0,
            cfg.query_size() as u32,
            cfg.rms_norm_eps.to_bits(),
            qkv_token_stride as u32,
            0,
            0,
        ));
        let attn_decode_params = core.create_op_params(OpParams::full(
            cfg.head_dim as u32,
            cfg.head_count as u32,
            cfg.kv_head_count as u32,
            capacity as u32,
            0,
            cfg.query_size() as u32,
            (cfg.head_count * capacity) as u32,
            0,
        ));
        let attn_prefill_params = core.create_op_params(OpParams::full(
            cfg.head_dim as u32,
            cfg.head_count as u32,
            cfg.kv_head_count as u32,
            capacity as u32,
            0,
            cfg.query_size() as u32,
            0,
            0,
        ));

        let mut layers = Vec::with_capacity(model.layers.len());
        // 上一层 residual_next 是否融合：决定本层 qkv 是否直接读 scratch 里的
        // 打包激活。第 0 层永远 false（读 initial_norm 写的 F32 norm）。
        let mut prev_res_fused = false;
        let mut prev_res_dual = false;
        for (index, layer) in model.layers.iter().enumerate() {
            let current = 0;
            let next = 1;
            let qkv_linear = WgpuLinear::new_fused_with_dual_scratch(
                core.clone(),
                model,
                &[&layer.q, &layer.k, &layer.v],
                &norm,
                &qkv,
                chunk,
                Some(&activation_scratch),
                prev_res_dual.then_some(&q8_0_scratch),
            )?;
            let o = WgpuLinear::new_with_scratch(
                core.clone(),
                model,
                &layer.o,
                &attention,
                &projected,
                chunk,
                Some(&activation_scratch),
            )?;
            let gate_up_linear = WgpuLinear::new_fused_with_scratch(
                core.clone(),
                model,
                &[&layer.gate, &layer.up],
                &norm,
                &gate_up,
                chunk,
                Some(&activation_scratch),
            )?;
            // 融合路径的 down 直接读 activation_scratch 里的打包激活；其
            // activation bind group（绑定 input）不再被 dispatch，绑一个
            // 16 字节占位避免与 binding 2 的共享 scratch 别名冲突。
            let down_input = if down_fused[index].is_some() {
                &core.dummy_u32
            } else {
                &activated
            };
            let down = WgpuLinear::new_with_scratch(
                core.clone(),
                model,
                &layer.down,
                down_input,
                &projected,
                chunk,
                Some(&activation_scratch),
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
            let rope_q = core.op_with_params(
                "rope_norm",
                rope_q_params.clone(),
                &qkv,
                &core.scratch,
                &q_norm,
                &query,
                &core.scratch_rw,
            );
            let kv = KvCache::new(
                &core,
                cfg,
                capacity,
                &query,
                &attn_decode_params,
                &attn_prefill_params,
                &attention,
            )?;
            // 融合版：K 过 RoPE+RMSNorm 后与 V 一起直接写进 kv_cache，
            // 省掉 key F32 中转与一次全局往返。
            let rope_kv = core.op_with_params(
                "rope_kv_write",
                rope_kv_params.clone(),
                &qkv,
                &core.scratch,
                &k_norm,
                kv.buffer(),
                &core.scratch_rw,
            );
            let residual_ffn = if let Some(kind) = gate_up_fused[index] {
                core.op(
                    kind.residual_entry(),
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
                    &activation_scratch,
                )
            } else {
                core.op(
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
                )
            };
            let residual_next = if let Some(kind) = next_qkv_fused[index] {
                let params = OpParams::full(
                    cfg.hidden_size as u32,
                    cfg.rms_norm_eps.to_bits(),
                    0,
                    0,
                    0,
                    0,
                    cfg.hidden_size as u32,
                    0,
                );
                match kind {
                    FusedAct::DualQ8KNoBsumQ8_0 | FusedAct::DualQ8KQ4KQ8_0 => core.op_dual(
                        kind.residual_entry(),
                        params,
                        &hidden[next],
                        &projected,
                        &next_norm,
                        &hidden[current],
                        &activation_scratch,
                        &q8_0_scratch,
                    ),
                    _ => core.op(
                        kind.residual_entry(),
                        params,
                        &hidden[next],
                        &projected,
                        &next_norm,
                        &hidden[current],
                        &activation_scratch,
                    ),
                }
            } else {
                core.op(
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
                )
            };
            let silu = if let Some(kind) = down_fused[index] {
                core.op(
                    kind.silu_entry(),
                    OpParams::full(cfg.feed_forward_size as u32, 0, 0, 0, 0, 0, 0, 0),
                    &gate_up,
                    &core.scratch,
                    &core.scratch,
                    &activation_scratch,
                    &core.scratch_rw,
                )
            } else {
                core.op(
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
                )
            };
            layers.push(GpuLayer {
                qkv: qkv_linear,
                o,
                gate_up: gate_up_linear,
                down,
                kv,
                rope_q,
                rope_kv,
                residual_ffn,
                residual_next,
                silu,
                qkv_prequantized: prev_res_fused,
                gate_up_prequantized: gate_up_fused[index].is_some(),
                down_prequantized: down_fused[index].is_some(),
                silu_fused: down_fused[index],
            });
            prev_res_fused = next_qkv_fused[index].is_some();
            prev_res_dual = matches!(
                next_qkv_fused[index],
                Some(FusedAct::DualQ8KNoBsumQ8_0 | FusedAct::DualQ8KQ4KQ8_0)
            );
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
            attention,
            projected,
            gate_up,
            activated,
            _activation_scratch: activation_scratch,
            _q8_0_scratch: q8_0_scratch,
            logits,
            readback,
            rope_q_params,
            rope_kv_params,
            attn_decode_params,
            attn_prefill_params,
            capacity,
            chunk,
            step,
            qkv_stride: qkv_stride / chunk,
            position: 0,
        })
    }
}

/// 该张量以 `tokens` 个 token 运行时 activation scratch 需要多少 u32 字。
fn activation_words(core: &WgpuCore, tensor: &crate::model::QuantTensor, tokens: usize) -> usize {
    let dp4a = match tensor.quant() {
        crate::gguf::QuantType::Q4_K => core.q4k_dp4a,
        crate::gguf::QuantType::Q6_K => core.q6k_dp4a,
        crate::gguf::QuantType::IQ2_S => core.iq2s_dp4a,
        crate::gguf::QuantType::IQ3_S => core.iq3s_dp4a,
        _ => false,
    };
    crate::backend::wgpu_activation::activation_words_for(tensor.quant(), tensor.cols(), dp4a)
        * tokens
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
    /// `forward_chunk` 的主体。`need_logits == false` 时（多 chunk prefill 的非尾块）
    /// 跳过 last_norm 拷贝、output（LM head）pass 和 logits 回读，只把主 pass 提交
    /// 并等待完成——省掉 LM head 全量权重扫描、一次 device→host 拷贝和一次 map
    /// 回读，同时保证每块都在自己的 TDR 窗口内结束。
    fn forward_chunk_inner(
        &mut self,
        model: &HunyuanDense,
        tokens: &[u32],
        position: usize,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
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
        if count >= 16 {
            // 多 token prefill 的 embedding 反量化按 token 并行（纯 CPU 读 mmap + 写本地 slot）。
            embeddings
                .par_chunks_mut(hidden)
                .zip(tokens.par_iter())
                .try_for_each(|(slot, &token)| model.embedding(token, slot))?;
        } else {
            for (index, token) in tokens.iter().enumerate() {
                model.embedding(
                    *token,
                    &mut embeddings[index * hidden..(index + 1) * hidden],
                )?;
            }
        }
        self.core
            .queue
            .write_buffer(&self.hidden[0], 0, bytemuck::cast_slice(&embeddings));

        // 共享 per-pass params：整个层循环里所有层共用这 4 份 uniform，每块只写
        // 一次（旧版是每层 4 次 set_params = 128 次 write_buffer / 块）。
        self.core.queue.write_buffer(
            &self.rope_q_params,
            0,
            bytemuck::bytes_of(&OpParams::full(
                cfg.head_dim as u32 | ((cfg.head_count as u32) << 16),
                0,
                position as u32,
                cfg.rope_theta.to_bits(),
                cfg.rms_norm_eps.to_bits(),
                0,
                self.qkv_stride as u32,
                cfg.query_size() as u32,
            )),
        );
        self.core.queue.write_buffer(
            &self.rope_kv_params,
            0,
            bytemuck::bytes_of(&OpParams::full(
                cfg.head_dim as u32 | ((cfg.kv_head_count as u32) << 16),
                self.capacity as u32,
                position as u32,
                cfg.query_size() as u32,
                cfg.rms_norm_eps.to_bits(),
                self.qkv_stride as u32,
                0,
                0,
            )),
        );
        if count > 1 {
            self.core.queue.write_buffer(
                &self.attn_prefill_params,
                0,
                bytemuck::bytes_of(&OpParams::full(
                    cfg.head_dim as u32,
                    cfg.head_count as u32,
                    cfg.kv_head_count as u32,
                    self.capacity as u32,
                    position as u32,
                    cfg.query_size() as u32,
                    count as u32,
                    0,
                )),
            );
        } else {
            self.core.queue.write_buffer(
                &self.attn_decode_params,
                0,
                bytemuck::bytes_of(&OpParams::full(
                    cfg.head_dim as u32,
                    cfg.head_count as u32,
                    cfg.kv_head_count as u32,
                    self.capacity as u32,
                    position as u32,
                    cfg.query_size() as u32,
                    (cfg.head_count * self.capacity) as u32,
                    0,
                )),
            );
        }

        const LAYER_LABELS: [&str; 10] = [
            "qkv", "rope_q", "rope_kv", "attn", "o", "res_ffn", "gate_up", "silu", "down",
            "res_next",
        ];
        let mut labels: Vec<&'static str> = Vec::new();
        if self.core.profiler.is_some() {
            labels.push("init_norm");
            for _ in 0..self.layers.len() {
                labels.extend(LAYER_LABELS);
            }
            if need_logits {
                labels.push("output");
            }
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
                if layer.qkv_prequantized {
                    // 上一层 residual_next 已把打包激活写进 scratch。
                    layer.qkv.record_prequantized(&mut pass, count);
                } else {
                    layer.qkv.record(&mut pass, count);
                }
                mark!();
                layer
                    .rope_q
                    .record_xy(&mut pass, cfg.head_count as u32, count as u32);
                mark!();
                layer
                    .rope_kv
                    .record_xy(&mut pass, cfg.kv_head_count as u32, count as u32);
                mark!();
                layer.kv.record(&mut pass, count);
                mark!();
                layer.o.record(&mut pass, count);
                mark!();
                layer.residual_ffn.record_xy(&mut pass, 1, count as u32);
                mark!();
                if layer.gate_up_prequantized {
                    layer.gate_up.record_prequantized(&mut pass, count);
                } else {
                    layer.gate_up.record(&mut pass, count);
                }
                mark!();
                let silu_blocks = match layer.silu_fused {
                    Some(kind) => kind.silu_blocks(cfg.feed_forward_size as u32),
                    None => (cfg.feed_forward_size as u32).div_ceil(64),
                };
                layer.silu.record_xy(&mut pass, silu_blocks, count as u32);
                mark!();
                if layer.down_prequantized {
                    layer.down.record_prequantized(&mut pass, count);
                } else {
                    layer.down.record(&mut pass, count);
                }
                mark!();
                layer.residual_next.record_xy(&mut pass, 1, count as u32);
            }
            if !need_logits {
                // 非尾块没有 output pass 补最后两个时间戳，在主 pass 末尾补一个，
                // 让 stamps[0..=labels.len()] 全部有效（report_profile 需要）。
                mark!();
            }
        }
        if need_logits {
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
        if need_logits {
            encoder.copy_buffer_to_buffer(
                &self.logits,
                0,
                &self.readback,
                0,
                (cfg.vocab_size * 4) as u64,
            );
        }
        let submission = self.core.queue.submit(Some(encoder.finish()));
        if need_logits {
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
            Ok(Some(logits))
        } else {
            // 非尾块也必须在本块内等待完成：多 chunk prompt 不把 >2s 的工作堆进
            // 同一个 Windows TDR 窗口。
            self.core.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })?;
            self.position += count;
            if profile_len > 0 {
                self.report_profile(&labels);
            }
            Ok(None)
        }
    }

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
        let logits = self.forward_chunk_inner(model, tokens, position, true)?;
        logits.ok_or_else(|| anyhow::anyhow!("forward_chunk produced no logits"))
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
        self.forward_chunk(model, &[token], position)
    }
}
