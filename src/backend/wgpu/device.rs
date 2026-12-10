use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::{
    Adapter, Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferDescriptor, BufferUsages, ComputePass, ComputePipeline, ComputePipelineDescriptor,
    Device, DeviceDescriptor, Instance, InstanceDescriptor, PipelineLayoutDescriptor, Queue,
    ShaderSource,
};

use super::super::wgpu_activation;
use super::super::wgpu_ops;
use super::super::wgpu_shader;
use super::tiles::MAX_SPLIT_K;
use crate::gguf::{QuantType, IQ2S_GRID, IQ3S_GRID};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct OpParams {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
}

impl OpParams {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn full(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32) -> Self {
        Self {
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            h,
        }
    }

    #[cfg(test)]
    pub(super) fn new(a: u32, b: u32, c: u32, d: u32, e: u32) -> Self {
        Self {
            a,
            b,
            c,
            d,
            e,
            f: 0,
            g: 0,
            h: 0,
        }
    }
}

pub(super) struct GpuOp {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

impl GpuOp {
    pub(super) fn record_xy(&self, pass: &mut ComputePass<'_>, x: u32, y: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
}

pub(super) struct Profiler {
    pub(super) queries: wgpu::QuerySet,
    pub(super) resolve: Buffer,
    pub(super) readback: Buffer,
}

#[allow(dead_code)]
pub(super) struct WgpuCore {
    pub(super) profiler: Option<Profiler>,
    pub(super) device: Device,
    pub(super) queue: Queue,
    pub(super) linear_layout: BindGroupLayout,
    pub(super) linear_pipelines: HashMap<QuantType, ComputePipeline>,
    /// 只有 Q8_0 GEMM 需要 dp4a；设备不支持时为 None，所有 token 数都走标量 kernel。
    pub(super) q4k_dp4a: bool,
    pub(super) q6k_dp4a: bool,
    pub(super) iq2s_dp4a: bool,
    pub(super) iq3s_dp4a: bool,
    pub(super) gemm_pipeline: Option<ComputePipeline>,
    pub(super) gemm_q4k_pipeline: Option<ComputePipeline>,
    pub(super) gemm_q6k_pipeline: Option<ComputePipeline>,
    pub(super) gemm_iq2s_pipeline: Option<ComputePipeline>,
    pub(super) gemm_iq3s_pipeline: Option<ComputePipeline>,
    /// 小批量多 token（MMVQ）pipeline：与 GEMM 同一 bind group layout，
    /// 2..=MMVQ_MAX_TOKENS 个 token 或 GEMM 主块后的尾 token 用。
    pub(super) mmvq_q8_pipeline: Option<ComputePipeline>,
    pub(super) mmvq_q4k_pipeline: Option<ComputePipeline>,
    pub(super) mmvq_q6k_pipeline: Option<ComputePipeline>,
    pub(super) mmvq_iq2s_pipeline: Option<ComputePipeline>,
    pub(super) mmvq_iq3s_pipeline: Option<ComputePipeline>,
    pub(super) reduce_layout: BindGroupLayout,
    pub(super) reduce_pipeline: ComputePipeline,
    pub(super) split_k_scratch: Buffer,
    /// 设备支持可移植的 subgroup 归约（Features::SUBGROUP + subgroup 尺寸在
    /// 16..=64），且未被 HY_NO_SUBGROUP=1 关闭。控制 ops / decode / MMVQ shader
    /// 的 subgroup 变体选择。
    pub(super) subgroups: bool,
    pub(super) activation_layout: BindGroupLayout,
    pub(super) activation_pipelines: HashMap<QuantType, ComputePipeline>,
    pub(super) ops_layout: BindGroupLayout,
    pub(super) ops_pipelines: HashMap<&'static str, ComputePipeline>,
    pub(super) tables: Buffer,
    /// 非 Q8_0 的 linear 用不到 scales binding，绑一个 16 字节占位。
    pub(super) dummy_u32: Buffer,
    pub(super) rope_table: Buffer,
    pub(super) scratch: Buffer,
    pub(super) scratch_rw: Buffer,
    /// HY_NO_GEMM=1：prefill 也固定走 decode kernel。WgpuCore::new 里读一次，
    /// 省掉每次 dispatch 都去查环境变量。
    pub(super) no_gemm: bool,
    /// HY_NO_SPLITK=1：关掉 Split-K 分片与归约。
    pub(super) no_splitk: bool,
    pub(super) adapter_name: String,
}

/// 本平台的原生 compute 后端，优先级从高到低。
///
/// 刻意不含 `Gl`：Windows 上 GL 后端是 WGL，光是建 `Instance` 就会起一个隐藏
/// 窗口线程，并把 `opengl32.dll` 连同厂商的 **OpenGL** ICD（例如 Intel 的
/// `igxelpgicd64.dll`）载进进程——即使后续什么都不驱动它。`Device`/`Queue`
/// 持有 `wgpu_core::Global`，一个没用上的 GL 实例会跟着进程活到底，最后在
/// `LdrShutdownProcess` 里卸载自家的 ICD 时崩溃。GL 只在 fallback 层出现。
fn primary_backends() -> &'static [wgpu::Backend] {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        // 这两个系统上 Metal 就是系统的 compute API；Vulkan 需要兼容层。
        &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// 最后一层兜底后端：原生层没有硬件 GPU 时才会探测。
fn fallback_backends() -> &'static [wgpu::Backend] {
    &[wgpu::Backend::Gl]
}

/// 一层探测：按顺序尝试的后端，每个后端各自一个单后端 `wgpu::Instance`。
#[derive(Debug, PartialEq, Eq)]
struct BackendTier {
    backends: &'static [wgpu::Backend],
}

/// 探测计划：原生后端层在前，fallback 层在后。纯函数，没有 GPU 也能测。
fn backend_plan() -> Vec<BackendTier> {
    vec![
        BackendTier {
            backends: primary_backends(),
        },
        BackendTier {
            backends: fallback_backends(),
        },
    ]
}

/// Discrete 优先，其次集成、虚拟，最后 CPU：解码是延迟敏感的，最快的设备
/// 比最先枚举到的那个更值。
fn device_type_rank(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

/// 是否为真实 GPU 硬件（软件光栅化器的 `Cpu` 不算）。
fn is_real_gpu(device_type: wgpu::DeviceType) -> bool {
    matches!(
        device_type,
        wgpu::DeviceType::DiscreteGpu
            | wgpu::DeviceType::IntegratedGpu
            | wgpu::DeviceType::VirtualGpu
    )
}

/// 在只初始化 `backend` 这一个后端的 `Instance` 里枚举它的 adapter。
///
/// Instance 和 adapters 一起返回：`Adapter` 必须比枚举它的驱动上下文活得短，
/// 把 Instance 交出去（而不是塞进某个长寿命结构）才能让落选的后端在下一个后端
/// 初始化之前就被析构。
fn probe_backend(backend: wgpu::Backend) -> (Instance, Vec<Adapter>) {
    let mut descriptor = InstanceDescriptor::new_without_display_handle();
    descriptor.backends = Backends::from(backend);
    let backends = descriptor.backends;
    let instance = Instance::new(descriptor);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// 过滤 + 排序一个后端的 adapter 列表：`query` 是名字子串，结果按
/// [`device_type_rank`] 最好的在前。
fn ranked_adapters(adapters: Vec<Adapter>, query: Option<&str>) -> Vec<Adapter> {
    let mut adapters: Vec<_> = adapters
        .into_iter()
        .filter(|adapter| match query {
            None => true,
            Some(query) => adapter.get_info().name.to_lowercase().contains(query),
        })
        .collect();
    adapters.sort_by_key(|adapter| device_type_rank(adapter.get_info().device_type));
    adapters
}

/// 按 [`backend_plan`] 逐层探测，返回选中的 adapter 连同枚举出它的那个单后端
/// `Instance`。
///
/// 一层只要给出硬件 GPU 就立刻返回，所以原生层有 GPU 的机器永远不会初始化
/// fallback 层——也就永远不会载入 GL/WGL 的 OpenGL ICD。原生层只有软件 adapter
/// 时，按后端优先级留下第一个这样的后端里排名最好的那个，再去 fallback 层碰一次
/// 运气；那边只有硬件 GPU 才值得换掉它，软件 adapter 一律不算数——那种机器应该
/// 走 CPU 后端，而不是留一个用不上的 GL 实例压在进程里。
fn select_adapter(adapter_name: Option<&str>) -> Option<(Instance, Adapter)> {
    let query = adapter_name.map(str::to_lowercase);
    let mut software: Option<(Instance, Adapter)> = None;
    for (tier_index, tier) in backend_plan().into_iter().enumerate() {
        for backend in tier.backends {
            let (instance, adapters) = probe_backend(*backend);
            let Some(adapter) = ranked_adapters(adapters, query.as_deref())
                .into_iter()
                .next()
            else {
                // 空手而归：在下一个后端建 Instance 之前就把它（以及它初始化过
                // 的驱动状态）丢掉。
                drop(instance);
                continue;
            };
            if is_real_gpu(adapter.get_info().device_type) {
                return Some((instance, adapter));
            }
            // 软件 adapter：留作最后的兜底，但要继续往后找真 GPU。
            if tier_index == 0 && software.is_none() {
                software = Some((instance, adapter));
            }
        }
    }
    software
}

/// 计划的可读形式，例如 `Vulkan/Metal, then Gl`。
fn plan_label(plan: &[BackendTier]) -> String {
    plan.iter()
        .map(|tier| {
            tier.backends
                .iter()
                .map(|backend| format!("{backend:?}"))
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect::<Vec<_>>()
        .join(", then ")
}

/// 计划里的每个后端都没给出可用 adapter。
fn no_adapter(adapter_name: Option<&str>) -> anyhow::Error {
    let plan = plan_label(&backend_plan());
    match adapter_name {
        Some(name) => anyhow::anyhow!("no wgpu adapter matching {name:?} (probed {plan})"),
        None => anyhow::anyhow!("no wgpu hardware adapter found (probed {plan})"),
    }
}

impl WgpuCore {
    pub(super) fn new(
        adapter_name: Option<&str>,
        capacity: usize,
        head_dim: usize,
        head_count: usize,
        rope_theta: f32,
        chunk: usize,
    ) -> Result<Self> {
        // 一个后端一个 Instance，只保留胜出者的：`_probe` 是枚举出 adapter 的
        // 那个单后端 Instance，`Device` 共享它的 `wgpu_core::Global`，所以它跟着
        // device 活着，不会多留一个未使用的后端。
        let (_probe, adapter) =
            select_adapter(adapter_name).ok_or_else(|| no_adapter(adapter_name))?;
        let info = adapter.get_info();
        let profile = std::env::var_os("HY_PROFILE").is_some();
        let no_gemm = std::env::var_os("HY_NO_GEMM").is_some();
        let no_splitk = std::env::var_os("HY_NO_SPLITK").is_some();
        // 可移植 subgroup 归约探测： Features::SUBGROUP 且 subgroup 尺寸落在
        // 16..=64（我们的 XOR 归约掩码最高到 16、slot 合并循环假设 num_sgs <=
        // WG_SIZE/16）。wgpu 30 的 Limits 没有 min/max_subgroup_size 字段，尺寸
        // 在 AdapterInfo 上；required_limits 无需额外字段。
        let adapter_features = adapter.features();
        // wgpu reports Metal's subgroup range conservatively as 4..64, so the
        // portable `min >= 16` gate disabled every subgroup kernel on Apple
        // silicon even though a simdgroup is 32 lanes wide. `HY_SUBGROUPS=1`
        // opts in on such adapters (the shuffles used are deltas 1..8, which
        // stay inside any 8-lane-or-wider subgroup).
        let subgroup_override = std::env::var_os("HY_SUBGROUPS").is_some();
        let subgroups = std::env::var_os("HY_NO_SUBGROUP").is_none()
            && adapter_features.contains(wgpu::Features::SUBGROUP)
            && ((info.subgroup_min_size >= 16 && info.subgroup_max_size <= 64)
                || subgroup_override);
        let mut required_features = wgpu::Features::empty();
        if profile {
            required_features |=
                wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        }
        if subgroups {
            required_features |= wgpu::Features::SUBGROUP;
        }
        let adapter_limits = adapter.limits();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(1024 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(1024 * 1024 * 1024),
            max_immediate_size: adapter_limits.max_immediate_size.min(128),
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup
                .min(1024),
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x.min(1024),
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .min(48 * 1024),
            max_compute_workgroups_per_dimension: adapter_limits
                .max_compute_workgroups_per_dimension,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("hy-mt3-wgpu"),
            required_features,
            required_limits: limits,
            ..Default::default()
        }))?;
        device.on_uncaptured_error(Arc::new(|error| {
            eprintln!("wgpu uncaptured error: {error:?}")
        }));

        let linear_layout = storage_layout(&device, "hy-mt3-linear-layout", 6, &[3]);
        let linear_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("hy-mt3-linear-pipeline-layout"),
            bind_group_layouts: &[Some(&linear_layout)],
            immediate_size: 0,
        });
        let mut linear_pipelines = HashMap::new();
        let mut dot_product = std::env::var_os("HY_NO_DP4A").is_none();
        let mut q4k_dp4a = false;
        let mut q6k_dp4a = false;
        let mut iq2s_dp4a = false;
        let mut iq3s_dp4a = false;
        for quant in [
            QuantType::F32,
            QuantType::F16,
            QuantType::Q8_0,
            QuantType::Q4_K,
            QuantType::Q6_K,
            QuantType::IQ2_S,
            QuantType::IQ3_S,
        ] {
            let entry = wgpu_shader::entry_point(quant);
            let is_dp4a_quant = matches!(
                quant,
                QuantType::Q8_0
                    | QuantType::Q4_K
                    | QuantType::Q6_K
                    | QuantType::IQ2_S
                    | QuantType::IQ3_S
            );
            let mut built = if dot_product || !is_dp4a_quant {
                try_pipeline(
                    &device,
                    &linear_pipeline_layout,
                    "hy-mt3-linear-pipeline",
                    &wgpu_shader::shader_source_for(quant, subgroups),
                    entry,
                )
            } else {
                None
            };
            if quant == QuantType::Q4_K && built.is_some() {
                q4k_dp4a = true;
            } else if quant == QuantType::Q6_K && built.is_some() {
                q6k_dp4a = true;
            } else if quant == QuantType::IQ2_S && built.is_some() {
                iq2s_dp4a = true;
            } else if quant == QuantType::IQ3_S && built.is_some() {
                iq3s_dp4a = true;
            }
            if built.is_none() && quant == QuantType::Q8_0 {
                dot_product = false;
                built = try_pipeline(
                    &device,
                    &linear_pipeline_layout,
                    "hy-mt3-linear-pipeline-fallback",
                    &wgpu_shader::q8_0_scalar_shader(),
                    entry,
                );
            } else if built.is_none() && quant == QuantType::Q4_K {
                q4k_dp4a = false;
                built = try_pipeline(
                    &device,
                    &linear_pipeline_layout,
                    "hy-mt3-q4k-fallback",
                    &wgpu_shader::generic_shader_source(QuantType::Q4_K),
                    "linear",
                );
            } else if built.is_none() && quant == QuantType::Q6_K {
                q6k_dp4a = false;
                built = try_pipeline(
                    &device,
                    &linear_pipeline_layout,
                    "hy-mt3-q6k-fallback",
                    &wgpu_shader::generic_shader_source(QuantType::Q6_K),
                    "linear",
                );
            } else if built.is_none() && quant == QuantType::IQ2_S {
                iq2s_dp4a = false;
                built = try_pipeline(
                    &device,
                    &linear_pipeline_layout,
                    "hy-mt3-iq2s-fallback",
                    &wgpu_shader::generic_shader_source(QuantType::IQ2_S),
                    "linear",
                );
            } else if built.is_none() && quant == QuantType::IQ3_S {
                iq3s_dp4a = false;
                built = try_pipeline(
                    &device,
                    &linear_pipeline_layout,
                    "hy-mt3-iq3s-fallback",
                    &wgpu_shader::generic_shader_source(QuantType::IQ3_S),
                    "linear",
                );
            }
            linear_pipelines.insert(
                quant,
                built.with_context(|| format!("no usable {quant} linear kernel"))?,
            );
        }

        let gemm_pipeline = if dot_product {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-gemm-pipeline",
                &wgpu_shader::gemm_shader_source(),
                "linear_q8_gemm",
            )
        } else {
            None
        };

        let gemm_q4k_pipeline = if q4k_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-gemm-q4k-pipeline",
                &wgpu_shader::gemm_q4k_shader_source(),
                "linear_q4k_gemm",
            )
        } else {
            None
        };

        let gemm_q6k_pipeline = if q6k_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-gemm-q6k-pipeline",
                &wgpu_shader::gemm_q6k_shader_source(),
                "linear_q6k_gemm",
            )
        } else {
            None
        };

        let gemm_iq2s_pipeline = if iq2s_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-gemm-iq2s-pipeline",
                &wgpu_shader::gemm_iq2s_shader_source(),
                "linear_iq2s_gemm",
            )
        } else {
            None
        };

        let gemm_iq3s_pipeline = if iq3s_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-gemm-iq3s-pipeline",
                &wgpu_shader::gemm_iq3s_shader_source(),
                "linear_iq3s_gemm",
            )
        } else {
            None
        };

        let mmvq_q8_pipeline = if dot_product {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-mmvq-q8-pipeline",
                &wgpu_shader::mmvq_q8_shader_source_for(subgroups),
                "linear_q8_mmvq",
            )
        } else {
            None
        };
        let mmvq_q4k_pipeline = if q4k_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-mmvq-q4k-pipeline",
                &wgpu_shader::mmvq_q4k_shader_source_for(subgroups),
                "linear_q4k_mmvq",
            )
        } else {
            None
        };
        let mmvq_q6k_pipeline = if q6k_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-mmvq-q6k-pipeline",
                &wgpu_shader::mmvq_q6k_shader_source_for(subgroups),
                "linear_q6k_mmvq",
            )
        } else {
            None
        };
        let mmvq_iq2s_pipeline = if iq2s_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-mmvq-iq2s-pipeline",
                &wgpu_shader::mmvq_iq2s_shader_source_for(subgroups),
                "linear_iq2s_mmvq",
            )
        } else {
            None
        };
        let mmvq_iq3s_pipeline = if iq3s_dp4a {
            try_pipeline(
                &device,
                &linear_pipeline_layout,
                "hy-mt3-mmvq-iq3s-pipeline",
                &wgpu_shader::mmvq_iq3s_shader_source_for(subgroups),
                "linear_iq3s_mmvq",
            )
        } else {
            None
        };

        let reduce_layout = storage_layout(&device, "hy-mt3-reduce-layout", 3, &[2]);
        let reduce_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("hy-mt3-reduce-pipeline-layout"),
            bind_group_layouts: &[Some(&reduce_layout)],
            immediate_size: 0,
        });
        let reduce_module = create_shader_module(
            &device,
            "hy-mt3-reduce-shader",
            &wgpu_shader::reduce_splitk_shader_source(),
        );
        let reduce_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("hy-mt3-reduce-pipeline"),
            layout: Some(&reduce_pipeline_layout),
            module: &reduce_module,
            entry_point: Some("reduce_splitk"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        // Split-K plane 布局是 [split_id][token][0..rows)，行数上限只需覆盖单个
        // linear group：fused QKV 按 K/KV 分组（7B q=4096、k+v=2048），o/down =
        // hidden_size（4096），因此 2 * head_dim * head_count = 8192 足够，不必
        // 装下整个 fused 输出（旧值 *3 在 chunk=256 时多花 17 MiB）。
        let max_split_rows = (head_count * head_dim * 2).max(4096);
        let split_k_scratch = storage_buffer(
            &device,
            "hy-mt3-splitk-scratch",
            (MAX_SPLIT_K as usize) * max_split_rows * chunk.max(1) * 4,
            BufferUsages::COPY_DST,
        );

        let activation_layout = storage_layout(&device, "hy-mt3-activation-layout", 3, &[2]);
        let activation_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("hy-mt3-activation-pipeline-layout"),
            bind_group_layouts: &[Some(&activation_layout)],
            immediate_size: 0,
        });
        let mut activation_pipelines = HashMap::new();
        for quant in [
            QuantType::F32,
            QuantType::F16,
            QuantType::Q8_0,
            QuantType::Q4_K,
            QuantType::Q6_K,
            QuantType::IQ2_S,
            QuantType::IQ3_S,
        ] {
            let module = create_shader_module(
                &device,
                "hy-mt3-activation-shader",
                &wgpu_activation::shader_source_for(
                    quant,
                    match quant {
                        QuantType::Q4_K => q4k_dp4a,
                        QuantType::Q6_K => q6k_dp4a,
                        QuantType::IQ2_S => iq2s_dp4a,
                        QuantType::IQ3_S => iq3s_dp4a,
                        _ => false,
                    },
                ),
            );
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("hy-mt3-activation-pipeline"),
                layout: Some(&activation_pipeline_layout),
                module: &module,
                entry_point: Some("quantize_activation"),
                compilation_options: Default::default(),
                cache: None,
            });
            activation_pipelines.insert(quant, pipeline);
        }

        let ops_layout = storage_layout(&device, "hy-mt3-ops-layout", 8, &[4, 5, 7]);
        let ops_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("hy-mt3-ops-pipeline-layout"),
            bind_group_layouts: &[Some(&ops_layout)],
            immediate_size: 0,
        });
        let ops_module = create_shader_module(
            &device,
            "hy-mt3-ops-shader",
            &wgpu_ops::shader_source_for(subgroups),
        );
        let mut ops_pipelines = HashMap::new();
        for entry in [
            "rms_norm",
            "residual_norm",
            "rope_norm",
            "kv_write",
            "attention",
            "attention_prefill",
            "silu_mul",
            "rope_kv_write",
            "silu_mul_q8_0",
            "silu_mul_q8_k_q4k",
            "silu_mul_q8_k_nobsum",
            "residual_norm_q8_0",
            "residual_norm_q8_k_q4k",
            "residual_norm_q8_k_nobsum",
            "residual_norm_dual_q8_k_nobsum_q8_0",
            "residual_norm_dual_q8_k_q4k_q8_0",
        ] {
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("hy-mt3-ops-pipeline"),
                layout: Some(&ops_pipeline_layout),
                module: &ops_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            ops_pipelines.insert(entry, pipeline);
        }

        let mut table_bytes = Vec::with_capacity(1024 * 8 + 512 * 4);
        for value in IQ2S_GRID {
            table_bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in IQ3S_GRID {
            table_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let dummy_u32 = storage_buffer(&device, "hy-mt3-dummy", 16, BufferUsages::COPY_DST);
        queue.write_buffer(&dummy_u32, 0, &[0u8; 16]);
        let tables = storage_buffer(
            &device,
            "hy-mt3-iq-tables",
            table_bytes.len(),
            BufferUsages::COPY_DST,
        );
        queue.write_buffer(&tables, 0, &table_bytes);
        let mut rope_values = Vec::with_capacity(capacity * (head_dim / 2) * 2);
        for position in 0..capacity {
            for index in 0..head_dim / 2 {
                let angle =
                    position as f32 * (1.0 / rope_theta.powf(2.0 * index as f32 / head_dim as f32));
                let (sin, cos) = angle.sin_cos();
                rope_values.push(cos);
                rope_values.push(sin);
            }
        }
        let rope_table = storage_buffer(
            &device,
            "hy-mt3-rope-table",
            rope_values.len() * 4,
            BufferUsages::COPY_DST,
        );
        queue.write_buffer(&rope_table, 0, bytemuck::cast_slice(&rope_values));
        let scratch = storage_buffer(
            &device,
            "hy-mt3-scratch-read",
            4096 * 4,
            BufferUsages::COPY_DST,
        );
        let scratch_rw = storage_buffer(
            &device,
            "hy-mt3-scratch-write",
            4096 * 4,
            BufferUsages::COPY_DST,
        );

        let profiler = if profile {
            let count = 640u32;
            Some(Profiler {
                queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("hy-mt3-profile-queries"),
                    ty: wgpu::QueryType::Timestamp,
                    count,
                }),
                resolve: device.create_buffer(&BufferDescriptor {
                    label: Some("hy-mt3-profile-resolve"),
                    size: (count * 8) as u64,
                    usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&BufferDescriptor {
                    label: Some("hy-mt3-profile-readback"),
                    size: (count * 8) as u64,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            })
        } else {
            None
        };
        device.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(Self {
            profiler,
            device,
            queue,
            linear_layout,
            linear_pipelines,
            q4k_dp4a,
            q6k_dp4a,
            iq2s_dp4a,
            iq3s_dp4a,
            gemm_pipeline,
            gemm_q4k_pipeline,
            gemm_q6k_pipeline,
            gemm_iq2s_pipeline,
            gemm_iq3s_pipeline,
            mmvq_q8_pipeline,
            mmvq_q4k_pipeline,
            mmvq_q6k_pipeline,
            mmvq_iq2s_pipeline,
            mmvq_iq3s_pipeline,
            reduce_layout,
            reduce_pipeline,
            split_k_scratch,
            subgroups,
            activation_layout,
            activation_pipelines,
            ops_layout,
            ops_pipelines,
            tables,
            dummy_u32,
            rope_table,
            scratch,
            scratch_rw,
            no_gemm,
            no_splitk,
            adapter_name: info.name,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn op(
        &self,
        entry: &'static str,
        params: OpParams,
        input0: &Buffer,
        input1: &Buffer,
        weight: &Buffer,
        output0: &Buffer,
        output1: &Buffer,
    ) -> GpuOp {
        self.op_with_params(
            entry,
            self.create_op_params(params),
            input0,
            input1,
            weight,
            output0,
            output1,
        )
    }

    /// 创建一份独立的 per-pass OpParams uniform buffer（创建时写入初值）。
    pub(super) fn create_op_params(&self, params: OpParams) -> Buffer {
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("hy-mt3-op-params"),
            size: std::mem::size_of::<OpParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::bytes_of(&params));
        buffer
    }

    /// 用调用方持有的共享 params buffer 建 GpuOp：同一 per-pass 参数（position
    /// 等）在所有层里相同，让 32 层共享一份 uniform，forward 时只写一次。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn op_with_params(
        &self,
        entry: &'static str,
        params_buffer: Buffer,
        input0: &Buffer,
        input1: &Buffer,
        weight: &Buffer,
        output0: &Buffer,
        output1: &Buffer,
    ) -> GpuOp {
        self.op_bound(
            entry,
            params_buffer,
            [
                input0.as_entire_binding(),
                input1.as_entire_binding(),
                weight.as_entire_binding(),
                output0.as_entire_binding(),
                output1.as_entire_binding(),
            ],
        )
    }

    pub(super) fn op_bound(
        &self,
        entry: &'static str,
        params_buffer: Buffer,
        resources: [BindingResource; 5],
    ) -> GpuOp {
        self.op_bound_with_output2(entry, params_buffer, resources, &self.scratch_rw)
    }

    /// 双量化 residual kernel 的第三输出；其余 binding 与普通 ops 完全一致。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn op_dual(
        &self,
        entry: &'static str,
        params: OpParams,
        input0: &Buffer,
        input1: &Buffer,
        weight: &Buffer,
        output0: &Buffer,
        output1: &Buffer,
        output2: &Buffer,
    ) -> GpuOp {
        self.op_bound_with_output2(
            entry,
            self.create_op_params(params),
            [
                input0.as_entire_binding(),
                input1.as_entire_binding(),
                weight.as_entire_binding(),
                output0.as_entire_binding(),
                output1.as_entire_binding(),
            ],
            output2,
        )
    }

    fn op_bound_with_output2(
        &self,
        entry: &'static str,
        params_buffer: Buffer,
        resources: [BindingResource; 5],
        output2: &Buffer,
    ) -> GpuOp {
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("hy-mt3-op-bind-group"),
            layout: &self.ops_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: resources[0].clone(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: resources[1].clone(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: resources[2].clone(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: resources[3].clone(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: resources[4].clone(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: self.rope_table.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: output2.as_entire_binding(),
                },
            ],
        });
        GpuOp {
            pipeline: self.ops_pipelines.get(entry).expect("ops pipeline").clone(),
            bind_group,
        }
    }
}

pub(super) fn storage_layout(
    device: &Device,
    label: &str,
    bindings: u32,
    writable: &[u32],
) -> BindGroupLayout {
    let mut entries = Vec::with_capacity(bindings as usize);
    for binding in 0..bindings {
        let ty = if binding == 0 {
            BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        } else if writable.contains(&binding) {
            BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        } else {
            BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        };
        entries.push(BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        });
    }
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// 创建 shader module：默认关掉 wgpu 的运行时检查（越界 / 未初始化等防御性
/// 代码会拖累 Inner loop 的寄存器分配与指令调度），`HY_CHECKED_SHADERS=1` 时
/// 恢复完整检查用于调试。
fn create_shader_module(device: &Device, label: &str, source: &str) -> wgpu::ShaderModule {
    let desc = wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(source.to_string().into()),
    };
    if std::env::var_os("HY_CHECKED_SHADERS").is_some() {
        device.create_shader_module(desc)
    } else {
        // SAFETY: all internal WGSL compute kernels explicitly guard buffer/smem indices,
        // have bounded finite loops, and non-zero divisors. Set HY_CHECKED_SHADERS=1 to
        // re-enable wgpu runtime checks during debugging.
        unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
    }
}

/// 尽力把一个 compute pipeline 真的建出来（失败返回 None 让调用方回退）。设备/驱动不支持某个扩展时，wgpu 只在
/// 验证阶段报错，所以用 error scope 捕获，失败就返回 None 让调用方回退。
fn try_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
    entry: &str,
) -> Option<ComputePipeline> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = create_shader_module(device, label, source);
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    match pollster::block_on(scope.pop()) {
        Some(error) => {
            eprintln!("hy-mt3: {label} unavailable on this device ({error}); using fallback");
            None
        }
        None => Some(pipeline),
    }
}

pub(super) fn storage_buffer(
    device: &Device,
    label: &str,
    size: usize,
    extra: BufferUsages,
) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: BufferUsages::STORAGE | extra | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// 后端探测计划是纯策略：哪个后端会拿到 `wgpu::Instance`，决定了厂商的
/// OpenGL ICD 会不会被载入并压在进程里。下面这些测试不碰 GPU。
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_tier_is_os_ordered_and_excludes_gl() {
        let apple = cfg!(any(target_os = "macos", target_os = "ios"));
        let expected: &[wgpu::Backend] = if apple {
            &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
        } else {
            &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
        };
        assert_eq!(primary_backends(), expected);
        assert!(
            !primary_backends().contains(&wgpu::Backend::Gl),
            "GL must never share the tier probed first"
        );
    }

    #[test]
    fn gl_is_the_last_resort_tier() {
        assert_eq!(fallback_backends().len(), 1);
        assert_eq!(fallback_backends()[0], wgpu::Backend::Gl);
    }

    #[test]
    fn plan_puts_the_native_tier_before_gl() {
        let plan = backend_plan();
        assert_eq!(plan.len(), 2, "native tier + fallback tier: {plan:?}");
        assert_eq!(plan[0].backends, primary_backends());
        assert_eq!(plan[1].backends, fallback_backends());
    }

    #[test]
    fn no_backend_is_probed_twice() {
        let mut seen: Vec<wgpu::Backend> = Vec::new();
        for tier in backend_plan() {
            assert!(!tier.backends.is_empty(), "an empty tier probes nothing");
            for backend in tier.backends {
                assert!(!seen.contains(backend), "{backend:?} probed twice");
                seen.push(*backend);
            }
        }
        // dx12 的 feature 在 Cargo.toml 里是刻意关掉的：计划里不能出现它。
        assert!(!seen.contains(&wgpu::Backend::Dx12));
    }

    #[test]
    fn device_type_order_prefers_discrete() {
        use wgpu::DeviceType;
        assert_eq!(device_type_rank(DeviceType::DiscreteGpu), 0);
        assert_eq!(device_type_rank(DeviceType::IntegratedGpu), 1);
        assert_eq!(device_type_rank(DeviceType::VirtualGpu), 2);
        assert_eq!(device_type_rank(DeviceType::Cpu), 3);
        assert!(
            device_type_rank(DeviceType::Cpu) < device_type_rank(DeviceType::Other),
            "unknown kinds rank below software rasterizers"
        );
    }

    #[test]
    fn only_hardware_devices_count_as_a_real_gpu() {
        use wgpu::DeviceType;
        for kind in [
            DeviceType::DiscreteGpu,
            DeviceType::IntegratedGpu,
            DeviceType::VirtualGpu,
        ] {
            assert!(is_real_gpu(kind), "{kind:?}");
        }
        for kind in [DeviceType::Cpu, DeviceType::Other] {
            assert!(!is_real_gpu(kind), "{kind:?}");
        }
    }
}
