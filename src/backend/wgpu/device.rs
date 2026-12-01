use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::{
    Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferDescriptor, BufferUsages, ComputePass, ComputePipeline, ComputePipelineDescriptor,
    Device, DeviceDescriptor, Instance, InstanceDescriptor, PipelineLayoutDescriptor, Queue,
    ShaderSource,
};

use super::super::wgpu_activation;
use super::super::wgpu_ops;
use super::super::wgpu_shader;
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
    params: Buffer,
    bind_group: BindGroup,
}

impl GpuOp {
    pub(super) fn set_params(&self, core: &WgpuCore, params: OpParams) {
        core.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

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
    pub(super) gemm_pipeline: ComputePipeline,
    pub(super) gemm_wide_pipeline: ComputePipeline,
    pub(super) activation_layout: BindGroupLayout,
    pub(super) activation_pipelines: HashMap<QuantType, ComputePipeline>,
    pub(super) ops_layout: BindGroupLayout,
    pub(super) ops_pipelines: HashMap<&'static str, ComputePipeline>,
    pub(super) tables: Buffer,
    pub(super) rope_table: Buffer,
    pub(super) scratch: Buffer,
    pub(super) scratch_rw: Buffer,
    score: Buffer,
    pub(super) adapter_name: String,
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
        let mut descriptor = InstanceDescriptor::new_without_display_handle();
        descriptor.backends = Backends::all();
        let instance = Instance::new(descriptor);
        let mut adapters = pollster::block_on(instance.enumerate_adapters(Backends::all()));
        if let Some(name) = adapter_name {
            let name = name.to_lowercase();
            adapters.retain(|adapter| adapter.get_info().name.to_lowercase().contains(&name));
        }
        adapters.sort_by_key(|adapter| match adapter.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Cpu => 3,
            _ => 4,
        });
        let adapter = adapters
            .into_iter()
            .next()
            .context("no matching wgpu adapter")?;
        let info = adapter.get_info();
        let profile = std::env::var_os("HY_PROFILE").is_some();
        let mut required_features = wgpu::Features::empty();
        if profile {
            required_features |=
                wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("hy-mt3-wgpu"),
            required_features,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))?;
        device.on_uncaptured_error(Arc::new(|error| {
            eprintln!("wgpu uncaptured error: {error}")
        }));

        let linear_layout = storage_layout(&device, "hy-mt3-linear-layout", 5, &[3]);
        let linear_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("hy-mt3-linear-pipeline-layout"),
            bind_group_layouts: &[Some(&linear_layout)],
            immediate_size: 0,
        });
        let mut linear_pipelines = HashMap::new();
        for quant in [
            QuantType::F32,
            QuantType::F16,
            QuantType::Q8_0,
            QuantType::Q4_K,
            QuantType::Q6_K,
            QuantType::IQ2_S,
            QuantType::IQ3_S,
        ] {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("hy-mt3-linear-shader"),
                source: ShaderSource::Wgsl(wgpu_shader::shader_source(quant).into()),
            });
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("hy-mt3-linear-pipeline"),
                layout: Some(&linear_pipeline_layout),
                module: &module,
                entry_point: Some(wgpu_shader::entry_point(quant)),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            linear_pipelines.insert(quant, pipeline);
        }

        let gemm_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hy-mt3-gemm-shader"),
            source: ShaderSource::Wgsl(wgpu_shader::gemm_shader_source().into()),
        });
        let gemm_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("hy-mt3-gemm-pipeline"),
            layout: Some(&linear_pipeline_layout),
            module: &gemm_module,
            entry_point: Some("linear_q8_gemm"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });

        let gemm_wide_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hy-mt3-gemm-wide-shader"),
            source: ShaderSource::Wgsl(wgpu_shader::gemm_wide_shader_source().into()),
        });
        let gemm_wide_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("hy-mt3-gemm-wide-pipeline"),
            layout: Some(&linear_pipeline_layout),
            module: &gemm_wide_module,
            entry_point: Some("linear_q8_gemm_wide"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });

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
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("hy-mt3-activation-shader"),
                source: ShaderSource::Wgsl(wgpu_activation::shader_source(quant).into()),
            });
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
        let ops_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hy-mt3-ops-shader"),
            source: ShaderSource::Wgsl(wgpu_ops::shader_source().into()),
        });
        let mut ops_pipelines = HashMap::new();
        for entry in [
            "rms_norm",
            "residual_norm",
            "rope_norm",
            "kv_write",
            "attention",
            "silu_mul",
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
        let score = storage_buffer(
            &device,
            "hy-mt3-attention-scores",
            chunk * head_count * capacity * 4,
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
            gemm_pipeline,
            gemm_wide_pipeline,
            activation_layout,
            activation_pipelines,
            ops_layout,
            ops_pipelines,
            tables,
            rope_table,
            scratch,
            scratch_rw,
            score,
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
        self.op_bound(
            entry,
            params,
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
        params: OpParams,
        resources: [BindingResource; 5],
    ) -> GpuOp {
        let params_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("hy-mt3-op-params"),
            size: std::mem::size_of::<OpParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buffer, 0, bytemuck::bytes_of(&params));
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
                    resource: self.score.as_entire_binding(),
                },
            ],
        });
        GpuOp {
            pipeline: self.ops_pipelines.get(entry).expect("ops pipeline").clone(),
            params: params_buffer,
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
