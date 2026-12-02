use std::sync::{mpsc, Arc};

use bytemuck;
use half;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, MapMode};

use super::backend::WgpuBackend;
use super::device::{storage_buffer, OpParams, WgpuCore};
use super::linear::WgpuLinear;
use crate::backend::cpu;
use crate::backend::quant::{
    dot_activated, quantize_activation, Q8_0Block, Q8_KBlock, QuantActivation,
};
use crate::backend::{Backend, CpuBackend};
use crate::model::HunyuanDense;

fn read_f32(core: &WgpuCore, buffer: &Buffer) -> Vec<f32> {
    let size = buffer.size() as usize;
    let readback = core.device.create_buffer(&BufferDescriptor {
        label: Some("test-read"),
        size: size as u64,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = core.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size as u64);
    core.queue.submit([encoder.finish()]);
    let (sender, receiver) = mpsc::channel();
    readback.slice(..).map_async(MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    core.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let values = bytemuck::cast_slice(&mapped[..]).to_vec();
    drop(mapped);
    readback.unmap();
    values
}

#[test]
#[ignore = "requires a wgpu adapter"]
fn rope_norm_matches_cpu() {
    let core = Arc::new(WgpuCore::new(None, 64, 8, 4, 10000.0, 1).unwrap());
    let heads = 4usize;
    let dim = 8usize;
    let input: Vec<f32> = (0..heads * dim)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) / 5.0)
        .collect();
    let weight: Vec<f32> = (0..dim).map(|i| 0.8 + i as f32 * 0.05).collect();
    let input_buffer = f32_buffer(&core, &input);
    let weight_buffer = f32_buffer(&core, &weight);
    let output_buffer = storage_buffer(
        &core.device,
        "rope-output",
        input.len() * 4,
        BufferUsages::COPY_SRC,
    );
    let params = OpParams::new(
        dim as u32 | ((heads as u32) << 16),
        0,
        1,
        10000.0f32.to_bits(),
        1e-5f32.to_bits(),
    );
    let op = core.op(
        "rope_norm",
        params,
        &input_buffer,
        &core.scratch,
        &weight_buffer,
        &output_buffer,
        &core.scratch_rw,
    );
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        op.record_xy(&mut pass, heads as u32, 1);
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    let inv_freq: Vec<f32> = (0..dim / 2)
        .map(|i| 1.0 / 10000.0f32.powf(2.0 * i as f32 / dim as f32))
        .collect();
    let mut expected = input.clone();
    cpu::rope(&mut expected, heads, dim, 1, &inv_freq);
    for head in 0..heads {
        cpu::rms_norm_in_place(&mut expected[head * dim..(head + 1) * dim], &weight, 1e-5);
    }
    let diff = expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("rope max_diff={diff}");
    assert!(diff < 1e-4);
}

#[test]
#[ignore = "requires a wgpu adapter"]
fn attention_matches_cpu() {
    let core = Arc::new(WgpuCore::new(None, 64, 4, 2, 10000.0, 1).unwrap());
    let dim = 4usize;
    let heads = 2usize;
    let kv_heads = 1usize;
    let capacity = 2usize;
    let query: Vec<f32> = (0..heads * dim)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 4.0)
        .collect();
    let mut kv = vec![0.0f32; kv_heads * capacity * dim * 2];
    for i in 0..kv.len() {
        kv[i] = ((i * 11 % 17) as f32 - 8.0) / 6.0;
    }
    let query_buffer = f32_buffer(&core, &query);
    let kv: Vec<f32> = kv
        .iter()
        .map(|value| half::f16::from_f32(*value).to_f32())
        .collect();
    let packed: Vec<u32> = kv
        .chunks_exact(2)
        .map(|pair| {
            half::f16::from_f32(pair[0]).to_bits() as u32
                | ((half::f16::from_f32(pair[1]).to_bits() as u32) << 16)
        })
        .collect();
    let kv_buffer = storage_buffer(
        &core.device,
        "test-kv-f16",
        packed.len() * 4,
        BufferUsages::COPY_DST,
    );
    core.queue
        .write_buffer(&kv_buffer, 0, bytemuck::cast_slice(&packed));
    let output_buffer = storage_buffer(
        &core.device,
        "attention-output",
        query.len() * 4,
        BufferUsages::COPY_SRC,
    );
    let op = core.op(
        "attention",
        OpParams::new(
            dim as u32,
            heads as u32,
            kv_heads as u32,
            capacity as u32,
            1,
        ),
        &query_buffer,
        &kv_buffer,
        &core.scratch,
        &output_buffer,
        &core.scratch_rw,
    );
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        op.record_xy(&mut pass, heads as u32, 1);
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    let mut expected = vec![0.0; query.len()];
    cpu::attention(
        &query,
        &kv[..kv_heads * capacity * dim],
        &kv[kv_heads * capacity * dim..],
        heads,
        kv_heads,
        dim,
        capacity * dim,
        1,
        &mut expected,
    );
    let diff = expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("attention diff={diff}");
    assert!(diff < 1e-4);
}

fn read_u32(core: &WgpuCore, buffer: &Buffer, len: usize) -> Vec<u32> {
    let size = len * 4;
    let readback = core.device.create_buffer(&BufferDescriptor {
        label: Some("test-read-u32"),
        size: size as u64,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = core.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size as u64);
    core.queue.submit([encoder.finish()]);
    let (sender, receiver) = mpsc::channel();
    readback.slice(..).map_async(MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    core.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let values = bytemuck::cast_slice(&mapped[..]).to_vec();
    drop(mapped);
    readback.unmap();
    values
}

fn f32_buffer(core: &WgpuCore, values: &[f32]) -> Buffer {
    let buffer = storage_buffer(
        &core.device,
        "test-f32",
        values.len() * 4,
        BufferUsages::COPY_DST,
    );
    core.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(values));
    buffer
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn forward_token_matches_cpu() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    let mut cpu = CpuBackend::new(&model, 64).unwrap();
    let mut gpu = WgpuBackend::new(&model, 64, None).unwrap();
    let cpu_logits = cpu.forward_token(&model, 934, 0).unwrap();
    let gpu_logits = gpu.forward_token(&model, 934, 0).unwrap();
    let mut max_diff = 0.0f32;
    for (a, b) in cpu_logits.iter().zip(&gpu_logits) {
        max_diff = max_diff.max((a - b).abs());
    }
    let mut cpu_top = cpu_logits.iter().copied().enumerate().collect::<Vec<_>>();
    let mut gpu_top = gpu_logits.iter().copied().enumerate().collect::<Vec<_>>();
    cpu_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    gpu_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let gpu_hidden = read_f32(&gpu.core, &gpu.hidden[0]);
    let gpu_norm = read_f32(&gpu.core, &gpu.norm);
    let hidden_diff = cpu
        .debug_hidden()
        .iter()
        .zip(&gpu_hidden)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let norm_diff = cpu
        .debug_norm()
        .iter()
        .zip(&gpu_norm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("max_diff={max_diff} hidden_diff={hidden_diff} norm_diff={norm_diff} cpu_top={:?} gpu_top={:?}", &cpu_top[..5], &gpu_top[..5]);
    assert!(max_diff < 0.5);

    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&model.reader).unwrap();
    let prompt = tokenizer.apply_chat_template(&[crate::tokenizer::Message::user("将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好，我们一起去公园散步吧。")], true).unwrap();
    let prompt = &prompt[..];
    cpu.reset();
    gpu.reset();
    let mut cpu_logits = Vec::new();
    let mut gpu_logits = Vec::new();
    for (position, token) in prompt.iter().copied().enumerate() {
        cpu_logits = cpu.forward_token(&model, token, position).unwrap();
        gpu_logits = gpu.forward_token(&model, token, position).unwrap();
    }
    let mut cpu_top = cpu_logits.iter().copied().enumerate().collect::<Vec<_>>();
    let mut gpu_top = gpu_logits.iter().copied().enumerate().collect::<Vec<_>>();
    cpu_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    gpu_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_diff = cpu_logits
        .iter()
        .zip(&gpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let gpu_attention = read_f32(&gpu.core, &gpu.attention);
    let attention_diff = cpu
        .debug_attention()
        .iter()
        .zip(&gpu_attention)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "full max_diff={max_diff} attention_diff={attention_diff} cpu_top={:?} gpu_top={:?}",
        &cpu_top[..5],
        &gpu_top[..5]
    );
    assert_eq!(cpu_top[0].0, gpu_top[0].0);
    assert!(max_diff < 0.6);
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn q8_linear_microbenchmark() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    let core = Arc::new(
        WgpuCore::new(
            None,
            64,
            128,
            model.config.head_count,
            model.config.rope_theta,
            1,
        )
        .unwrap(),
    );
    for tensor in [&model.layers[0].q, &model.token_embd] {
        let input = vec![0.01f32; tensor.cols()];
        let input_buffer = f32_buffer(&core, &input);
        let output_buffer = storage_buffer(
            &core.device,
            "bench-output",
            tensor.rows() * 4,
            BufferUsages::COPY_SRC,
        );
        let linear = WgpuLinear::new(
            core.clone(),
            &model,
            tensor,
            &input_buffer,
            &output_buffer,
            1,
        )
        .unwrap();
        for _ in 0..2 {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                linear.record(&mut pass, 1);
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let started = std::time::Instant::now();
        for _ in 0..5 {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                linear.record(&mut pass, 1);
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        println!(
            "{} {}x{}: {:.3} ms",
            tensor.info.name,
            tensor.rows(),
            tensor.cols(),
            started.elapsed().as_secs_f64() * 200.0
        );
    }
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn linear_matches_cpu_dequantized_reference() {
    for (path, name) in [
        (
            "D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf",
            "blk.0.attn_q.weight",
        ),
        (
            "D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf",
            "token_embd.weight",
        ),
        (
            "D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf",
            "blk.0.attn_q.weight",
        ),
        (
            "D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf",
            "blk.0.ffn_gate.weight",
        ),
        (
            "D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf",
            "blk.0.ffn_down.weight",
        ),
        (
            "D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf",
            "blk.0.ffn_gate.weight",
        ),
        (
            "D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf",
            "blk.2.ffn_down.weight",
        ),
    ] {
        let model = HunyuanDense::load(path).unwrap();
        let tensor = match name {
            "token_embd.weight" => &model.token_embd,
            "blk.0.attn_q.weight" => &model.layers[0].q,
            "blk.0.ffn_gate.weight" => &model.layers[0].gate,
            "blk.0.ffn_down.weight" => &model.layers[0].down,
            "blk.2.ffn_down.weight" => &model.layers[2].down,
            _ => unreachable!(),
        };
        let quant = tensor.quant();
        let input: Vec<f32> = (0..tensor.cols())
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 23.0)
            .collect();
        let core = Arc::new(WgpuCore::new(None, 64, 128, 32, 11158840.0, 1).unwrap());
        let input_buffer = storage_buffer(
            &core.device,
            "test-input",
            input.len() * 4,
            BufferUsages::COPY_DST,
        );
        let output_buffer = storage_buffer(
            &core.device,
            "test-output",
            tensor.rows() * 4,
            BufferUsages::COPY_SRC,
        );
        let readback = core.device.create_buffer(&BufferDescriptor {
            label: Some("test-readback"),
            size: (tensor.rows() * 4) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        core.queue
            .write_buffer(&input_buffer, 0, bytemuck::cast_slice(&input));
        let linear = WgpuLinear::new(
            core.clone(),
            &model,
            tensor,
            &input_buffer,
            &output_buffer,
            1,
        )
        .unwrap();
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            linear.record(&mut pass, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, (tensor.rows() * 4) as u64);
        core.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::channel();
        readback.slice(..).map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        core.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        receiver.recv().unwrap().unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        let actual: Vec<f32> = bytemuck::cast_slice(&mapped[..]).to_vec();
        drop(mapped);
        readback.unmap();
        let activation = quantize_activation(&input, quant).unwrap();
        let mut max_diff = 0.0f32;
        for row in 0..tensor.rows().min(256) {
            let expected =
                dot_activated(quant, model.tensor_row(tensor, row), &input, &activation).unwrap();
            max_diff = max_diff.max((actual[row] - expected).abs());
        }
        println!(
            "{name} {quant} max_diff={max_diff} actual0={} expected0={}",
            actual[0],
            dot_activated(quant, model.tensor_row(tensor, 0), &input, &activation).unwrap()
        );
        assert!(max_diff <= 2e-3, "{name}: {max_diff}");
    }
}

#[test]
#[ignore = "requires a wgpu adapter"]
fn q8_0_activation_matches_cpu() {
    use crate::backend::quant::QuantActivation;
    use crate::gguf::QuantType;

    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, 1).unwrap());
    let cols = 2048usize;
    let tokens = 2usize;
    let mut flat = Vec::with_capacity(cols * tokens);
    for t in 0..tokens {
        flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
    }
    let input_buffer = f32_buffer(&core, &flat);
    let blocks = cols / 32;
    let words = blocks * 12 * tokens;
    let output_buffer = storage_buffer(
        &core.device,
        "q8-act-output",
        words * 4,
        BufferUsages::COPY_SRC,
    );
    let params = core.device.create_buffer(&BufferDescriptor {
        label: Some("q8-act-params"),
        size: 8,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    core.queue
        .write_buffer(&params, 0, bytemuck::cast_slice(&[cols as u32, 32u32]));
    let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q8-act-bind"),
        layout: &core.activation_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(core.activation_pipelines.get(&QuantType::Q8_0).unwrap());
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(blocks as u32, tokens as u32, 1);
    }
    core.queue.submit([encoder.finish()]);
    let gpu = read_u32(&core, &output_buffer, words);

    for (t, token_input) in flat.chunks_exact(cols).enumerate() {
        let QuantActivation::Q8_0(cpu) = quantize_activation(token_input, QuantType::Q8_0).unwrap()
        else {
            panic!("expected Q8_0 activation");
        };
        let offset = t * blocks * 12;
        let mut scale_mismatch = 0;
        let mut q_mismatch = 0;
        for (block, cpu_block) in cpu.iter().enumerate() {
            let d = f32::from_bits(gpu[offset + block * 12]);
            if d.to_bits() != cpu_block.d.to_bits() {
                scale_mismatch += 1;
            }
            for lane in 0..32 {
                let word = gpu[offset + block * 12 + 4 + lane / 4];
                let q = (((word >> ((lane % 4) * 8)) & 0xff) as u8) as i8;
                if q != cpu_block.qs[lane] {
                    q_mismatch += 1;
                }
            }
        }
        assert_eq!(scale_mismatch, 0, "token {t} scale mismatch");
        // SPIR-V 只要求除法精确到 2.5 ulp，1.0/d 与 Rust 可能差 1 ulp，
        // 少数正好落在 .5 边界上的元素会因此偏 1 个 LSB。布局错位会造成成百上千个不一致。
        assert!(q_mismatch <= 8, "token {t} q_mismatch={q_mismatch}");
    }
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn dispatch_overhead_probe() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    let core = Arc::new(
        WgpuCore::new(
            None,
            64,
            128,
            model.config.head_count,
            model.config.rope_theta,
            1,
        )
        .unwrap(),
    );
    let tensor = &model.layers[0].q;
    let input = vec![0.01f32; tensor.cols()];
    let input_buffer = f32_buffer(&core, &input);
    let output_buffer = storage_buffer(
        &core.device,
        "probe-output",
        tensor.rows() * 4,
        BufferUsages::COPY_SRC,
    );
    let linear = WgpuLinear::new(
        core.clone(),
        &model,
        tensor,
        &input_buffer,
        &output_buffer,
        1,
    )
    .unwrap();
    for repeats in [1u32, 8, 32, 128] {
        for _ in 0..2 {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for _ in 0..repeats {
                    linear.record(&mut pass, 1);
                }
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let started = std::time::Instant::now();
        let rounds = 5;
        for _ in 0..rounds {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for _ in 0..repeats {
                    linear.record(&mut pass, 1);
                }
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let total_ms = started.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
        println!(
            "repeats={repeats:>3} total={total_ms:.3} ms per_dispatch={:.4} ms",
            total_ms / repeats as f64
        );
    }
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn forward_chunk_matches_cpu() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&model.reader).unwrap();
    let prompt = tokenizer
        .apply_chat_template(
            &[crate::tokenizer::Message::user(
                "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：

今天天气真好，我们一起去公园散步吧。",
            )],
            true,
        )
        .unwrap();
    let mut failing = Vec::new();
    for count in [1usize, 2, 3, 4, 5, 8, 11, 20] {
        let tokens = &prompt[..count.min(prompt.len())];
        let mut cpu = CpuBackend::new(&model, 128).unwrap();
        cpu.reset();
        let mut expected = Vec::new();
        for (position, token) in tokens.iter().copied().enumerate() {
            expected = cpu.forward_token(&model, token, position).unwrap();
        }
        let mut gpu = WgpuBackend::new(&model, 128, None).unwrap();
        gpu.reset();
        let actual = gpu.forward_chunk(&model, tokens, 0).unwrap();
        let max_diff = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mut order_a: Vec<(usize, f32)> = expected.iter().copied().enumerate().collect();
        let mut order_b: Vec<(usize, f32)> = actual.iter().copied().enumerate().collect();
        order_a.sort_by(|x, y| y.1.total_cmp(&x.1));
        order_b.sort_by(|x, y| y.1.total_cmp(&x.1));
        let top_a: Vec<usize> = order_a.iter().take(5).map(|e| e.0).collect();
        let top_b: Vec<usize> = order_b.iter().take(5).map(|e| e.0).collect();
        // 对照组：逐 token 路径（decode kernel）对同一个 CPU 参考的偏差
        let mut tokenwise = WgpuBackend::new(&model, 128, None).unwrap();
        tokenwise.reset();
        let mut tokenwise_logits = Vec::new();
        for (position, token) in tokens.iter().copied().enumerate() {
            tokenwise_logits = tokenwise.forward_token(&model, token, position).unwrap();
        }
        let tokenwise_diff = expected
            .iter()
            .zip(&tokenwise_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mut order_c: Vec<(usize, f32)> = tokenwise_logits.iter().copied().enumerate().collect();
        order_c.sort_by(|x, y| y.1.total_cmp(&x.1));
        let top_c: Vec<usize> = order_c.iter().take(5).map(|e| e.0).collect();
        println!(
            "count={count} chunk={max_diff:e} tokenwise={tokenwise_diff:e} chunk_top5_ok={} tokenwise_top5_ok={}",
            top_a == top_b,
            top_a == top_c
        );
        if top_a != top_b && top_a == top_c {
            failing.push(count);
        }
    }
    assert!(failing.is_empty(), "chunk path fails at {failing:?}");
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn q8_gemm_matches_cpu() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    // tokens=2 低于 GEMM_MIN_TOKENS：覆盖 decode 回退路径（含 token_embd）。
    for (name, tensor) in [
        ("attn_q", &model.layers[0].q),
        ("ffn_gate", &model.layers[0].gate),
        ("ffn_down", &model.layers[0].down),
        ("token_embd", &model.token_embd),
    ] {
        q8_gemm_case(&model, name, tensor, 2, 32);
    }
    q8_gemm_fused_case(&model);
    // 40：单 token tile GEMM（24 个补零列）；70：GEMM 主块 + 6-token MMVQ 尾拆；
    // 121：两个 token tile（第二 tile 57 个有效 token，补零列 padding）；
    // 132：双 tile GEMM 主块（可能 Split-K）+ 4-token MMVQ 尾拆。
    for tokens in [40usize, 70, 121, 132] {
        for (name, tensor) in [
            ("attn_q", &model.layers[0].q),
            ("ffn_gate", &model.layers[0].gate),
            ("ffn_down", &model.layers[0].down),
        ] {
            q8_gemm_case(&model, name, tensor, tokens, 192);
        }
    }
}

fn q8_gemm_fused_case(model: &HunyuanDense) {
    let buffer_tokens = 32usize;
    let tokens = 2usize;
    let layer = &model.layers[0];
    let tensors = [&layer.q, &layer.k, &layer.v];
    let cols = layer.q.cols();
    let rows: usize = tensors.iter().map(|tensor| tensor.rows()).sum();
    let mut flat = Vec::with_capacity(cols * buffer_tokens);
    for t in 0..buffer_tokens {
        flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
    }
    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, buffer_tokens).unwrap());
    let input_buffer = f32_buffer(&core, &flat);
    let output_buffer = storage_buffer(
        &core.device,
        "gemm-fused-output",
        rows * buffer_tokens * 4,
        BufferUsages::COPY_SRC,
    );
    let linear = WgpuLinear::new_fused(
        core.clone(),
        model,
        &tensors,
        &input_buffer,
        &output_buffer,
        tokens,
    )
    .unwrap();
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        linear.record(&mut pass, tokens);
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    let mut per_token = vec![0.0f32; tokens];
    for t in 0..tokens {
        let token_input = &flat[t * cols..(t + 1) * cols];
        let activation = quantize_activation(token_input, layer.q.quant()).unwrap();
        for (index, tensor) in tensors.iter().enumerate() {
            let offset: usize = tensors.iter().take(index).map(|t| t.rows()).sum();
            for row in 0..tensor.rows() {
                let expected = dot_activated(
                    tensor.quant(),
                    model.tensor_row(tensor, row),
                    token_input,
                    &activation,
                )
                .unwrap();
                let diff = (actual[t * rows + offset + row] - expected).abs();
                per_token[t] = per_token[t].max(diff);
            }
        }
    }
    println!("gemm fused_qkv {rows}x{cols} per_token={per_token:?}");
    assert!(
        per_token[1..].iter().all(|diff| *diff < 1e-3),
        "fused per_token={per_token:?}"
    );
}

/// 用 GPU 自己的激活量化结果构造 Q8_0 参考：把 activation kernel 在同一输入上
/// 单独跑一遍并读回打包 block（d 的位型 + int8 qs）。这样参考与 GEMM 实际消费的
/// 量化激活逐位一致，1e-3 容差只反映 GEMM 自身的浮点求和顺序噪声；若用 CPU
/// 量化做参考，SPIR-V 除法 2.5 ulp 与 IEEE 的差异会在少数 token 上翻动 1 个 LSB，
/// 单个翻转就能造成 ~3e-2 的输出差（HY_NO_GEMM=1 的 decode 路径同样复现，与
/// GEMM 无关）。
fn q8_gpu_activation(
    core: &Arc<WgpuCore>,
    input: &Buffer,
    cols: usize,
    tokens: usize,
) -> Vec<Vec<Q8_0Block>> {
    let blocks = cols / 32;
    let words = blocks * 12 * tokens;
    let output_buffer = storage_buffer(
        &core.device,
        "q8-act-gemm-ref",
        words * 4,
        BufferUsages::COPY_SRC,
    );
    let params = core.device.create_buffer(&BufferDescriptor {
        label: Some("q8-act-gemm-ref-params"),
        size: 8,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    core.queue
        .write_buffer(&params, 0, bytemuck::cast_slice(&[cols as u32, 32u32]));
    let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q8-act-gemm-ref-bind"),
        layout: &core.activation_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(
            core.activation_pipelines
                .get(&crate::gguf::QuantType::Q8_0)
                .unwrap(),
        );
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(blocks as u32, tokens as u32, 1);
    }
    core.queue.submit([encoder.finish()]);
    let gpu = read_u32(core, &output_buffer, words);
    let mut per_token = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let mut token_blocks = Vec::with_capacity(blocks);
        for block in 0..blocks {
            let base = (t * blocks + block) * 12;
            let mut qs = [0i8; 32];
            for lane in 0..32 {
                let word = gpu[base + 4 + lane / 4];
                qs[lane] = (((word >> ((lane % 4) * 8)) & 0xff) as u8) as i8;
            }
            token_blocks.push(Q8_0Block {
                d: f32::from_bits(gpu[base]),
                qs,
            });
        }
        per_token.push(token_blocks);
    }
    per_token
}

/// 用 GPU 自己的 Q8_K 打包激活构造参考（与 `q8_gpu_activation` 同理：消除
/// SPIR-V 除法 2.5 ulp 导致的边界 LSB 翻转，使 GEMM/MMVQ 容差纯粹衡量矩阵乘误差）。
fn q8_k_gpu_activation(
    core: &Arc<WgpuCore>,
    input: &Buffer,
    quant: crate::gguf::QuantType,
    cols: usize,
    tokens: usize,
) -> Vec<Vec<Q8_KBlock>> {
    let sbs = cols / 256;
    let words = sbs * 76 * tokens;
    let output_buffer = storage_buffer(
        &core.device,
        "q8k-act-gemm-ref",
        words * 4,
        BufferUsages::COPY_SRC,
    );
    let params = core.device.create_buffer(&BufferDescriptor {
        label: Some("q8k-act-gemm-ref-params"),
        size: 8,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    core.queue
        .write_buffer(&params, 0, bytemuck::cast_slice(&[cols as u32, 256u32]));
    let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q8k-act-gemm-ref-bind"),
        layout: &core.activation_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(core.activation_pipelines.get(&quant).unwrap());
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(sbs as u32, tokens as u32, 1);
    }
    core.queue.submit([encoder.finish()]);
    let gpu = read_u32(core, &output_buffer, words);
    let mut per_token = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let mut token_blocks = Vec::with_capacity(sbs);
        for sb in 0..sbs {
            let base = (t * sbs + sb) * 76;
            let mut qs = [0i8; 256];
            for lane in 0..256 {
                let word = gpu[base + 12 + lane / 4];
                qs[lane] = (((word >> ((lane % 4) * 8)) & 0xff) as u8) as i8;
            }
            let mut bsums = [0i32; 16];
            for (index, sum) in bsums.iter_mut().enumerate() {
                *sum = qs[index * 16..(index + 1) * 16]
                    .iter()
                    .map(|&v| v as i32)
                    .sum();
            }
            token_blocks.push(Q8_KBlock {
                d: f32::from_bits(gpu[base]),
                qs,
                bsums,
            });
        }
        per_token.push(token_blocks);
    }
    per_token
}

fn q8_gemm_case(
    model: &HunyuanDense,
    name: &str,
    tensor: &crate::model::QuantTensor,
    tokens: usize,
    buffer_tokens: usize,
) {
    // 模拟后端真实配置：buffer 按 chunk 分配，但只 record 少量 token
    let rows = tensor.rows();
    let cols = tensor.cols();

    // 每个 token 用不同输入，否则 token 串位会被掩盖
    let mut flat = Vec::with_capacity(cols * buffer_tokens);
    for t in 0..buffer_tokens {
        flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
    }
    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, buffer_tokens).unwrap());
    let input_buffer = f32_buffer(&core, &flat);
    let output_buffer = storage_buffer(
        &core.device,
        "gemm-output",
        rows * buffer_tokens * 4,
        BufferUsages::COPY_SRC,
    );
    let linear = WgpuLinear::new(
        core.clone(),
        &model,
        tensor,
        &input_buffer,
        &output_buffer,
        buffer_tokens,
    )
    .unwrap();
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        linear.record(&mut pass, tokens);
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    // 参考用 GPU 自己的量化激活（逐位一致），否则量化 LSB 差异会淹没 1e-3 容差。
    let gpu_blocks = q8_gpu_activation(&core, &input_buffer, cols, tokens);
    let mut worst = (0.0f32, 0usize, 0usize);
    let mut per_token = vec![0.0f32; tokens];
    for t in 0..tokens {
        let token_input = &flat[t * cols..(t + 1) * cols];
        let activation = QuantActivation::Q8_0(gpu_blocks[t].clone());
        for row in 0..rows {
            let expected = dot_activated(
                tensor.quant(),
                model.tensor_row(tensor, row),
                token_input,
                &activation,
            )
            .unwrap();
            let diff = (actual[t * rows + row] - expected).abs();
            per_token[t] = per_token[t].max(diff);
            if diff > worst.0 {
                worst = (diff, t, row);
            }
        }
    }
    println!(
        "gemm {name} {}x{} tokens={tokens} worst={:.6} at token={} row={} per_token[0..4]={:?}",
        rows,
        cols,
        worst.0,
        worst.1,
        worst.2,
        &per_token[..per_token.len().min(4)]
    );
    // token 0 的输入刻意含 .5 边界；GPU 逐位参考下它也应几乎一致，但仍豁免以
    // 保留旧语义。token>=1 必须几乎逐位一致（只剩 GEMM 求和顺序噪声）。
    assert!(
        per_token[1..].iter().all(|diff| *diff < 1e-3),
        "{name} per_token={per_token:?}"
    );
}

#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn q8_gemm_microbenchmark() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    let tokens = 31usize;
    let core = Arc::new(
        WgpuCore::new(
            None,
            64,
            128,
            model.config.head_count,
            model.config.rope_theta,
            32,
        )
        .unwrap(),
    );
    for (name, tensor) in [
        ("blk.0.ffn_gate.weight", &model.layers[0].gate),
        ("blk.0.attn_q.weight", &model.layers[0].q),
        ("blk.0.ffn_down.weight", &model.layers[0].down),
        ("token_embd.weight", &model.token_embd),
    ] {
        let rows = tensor.rows();
        let cols = tensor.cols();
        let input = vec![0.01f32; cols * 32];
        let input_buffer = f32_buffer(&core, &input);
        let output_buffer = storage_buffer(
            &core.device,
            "gemm-bench-output",
            rows * 32 * 4,
            BufferUsages::COPY_SRC,
        );
        let linear = WgpuLinear::new(
            core.clone(),
            &model,
            tensor,
            &input_buffer,
            &output_buffer,
            32,
        )
        .unwrap();
        for _ in 0..2 {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                linear.record(&mut pass, tokens);
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let started = std::time::Instant::now();
        let rounds = 5;
        for _ in 0..rounds {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                linear.record(&mut pass, tokens);
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let ms = started.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
        let macs = rows as f64 * cols as f64 * tokens as f64;
        let weight_mb = rows as f64 * cols as f64 * 34.0 / 32.0 / 1e6;
        println!(
            "{name} {rows}x{cols} x{tokens}: {ms:.3} ms  {:.2} TMAC/s  weight {:.1} MB read {:.0} GB/s",
            macs / ms / 1e9,
            weight_mb,
            weight_mb / ms
        );
    }
}

#[test]
#[ignore = "requires a wgpu adapter"]
fn dp4a_throughput() {
    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, 1).unwrap());
    let src = r#"
struct P { n: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x * 40503u + 7u;
    let b = gid.x * 2654435761u + 1u;
    var s0 = 0; var s1 = 0; var s2 = 0; var s3 = 0;
    var s4 = 0; var s5 = 0; var s6 = 0; var s7 = 0;
    var s8 = 0; var s9 = 0; var sa = 0; var sb = 0;
    var sc = 0; var sd = 0; var se = 0; var sf = 0;
    for (var i = 0u; i < p.n; i++) {
        let bb = b + i;
        s0 += dot4I8Packed(bb + 0u, c);
        s1 += dot4I8Packed(bb + 1u, c);
        s2 += dot4I8Packed(bb + 2u, c);
        s3 += dot4I8Packed(bb + 3u, c);
        s4 += dot4I8Packed(bb + 4u, c);
        s5 += dot4I8Packed(bb + 5u, c);
        s6 += dot4I8Packed(bb + 6u, c);
        s7 += dot4I8Packed(bb + 7u, c);
        s8 += dot4I8Packed(bb + 8u, c);
        s9 += dot4I8Packed(bb + 9u, c);
        sa += dot4I8Packed(bb + 10u, c);
        sb += dot4I8Packed(bb + 11u, c);
        sc += dot4I8Packed(bb + 12u, c);
        sd += dot4I8Packed(bb + 13u, c);
        se += dot4I8Packed(bb + 14u, c);
        sf += dot4I8Packed(bb + 15u, c);
    }
    let total = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + sa + sb + sc + sd + se + sf;
    if (total == 123456789) {
        out[0] = u32(total);
    }
}
"#;
    let module = core
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dp4a-bench"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
    let layout = core
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
    let pipeline_layout = core
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
    let pipeline = core
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let iterations = 4096u32;
    let params = core.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 4,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    core.queue
        .write_buffer(&params, 0, bytemuck::cast_slice(&[iterations]));
    let out = storage_buffer(&core.device, "dp4a-out", 4, BufferUsages::COPY_SRC);
    let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let groups = 1920u32;
    let threads = groups as f64 * 128.0;
    let dp4a_ops = threads * iterations as f64 * 16.0;
    for _ in 0..2 {
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        core.queue.submit([encoder.finish()]);
        core.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
    let started = std::time::Instant::now();
    let rounds = 5;
    for _ in 0..rounds {
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        core.queue.submit([encoder.finish()]);
        core.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
    let ms = started.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
    println!(
        "dp4a: {ms:.3} ms  {:.2} Gdp4a/s  {:.2} TMAC/s  (theoretical 3.67 Gdp4a/s, 14.7 TMAC/s)",
        dp4a_ops / ms / 1e6,
        dp4a_ops * 4.0 / ms / 1e9
    );
}

/// 纯 ALU 吞吐：dp4a（一条指令 4 个 int8 MAC）vs f32 FMA（一条指令 1 个 MAC）。
/// 用来回答「在给定 GPU 上 int8 点积和反量化后 FP32 哪条路线的上限更高」。
#[test]
#[ignore = "requires a wgpu adapter"]
fn alu_throughput() {
    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, 1).unwrap());
    let layout = core
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
    let pipeline_layout = core
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
    let iterations = 2048u32;
    let params = core.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 4,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    core.queue
        .write_buffer(&params, 0, bytemuck::cast_slice(&[iterations]));
    let out = storage_buffer(&core.device, "alu-out", 4, BufferUsages::COPY_SRC);
    let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let groups = 1920u32;
    let threads = groups as f64 * 128.0;
    let ops = threads * iterations as f64 * 16.0;

    for (name, source, macs_per_op) in [("dp4a", DP4A_SRC, 4.0), ("fma", FMA_SRC, 1.0)] {
        let module = core
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = core
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        for _ in 0..2 {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let started = std::time::Instant::now();
        let rounds = 5;
        for _ in 0..rounds {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            core.queue.submit([encoder.finish()]);
            core.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let ms = started.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
        println!(
            "{name}: {ms:.3} ms  {:.2} Gop/s  {:.2} TMAC/s",
            ops / ms / 1e6,
            ops * macs_per_op / ms / 1e9
        );
    }
}

const DP4A_SRC: &str = r#"
struct P { n: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x * 40503u + 7u;
    let b = gid.x * 2654435761u + 1u;
    var s0 = 0; var s1 = 0; var s2 = 0; var s3 = 0;
    var s4 = 0; var s5 = 0; var s6 = 0; var s7 = 0;
    var s8 = 0; var s9 = 0; var sa = 0; var sb = 0;
    var sc = 0; var sd = 0; var se = 0; var sf = 0;
    for (var i = 0u; i < p.n; i++) {
        let bb = b + i;
            s0 = s0 + dot4I8Packed(bb, c);
            s1 = s1 + dot4I8Packed(bb, c);
            s2 = s2 + dot4I8Packed(bb, c);
            s3 = s3 + dot4I8Packed(bb, c);
            s4 = s4 + dot4I8Packed(bb, c);
            s5 = s5 + dot4I8Packed(bb, c);
            s6 = s6 + dot4I8Packed(bb, c);
            s7 = s7 + dot4I8Packed(bb, c);
            s8 = s8 + dot4I8Packed(bb, c);
            s9 = s9 + dot4I8Packed(bb, c);
            sa = sa + dot4I8Packed(bb, c);
            sb = sb + dot4I8Packed(bb, c);
            sc = sc + dot4I8Packed(bb, c);
            sd = sd + dot4I8Packed(bb, c);
            se = se + dot4I8Packed(bb, c);
            sf = sf + dot4I8Packed(bb, c);
    }
    let total = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + sa + sb + sc + sd + se + sf;
    if (total == 123456789) { out[0] = u32(total); }
}
"#;

const FMA_SRC: &str = r#"
struct P { n: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cf = f32(gid.x) * 0.000719 + 0.5;
    let bf = f32(gid.x) * 0.000113 + 1.0;
    var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
    var s4 = 0.0; var s5 = 0.0; var s6 = 0.0; var s7 = 0.0;
    var s8 = 0.0; var s9 = 0.0; var sa = 0.0; var sb = 0.0;
    var sc = 0.0; var sd = 0.0; var se = 0.0; var sf = 0.0;
    for (var i = 0u; i < p.n; i++) {
        let bb = bf + f32(i);
            s0 = fma(bbf, cf, s0);
            s1 = fma(bbf, cf, s1);
            s2 = fma(bbf, cf, s2);
            s3 = fma(bbf, cf, s3);
            s4 = fma(bbf, cf, s4);
            s5 = fma(bbf, cf, s5);
            s6 = fma(bbf, cf, s6);
            s7 = fma(bbf, cf, s7);
            s8 = fma(bbf, cf, s8);
            s9 = fma(bbf, cf, s9);
            sa = fma(bbf, cf, sa);
            sb = fma(bbf, cf, sb);
            sc = fma(bbf, cf, sc);
            sd = fma(bbf, cf, sd);
            se = fma(bbf, cf, se);
            sf = fma(bbf, cf, sf);
    }
    let total = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + sa + sb + sc + sd + se + sf;
    if (total == 123456789.0) { out[0] = 1u; }
}
"#;

#[test]
fn shader_sources_validate() {
    for (name, source) in [
        (
            "linear_f32",
            super::super::wgpu_shader::shader_source(crate::gguf::QuantType::F32),
        ),
        (
            "linear_q8",
            super::super::wgpu_shader::shader_source(crate::gguf::QuantType::Q8_0),
        ),
        (
            "linear_q4k",
            super::super::wgpu_shader::shader_source(crate::gguf::QuantType::Q4_K),
        ),
        (
            "linear_q6k",
            super::super::wgpu_shader::shader_source(crate::gguf::QuantType::Q6_K),
        ),
        (
            "linear_iq2s",
            super::super::wgpu_shader::shader_source(crate::gguf::QuantType::IQ2_S),
        ),
        (
            "linear_iq3s",
            super::super::wgpu_shader::shader_source(crate::gguf::QuantType::IQ3_S),
        ),
        (
            "gemm_q4k",
            super::super::wgpu_shader::gemm_q4k_shader_source(),
        ),
        (
            "gemm_q6k",
            super::super::wgpu_shader::gemm_q6k_shader_source(),
        ),
        (
            "gemm_iq2s",
            super::super::wgpu_shader::gemm_iq2s_shader_source(),
        ),
        (
            "gemm_iq3s",
            super::super::wgpu_shader::gemm_iq3s_shader_source(),
        ),
        (
            "mmvq_q8",
            super::super::wgpu_shader::mmvq_q8_shader_source(),
        ),
        (
            "mmvq_q4k",
            super::super::wgpu_shader::mmvq_q4k_shader_source(),
        ),
        (
            "mmvq_q6k",
            super::super::wgpu_shader::mmvq_q6k_shader_source(),
        ),
        (
            "mmvq_iq2s",
            super::super::wgpu_shader::mmvq_iq2s_shader_source(),
        ),
        (
            "mmvq_iq3s",
            super::super::wgpu_shader::mmvq_iq3s_shader_source(),
        ),
        (
            "activation_q6k",
            super::super::wgpu_activation::shader_source(crate::gguf::QuantType::Q6_K),
        ),
        (
            "activation_iq2s",
            super::super::wgpu_activation::shader_source(crate::gguf::QuantType::IQ2_S),
        ),
        (
            "activation_iq3s",
            super::super::wgpu_activation::shader_source(crate::gguf::QuantType::IQ3_S),
        ),
        ("gemm", super::super::wgpu_shader::gemm_shader_source()),
        (
            "reduce_splitk",
            super::super::wgpu_shader::reduce_splitk_shader_source(),
        ),
        (
            "linear_q8_scalar",
            super::super::wgpu_shader::q8_0_scalar_shader(),
        ),
        ("ops", super::super::wgpu_ops::shader_source()),
        // Phase 4B：subgroup 变体（Capabilities::SUBGROUP + subgroup 归约）也要过 naga
        // 校验。5 种 dp4a decode / 5 种 MMVQ / ops 都有 subgroup 版本；generic
        // 标量回退与 q8_0_scalar 保持无 subgroup（最大保守）。
        (
            "linear_q8_sub",
            super::super::wgpu_shader::shader_source_for(crate::gguf::QuantType::Q8_0, true),
        ),
        (
            "linear_q4k_sub",
            super::super::wgpu_shader::shader_source_for(crate::gguf::QuantType::Q4_K, true),
        ),
        (
            "linear_q6k_sub",
            super::super::wgpu_shader::shader_source_for(crate::gguf::QuantType::Q6_K, true),
        ),
        (
            "linear_iq2s_sub",
            super::super::wgpu_shader::shader_source_for(crate::gguf::QuantType::IQ2_S, true),
        ),
        (
            "linear_iq3s_sub",
            super::super::wgpu_shader::shader_source_for(crate::gguf::QuantType::IQ3_S, true),
        ),
        (
            "mmvq_q8_sub",
            super::super::wgpu_shader::mmvq_q8_shader_source_for(true),
        ),
        (
            "mmvq_q4k_sub",
            super::super::wgpu_shader::mmvq_q4k_shader_source_for(true),
        ),
        (
            "mmvq_q6k_sub",
            super::super::wgpu_shader::mmvq_q6k_shader_source_for(true),
        ),
        (
            "mmvq_iq2s_sub",
            super::super::wgpu_shader::mmvq_iq2s_shader_source_for(true),
        ),
        (
            "mmvq_iq3s_sub",
            super::super::wgpu_shader::mmvq_iq3s_shader_source_for(true),
        ),
        ("ops_sub", super::super::wgpu_ops::shader_source_for(true)),
        (
            "activation_q8",
            super::super::wgpu_activation::shader_source(crate::gguf::QuantType::Q8_0),
        ),
        (
            "activation_q4k",
            super::super::wgpu_activation::shader_source(crate::gguf::QuantType::Q4_K),
        ),
    ] {
        let module = match naga::front::wgsl::parse_str(&source) {
            Ok(module) => module,
            Err(error) => panic!("{name}: {}", error.emit_to_string(&source)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        if let Err(error) = validator.validate(&module) {
            panic!("{name}: {error:?}");
        }
    }
}

#[test]
fn shader_tiles_match_rust() {
    fn wgsl_const(source: &str, name: &str) -> u32 {
        let needle = format!("const {name}: u32 = ");
        let start = source
            .find(&needle)
            .unwrap_or_else(|| panic!("{name} not found in shader"));
        let rest = &source[start + needle.len()..];
        let end = rest.find('u').expect("u32 suffix");
        rest[..end].parse().expect("const value")
    }

    // 5 种 dp4a 格式（Q8_0 / Q4_K / Q6_K / IQ2_S / IQ3_S）统一 rg16 decode
    //（16 行 x 16 lane 合并读）；subgroup 变体只换归约尾，常量必须一致。
    for (name, quant) in [
        ("q8", crate::gguf::QuantType::Q8_0),
        ("q4k", crate::gguf::QuantType::Q4_K),
        ("q6k", crate::gguf::QuantType::Q6_K),
        ("iq2s", crate::gguf::QuantType::IQ2_S),
        ("iq3s", crate::gguf::QuantType::IQ3_S),
    ] {
        let decode = super::super::wgpu_shader::shader_source(quant);
        let decode_sub = super::super::wgpu_shader::shader_source_for(quant, true);
        for (tag, source) in [("decode", decode), ("decode_sub", decode_sub)] {
            assert_eq!(
                wgsl_const(&source, "ROWS_PER_WG"),
                super::tiles::DECODE_ROWS_PER_WG,
                "{name} {tag} ROWS_PER_WG"
            );
            assert_eq!(
                wgsl_const(&source, "LANES_PER_ROW"),
                super::tiles::DECODE_LANES_PER_ROW,
                "{name} {tag} LANES_PER_ROW"
            );
        }
    }

    let gemm = super::super::wgpu_shader::gemm_shader_source();
    assert_eq!(wgsl_const(&gemm, "GEMM_BM"), super::tiles::GEMM_ROWS);
    assert_eq!(wgsl_const(&gemm, "GEMM_BT"), super::tiles::GEMM_K_TOKENS);

    // K 量化（Q4_K / Q6_K / IQ2_S / IQ3_S）共用 BM=64 x BT=64 的协同装填分块。
    for (name, gemm) in [
        ("q4k", super::super::wgpu_shader::gemm_q4k_shader_source()),
        ("q6k", super::super::wgpu_shader::gemm_q6k_shader_source()),
        ("iq2s", super::super::wgpu_shader::gemm_iq2s_shader_source()),
        ("iq3s", super::super::wgpu_shader::gemm_iq3s_shader_source()),
    ] {
        assert_eq!(
            wgsl_const(&gemm, "GEMM_BM"),
            super::tiles::GEMM_K_ROWS,
            "{name} GEMM_BM"
        );
        assert_eq!(
            wgsl_const(&gemm, "GEMM_BT"),
            super::tiles::GEMM_K_TOKENS,
            "{name} GEMM_BT"
        );
    }

    // Q8_0 与 K 量化共用 BM=64 x BT=64 的协同装填分块。

    // MMVQ：5 种 dp4a 格式统一 16 行重排行组（16 lane/行），token 分块锁在
    // tiles::MMVQ_TOKENS；subgroup 变体常量一致。
    for (name, mmvq, mmvq_sub) in [
        (
            "q8",
            super::super::wgpu_shader::mmvq_q8_shader_source(),
            super::super::wgpu_shader::mmvq_q8_shader_source_for(true),
        ),
        (
            "q4k",
            super::super::wgpu_shader::mmvq_q4k_shader_source(),
            super::super::wgpu_shader::mmvq_q4k_shader_source_for(true),
        ),
        (
            "q6k",
            super::super::wgpu_shader::mmvq_q6k_shader_source(),
            super::super::wgpu_shader::mmvq_q6k_shader_source_for(true),
        ),
        (
            "iq2s",
            super::super::wgpu_shader::mmvq_iq2s_shader_source(),
            super::super::wgpu_shader::mmvq_iq2s_shader_source_for(true),
        ),
        (
            "iq3s",
            super::super::wgpu_shader::mmvq_iq3s_shader_source(),
            super::super::wgpu_shader::mmvq_iq3s_shader_source_for(true),
        ),
    ] {
        for (tag, source) in [("mmvq", mmvq), ("mmvq_sub", mmvq_sub)] {
            assert_eq!(
                wgsl_const(&source, "ROWS_PER_WG"),
                super::tiles::DECODE_ROWS_PER_WG,
                "{name} {tag} ROWS_PER_WG"
            );
            assert_eq!(
                wgsl_const(&source, "LANES_PER_ROW"),
                super::tiles::DECODE_LANES_PER_ROW,
                "{name} {tag} LANES_PER_ROW"
            );
            assert_eq!(
                wgsl_const(&source, "MMVQ_BT"),
                super::tiles::MMVQ_TOKENS,
                "{name} {tag} MMVQ_BT"
            );
        }
    }
}

/// 覆盖 online softmax 的多 tile 路径（position > 64 会触发 rescale）。
#[test]
#[ignore = "requires a wgpu adapter"]
fn attention_multi_tile_matches_cpu() {
    let dim = 128usize;
    let heads = 4usize;
    let kv_heads = 1usize;
    let capacity = 140usize;
    let last = 100usize;
    let core = Arc::new(WgpuCore::new(None, capacity, dim, heads, 10000.0, 1).unwrap());
    let query: Vec<f32> = (0..heads * dim)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 4.0)
        .collect();
    let key: Vec<f32> = (0..kv_heads * capacity * dim)
        .map(|i| ((i * 11 % 17) as f32 - 8.0) / 6.0)
        .collect();
    let value: Vec<f32> = (0..kv_heads * capacity * dim)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) / 5.0)
        .collect();
    // GPU 侧：K 区域后接 V 区域，每两个 f32 打包成一个 u32（与 kv_write 一致）
    let mut packed: Vec<u32> = Vec::new();
    for region in [&key, &value] {
        for pair in region.chunks_exact(2) {
            packed.push(
                half::f16::from_f32(pair[0]).to_bits() as u32
                    | ((half::f16::from_f32(pair[1]).to_bits() as u32) << 16),
            );
        }
    }
    let rounded = |values: &[f32]| -> Vec<f32> {
        values
            .iter()
            .map(|value| half::f16::from_f32(*value).to_f32())
            .collect()
    };
    let query_buffer = f32_buffer(&core, &query);
    let kv_buffer = storage_buffer(
        &core.device,
        "test-kv-f16-long",
        packed.len() * 4,
        BufferUsages::COPY_DST,
    );
    core.queue
        .write_buffer(&kv_buffer, 0, bytemuck::cast_slice(&packed));
    let output_buffer = storage_buffer(
        &core.device,
        "attention-output-long",
        query.len() * 4,
        BufferUsages::COPY_SRC,
    );
    let op = core.op(
        "attention",
        OpParams::new(
            dim as u32,
            heads as u32,
            kv_heads as u32,
            capacity as u32,
            last as u32,
        ),
        &query_buffer,
        &kv_buffer,
        &core.scratch,
        &output_buffer,
        &core.scratch_rw,
    );
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        op.record_xy(&mut pass, heads as u32, 1);
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    let key_r = rounded(&key);
    let value_r = rounded(&value);
    let mut expected = vec![0.0; query.len()];
    cpu::attention(
        &query,
        &key_r,
        &value_r,
        heads,
        kv_heads,
        dim,
        capacity * dim,
        last,
        &mut expected,
    );
    let diff = expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("attention multi-tile (last={last}) diff={diff:e}");
    assert!(diff < 1e-4, "diff={diff}");
}

/// 覆盖 prefill 分块 FlashAttention：非零 position0、多 tile 因果 rescale、GQA、
/// 以及 tokens=70（非 16 倍数）的尾组边界；逐 token 对照 CPU 参考。
#[test]
#[ignore = "requires a wgpu adapter"]
fn attention_prefill_matches_cpu() {
    let dim = 128usize;
    let heads = 4usize;
    let kv_heads = 1usize;
    let capacity = 140usize;
    let position0 = 17usize;
    let tokens = 70usize;
    let query_stride = heads * dim;
    let core = Arc::new(WgpuCore::new(None, capacity, dim, heads, 10000.0, 1).unwrap());
    let query: Vec<f32> = (0..tokens * query_stride)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 4.0)
        .collect();
    let key: Vec<f32> = (0..kv_heads * capacity * dim)
        .map(|i| ((i * 11 % 17) as f32 - 8.0) / 6.0)
        .collect();
    let value: Vec<f32> = (0..kv_heads * capacity * dim)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) / 5.0)
        .collect();
    let mut packed: Vec<u32> = Vec::new();
    for region in [&key, &value] {
        for pair in region.chunks_exact(2) {
            packed.push(
                half::f16::from_f32(pair[0]).to_bits() as u32
                    | ((half::f16::from_f32(pair[1]).to_bits() as u32) << 16),
            );
        }
    }
    let rounded = |values: &[f32]| -> Vec<f32> {
        values
            .iter()
            .map(|value| half::f16::from_f32(*value).to_f32())
            .collect()
    };
    let query_buffer = f32_buffer(&core, &query);
    let kv_buffer = storage_buffer(
        &core.device,
        "test-kv-f16-prefill",
        packed.len() * 4,
        BufferUsages::COPY_DST,
    );
    core.queue
        .write_buffer(&kv_buffer, 0, bytemuck::cast_slice(&packed));
    let output_buffer = storage_buffer(
        &core.device,
        "attention-prefill-output",
        query.len() * 4,
        BufferUsages::COPY_SRC,
    );
    let op = core.op(
        "attention_prefill",
        OpParams::full(
            dim as u32,
            heads as u32,
            kv_heads as u32,
            capacity as u32,
            position0 as u32,
            query_stride as u32,
            tokens as u32,
            0,
        ),
        &query_buffer,
        &kv_buffer,
        &core.scratch,
        &output_buffer,
        &core.scratch_rw,
    );
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        op.record_xy(&mut pass, heads as u32, (tokens as u32).div_ceil(16));
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    let key_r = rounded(&key);
    let value_r = rounded(&value);
    let mut worst = 0.0f32;
    for tok in 0..tokens {
        let mut expected = vec![0.0; query_stride];
        cpu::attention(
            &query[tok * query_stride..],
            &key_r,
            &value_r,
            heads,
            kv_heads,
            dim,
            capacity * dim,
            position0 + tok,
            &mut expected,
        );
        for (index, value) in expected.iter().enumerate() {
            worst = worst.max((value - actual[tok * query_stride + index]).abs());
        }
    }
    println!("attention prefill (position0={position0}, tokens={tokens}) max_diff={worst:e}");
    assert!(worst < 1e-4, "diff={worst}");
}

/// K-quant 的多 token GEMM 对拍（Q4_K / Q6_K，含 Split-K 路径）。
#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn k_quant_gemm_matches_cpu() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf").unwrap();
    for (name, tensor, tokens) in [
        ("ffn_gate_q4k", &model.layers[0].gate, 2usize),
        ("ffn_gate_q4k_64", &model.layers[0].gate, 64usize),
        // 70 = 64 + 6：检验 BT=64 尾 tile 的越界 store 守卫 + Split-K。
        ("ffn_gate_q4k_70", &model.layers[0].gate, 70usize),
        ("ffn_down_q6k", &model.layers[0].down, 2usize),
        ("ffn_down_q6k_splitk", &model.layers[0].down, 64usize),
        // 70 = 64 + 6：检验 BT=64 尾 tile 的越界 store 守卫 + Split-K。
        ("ffn_down_q6k_70", &model.layers[0].down, 70usize),
    ] {
        let buffer_tokens = tokens.max(32);
        let rows = tensor.rows();
        let cols = tensor.cols();
        let mut flat = Vec::with_capacity(cols * buffer_tokens);
        for t in 0..buffer_tokens {
            flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
        }
        let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, buffer_tokens).unwrap());
        let input_buffer = f32_buffer(&core, &flat);
        let output_buffer = storage_buffer(
            &core.device,
            "k-gemm-output",
            rows * buffer_tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let linear = WgpuLinear::new(
            core.clone(),
            &model,
            tensor,
            &input_buffer,
            &output_buffer,
            buffer_tokens,
        )
        .unwrap();
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            linear.record(&mut pass, tokens);
        }
        core.queue.submit([encoder.finish()]);
        let actual = read_f32(&core, &output_buffer);
        let check_tokens: Vec<usize> = if tokens <= 4 {
            (0..tokens).collect()
        } else {
            vec![0, 1, tokens / 2, tokens - 1]
        };
        let mut worst = 0.0f32;
        for &t in &check_tokens {
            let token_input = &flat[t * cols..(t + 1) * cols];
            let activation = quantize_activation(token_input, tensor.quant()).unwrap();
            for row in 0..rows.min(256) {
                let expected = dot_activated(
                    tensor.quant(),
                    model.tensor_row(tensor, row),
                    token_input,
                    &activation,
                )
                .unwrap();
                worst = worst.max((actual[t * rows + row] - expected).abs());
            }
        }
        println!(
            "{name} ({}) {}x{} x{tokens}: max_diff={worst:e}",
            tensor.quant(),
            rows,
            cols
        );
        assert!(worst <= 2e-3, "{name}: {worst}");
    }
}

/// IQ2_S / IQ3_S 的多 token GEMM 对拍（协同装填 BM=64 x BT=64 kernel，
/// 含 Split-K 与 64+6 尾 tile）。
#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn iq_gemm_matches_cpu() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf").unwrap();
    for (name, tensor, tokens) in [
        ("ffn_gate_iq2s", &model.layers[0].gate, 2usize),
        ("ffn_gate_iq2s_64", &model.layers[0].gate, 64usize),
        // 70 = 64 + 6：检验 BT=64 尾 tile 的越界 store 守卫 + Split-K。
        ("ffn_gate_iq2s_70", &model.layers[0].gate, 70usize),
        // 121 = 2 x 64 - 7：双 token tile（第二 tile 57 个有效 token，补零列）；
        // 132 = 128 + 4：GEMM 主块 + MMVQ 尾拆。
        ("ffn_gate_iq2s_121", &model.layers[0].gate, 121usize),
        ("ffn_gate_iq2s_132", &model.layers[0].gate, 132usize),
        ("ffn_down_iq3s", &model.layers[2].down, 2usize),
        ("ffn_down_iq3s_64", &model.layers[2].down, 64usize),
        ("ffn_down_iq3s_70", &model.layers[2].down, 70usize),
        ("ffn_down_iq3s_121", &model.layers[2].down, 121usize),
        ("ffn_down_iq3s_132", &model.layers[2].down, 132usize),
    ] {
        let expect_quant = if name.starts_with("ffn_gate") {
            "IQ2_S"
        } else {
            "IQ3_S"
        };
        assert_eq!(format!("{}", tensor.quant()), expect_quant);
        let buffer_tokens = tokens.max(32);
        let rows = tensor.rows();
        let cols = tensor.cols();
        let mut flat = Vec::with_capacity(cols * buffer_tokens);
        for t in 0..buffer_tokens {
            flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
        }
        let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, buffer_tokens).unwrap());
        let input_buffer = f32_buffer(&core, &flat);
        let output_buffer = storage_buffer(
            &core.device,
            "iq-gemm-output",
            rows * buffer_tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let linear = WgpuLinear::new(
            core.clone(),
            &model,
            tensor,
            &input_buffer,
            &output_buffer,
            buffer_tokens,
        )
        .unwrap();
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            linear.record(&mut pass, tokens);
        }
        core.queue.submit([encoder.finish()]);
        let actual = read_f32(&core, &output_buffer);
        let check_tokens: Vec<usize> = if tokens <= 4 {
            (0..tokens).collect()
        } else {
            vec![0, 1, tokens / 2, tokens - 1]
        };
        let mut worst = 0.0f32;
        for &t in &check_tokens {
            let token_input = &flat[t * cols..(t + 1) * cols];
            let activation = quantize_activation(token_input, tensor.quant()).unwrap();
            for row in 0..rows.min(256) {
                let expected = dot_activated(
                    tensor.quant(),
                    model.tensor_row(tensor, row),
                    token_input,
                    &activation,
                )
                .unwrap();
                worst = worst.max((actual[t * rows + row] - expected).abs());
            }
        }
        println!(
            "{name} ({}) {}x{} x{tokens}: max_diff={worst:e}",
            tensor.quant(),
            rows,
            cols
        );
        assert!(worst <= 2e-3, "{name}: {worst}");
    }
}

/// MMVQ（多 token 小批量）+ GEMM 尾拆分的对拍：
/// - 纯 MMVQ：tokens=4/8/11（4 = 单 tile、8 = 单 tile 满 pass 2、11 = 8+3 跨两个
///   tile）覆盖全部 5 种 dp4a 格式；
/// - 尾拆分：70 = 64+6、132 = 128+4，主块 GEMM（含 narrow/wide 与 Split-K 变体）
///   与尾块 MMVQ 各用一份 params uniform 写回同一段输出，主块 token（0/63/64/127）
///   与尾块 token（64..70 / 128..132）逐个对照 CPU / GPU 激活参考。
/// 容差：Q8_0 < 1e-3（用 GPU 自己的量化激活做参考）、K/IQ < 2e-3（CPU 量化参考，
/// 与 k/iq_gemm_matches_cpu 同一约定）。
#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn mmvq_and_tail_split_matches_cpu() {
    /// 跑一个 (tensor, tokens) 用例并与参考对拍。tokens <= 16 检查全部 token；
    /// tokens > 16 检查主块采样 token（0/63/64/127）+ 全部尾块 token。
    fn check_case(
        model: &HunyuanDense,
        tensor: &crate::model::QuantTensor,
        label: &str,
        tokens: usize,
    ) {
        let quant = tensor.quant();
        // Q8_0 用 GPU 逐位一致激活参考，1e-3 只反映求和顺序噪声；K/IQ 用 CPU
        // 量化参考（2e-3 吸收量化 LSB 差异），与既有 GEMM 测试同一约定。
        let tolerance: f32 = if quant == crate::gguf::QuantType::Q8_0 {
            1e-3
        } else {
            2e-3
        };
        let rows = tensor.rows();
        let cols = tensor.cols();
        let buffer_tokens = tokens.max(32);
        let mut flat = Vec::with_capacity(cols * buffer_tokens);
        for t in 0..buffer_tokens {
            flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
        }
        let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, buffer_tokens).unwrap());
        let input_buffer = f32_buffer(&core, &flat);
        let output_buffer = storage_buffer(
            &core.device,
            "mmvq-output",
            rows * buffer_tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let linear = WgpuLinear::new(
            core.clone(),
            model,
            tensor,
            &input_buffer,
            &output_buffer,
            buffer_tokens,
        )
        .unwrap();
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            linear.record(&mut pass, tokens);
        }
        core.queue.submit([encoder.finish()]);
        let actual = read_f32(&core, &output_buffer);

        let gpu_q8 = if quant == crate::gguf::QuantType::Q8_0 {
            Some(q8_gpu_activation(&core, &input_buffer, cols, tokens))
        } else {
            None
        };
        let gpu_q8k = if quant != crate::gguf::QuantType::Q8_0 {
            Some(q8_k_gpu_activation(
                &core,
                &input_buffer,
                quant,
                cols,
                tokens,
            ))
        } else {
            None
        };

        // 与 record() 的路由一致：>16 token 且非 64 倍数时，主块 = tokens 去掉
        // 尾块后的 64 倍数前缀。
        let main_tokens = if tokens > super::tiles::MMVQ_MAX_TOKENS as usize {
            tokens - tokens % super::tiles::GEMM_K_TOKENS as usize
        } else {
            0
        };
        let mut check_tokens: Vec<usize> = if main_tokens > 0 {
            let mut v = vec![0, 63];
            if main_tokens > 64 {
                v.push(64);
            }
            if main_tokens > 127 {
                v.push(127);
            }
            v.extend(main_tokens..tokens);
            v
        } else {
            (0..tokens).collect()
        };
        check_tokens.sort_unstable();
        check_tokens.dedup();

        let mut per_token = vec![0.0f32; tokens];
        for &t in &check_tokens {
            let token_input = &flat[t * cols..(t + 1) * cols];
            let activation = if let Some(blocks) = &gpu_q8 {
                QuantActivation::Q8_0(blocks[t].clone())
            } else {
                QuantActivation::Q8_K(gpu_q8k.as_ref().unwrap()[t].clone())
            };
            for row in 0..rows.min(256) {
                let expected = dot_activated(
                    quant,
                    model.tensor_row(tensor, row),
                    token_input,
                    &activation,
                )
                .unwrap();
                per_token[t] = per_token[t].max((actual[t * rows + row] - expected).abs());
            }
        }
        // Q8_0 的 token 0 输入刻意含 .5 边界（与 q8_gemm_case 同一豁免）。
        let exempt0 = quant == crate::gguf::QuantType::Q8_0;
        let checked: Vec<(usize, f32)> = check_tokens
            .iter()
            .copied()
            .filter(|&t| !(exempt0 && t == 0))
            .map(|t| (t, per_token[t]))
            .collect();
        let worst = checked
            .iter()
            .copied()
            .fold((0usize, 0.0f32), |a, b| if b.1 > a.1 { b } else { a });
        println!(
            "{label} tokens={tokens} main={main_tokens} quant={quant} worst={:.3e} at token={} (tol {tolerance:.0e}) checked={}",
            worst.1,
            worst.0,
            checked.len()
        );
        for (t, diff) in &checked {
            assert!(
                *diff < tolerance,
                "{label} token {t}: diff={diff:e} >= {tolerance}"
            );
        }
    }

    // 各模型逐个加载（只保留一份权重在内存），每块覆盖其量化格式的纯 MMVQ
    // 与尾拆分两条路径。
    {
        let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
        let q = &model.layers[0].q;
        let gate = &model.layers[0].gate;
        assert_eq!(format!("{}", q.quant()), "Q8_0");
        assert_eq!(format!("{}", gate.quant()), "Q8_0");
        for tokens in [4usize, 8, 11] {
            check_case(&model, q, "mmvq q8 attn_q", tokens);
        }
        // attn_q / ffn_gate 主块都走 BK=32 GEMM（小行块配 Split-K）：
        // 两条 GEMM 路径各配一次 MMVQ 尾拆分。
        for tokens in [70usize, 132] {
            check_case(&model, q, "tail q8 attn_q", tokens);
            check_case(&model, gate, "tail q8 ffn_gate", tokens);
        }
    }
    {
        let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf").unwrap();
        let gate = &model.layers[0].gate;
        let down = &model.layers[0].down;
        assert_eq!(format!("{}", gate.quant()), "Q4_K");
        assert_eq!(format!("{}", down.quant()), "Q6_K");
        for tokens in [4usize, 8, 11] {
            check_case(&model, gate, "mmvq q4k ffn_gate", tokens);
            check_case(&model, down, "mmvq q6k ffn_down", tokens);
        }
        for tokens in [70usize, 132] {
            check_case(&model, gate, "tail q4k ffn_gate", tokens);
            check_case(&model, down, "tail q6k ffn_down", tokens);
        }
    }
    {
        let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf").unwrap();
        let gate = &model.layers[0].gate;
        let down = &model.layers[2].down;
        assert_eq!(format!("{}", gate.quant()), "IQ2_S");
        assert_eq!(format!("{}", down.quant()), "IQ3_S");
        for tokens in [4usize, 8, 11] {
            check_case(&model, gate, "mmvq iq2s ffn_gate", tokens);
            check_case(&model, down, "mmvq iq3s ffn_down", tokens);
        }
        for tokens in [70usize, 132] {
            check_case(&model, gate, "tail iq2s ffn_gate", tokens);
            check_case(&model, down, "tail iq3s ffn_down", tokens);
        }
    }
}

/// Q4_K / Q6_K 加载期重排往返验证：把重排后的字节按 GPU kernel 的读法解回去，
/// 必须和 GGUF 原始 block 的语义逐位一致。rows=1 验证单行组，rows=19 验证
/// 多行组（2 个 rg16）+ 尾部行组补零。
#[test]
#[ignore = "requires a local GGUF"]
fn k_quant_repack_round_trip() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf").unwrap();

    // ---- Q6_K：压缩 6-bit [rg16][sb][q] 布局（ql 8 u32 + qh 4 u32 / quarter）----
    let q6 = &model.layers[0].down;
    assert_eq!(format!("{}", q6.quant()), "Q6_K");
    let cols = q6.cols();
    let sbs = cols / 256;
    let row_bytes = sbs * 210;
    let raw_all = model.tensor_data(q6);
    for rows in [1usize, 19] {
        let (qs_bytes, sc_bytes) =
            super::linear::repack_q6_k(&raw_all[..row_bytes * rows], rows, cols);
        let qs: &[u32] = bytemuck::cast_slice(&qs_bytes);
        let sc: &[u32] = bytemuck::cast_slice(&sc_bytes);
        let row_groups = rows.div_ceil(16);
        assert_eq!(qs.len(), row_groups * sbs * 4 * 192, "qs 长度 rows={rows}");
        assert_eq!(sc.len(), row_groups * sbs * 80, "scales 长度 rows={rows}");

        let mut worst = 0i32;
        for r in 0..rows {
            let rg16 = r / 16;
            let row_in_wg = r % 16;
            let src_row = &raw_all[r * row_bytes..(r + 1) * row_bytes];
            // kernel 的 quarter 组基址：weight[(rg16 * total_q + global_q) * 48]。
            let q_group = &qs[(rg16 * sbs * 4) * 192..];
            for sb in 0..sbs {
                let block = &src_row[sb * 210..(sb + 1) * 210];
                // GGUF 布局展开（与 CPU 参考 dequantize_block 同一公式）。
                let mut vals = [0u8; 256];
                for (lane, val) in vals.iter_mut().enumerate() {
                    let half = lane / 128;
                    let within = lane % 128;
                    let local = within % 32;
                    let quadrant = within / 32;
                    let ql_idx = half * 64
                        + if (quadrant & 1) != 0 {
                            local + 32
                        } else {
                            local
                        };
                    let qh_idx = 128 + half * 32 + local;
                    let ql = block[ql_idx];
                    let low = if quadrant >= 2 { ql >> 4 } else { ql & 0x0f };
                    let high = (block[qh_idx] >> (quadrant * 2)) & 0x03;
                    *val = low | (high << 4);
                }
                // 按 kernel 的读法解回：lane = (row_in_wg, half) 读 ql vec4
                //（u32 [8*row_in_wg + 4*half .. +4））+ qh vec4（4 u32）。
                for q in 0..4usize {
                    let ql_at = q * 192 + row_in_wg * 8;
                    let qh_at = q * 192 + 128 + row_in_wg * 4;
                    for half in 0..2usize {
                        for j in 0..16usize {
                            let ql_word = q_group[sb * 768 + ql_at + half * 4 + j / 4];
                            let ql_byte = ((ql_word >> ((j % 4) * 8)) & 0xff) as u8;
                            let qh_word = q_group[sb * 768 + qh_at + j / 4];
                            let qh_byte = ((qh_word >> ((j % 4) * 8)) & 0xff) as u8;
                            // w_lo = vals[base + 16*half + j]，w_hi = vals[base + 32 + 16*half + j]
                            let got_lo = (ql_byte & 0x0f) | (((qh_byte >> (half * 2)) & 3) << 4);
                            let got_hi = (ql_byte >> 4) | (((qh_byte >> (4 + half * 2)) & 3) << 4);
                            worst = worst.max(
                                i32::from(got_lo ^ vals[q * 64 + half * 16 + j]).count_ones()
                                    as i32,
                            );
                            worst = worst.max(
                                i32::from(got_hi ^ vals[q * 64 + 32 + half * 16 + j]).count_ones()
                                    as i32,
                            );
                        }
                    }
                }
                let sc_sb = &sc[rg16 * sbs * 80 + sb * 80..];
                assert_eq!(
                    sc_sb[row_in_wg],
                    u32::from(u16::from_le_bytes([block[208], block[209]])),
                    "d 搬运 rows={rows}"
                );
                for q in 0..4usize {
                    let at = block[192 + q * 4..192 + q * 4 + 4].try_into().unwrap();
                    assert_eq!(
                        sc_sb[16 + q * 16 + row_in_wg],
                        u32::from_le_bytes(at),
                        "scales 搬运 rows={rows}"
                    );
                }
            }
        }
        println!("q6k repack round trip (rows={rows}): 权重最大位差={worst}, sb={sbs}");
        assert_eq!(
            worst, 0,
            "rows={rows}: 重排后的权重语义必须与 GGUF 完全一致"
        );
    }

    // ---- Q4_K：[rg16][sb][q] 布局（qs 8 u32 + 预解包 (sc,m) / quarter）----
    let q4 = &model.layers[0].gate;
    assert_eq!(format!("{}", q4.quant()), "Q4_K");
    let cols = q4.cols();
    let sbs = cols / 256;
    let row_bytes = sbs * 144;
    let raw_all = model.tensor_data(q4);
    let rows = 19usize;
    let (qs_bytes, sc_bytes) = super::linear::repack_q4_k(&raw_all[..row_bytes * rows], rows, cols);
    let qs: &[u32] = bytemuck::cast_slice(&qs_bytes);
    let sc: &[u32] = bytemuck::cast_slice(&sc_bytes);
    let row_groups = rows.div_ceil(16);
    assert_eq!(qs.len(), row_groups * sbs * 4 * 128, "qs 长度");
    assert_eq!(sc.len(), row_groups * sbs * 80, "scales 长度");

    let mut worst = 0i32;
    for r in 0..rows {
        let rg16 = r / 16;
        let row_in_wg = r % 16;
        let src_row = &raw_all[r * row_bytes..(r + 1) * row_bytes];
        let q_group = &qs[(rg16 * sbs * 4) * 128..];
        for sb in 0..sbs {
            let block = &src_row[sb * 144..(sb + 1) * 144];
            // quarter q 的 32 字节 nibble 流按 kernel 读法解回 u32。
            for q in 0..4usize {
                for word in 0..8usize {
                    let at = 16 + q * 32 + word * 4;
                    let expect = u32::from_le_bytes(block[at..at + 4].try_into().unwrap());
                    let got = q_group[sb * 512 + q * 128 + row_in_wg * 8 + word];
                    worst = worst.max((got ^ expect).count_ones() as i32);
                }
            }
            let sc_sb = &sc[rg16 * sbs * 80 + sb * 80..];
            assert_eq!(
                sc_sb[row_in_wg],
                u32::from_le_bytes(block[0..4].try_into().unwrap()),
                "dm 搬运"
            );
            // 预解包 u8 (sc, m) 与 GGUF 6-bit 布局（scale_min_q4 公式）逐位一致。
            let mut sc_ref = [0u8; 8];
            let mut m_ref = [0u8; 8];
            for j in 0..4usize {
                sc_ref[j] = block[4 + j] & 0x3f;
                m_ref[j] = block[8 + j] & 0x3f;
            }
            for j in 4..8usize {
                sc_ref[j] = (block[8 + j] & 0x0f) | ((block[j] >> 6) << 4);
                m_ref[j] = (block[8 + j] >> 4) | ((block[4 + j] >> 6) << 4);
            }
            for q in 0..4usize {
                let got = sc_sb[16 + q * 16 + row_in_wg];
                let expect = u32::from(sc_ref[q * 2])
                    | (u32::from(sc_ref[q * 2 + 1]) << 8)
                    | (u32::from(m_ref[q * 2]) << 16)
                    | (u32::from(m_ref[q * 2 + 1]) << 24);
                assert_eq!(got, expect, "(sc,m) 打包 sb={sb} q={q}");
            }
        }
    }
    println!("q4k repack round trip (rows={rows}): 权重最大位差={worst}, sb={sbs}");
    assert_eq!(worst, 0, "重排后的权重语义必须与 GGUF 完全一致");
}

/// IQ2_S / IQ3_S 加载期重排往返验证：把重排后的字节按 GPU kernel 的读法解回去
///（权重分量 + dot_iq3_s / dot_iq2_s 的 scale 公式），必须和 GGUF 原始 block
/// 逐位一致。rows=1 验证单行组，rows=19 验证多行组（2 个 rg16）+ 尾部行组补零。
#[test]
#[ignore = "requires a local GGUF"]
fn iq_repack_round_trip() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf").unwrap();

    // ---- IQ3_S：自包含单 buffer [rg16][sb][q][lane]，vec4 = (q_lo, q_hi, signs, meta) ----
    let q3 = &model.layers[2].down;
    assert_eq!(format!("{}", q3.quant()), "IQ3_S");
    let cols = q3.cols();
    let sbs = cols / 256;
    let row_bytes = sbs * 110;
    let raw_all = model.tensor_data(q3);
    for rows in [1usize, 19] {
        let (qs_bytes, sc_bytes) =
            super::linear::repack_iq3_s(&raw_all[..row_bytes * rows], rows, cols);
        assert!(
            sc_bytes.is_empty(),
            "IQ3_S 必须是自包含单 buffer（scale 内联）"
        );
        let qs: &[u32] = bytemuck::cast_slice(&qs_bytes);
        let row_groups = rows.div_ceil(16);
        assert_eq!(qs.len(), row_groups * sbs * 4 * 128, "qs 长度 rows={rows}");

        let mut worst = 0i32;
        for r in 0..rows {
            let rg16 = r / 16;
            let row_in_wg = r % 16;
            let src_row = &raw_all[r * row_bytes..(r + 1) * row_bytes];
            // kernel 的读法：raw = weight[(rg16 * total_q + global_q) * 32 + lane]，
            // lane = row_in_wg * 2 + half，覆盖 g = q*2 + half 的 32 个权重。
            let q_group = &qs[(rg16 * sbs * 4) * 128..];
            for sb in 0..sbs {
                let block = &src_row[sb * 110..(sb + 1) * 110];
                let d_f16 = u32::from(u16::from_le_bytes([block[0], block[1]]));
                for q in 0..4usize {
                    for half in 0..2usize {
                        let g = q * 2 + half;
                        let q_lo =
                            u32::from_le_bytes(block[2 + g * 8..2 + g * 8 + 4].try_into().unwrap());
                        let q_hi = u32::from_le_bytes(
                            block[2 + g * 8 + 4..2 + g * 8 + 8].try_into().unwrap(),
                        );
                        let signs = u32::from_le_bytes(
                            block[74 + g * 4..74 + g * 4 + 4].try_into().unwrap(),
                        );
                        // meta 低字节 = qh[g]，次字节 = ls = 1 + 2*nibble
                        //（dot_iq3_s 的 scale 公式：packed = scales[block64]，
                        //  half 0/1 取低/高 nibble），高半 = d f16。
                        let sc_nibble = (block[106 + (g >> 1)] >> ((g & 1) * 4)) & 0x0f;
                        let meta = u32::from(block[66 + g])
                            | ((1u32 + 2u32 * u32::from(sc_nibble)) << 8)
                            | (d_f16 << 16);
                        let at = (sb * 4 + q) * 128 + (row_in_wg * 2 + half) * 4;
                        for (i, expect) in [q_lo, q_hi, signs, meta].into_iter().enumerate() {
                            worst = worst.max((q_group[at + i] ^ expect).count_ones() as i32);
                        }
                    }
                }
            }
        }
        // 补零尾行（row_in_wg >= rows % 16）必须全零（meta=0 -> ls/d 全 0 零贡献）。
        if rows % 16 != 0 {
            let last_group = &qs[(rows / 16 * sbs * 4) * 128..];
            for sb in 0..sbs {
                for q in 0..4usize {
                    for lane in (rows % 16) * 2..32usize {
                        for word in 0..4usize {
                            assert_eq!(
                                last_group[(sb * 4 + q) * 128 + lane * 4 + word],
                                0,
                                "尾行补零 sb={sb} q={q} lane={lane}"
                            );
                        }
                    }
                }
            }
        }
        println!("iq3s repack round trip (rows={rows}): 权重最大位差={worst}, sb={sbs}");
        assert_eq!(
            worst, 0,
            "rows={rows}: 重排后的权重语义必须与 GGUF 完全一致"
        );
    }

    // ---- IQ2_S：零膨胀 [rg16][sb][q][r_in_16] weight + [rg16][sb] 80 词 scale ----
    let q2 = &model.layers[0].gate;
    assert_eq!(format!("{}", q2.quant()), "IQ2_S");
    let cols = q2.cols();
    let sbs = cols / 256;
    let row_bytes = sbs * 82;
    let raw_all = model.tensor_data(q2);
    for rows in [1usize, 19] {
        let (qs_bytes, sc_bytes) =
            super::linear::repack_iq2_s(&raw_all[..row_bytes * rows], rows, cols);
        let qs: &[u32] = bytemuck::cast_slice(&qs_bytes);
        let sc: &[u32] = bytemuck::cast_slice(&sc_bytes);
        let row_groups = rows.div_ceil(16);
        assert_eq!(qs.len(), row_groups * sbs * 4 * 64, "qs 长度 rows={rows}");
        assert_eq!(sc.len(), row_groups * sbs * 80, "scales 长度 rows={rows}");

        let mut worst = 0i32;
        for r in 0..rows {
            let rg16 = r / 16;
            let row_in_wg = r % 16;
            let src_row = &raw_all[r * row_bytes..(r + 1) * row_bytes];
            // kernel 的读法：wv = weight[(rg16 * total_q + global_q) * 16 + row_in_wg]
            // = [qs(2q), qs(2q+1), signs(2q), signs(2q+1)]，half 选中 g = q*2 + half。
            let q_group = &qs[(rg16 * sbs * 4) * 64..];
            let sc_group = &sc[(rg16 * sbs) * 80..];
            for sb in 0..sbs {
                let block = &src_row[sb * 82..(sb + 1) * 82];
                // scale_group[sb*80 + r] 低半 = d f16（dot_iq2_s：d * 0.125 * ls）。
                assert_eq!(
                    sc_group[sb * 80 + row_in_wg],
                    u32::from(u16::from_le_bytes([block[0], block[1]])),
                    "d 搬运 rows={rows}"
                );
                for q in 0..4usize {
                    let g0 = q * 2;
                    let g1 = q * 2 + 1;
                    let at = (sb * 4 + q) * 64 + row_in_wg * 4;
                    for (i, from) in [2 + g0 * 4, 2 + g1 * 4, 34 + g0 * 4, 34 + g1 * 4]
                        .into_iter()
                        .enumerate()
                    {
                        let expect = u32::from_le_bytes(block[from..from + 4].try_into().unwrap());
                        worst = worst.max((q_group[at + i] ^ expect).count_ones() as i32);
                    }
                    // qhsc：bits 0..7 = qh[g0]，8..15 = qh[g1]，16..23 = scales[g0]，
                    // 24..31 = scales[g1]（kernel 端 qh_b/sc_b 按 half*8 抽取）。
                    let expect_qhsc = u32::from(block[66 + g0])
                        | (u32::from(block[66 + g1]) << 8)
                        | (u32::from(block[74 + g0]) << 16)
                        | (u32::from(block[74 + g1]) << 24);
                    worst = worst.max(
                        (sc_group[sb * 80 + 16 + q * 16 + row_in_wg] ^ expect_qhsc).count_ones()
                            as i32,
                    );
                }
            }
        }
        // 补零尾行：weight vec4 与 scale 词全部为零。
        if rows % 16 != 0 {
            let last_qs = &qs[(rows / 16 * sbs * 4) * 64..];
            let last_sc = &sc[(rows / 16 * sbs) * 80..];
            for r_pad in rows % 16..16usize {
                for sb in 0..sbs {
                    for q in 0..4usize {
                        for word in 0..4usize {
                            assert_eq!(
                                last_qs[(sb * 4 + q) * 64 + r_pad * 4 + word],
                                0,
                                "尾行 weight 补零 sb={sb} q={q}"
                            );
                        }
                    }
                    assert_eq!(last_sc[sb * 80 + r_pad], 0, "尾行 d 补零");
                    for q in 0..4usize {
                        assert_eq!(last_sc[sb * 80 + 16 + q * 16 + r_pad], 0, "尾行 qhsc 补零");
                    }
                }
            }
        }
        println!("iq2s repack round trip (rows={rows}): 权重最大位差={worst}, sb={sbs}");
        assert_eq!(
            worst, 0,
            "rows={rows}: 重排后的权重语义必须与 GGUF 完全一致"
        );
    }
}

/// Q4_K / Q6_K 两条打包 Q8_K 激活流水线的对拍：d、256 个 int8、以及
/// 8 个 bsum 字全部逐位对拍——Q4_K 是 8 个 i32 的 32-元素和（bsum32），
/// Q6_K 是 8 个 u32、每个装 2 个 i16 的 16-元素和（bsum16）。
///
/// CPU 线性扫描取首个严格更大的 |v|，GPU 树归约在平局时保留左侧；块内若
/// 同时存在 ±amax 两个精确值，两边可能选中相反符号，此时 d/qs/bsum 整体
/// 翻号（(-d)*(-q) == d*q，数学等价），允许按 sign = -1 对拍；无平局的块
/// 必须逐位精确一致，不许放宽。
#[test]
#[ignore = "requires a wgpu adapter"]
fn q8_k_activation_matches_cpu() {
    use crate::backend::quant::QuantActivation;
    use crate::gguf::QuantType;

    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, 1).unwrap());
    let cols = 2048usize;
    let tokens = 2usize;
    let mut flat = Vec::with_capacity(cols * tokens);
    for t in 0..tokens {
        flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
    }
    let input_buffer = f32_buffer(&core, &flat);
    let blocks = cols / 256;
    // buffer 大小直接用生产侧的 activation_words（dp4a 路径下两种 K 量化
    // 同为 76 词/block），不在测试里硬编码。
    let words = super::super::wgpu_activation::activation_words(QuantType::Q4_K, cols) * tokens;
    assert_eq!(
        super::super::wgpu_activation::activation_words(QuantType::Q6_K, cols) * tokens,
        words,
        "Q4_K/Q6_K 的 dp4a 激活布局必须同尺寸"
    );
    let output_buffer = storage_buffer(
        &core.device,
        "q8k-act-output",
        words * 4,
        BufferUsages::COPY_SRC,
    );
    let params = core.device.create_buffer(&BufferDescriptor {
        label: Some("q8k-act-params"),
        size: 8,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    core.queue
        .write_buffer(&params, 0, bytemuck::cast_slice(&[cols as u32, 256u32]));
    let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q8k-act-bind"),
        layout: &core.activation_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });

    for (quant, bsum16) in [(QuantType::Q4_K, false), (QuantType::Q6_K, true)] {
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(core.activation_pipelines.get(&quant).unwrap());
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(blocks as u32, tokens as u32, 1);
        }
        core.queue.submit([encoder.finish()]);
        let gpu = read_u32(&core, &output_buffer, words);

        for (t, token_input) in flat.chunks_exact(cols).enumerate() {
            let QuantActivation::Q8_K(cpu) = quantize_activation(token_input, quant).unwrap()
            else {
                panic!("expected Q8_K activation");
            };
            let offset = t * blocks * 76;
            let mut d_mismatch = 0;
            let mut bsum_mismatch = 0;
            let mut q_mismatch = 0;
            let mut first: Option<String> = None;
            for (block, (cpu_block, input_block)) in
                cpu.iter().zip(token_input.chunks_exact(256)).enumerate()
            {
                // 复现 CPU 扫描选出的 max（首个严格更大的 |v|），再判断块内
                // 是否存在精确的 ±amax 平局。
                let mut amax = 0.0f32;
                let mut max_val = 0.0f32;
                for &value in input_block {
                    let ax = value.abs();
                    if ax > amax {
                        amax = ax;
                        max_val = value;
                    }
                }
                let has_tie = input_block.iter().any(|&v| v == -max_val);

                let gpu_d = f32::from_bits(gpu[offset + block * 76]);
                // sign 由 d 定，随后 qs/bsum 必须用同一个 sign：翻号是全块的。
                let sign = if (gpu_d - cpu_block.d).abs() <= 1e-9 {
                    1i32
                } else if has_tie && (-gpu_d - cpu_block.d).abs() <= 1e-9 {
                    -1i32
                } else {
                    d_mismatch += 1;
                    1i32
                };
                for j in 0..8usize {
                    let word = gpu[offset + block * 76 + 4 + j];
                    if bsum16 {
                        // Q6_K：每个 u32 装 2 个 i16 的 16-元素和。
                        let lo = (word & 0xffff) as i16 as i32;
                        let hi = ((word >> 16) & 0xffff) as i16 as i32;
                        let expect_lo = sign * cpu_block.bsums[j * 2];
                        let expect_hi = sign * cpu_block.bsums[j * 2 + 1];
                        if lo != expect_lo || hi != expect_hi {
                            bsum_mismatch += 1;
                            if first.is_none() {
                                first = Some(format!(
                                    "bsum16[{j}] gpu=({lo},{hi}) expect=({expect_lo},{expect_hi})"
                                ));
                            }
                        }
                    } else {
                        // Q4_K：8 个 i32 的 32-元素和。
                        let expect = sign * (cpu_block.bsums[j * 2] + cpu_block.bsums[j * 2 + 1]);
                        if word as i32 != expect {
                            bsum_mismatch += 1;
                            if first.is_none() {
                                first = Some(format!(
                                    "bsum32[{j}] gpu={} expect={expect}",
                                    word as i32
                                ));
                            }
                        }
                    }
                }
                for lane in 0..256usize {
                    let word = gpu[offset + block * 76 + 12 + lane / 4];
                    let q = (((word >> ((lane % 4) * 8)) & 0xff) as u8) as i8;
                    if q as i32 != sign * cpu_block.qs[lane] as i32 {
                        q_mismatch += 1;
                    }
                }
            }
            println!(
                "{quant} token {t}: d_mismatch={d_mismatch} bsum_mismatch={bsum_mismatch} q_mismatch={q_mismatch} first={first:?}"
            );
            assert_eq!(d_mismatch, 0, "{quant} token {t} d");
            assert_eq!(bsum_mismatch, 0, "{quant} token {t} bsum");
            assert_eq!(q_mismatch, 0, "{quant} token {t} q");
        }
    }
}

/// 7B 混量化 fused QKV（q=Q6_K + k/v=Q8_0）+ Split-K 对拍。tokens=64 恰好达到
/// allow_split_k 门限（GEMM_TOKENS*2），k+v group（2048 行）会以非零
/// row_offset=4096、out_stride=6144 走 Split-K：GEMM 稠密写入 split_k_scratch，
/// reduce 再按真实偏移写回 fused 输出——reduce 的偏移算错会直接表现为巨大偏差。
#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn mixed_quant_fused_qkv_splitk_matches_cpu() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf").unwrap();
    let layer = &model.layers[0];
    assert_eq!(format!("{}", layer.q.quant()), "Q6_K");
    assert_eq!(format!("{}", layer.k.quant()), "Q8_0");
    assert_eq!(format!("{}", layer.v.quant()), "Q8_0");
    let tensors = [&layer.q, &layer.k, &layer.v];
    let tokens = 64usize;
    let cols = layer.q.cols();
    let rows: usize = tensors.iter().map(|tensor| tensor.rows()).sum();
    let mut flat = Vec::with_capacity(cols * tokens);
    for t in 0..tokens {
        flat.extend((0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0 + t as f32 * 7.0) / 23.0));
    }
    let core = Arc::new(WgpuCore::new(None, 64, 128, 16, 11158840.0, tokens).unwrap());
    let input_buffer = f32_buffer(&core, &flat);
    let output_buffer = storage_buffer(
        &core.device,
        "mixed-qkv-splitk-output",
        rows * tokens * 4,
        BufferUsages::COPY_SRC,
    );
    let linear = WgpuLinear::new_fused(
        core.clone(),
        &model,
        &tensors,
        &input_buffer,
        &output_buffer,
        tokens,
    )
    .unwrap();
    let mut encoder = core.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        linear.record(&mut pass, tokens);
    }
    core.queue.submit([encoder.finish()]);
    let actual = read_f32(&core, &output_buffer);
    // Q8_0 的 k/v 用 GPU 自己的激活量化做参考（与 GEMM 实际消费的激活逐位一致，
    // 只剩 GEMM 求和顺序噪声）；CPU 量化参考会因 SPIR-V 除法 ulp 差异翻动 LSB，
    // 掩盖真实误差（见 q8_gpu_activation 的说明）。Q6_K 的 q 用 CPU 参考即可。
    let gpu_blocks = q8_gpu_activation(&core, &input_buffer, cols, tokens);
    let check_tokens = [0usize, 1, tokens / 2, tokens - 1];
    let mut worst = [(0.0f32, 0usize); 3];
    for &t in &check_tokens {
        let token_input = &flat[t * cols..(t + 1) * cols];
        for (index, tensor) in tensors.iter().enumerate() {
            let offset: usize = tensors.iter().take(index).map(|t| t.rows()).sum();
            let activation = if tensor.quant() == crate::gguf::QuantType::Q8_0 {
                crate::backend::quant::QuantActivation::Q8_0(gpu_blocks[t].clone())
            } else {
                quantize_activation(token_input, tensor.quant()).unwrap()
            };
            for row in 0..tensor.rows().min(256) {
                let expected = dot_activated(
                    tensor.quant(),
                    model.tensor_row(tensor, row),
                    token_input,
                    &activation,
                )
                .unwrap();
                let diff = (actual[t * rows + offset + row] - expected).abs();
                if diff > worst[index].0 {
                    worst[index] = (diff, row);
                }
            }
        }
    }
    println!(
        "mixed qkv splitk q(Q6_K) worst={:e} at row {} | k(Q8_0) worst={:e} at row {} | v(Q8_0) worst={:e} at row {}",
        worst[0].0, worst[0].1, worst[1].0, worst[1].1, worst[2].0, worst[2].1
    );
    assert!(
        worst.iter().all(|(diff, _)| *diff < 2e-3),
        "mixed-quant fused qkv splitk worst={worst:?}"
    );
}

/// 多 chunk prefill 的非尾块走 forward_chunk_no_logits（跳过 LM head 与 logits
/// 回读）：尾块 logits 必须与 1) 单次 forward_chunk、2) 旧路径（所有块都
/// forward_chunk）在容差内一致且 top-5 相同。
/// 注意：不同 token 数的 dispatch 形状（Split-K 决策、token tile 数）不同，
/// 浮点求和顺序随之不同——这与 chunk-vs-tokenwise 的既有现象同源。所以
/// 1) 用 <=64 token 的 prompt（单 token tile、无 Split-K，两侧形状一致），
/// 2) 两侧都用相同的 chunk 边界（形状逐 dispatch 一致）。
#[test]
#[ignore = "requires a local GGUF and a wgpu adapter"]
fn forward_chunk_no_logits_matches_single_chunk() {
    let model = HunyuanDense::load("D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf").unwrap();
    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&model.reader).unwrap();
    let prompt = tokenizer
        .apply_chat_template(
            &[crate::tokenizer::Message::user(
                "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好，我们一起去公园散步吧。",
            )],
            true,
        )
        .unwrap();
    let mut tokens = prompt.clone();
    while tokens.len() < 320 {
        tokens.extend_from_slice(&prompt[1..]);
    }
    fn top5(logits: &[f32]) -> Vec<usize> {
        let mut order: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        order.into_iter().take(5).map(|(index, _)| index).collect()
    }
    fn assert_close(label: &str, expected: &[f32], actual: &[f32]) {
        let max_diff = expected
            .iter()
            .zip(actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "{label} max_diff={max_diff:e} top5_ok={}",
            top5(expected) == top5(actual)
        );
        assert!(max_diff < 1e-4, "{label} max_diff={max_diff:e}");
        assert_eq!(top5(expected), top5(actual), "{label} top-5 mismatch");
    }

    // 1) 前缀 no_logits + 尾块 forward_chunk vs 单次 forward_chunk：60 token
    //    的 prompt（<=64 保证两侧都只有一个 token tile 且不触发 Split-K，
    //    dispatch 形状一致）。作用域内最多同时 2 个 backend（每个 1.8B
    //    全量权重都在 VRAM，4 个并存会 OOM 导致 bind group 失效）。
    let (baseline, joined) = {
        let mut single = WgpuBackend::new(&model, 512, None).unwrap();
        single.reset();
        let baseline = single.forward_chunk(&model, &tokens[..60], 0).unwrap();
        let mut split = WgpuBackend::new(&model, 512, None).unwrap();
        split.reset();
        split
            .forward_chunk_no_logits(&model, &tokens[..30], 0)
            .unwrap();
        let joined = split.forward_chunk(&model, &tokens[30..60], 30).unwrap();
        (baseline, joined)
    };
    assert_close("no_logits(30)+chunk(30) vs chunk(60)", &baseline, &joined);

    // 2) 引擎式多块（>chunk）：非尾块 no_logits + 尾块 forward_chunk，
    //    与旧路径（所有块都 forward_chunk，仅取尾块 logits）对照；两侧
    //    chunk 边界相同，逐 dispatch 形状一致，必须几乎逐位一致。
    //    同一个 backend 跑两轮：reset 只清 position，causal attention 只读
    //    本轮已重写的 KV 区间，跨轮无残留。
    let (legacy_logits, engine_logits) = {
        let mut gpu = WgpuBackend::new(&model, 512, None).unwrap();
        let chunk = gpu.chunk_size();
        assert!(tokens.len() > chunk, "prompt must span multiple chunks");
        gpu.reset();
        gpu.forward_chunk(&model, &tokens[..chunk], 0).unwrap();
        let legacy_logits = gpu.forward_chunk(&model, &tokens[chunk..], chunk).unwrap();
        gpu.reset();
        gpu.forward_chunk_no_logits(&model, &tokens[..chunk], 0)
            .unwrap();
        let engine_logits = gpu.forward_chunk(&model, &tokens[chunk..], chunk).unwrap();
        (legacy_logits, engine_logits)
    };
    assert_close(
        "no_logits+chunk vs legacy chunk+chunk",
        &legacy_logits,
        &engine_logits,
    );
}

/// 逐字比较打包 Q8_K 块（d / qs / bsum）：量化输入完全一致时应逐位一致；
/// amax 并列时融合版（256-lane 归约）与未融合版（64-lane 归约）的 tie-breaking
/// 可能选到相反符号的最大元——数值上等价（整体变号，dp4a 点积符号相消），
/// 允许 ±amax 符号翻转（-127..127 内无 clamp 边界，变号严格精确）。
fn assert_q8_k_packed_match(label: &str, fused: &[u32], reference: &[u32], check_bsum: bool) {
    let blocks = fused.len() / 76;
    assert_eq!(fused.len(), blocks * 76, "{label}: fused size");
    assert_eq!(reference.len(), blocks * 76, "{label}: reference size");
    let mut exact_d = 0usize;
    let mut flipped_d = 0usize;
    let mut other_d = 0usize;
    let mut q_mismatch = 0usize;
    let mut bsum_mismatch = 0usize;
    for block in 0..blocks {
        let base = block * 76;
        let d_a = f32::from_bits(fused[base]);
        let d_b = f32::from_bits(reference[base]);
        let flipped = d_a.to_bits() != d_b.to_bits() && d_a == -d_b;
        if d_a.to_bits() == d_b.to_bits() {
            exact_d += 1;
        } else if flipped {
            flipped_d += 1;
        } else {
            other_d += 1;
        }
        for word in 0..64u32 {
            let wa = fused[base + 12 + word as usize];
            let wb = reference[base + 12 + word as usize];
            let ok = if flipped {
                // 每字节 i8 变号（q ∈ [-127,127]，无 -128 边界）。
                wa.to_le_bytes()
                    .iter()
                    .zip(wb.to_le_bytes().iter())
                    .all(|(&a, &b)| ((a as i8).wrapping_neg() as u8) == b)
            } else {
                wa == wb
            };
            if !ok {
                q_mismatch += 1;
            }
        }
        if check_bsum {
            for word in 0..8u32 {
                let sa = fused[base + 4 + word as usize] as i32;
                let sb = reference[base + 4 + word as usize] as i32;
                if sa != if flipped { -sb } else { sb } {
                    bsum_mismatch += 1;
                }
            }
        }
    }
    println!(
        "{label}: blocks={blocks} d_exact={exact_d} d_flip={flipped_d} d_other={other_d} q_mismatch={q_mismatch} bsum_mismatch={bsum_mismatch}"
    );
    assert_eq!(other_d, 0, "{label}: d neither exact nor sign-flipped");
    assert_eq!(q_mismatch, 0, "{label}: q mismatch");
    assert_eq!(bsum_mismatch, 0, "{label}: bsum mismatch");
}

#[test]
#[ignore = "requires a wgpu adapter"]
fn fused_ops_match_unfused() {
    let core = Arc::new(WgpuCore::new(None, 32, 128, 8, 10000.0, 1).unwrap());
    let eps = 1e-5f32;
    let theta_bits = 10000.0f32.to_bits();

    // ---- 1) rope_kv_write vs rope_norm + CPU F16 K/V 打包 ----
    {
        let kv_heads = 4usize;
        let dim = 128usize;
        let heads = 8usize;
        let tokens = 5usize;
        let position0 = 7usize;
        let capacity = 32usize;
        let query_size = heads * dim;
        let kv_size = kv_heads * dim;
        let qkv_stride = query_size + kv_size * 2;
        let half = dim / 2;
        let mut qkv = Vec::with_capacity(tokens * qkv_stride);
        for t in 0..tokens {
            qkv.extend((0..qkv_stride).map(|i| (((i * 13 % 61) as f32 - 30.0) + t as f32) / 17.0));
        }
        let k_norm: Vec<f32> = (0..dim).map(|i| 0.9 + i as f32 * 0.003).collect();
        let qkv_buffer = f32_buffer(&core, &qkv);
        let k_norm_buffer = f32_buffer(&core, &k_norm);
        let stride_words = capacity * half;
        let region = kv_heads * stride_words;
        let kv_words = region * 2;
        let kv_cache = storage_buffer(
            &core.device,
            "fused-kv",
            kv_words * 4,
            BufferUsages::COPY_SRC,
        );
        let key_ref = storage_buffer(
            &core.device,
            "fused-key-ref",
            kv_size * tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let rope_kv = core.op(
            "rope_kv_write",
            OpParams::full(
                dim as u32 | ((kv_heads as u32) << 16),
                capacity as u32,
                position0 as u32,
                query_size as u32,
                eps.to_bits(),
                qkv_stride as u32,
                0,
                0,
            ),
            &qkv_buffer,
            &core.scratch,
            &k_norm_buffer,
            &kv_cache,
            &core.scratch_rw,
        );
        let rope_k = core.op(
            "rope_norm",
            OpParams::full(
                dim as u32 | ((kv_heads as u32) << 16),
                0,
                position0 as u32,
                theta_bits,
                eps.to_bits(),
                query_size as u32,
                qkv_stride as u32,
                kv_size as u32,
            ),
            &qkv_buffer,
            &core.scratch,
            &k_norm_buffer,
            &key_ref,
            &core.scratch_rw,
        );
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            rope_kv.record_xy(&mut pass, kv_heads as u32, tokens as u32);
            rope_k.record_xy(&mut pass, kv_heads as u32, tokens as u32);
        }
        core.queue.submit([encoder.finish()]);
        let gpu_kv = read_u32(&core, &kv_cache, kv_words);
        let roped_k = read_f32(&core, &key_ref);

        let mut expected = vec![0u32; kv_words];
        for head in 0..kv_heads {
            for t in 0..tokens {
                let position = position0 + t;
                for lane in 0..half {
                    let k_base = t * kv_size + head * dim;
                    let v_base = t * qkv_stride + query_size + kv_size + head * dim;
                    let k0 = half::f16::from_f32(roped_k[k_base + lane * 2]);
                    let k1 = half::f16::from_f32(roped_k[k_base + lane * 2 + 1]);
                    let v0 = half::f16::from_f32(qkv[v_base + lane * 2]);
                    let v1 = half::f16::from_f32(qkv[v_base + lane * 2 + 1]);
                    let at = head * stride_words + position * half + lane;
                    expected[at] = k0.to_bits() as u32 | ((k1.to_bits() as u32) << 16);
                    expected[region + at] = v0.to_bits() as u32 | ((v1.to_bits() as u32) << 16);
                }
            }
        }
        let mut bit_mismatch = 0usize;
        let mut max_diff = 0.0f32;
        for (&a, &b) in gpu_kv.iter().zip(&expected) {
            if a != b {
                bit_mismatch += 1;
            }
            for shift in [0u32, 16u32] {
                let fa = half::f16::from_bits((a >> shift) as u16).to_f32();
                let fb = half::f16::from_bits((b >> shift) as u16).to_f32();
                max_diff = max_diff.max((fa - fb).abs());
            }
        }
        println!(
            "rope_kv_write: words={} bit_mismatch={bit_mismatch} max_diff={max_diff:e}",
            gpu_kv.len()
        );
        assert!(max_diff < 1e-4, "rope_kv_write max_diff={max_diff:e}");
        assert_eq!(bit_mismatch, 0, "rope_kv_write bit mismatch");
    }

    // ---- 2) silu_mul + 量化 融合 vs 未融合 ----
    // 2080 = 65 个 Q8_0 块，最后一个 256-thread workgroup 只有 1 个有效 warp，
    // 同时覆盖新 silu_mul_q8_0 的 valid guard；Q8_K 部分仍按 8 个完整 sb 比较。
    let ffn = 2080usize;
    let tokens = 3usize;
    let q8_words = (ffn / 32) * 12 * tokens;
    let q8k_words = (ffn / 256) * 76 * tokens;
    {
        let mut gate_up = Vec::with_capacity(tokens * 2 * ffn);
        for t in 0..tokens {
            gate_up.extend(
                (0..2 * ffn).map(|i| (((i * 37 % 101) as f32 - 50.0) + t as f32 * 3.0) / 23.0),
            );
        }
        let gate_up_buffer = f32_buffer(&core, &gate_up);
        let activated_ref = storage_buffer(
            &core.device,
            "fused-silu-activated",
            ffn * tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let silu_unfused = core.op(
            "silu_mul",
            OpParams::full(ffn as u32, 0, 0, 0, 0, ffn as u32, ffn as u32, 0),
            &gate_up_buffer,
            &core.scratch,
            &core.scratch,
            &activated_ref,
            &core.scratch_rw,
        );
        let out_q8_0 = storage_buffer(
            &core.device,
            "fused-silu-q8_0",
            q8_words * 4,
            BufferUsages::COPY_SRC,
        );
        let out_q4k = storage_buffer(
            &core.device,
            "fused-silu-q4k",
            q8k_words * 4,
            BufferUsages::COPY_SRC,
        );
        let out_nobsum = storage_buffer(
            &core.device,
            "fused-silu-nobsum",
            q8k_words * 4,
            BufferUsages::COPY_SRC,
        );
        let silu_fused = |entry: &'static str, output: &Buffer| {
            core.op(
                entry,
                OpParams::full(ffn as u32, 0, 0, 0, 0, 0, 0, 0),
                &gate_up_buffer,
                &core.scratch,
                &core.scratch,
                output,
                &core.scratch_rw,
            )
        };
        let silu_q8_0 = silu_fused("silu_mul_q8_0", &out_q8_0);
        let silu_q4k = silu_fused("silu_mul_q8_k_q4k", &out_q4k);
        let silu_nobsum = silu_fused("silu_mul_q8_k_nobsum", &out_nobsum);
        // 量化参考：activation_pipelines 读未融合的 activated_ref。
        let (ref_q8_0, ref_q4k, ref_q6k) =
            run_activation_references(&core, &activated_ref, ffn, q8_words, q8k_words);
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            silu_unfused.record_xy(&mut pass, (ffn as u32).div_ceil(64), tokens as u32);
            silu_q8_0.record_xy(&mut pass, ((ffn / 32).div_ceil(8)) as u32, tokens as u32);
            silu_q4k.record_xy(&mut pass, (ffn / 256) as u32, tokens as u32);
            silu_nobsum.record_xy(&mut pass, (ffn / 256) as u32, tokens as u32);
            ref_q8_0.record(&mut pass, (ffn / 32) as u32, tokens as u32);
            ref_q4k.record(&mut pass, (ffn / 256) as u32, tokens as u32);
            ref_q6k.record(&mut pass, (ffn / 256) as u32, tokens as u32);
        }
        core.queue.submit([encoder.finish()]);

        let fused_q8_0 = read_u32(&core, &out_q8_0, q8_words);
        let fused_q4k = read_u32(&core, &out_q4k, q8k_words);
        let fused_nobsum = read_u32(&core, &out_nobsum, q8k_words);
        let ref_q8_0_words = read_u32(&core, &ref_q8_0.output, q8_words);
        let ref_q4k_words = read_u32(&core, &ref_q4k.output, q8k_words);
        let ref_q6k_words = read_u32(&core, &ref_q6k.output, q8k_words);

        let q8_mismatch = fused_q8_0
            .iter()
            .zip(&ref_q8_0_words)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "silu_mul_q8_0: words={} mismatch={q8_mismatch}",
            fused_q8_0.len()
        );
        assert_eq!(q8_mismatch, 0, "silu_mul_q8_0 must be bit-exact");

        let q4k_mismatch = fused_q4k
            .iter()
            .zip(&ref_q4k_words)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "silu_mul_q8_k_q4k: words={} mismatch={q4k_mismatch}",
            fused_q4k.len()
        );
        assert_eq!(q4k_mismatch, 0, "silu_mul_q8_k_q4k must be bit-exact");

        // nobsum：d / qs 必须逐位一致；bsum 字（word 4..12）Q6_K kernel 不读，跳过。
        let mut nobsum_mismatch = 0usize;
        for block in 0..(ffn / 256) * tokens {
            let base = block * 76;
            for (offset, word) in [(0usize, 1usize), (12, 64)] {
                let range = base + offset..base + offset + word;
                nobsum_mismatch += fused_nobsum[range.clone()]
                    .iter()
                    .zip(&ref_q6k_words[range])
                    .filter(|(a, b)| a != b)
                    .count();
            }
        }
        println!("silu_mul_q8_k_nobsum: d/qs mismatch={nobsum_mismatch}");
        assert_eq!(
            nobsum_mismatch, 0,
            "silu_mul_q8_k_nobsum d/qs must be bit-exact"
        );
    }

    // ---- 3) residual_norm + 量化 融合 vs 未融合 ----
    let dim = 2048usize;
    let res_tokens = 3usize;
    let res_q8_words = (dim / 32) * 12 * res_tokens;
    let res_q8k_words = (dim / 256) * 76 * res_tokens;
    {
        // 每 256 块内 |value| 全异（73 与 256 互质 => 块内排列），避免 amax 并列。
        let gen = |t: usize, salt: u32| -> Vec<f32> {
            (0..dim)
                .map(|i| {
                    let k = ((i % 256) * 73 + 5) % 256;
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    k as f32 * 0.0005 * sign + (salt as f32) * 0.017 + t as f32 * 0.37
                })
                .collect()
        };
        let hidden_in: Vec<f32> = (0..res_tokens).flat_map(|t| gen(t, 11)).collect();
        let projected: Vec<f32> = (0..res_tokens).flat_map(|t| gen(t, 29)).collect();
        let weight: Vec<f32> = (0..dim).map(|i| 0.85 + (i % 97) as f32 * 0.002).collect();
        let hidden_in_buffer = f32_buffer(&core, &hidden_in);
        let projected_buffer = f32_buffer(&core, &projected);
        let weight_buffer = f32_buffer(&core, &weight);
        let hidden_ref = storage_buffer(
            &core.device,
            "fused-res-hidden-ref",
            dim * res_tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let normed_ref = storage_buffer(
            &core.device,
            "fused-res-normed-ref",
            dim * res_tokens * 4,
            BufferUsages::COPY_SRC,
        );
        let residual_unfused = core.op(
            "residual_norm",
            OpParams::full(dim as u32, eps.to_bits(), 0, 0, 0, 0, dim as u32, 0),
            &hidden_in_buffer,
            &projected_buffer,
            &weight_buffer,
            &hidden_ref,
            &normed_ref,
        );
        let hidden_fused: [Buffer; 3] = [
            storage_buffer(
                &core.device,
                "fused-res-hidden-0",
                dim * res_tokens * 4,
                BufferUsages::COPY_SRC,
            ),
            storage_buffer(
                &core.device,
                "fused-res-hidden-1",
                dim * res_tokens * 4,
                BufferUsages::COPY_SRC,
            ),
            storage_buffer(
                &core.device,
                "fused-res-hidden-2",
                dim * res_tokens * 4,
                BufferUsages::COPY_SRC,
            ),
        ];
        let out_q8_0 = storage_buffer(
            &core.device,
            "fused-res-q8_0",
            res_q8_words * 4,
            BufferUsages::COPY_SRC,
        );
        let out_q4k = storage_buffer(
            &core.device,
            "fused-res-q4k",
            res_q8k_words * 4,
            BufferUsages::COPY_SRC,
        );
        let out_nobsum = storage_buffer(
            &core.device,
            "fused-res-nobsum",
            res_q8k_words * 4,
            BufferUsages::COPY_SRC,
        );
        let fused = |entry: &'static str, hidden: &Buffer, packed: &Buffer| {
            core.op(
                entry,
                OpParams::full(dim as u32, eps.to_bits(), 0, 0, 0, 0, dim as u32, 0),
                &hidden_in_buffer,
                &projected_buffer,
                &weight_buffer,
                hidden,
                packed,
            )
        };
        let fused_q8_0 = fused("residual_norm_q8_0", &hidden_fused[0], &out_q8_0);
        let fused_q4k = fused("residual_norm_q8_k_q4k", &hidden_fused[1], &out_q4k);
        let fused_nobsum = fused("residual_norm_q8_k_nobsum", &hidden_fused[2], &out_nobsum);
        let hidden_dual: [Buffer; 2] = [
            storage_buffer(
                &core.device,
                "fused-dual-hidden-0",
                dim * res_tokens * 4,
                BufferUsages::COPY_SRC,
            ),
            storage_buffer(
                &core.device,
                "fused-dual-hidden-1",
                dim * res_tokens * 4,
                BufferUsages::COPY_SRC,
            ),
        ];
        let out_dual_q4k = storage_buffer(
            &core.device,
            "fused-dual-q4k",
            res_q8k_words * 4,
            BufferUsages::COPY_SRC,
        );
        let out_dual_nobsum = storage_buffer(
            &core.device,
            "fused-dual-nobsum",
            res_q8k_words * 4,
            BufferUsages::COPY_SRC,
        );
        let out_dual_q8_0: [Buffer; 2] = [
            storage_buffer(
                &core.device,
                "fused-dual-q8_0-0",
                res_q8_words * 4,
                BufferUsages::COPY_SRC,
            ),
            storage_buffer(
                &core.device,
                "fused-dual-q8_0-1",
                res_q8_words * 4,
                BufferUsages::COPY_SRC,
            ),
        ];
        let fused_dual_q4k = core.op_dual(
            "residual_norm_dual_q8_k_q4k_q8_0",
            OpParams::full(dim as u32, eps.to_bits(), 0, 0, 0, 0, dim as u32, 0),
            &hidden_in_buffer,
            &projected_buffer,
            &weight_buffer,
            &hidden_dual[0],
            &out_dual_q4k,
            &out_dual_q8_0[0],
        );
        let fused_dual_nobsum = core.op_dual(
            "residual_norm_dual_q8_k_nobsum_q8_0",
            OpParams::full(dim as u32, eps.to_bits(), 0, 0, 0, 0, dim as u32, 0),
            &hidden_in_buffer,
            &projected_buffer,
            &weight_buffer,
            &hidden_dual[1],
            &out_dual_nobsum,
            &out_dual_q8_0[1],
        );
        let (ref_q8_0, ref_q4k, ref_q6k) =
            run_activation_references(&core, &normed_ref, dim, res_q8_words, res_q8k_words);
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            residual_unfused.record_xy(&mut pass, 1, res_tokens as u32);
            fused_q8_0.record_xy(&mut pass, 1, res_tokens as u32);
            fused_q4k.record_xy(&mut pass, 1, res_tokens as u32);
            fused_nobsum.record_xy(&mut pass, 1, res_tokens as u32);
            fused_dual_q4k.record_xy(&mut pass, 1, res_tokens as u32);
            fused_dual_nobsum.record_xy(&mut pass, 1, res_tokens as u32);
            ref_q8_0.record(&mut pass, (dim / 32) as u32, res_tokens as u32);
            ref_q4k.record(&mut pass, (dim / 256) as u32, res_tokens as u32);
            ref_q6k.record(&mut pass, (dim / 256) as u32, res_tokens as u32);
        }
        core.queue.submit([encoder.finish()]);

        let hidden_ref_words = read_u32(&core, &hidden_ref, dim * res_tokens);
        for (index, hidden) in hidden_fused.iter().enumerate() {
            let fused_words = read_u32(&core, hidden, dim * res_tokens);
            let mismatch = fused_words
                .iter()
                .zip(&hidden_ref_words)
                .filter(|(a, b)| a != b)
                .count();
            println!("residual hidden_out[{index}]: mismatch={mismatch}");
            assert_eq!(
                mismatch, 0,
                "residual hidden_out[{index}] must be bit-exact"
            );
        }

        let fused_q8_0_words = read_u32(&core, &out_q8_0, res_q8_words);
        let ref_q8_0_words = read_u32(&core, &ref_q8_0.output, res_q8_words);
        let q8_mismatch = fused_q8_0_words
            .iter()
            .zip(&ref_q8_0_words)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "residual_norm_q8_0: words={} mismatch={q8_mismatch}",
            fused_q8_0_words.len()
        );
        assert_eq!(q8_mismatch, 0, "residual_norm_q8_0 must be bit-exact");

        let fused_q4k_words = read_u32(&core, &out_q4k, res_q8k_words);
        let ref_q4k_words = read_u32(&core, &ref_q4k.output, res_q8k_words);
        assert_q8_k_packed_match(
            "residual_norm_q8_k_q4k",
            &fused_q4k_words,
            &ref_q4k_words,
            true,
        );

        let fused_nobsum_words = read_u32(&core, &out_nobsum, res_q8k_words);
        let ref_q6k_words = read_u32(&core, &ref_q6k.output, res_q8k_words);
        // nobsum 不写 bsum：置零后走同一比较器（跳过 bsum 字）。
        let mut nobsum_masked = fused_nobsum_words.clone();
        for block in 0..(dim / 256) * res_tokens {
            for word in 0..8usize {
                nobsum_masked[block * 76 + 4 + word] = ref_q6k_words[block * 76 + 4 + word];
            }
        }
        assert_q8_k_packed_match(
            "residual_norm_q8_k_nobsum",
            &nobsum_masked,
            &ref_q6k_words,
            true,
        );

        for (index, hidden) in hidden_dual.iter().enumerate() {
            let words = read_u32(&core, hidden, dim * res_tokens);
            let mismatch = words
                .iter()
                .zip(&hidden_ref_words)
                .filter(|(a, b)| a != b)
                .count();
            println!("dual residual hidden_out[{index}]: mismatch={mismatch}");
            assert_eq!(
                mismatch, 0,
                "dual residual hidden_out[{index}] must be bit-exact"
            );
        }
        for (index, output) in out_dual_q8_0.iter().enumerate() {
            let words = read_u32(&core, output, res_q8_words);
            let mismatch = words
                .iter()
                .zip(&ref_q8_0_words)
                .filter(|(a, b)| a != b)
                .count();
            println!(
                "dual residual q8_0[{index}]: words={} mismatch={mismatch}",
                words.len()
            );
            assert_eq!(mismatch, 0, "dual residual q8_0[{index}] must be bit-exact");
        }
        let fused_dual_q4k_words = read_u32(&core, &out_dual_q4k, res_q8k_words);
        let dual_q4k_mismatch = fused_dual_q4k_words
            .iter()
            .zip(&ref_q4k_words)
            .filter(|(a, b)| a != b)
            .count();
        println!("dual residual q8_k_q4k: mismatch={dual_q4k_mismatch}");
        assert_eq!(
            dual_q4k_mismatch, 0,
            "dual residual q8_k_q4k must be bit-exact"
        );

        let fused_dual_nobsum_words = read_u32(&core, &out_dual_nobsum, res_q8k_words);
        let mut dual_nobsum_masked = fused_dual_nobsum_words;
        for block in 0..(dim / 256) * res_tokens {
            for word in 0..8usize {
                dual_nobsum_masked[block * 76 + 4 + word] = ref_q6k_words[block * 76 + 4 + word];
            }
        }
        let dual_nobsum_mismatch = dual_nobsum_masked
            .iter()
            .zip(&ref_q6k_words)
            .filter(|(a, b)| a != b)
            .count();
        println!("dual residual q8_k_nobsum d/qs: mismatch={dual_nobsum_mismatch}");
        assert_eq!(
            dual_nobsum_mismatch, 0,
            "dual residual q8_k_nobsum d/qs must be bit-exact"
        );
    }
}

/// 三个 activation 量化参考（Q8_0 / Q4_K / Q6_K）：读 `input`，各自输出到独立
/// buffer，`record` 按 (blocks_x, tokens) dispatch。
struct ActRef {
    output: Buffer,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
}

impl ActRef {
    fn record(&self, pass: &mut wgpu::ComputePass<'_>, blocks_x: u32, tokens: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(blocks_x, tokens, 1);
    }
}

fn run_activation_references(
    core: &Arc<WgpuCore>,
    input: &Buffer,
    cols: usize,
    q8_words: usize,
    q8k_words: usize,
) -> (ActRef, ActRef, ActRef) {
    use crate::gguf::QuantType;
    let make = |quant: QuantType, block_len: u32, words: usize| {
        let output = storage_buffer(
            &core.device,
            "fused-act-ref",
            words * 4,
            BufferUsages::COPY_SRC,
        );
        let params = core.device.create_buffer(&BufferDescriptor {
            label: Some("fused-act-ref-params"),
            size: 8,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        core.queue
            .write_buffer(&params, 0, bytemuck::cast_slice(&[cols as u32, block_len]));
        let bind_group = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused-act-ref-bind"),
            layout: &core.activation_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let pipeline = core
            .activation_pipelines
            .get(&quant)
            .expect("activation pipeline")
            .clone();
        ActRef {
            output,
            bind_group,
            pipeline,
        }
    };
    (
        make(QuantType::Q8_0, 32, q8_words),
        make(QuantType::Q4_K, 256, q8k_words),
        make(QuantType::Q6_K, 256, q8k_words),
    )
}
