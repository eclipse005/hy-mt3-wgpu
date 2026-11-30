use std::sync::{mpsc, Arc};

use bytemuck;
use half;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, MapMode};

use super::backend::WgpuBackend;
use super::device::{storage_buffer, OpParams, WgpuCore};
use super::linear::WgpuLinear;
use crate::backend::cpu;
use crate::backend::quant::{dot_activated, quantize_activation};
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
    let core = Arc::new(WgpuCore::new(None, 64, 8, 4, 10000.0).unwrap());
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
        op.record(&mut pass, heads as u32);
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
    let core = Arc::new(WgpuCore::new(None, 64, 4, 2, 10000.0).unwrap());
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
        op.record(&mut pass, heads as u32);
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
        let linear =
            WgpuLinear::new(core.clone(), &model, tensor, &input_buffer, &output_buffer).unwrap();
        for _ in 0..2 {
            let mut encoder = core.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                linear.record(&mut pass);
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
                linear.record(&mut pass);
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
            "blk.2.ffn_down.weight" => &model.layers[2].down,
            _ => unreachable!(),
        };
        let quant = tensor.quant();
        let input: Vec<f32> = (0..tensor.cols())
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 23.0)
            .collect();
        let core = Arc::new(WgpuCore::new(None, 64, 128, 32, 11158840.0).unwrap());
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
        let linear =
            WgpuLinear::new(core.clone(), &model, tensor, &input_buffer, &output_buffer).unwrap();
        let mut encoder = core.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            linear.record(&mut pass);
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
