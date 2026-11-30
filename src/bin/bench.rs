use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use hy_mt3_wgpu::engine::{BackendKind, GenerationConfig, InferenceEngine, LoadConfig};

#[derive(Debug, Parser)]
#[command(about = "Measure Hy-MT3 prompt and decode throughput")]
struct Args {
    #[arg(short, long)]
    model: PathBuf,
    #[arg(long, default_value = "cpu")]
    backend: String,
    #[arg(long)]
    adapter: Option<String>,
    #[arg(long, default_value_t = 4096)]
    ctx_size: usize,
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    #[arg(long, default_value = "英语")]
    target: String,
    #[arg(long)]
    no_fallback: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let backend = match args.backend.as_str() {
        "cpu" => BackendKind::Cpu,
        "wgpu" => BackendKind::Wgpu,
        other => anyhow::bail!("unknown backend {other}"),
    };
    let generation = GenerationConfig {
        max_tokens: args.max_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let load = LoadConfig {
        backend,
        context_size: args.ctx_size,
        adapter_name: args.adapter,
        fallback_to_cpu: !args.no_fallback,
    };
    let started = Instant::now();
    let mut engine = InferenceEngine::load(&args.model, load, generation)?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    let text = "今天天气真好，我们一起去公园散步吧。".repeat(args.repeat);
    let started = Instant::now();
    let result = engine.translate(&text, &args.target)?;
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let prompt_tps = result.prompt_tokens as f64 * 1000.0 / result.prompt_ms;
    let decode_tps = result.generated_tokens as f64 * 1000.0 / result.decode_ms;
    println!(
        "backend={} model={} prompt_tokens={} generated={} load_ms={:.1} prompt_ms={:.1} decode_ms={:.1} prompt_tps={:.2} decode_tps={:.2} total_ms={:.1}",
        engine.backend_name(),
        args.model.display(),
        result.prompt_tokens,
        result.generated_tokens,
        load_ms,
        result.prompt_ms,
        result.decode_ms,
        prompt_tps,
        decode_tps,
        total_ms
    );
    Ok(())
}
