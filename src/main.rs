use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::Parser;
use hy_mt3_wgpu::engine::{BackendKind, GenerationConfig, InferenceEngine, LoadConfig};

#[derive(Debug, Parser)]
#[command(name = "hy-mt3-wgpu", version, about = "Hy-MT3 GGUF inference in Rust")]
struct Args {
    #[arg(short, long)]
    model: PathBuf,
    #[arg(short, long)]
    text: Option<String>,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value = "英语")]
    target: String,
    #[arg(long, default_value = "cpu")]
    backend: String,
    #[arg(long)]
    adapter: Option<String>,
    #[arg(long)]
    no_fallback: bool,
    #[arg(long, default_value_t = 4096)]
    ctx_size: usize,
    #[arg(long, default_value_t = 4096)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long, default_value_t = 20)]
    top_k: usize,
    #[arg(long, default_value_t = 0.6)]
    top_p: f32,
    #[arg(long, default_value_t = 1.05)]
    repetition_penalty: f32,
    #[arg(long, default_value_t = 64)]
    repeat_last_n: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    greedy: bool,
    #[arg(long)]
    ignore_eos: bool,
    #[arg(long)]
    print_tokens: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let backend = match args.backend.as_str() {
        "cpu" => BackendKind::Cpu,
        "wgpu" => BackendKind::Wgpu,
        other => bail!("unknown backend {other}; expected cpu or wgpu"),
    };
    let generation = GenerationConfig {
        max_tokens: args.max_tokens,
        temperature: if args.greedy { 0.0 } else { args.temperature },
        top_k: if args.greedy { 0 } else { args.top_k },
        top_p: if args.greedy { 1.0 } else { args.top_p },
        repetition_penalty: args.repetition_penalty,
        repeat_last_n: args.repeat_last_n,
        seed: args.seed,
        ignore_eos: args.ignore_eos,
    };
    let load = LoadConfig {
        backend,
        context_size: args.ctx_size,
        adapter_name: args.adapter,
        fallback_to_cpu: !args.no_fallback,
    };
    let mut engine = InferenceEngine::load(&args.model, load, generation)?;
    let result = if let Some(prompt) = args.prompt {
        engine.generate_prompt(&prompt)?
    } else {
        let text = args
            .text
            .unwrap_or_else(|| "今天天气真好，我们一起去公园散步吧。".to_owned());
        engine.translate(&text, &args.target)?
    };
    println!("{}", result.text);
    if args.print_tokens {
        println!("tokens: {:?}", result.token_ids);
    }
    eprintln!(
        "backend={} prompt_tokens={} generated_tokens={} prompt_ms={:.1} decode_ms={:.1}",
        engine.backend_name(),
        result.prompt_tokens,
        result.generated_tokens,
        result.prompt_ms,
        result.decode_ms
    );
    Ok(())
}
