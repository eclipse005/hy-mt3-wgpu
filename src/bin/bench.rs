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
    #[arg(long)]
    prompt_tokens: Option<usize>,
    #[arg(long, default_value_t = 0)]
    warmup: usize,
    #[arg(long, default_value_t = 1)]
    runs: usize,
    #[arg(long)]
    ignore_eos: bool,
    #[arg(long, default_value = "英语")]
    target: String,
    #[arg(long)]
    no_fallback: bool,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let len = values.len();
    if len % 2 == 1 {
        values[len / 2]
    } else {
        (values[len / 2 - 1] + values[len / 2]) / 2.0
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.runs == 0 {
        anyhow::bail!("--runs must be at least 1");
    }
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
        ignore_eos: args.ignore_eos,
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
    let exact_tokens = if let Some(prompt_tokens) = args.prompt_tokens {
        if prompt_tokens == 0 {
            anyhow::bail!("--prompt-tokens must be at least 1");
        }
        let base = engine
            .tokenizer()
            .encode("今天天气真好，我们一起去公园散步吧。")?;
        if base.is_empty() {
            anyhow::bail!("tokenizer returned an empty base prompt");
        }
        let mut tokens = Vec::with_capacity(prompt_tokens);
        while tokens.len() < prompt_tokens {
            tokens.extend_from_slice(&base);
        }
        tokens.truncate(prompt_tokens);
        Some(tokens)
    } else {
        None
    };
    let run = |engine: &mut InferenceEngine| -> Result<hy_mt3_wgpu::engine::GenerationResult> {
        if let Some(tokens) = &exact_tokens {
            engine.generate_tokens(tokens)
        } else {
            engine.translate(&text, &args.target)
        }
    };
    for _ in 0..args.warmup {
        run(&mut engine)?;
    }

    let mut prompt_ms = Vec::with_capacity(args.runs);
    let mut decode_ms = Vec::with_capacity(args.runs);
    let mut prompt_tps = Vec::with_capacity(args.runs);
    let mut decode_tps = Vec::with_capacity(args.runs);
    let mut last_prompt_tokens = 0usize;
    let mut last_generated = 0usize;
    for _ in 0..args.runs {
        let started = Instant::now();
        let result = run(&mut engine)?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let run_prompt_tps = result.prompt_tokens as f64 * 1000.0 / result.prompt_ms;
        let run_decode_tps = result.generated_tokens as f64 * 1000.0 / result.decode_ms;
        println!(
            "backend={} model={} prompt_tokens={} generated={} load_ms={:.1} prompt_ms={:.1} decode_ms={:.1} prompt_tps={:.2} decode_tps={:.2} total_ms={:.1}",
            engine.backend_name(),
            args.model.display(),
            result.prompt_tokens,
            result.generated_tokens,
            load_ms,
            result.prompt_ms,
            result.decode_ms,
            run_prompt_tps,
            run_decode_tps,
            total_ms
        );
        last_prompt_tokens = result.prompt_tokens;
        last_generated = result.generated_tokens;
        prompt_ms.push(result.prompt_ms);
        decode_ms.push(result.decode_ms);
        prompt_tps.push(run_prompt_tps);
        decode_tps.push(run_decode_tps);
    }
    if args.runs > 1 {
        println!(
            "summary backend={} model={} prompt_tokens={} generated={} runs={} median_prompt_ms={:.1} median_decode_ms={:.1} median_prompt_tps={:.2} median_decode_tps={:.2}",
            engine.backend_name(),
            args.model.display(),
            last_prompt_tokens,
            last_generated,
            args.runs,
            median(&mut prompt_ms),
            median(&mut decode_ms),
            median(&mut prompt_tps),
            median(&mut decode_tps),
        );
    }
    Ok(())
}
