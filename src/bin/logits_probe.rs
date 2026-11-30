use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use hy_mt3_wgpu::engine::{GenerationConfig, InferenceEngine, LoadConfig};
use hy_mt3_wgpu::tokenizer::Message;

#[derive(Debug, Parser)]
#[command(about = "Print top logits for a rendered Hy-MT3 prompt")]
struct Args {
    #[arg(short, long)]
    model: PathBuf,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value_t = 20)]
    top: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut engine = InferenceEngine::load(
        &args.model,
        LoadConfig {
            context_size: 4096,
            ..Default::default()
        },
        GenerationConfig::default(),
    )?;
    let prompt = args.prompt.unwrap_or_else(|| "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好，我们一起去公园散步吧。".to_owned());
    let tokens = engine
        .tokenizer()
        .apply_chat_template(&[Message::user(&prompt)], true)?;
    let logits = engine.forward_tokens(&tokens)?;
    let mut top: Vec<(u32, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(id, logit)| (id as u32, logit))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("prompt_tokens={} vocab={}", tokens.len(), logits.len());
    for (id, logit) in top.into_iter().take(args.top) {
        println!(
            "{id} {logit:.9} {}",
            engine.tokenizer().decode(&[id], true)?
        );
    }
    Ok(())
}
