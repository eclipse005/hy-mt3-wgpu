use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use hy_mt3_wgpu::gguf::GgufReader;

#[derive(Debug, Parser)]
#[command(about = "Inspect a GGUF model without loading its weights")]
struct Args {
    model: PathBuf,
    #[arg(long)]
    tensors: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let gguf = GgufReader::open(&args.model)?;
    let get = |key: &str| gguf.metadata.get(key);
    let string = |key: &str| get(key).and_then(|v| v.as_str()).unwrap_or("<missing>");
    let number = |key: &str| get(key).and_then(|v| v.as_u64()).unwrap_or(0);

    println!("file: {}", args.model.display());
    println!("gguf version: {}", gguf.version);
    println!("architecture: {}", string("general.architecture"));
    println!("name: {}", string("general.name"));
    println!("size label: {}", string("general.size_label"));
    let vocab_size = get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .map_or(0, |tokens| tokens.len());
    println!(
        "tokenizer: {} ({vocab_size} tokens)",
        string("tokenizer.ggml.model")
    );
    println!("blocks: {}", number("hunyuan-dense.block_count"));
    println!("context: {}", number("hunyuan-dense.context_length"));
    println!("tensors: {}", gguf.tensors.len());

    let mut counts = BTreeMap::new();
    let mut bytes = 0usize;
    for tensor in &gguf.tensors {
        *counts.entry(tensor.quant.to_string()).or_insert(0usize) += 1;
        bytes += tensor.byte_len;
    }
    println!(
        "tensor bytes: {bytes} ({:.2} GiB)",
        bytes as f64 / 1024.0_f64.powi(3)
    );
    for (quant, count) in counts {
        println!("  {quant}: {count}");
    }

    if args.tensors {
        for tensor in &gguf.tensors {
            println!(
                "{} {:?} {} {} bytes",
                tensor.name, tensor.dims, tensor.quant, tensor.byte_len
            );
        }
    }
    Ok(())
}
