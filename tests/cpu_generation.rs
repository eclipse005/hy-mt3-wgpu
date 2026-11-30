use std::path::PathBuf;

use anyhow::Result;
use hy_mt3_wgpu::engine::{BackendKind, GenerationConfig, InferenceEngine, LoadConfig};

fn model(name: &str) -> PathBuf {
    std::env::var_os("HY_MT3_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/Hy-MT3/models"))
        .join(name)
}

#[test]
#[ignore = "requires local Hy-MT3 GGUF models"]
fn greedy_prefixes_match_llama_b12823() -> Result<()> {
    let generation = GenerationConfig {
        max_tokens: 2,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    for (name, expected) in [
        ("Hy-MT3-1.8B-Q8_0.gguf", [628, 9969]),
        ("Hy-MT3-1.8B-Q4_K_M.gguf", [628, 9969]),
        ("Hy-MT3-7B-Q4_K_M.gguf", [791, 9282]),
        ("Hy-MT3-7B-IQ2.gguf", [791, 9282]),
    ] {
        let mut engine = InferenceEngine::load(
            model(name),
            LoadConfig {
                backend: BackendKind::Cpu,
                context_size: 512,
                ..Default::default()
            },
            generation.clone(),
        )?;
        let result = engine.translate("今天天气真好，我们一起去公园散步吧。", "英语")?;
        assert_eq!(result.token_ids, expected, "{name}");
    }
    Ok(())
}
