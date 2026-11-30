use std::path::PathBuf;

use anyhow::Result;
use hy_mt3_wgpu::gguf::GgufReader;
use hy_mt3_wgpu::tokenizer::{Message, Tokenizer};

fn model(name: &str) -> PathBuf {
    std::env::var_os("HY_MT3_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/Hy-MT3/models"))
        .join(name)
}

#[test]
#[ignore = "requires local Hy-MT3 GGUF models"]
fn token_ids_match_llama_b12823() -> Result<()> {
    let prompt =
        "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好。";
    let messages = [Message::user(prompt)];

    let dense = GgufReader::open(model("Hy-MT3-1.8B-Q4_K_M.gguf"))?;
    let tokenizer = Tokenizer::from_gguf(&dense)?;
    assert_eq!(
        tokenizer.apply_chat_template(&messages, true)?,
        [
            120000, 120006, 934, 80575, 5832, 403, 7813, 270, 2803, 22413, 8287, 5832, 4510, 2822,
            270, 4426, 27183, 6465, 1879, 7331, 12523, 104846, 292, 120007
        ]
    );

    let seven = GgufReader::open(model("Hy-MT3-7B-Q4_K_M.gguf"))?;
    let tokenizer = Tokenizer::from_gguf(&seven)?;
    assert_eq!(
        tokenizer.apply_chat_template(&messages, true)?,
        [
            127958, 45163, 88852, 100481, 106111, 18184, 105078, 3922, 61633, 108521, 67117,
            106111, 101495, 60251, 3922, 101007, 109397, 102189, 49543, 104944, 105242, 89151,
            53901, 1811, 127962
        ]
    );
    Ok(())
}
