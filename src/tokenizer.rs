use std::collections::HashMap;

use crate::gguf::GgufReader;
use anyhow::{bail, Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatTemplate {
    HunyuanDense18,
    Hunyuan7,
}

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    template: ChatTemplate,
    pub bos_token: u32,
    pub eos_token: u32,
    pub pad_token: Option<u32>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufReader) -> Result<Self> {
        let tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .context("missing tokenizer.ggml.tokens")?;
        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .context("missing tokenizer.ggml.token_type")?;
        if tokens.len() != token_types.len() {
            bail!("tokenizer vocabulary and token_type lengths differ");
        }
        if gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            != Some("gpt2")
        {
            bail!("only GPT-2 BPE GGUF tokenizers are supported");
        }

        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut added_tokens = Vec::new();
        for (id, (token, kind)) in tokens.iter().zip(token_types).enumerate() {
            let token = token.as_str().context("non-string tokenizer token")?;
            vocab.insert(token.to_owned(), id as u32);
            if kind.as_u64() == Some(3) {
                added_tokens.push(serde_json::json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                }));
            }
        }

        let merges = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .context("missing tokenizer.ggml.merges")?;
        let merges: Vec<[String; 2]> = merges
            .iter()
            .map(|value| {
                let merge = value.as_str().context("non-string BPE merge")?;
                let (left, right) = merge.split_once(' ').context("invalid BPE merge")?;
                Ok([left.to_owned(), right.to_owned()])
            })
            .collect::<Result<_>>()?;

        let bos_token = metadata_u32(gguf, "tokenizer.ggml.bos_token_id")?;
        let eos_token = metadata_u32(gguf, "tokenizer.ggml.eos_token_id")?;
        let pad_token = gguf
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u64())
            .map(|id| id as u32);
        for id in std::iter::once(bos_token)
            .chain(std::iter::once(eos_token))
            .chain(pad_token)
        {
            if id as usize >= vocab.len() {
                bail!("special token id {id} exceeds vocabulary");
            }
        }

        let tokenizer_pre = gguf
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let pre_tokenizer = match tokenizer_pre {
            "hunyuan-dense" => serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": "\\p{N}{1,3}" }, "behavior": "Isolated", "invert": false },
                    { "type": "Split", "pattern": { "Regex": "[一-龥぀-ゟ゠-ヿ]+" }, "behavior": "Isolated", "invert": false },
                    { "type": "Split", "pattern": { "Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, "behavior": "Isolated", "invert": false },
                    { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
                ],
            }),
            "hunyuan" => serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}]+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, "behavior": "Isolated", "invert": false },
                    { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
                ],
            }),
            other => bail!("unsupported tokenizer.ggml.pre {other}"),
        };

        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": pre_tokenizer,
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges,
            },
        });
        let inner = tokenizers::Tokenizer::from_bytes(json.to_string().as_bytes())
            .map_err(|error| anyhow::anyhow!("build GGUF tokenizer: {error}"))?;
        let template = if gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .is_some_and(|template| template.contains("hy_begin"))
        {
            ChatTemplate::HunyuanDense18
        } else if gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .is_some_and(|template| template.contains("namespace(has_head"))
        {
            ChatTemplate::Hunyuan7
        } else {
            bail!("unsupported Hy-MT3 chat template");
        };

        Ok(Self {
            inner,
            template,
            bos_token,
            eos_token,
            pad_token,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .inner
            .encode(text, false)
            .map_err(|error| anyhow::anyhow!("tokenize input: {error}"))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        Ok(self
            .inner
            .decode(ids, skip_special_tokens)
            .map_err(|error| anyhow::anyhow!("detokenize output: {error}"))?)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn apply_chat_template(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        if messages.is_empty() {
            bail!("chat template requires at least one message");
        }
        let rendered = match self.template {
            ChatTemplate::HunyuanDense18 => render_dense18(messages, add_generation_prompt),
            ChatTemplate::Hunyuan7 => render_hunyuan7(messages),
        };
        self.encode(&rendered)
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(false)
    }
}

fn metadata_u32(gguf: &GgufReader, key: &str) -> Result<u32> {
    gguf.metadata
        .get(key)
        .and_then(|v| v.as_u64())
        .and_then(|id| u32::try_from(id).ok())
        .with_context(|| format!("missing or invalid {key}"))
}

fn render_dense18(messages: &[Message], add_generation_prompt: bool) -> String {
    const BEGIN: &str = "<｜hy_begin▁of▁sentence｜>";
    const USER: &str = "<｜hy_User｜>";
    const ASSISTANT: &str = "<｜hy_Assistant｜>";
    const EOS: &str = "<｜hy_place▁holder▁no▁2｜>";
    const SYSTEM_END: &str = "<｜hy_place▁holder▁no▁3｜>";
    const NO_GENERATION: &str = "<｜hy_place▁holder▁no▁8｜>";

    let mut output = String::new();
    let mut start = 0;
    if messages[0].role == Role::System {
        output.push_str(BEGIN);
        output.push_str(&messages[0].content);
        output.push_str(SYSTEM_END);
        start = 1;
    } else {
        output.push_str(BEGIN);
    }
    for message in &messages[start..] {
        match message.role {
            Role::System => {}
            Role::User => {
                output.push_str(USER);
                output.push_str(&message.content);
            }
            Role::Assistant => {
                output.push_str(ASSISTANT);
                output.push_str(&message.content);
                output.push_str(EOS);
            }
        }
    }
    output.push_str(if add_generation_prompt {
        ASSISTANT
    } else {
        NO_GENERATION
    });
    output
}

fn render_hunyuan7(messages: &[Message]) -> String {
    const START: &str = "<|startoftext|>";
    const USER_END: &str = "<|extra_0|>";
    const SYSTEM_END: &str = "<|extra_4|>";
    const EOS: &str = "<|eos|>";

    let mut output = String::new();
    let mut has_head = true;
    for (index, message) in messages.iter().enumerate() {
        let mut content = message.content.clone();
        if index == 0 {
            if content.is_empty() {
                has_head = false;
            } else if message.role == Role::System {
                content = format!("{START}{content}{SYSTEM_END}");
            }
        }
        match message.role {
            Role::System => {}
            Role::User => {
                if index != 1 || !has_head {
                    content = format!("{START}{content}");
                }
                content.push_str(USER_END);
            }
            Role::Assistant => content.push_str(EOS),
        }
        output.push_str(&content);
    }
    output
}
