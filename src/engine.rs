use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};

use crate::backend::{Backend, CpuBackend, WgpuBackend};
use crate::model::HunyuanDense;
use crate::sampler::Sampler;

pub use crate::sampler::GenerationConfig;
use crate::tokenizer::{Message, Tokenizer};

fn catch_wgpu<T>(operation: impl FnOnce() -> Result<T>) -> Result<T> {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = catch_unwind(AssertUnwindSafe(operation));
    std::panic::set_hook(previous);
    match result {
        Ok(result) => result,
        Err(_) => Err(anyhow::anyhow!("wgpu device lost")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Wgpu,
}

#[derive(Debug, Clone)]
pub struct LoadConfig {
    pub backend: BackendKind,
    pub context_size: usize,
    pub adapter_name: Option<String>,
    pub fallback_to_cpu: bool,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::Cpu,
            context_size: 4096,
            adapter_name: None,
            fallback_to_cpu: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
}

pub struct InferenceEngine {
    model: HunyuanDense,
    tokenizer: Tokenizer,
    backend: Box<dyn Backend>,
    generation: GenerationConfig,
    sampler: Sampler,
    kind: BackendKind,
    context_size: usize,
    fallback_to_cpu: bool,
}

impl InferenceEngine {
    pub fn load(
        path: impl AsRef<Path>,
        load: LoadConfig,
        generation: GenerationConfig,
    ) -> Result<Self> {
        let model = HunyuanDense::load(path)?;
        let tokenizer = Tokenizer::from_gguf(&model.reader)?;
        if tokenizer.vocab_size() != model.config.vocab_size {
            bail!(
                "tokenizer vocabulary {} does not match model {}",
                tokenizer.vocab_size(),
                model.config.vocab_size
            );
        }
        let mut kind = load.backend;
        let backend: Box<dyn Backend> = match load.backend {
            BackendKind::Cpu => Box::new(CpuBackend::new(&model, load.context_size)?),
            BackendKind::Wgpu => match catch_wgpu(|| {
                WgpuBackend::new(&model, load.context_size, load.adapter_name.as_deref())
            }) {
                Ok(backend) => Box::new(backend),
                Err(error) if load.fallback_to_cpu => {
                    eprintln!("wgpu unavailable ({error:#}); falling back to CPU");
                    kind = BackendKind::Cpu;
                    Box::new(CpuBackend::new(&model, load.context_size)?)
                }
                Err(error) => return Err(error),
            },
        };
        let sampler = Sampler::new(generation.clone())?;
        Ok(Self {
            model,
            tokenizer,
            backend,
            generation,
            sampler,
            kind,
            context_size: load.context_size,
            fallback_to_cpu: load.fallback_to_cpu,
        })
    }

    pub fn model(&self) -> &HunyuanDense {
        &self.model
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    pub fn generate(&mut self, messages: &[Message]) -> Result<GenerationResult> {
        let prompt = self.tokenizer.apply_chat_template(messages, true)?;
        self.generate_tokens(&prompt)
    }

    pub fn generate_prompt(&mut self, prompt: &str) -> Result<GenerationResult> {
        let messages = [Message::user(prompt)];
        self.generate(&messages)
    }

    pub fn translate(&mut self, text: &str, target_language: &str) -> Result<GenerationResult> {
        let prompt = format!(
            "将以下文本翻译为 {target_language}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
        );
        self.generate_prompt(&prompt)
    }

    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self.forward_tokens_inner(tokens) {
            Err(error) if self.can_fallback(&error) => {
                self.fallback();
                self.forward_tokens_inner(tokens)
            }
            result => result,
        }
    }

    fn forward_tokens_inner(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.backend.reset();
        if tokens.is_empty() {
            bail!("cannot forward an empty token sequence");
        }
        if tokens.len() > self.context_size {
            bail!(
                "prompt has {} tokens, configured KV capacity is {}",
                tokens.len(),
                self.context_size
            );
        }
        let chunk = self.backend.chunk_size().max(1);
        let mut logits = Vec::new();
        let mut position = 0;
        for (index, block) in tokens.chunks(chunk).enumerate() {
            // 只有最后一个 chunk 需要 logits：非尾块跳过 LM head 与回读。
            let is_last = (index + 1) * chunk >= tokens.len();
            if is_last {
                logits = self.forward_chunk(block, position)?;
            } else {
                self.forward_chunk_no_logits(block, position)?;
            }
            position += block.len();
        }
        Ok(logits)
    }

    fn forward_token(&mut self, token: u32, position: usize) -> Result<Vec<f32>> {
        catch_wgpu(|| self.backend.forward_token(&self.model, token, position))
    }

    fn forward_chunk(&mut self, tokens: &[u32], position: usize) -> Result<Vec<f32>> {
        catch_wgpu(|| self.backend.forward_chunk(&self.model, tokens, position))
    }

    fn forward_chunk_no_logits(&mut self, tokens: &[u32], position: usize) -> Result<()> {
        catch_wgpu(|| self.backend.forward_chunk_no_logits(&self.model, tokens, position))
    }

    fn can_fallback(&self, error: &anyhow::Error) -> bool {
        if !self.fallback_to_cpu || self.kind == BackendKind::Cpu {
            return false;
        }
        let text = format!("{error:#}").to_lowercase();
        [
            "device is lost",
            "device lost",
            "async map",
            "out of memory",
            "timed out",
        ]
        .iter()
        .any(|needle| text.contains(needle))
    }

    fn fallback(&mut self) {
        eprintln!("wgpu execution failed; falling back to CPU and restarting the request");
        self.backend = Box::new(
            CpuBackend::new(&self.model, self.context_size).expect("CPU backend allocation"),
        );
        self.kind = BackendKind::Cpu;
    }

    pub fn generate_tokens(&mut self, prompt: &[u32]) -> Result<GenerationResult> {
        match self.generate_tokens_inner(prompt) {
            Err(error) if self.can_fallback(&error) => {
                self.fallback();
                self.generate_tokens_inner(prompt)
            }
            result => result,
        }
    }

    fn generate_tokens_inner(&mut self, prompt: &[u32]) -> Result<GenerationResult> {
        if prompt.is_empty() {
            bail!("cannot generate from an empty prompt");
        }
        if prompt.len().saturating_add(self.generation.max_tokens) > self.context_size {
            bail!(
                "prompt plus max_tokens exceeds configured KV capacity {}",
                self.context_size
            );
        }
        self.backend.reset();
        self.sampler.reset(self.generation.seed);
        for token in prompt {
            self.sampler.accept(*token);
        }

        let prompt_start = Instant::now();
        let chunk = self.backend.chunk_size().max(1);
        let mut logits = Vec::new();
        let mut position = 0;
        for (index, block) in prompt.chunks(chunk).enumerate() {
            // 只有最后一个 chunk 需要 logits：非尾块跳过 LM head 与回读。
            let is_last = (index + 1) * chunk >= prompt.len();
            if is_last {
                logits = self.forward_chunk(block, position)?;
            } else {
                self.forward_chunk_no_logits(block, position)?;
            }
            position += block.len();
        }
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

        let decode_start = Instant::now();
        let mut generated = Vec::new();
        for _ in 0..self.generation.max_tokens {
            let token = self.sampler.sample(
                &logits,
                self.tokenizer.eos_token,
                self.generation.ignore_eos,
            )?;
            if token == self.tokenizer.eos_token && !self.generation.ignore_eos {
                break;
            }
            generated.push(token);
            if generated.len() == self.generation.max_tokens {
                break;
            }
            let position = prompt.len() + generated.len() - 1;
            logits = self.forward_token(token, position)?;
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let text = self.tokenizer.decode(&generated, true)?;
        Ok(GenerationResult {
            text,
            generated_tokens: generated.len(),
            token_ids: generated,
            prompt_tokens: prompt.len(),
            prompt_ms,
            decode_ms,
        })
    }
}
