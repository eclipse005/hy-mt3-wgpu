# Hy-MT3 wgpu

**Tencent Hy-MT3 translation in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/hy-mt3-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/hy-mt3-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/hy-mt3-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/hy-mt3-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/hy-mt3-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of [Tencent Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3) (GGUF), using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration and runtime-dispatched SIMD for CPU inference.

The goal is simple: run Hy-MT3 **locally and natively** without Python, CUDA, or external C++ runtimes.

### Features

* 🦀 Pure Rust
* 🎮 GPU acceleration with wgpu (Vulkan / Metal / DX12)
* 🌍 Cross-platform GPU support
* 🖥️ Windows / macOS / Linux
* ⚡ Optimized CPU backend & automatic fallback (AVX2+FMA+F16C / AVX-VNNI / scalar)
* 📦 Offline local GGUF inference
* 🌐 Supported models (4 official GGUF checkpoints): `Hy-MT3-1.8B-Q8_0`, `Hy-MT3-1.8B-Q4_K_M`, `Hy-MT3-7B-Q4_K_M`, `Hy-MT3-7B-IQ2`
* 🔢 Native quantized kernels (`Q8_0`, `Q4_K`, `Q6_K`, `IQ2_S`, `IQ3_S`)
* 🎯 Official chat template & sampling alignment
* 🧩 CLI + Rust library

### Install

As a Cargo dependency:

```toml
[dependencies]
hy-mt3-wgpu = { git = "https://github.com/eclipse005/hy-mt3-wgpu.git" }
```

Or build the CLI and benchmark tools from source:

```bash
git clone https://github.com/eclipse005/hy-mt3-wgpu.git
cd hy-mt3-wgpu
cargo build --release --bins   # target/release/hy-mt3-wgpu, hy-mt3-bench, gguf-inspect
```

### Supported models & download

Weights are **not** included in this repository. **Only the 4 official dense GGUF checkpoints below are supported** (102 languages); other checkpoints such as `Hy-MT3-30B-A3B` (MoE), safetensors/FP8 weights, or other quantization variants are not supported.

Download the `.gguf` files from Hugging Face or [ModelScope](https://modelscope.cn/collections/Tencent-Hunyuan/Hy-MT3) (rights remain with Tencent) and pass the file directly to `--model`:

| File | Size | Quantization | Source |
|------|-----:|--------------|--------|
| `Hy-MT3-1.8B-Q8_0.gguf` | 1.91 GB | `Q8_0` | [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) |
| `Hy-MT3-1.8B-Q4_K_M.gguf` | 1.35 GB | `Q8_0` / `Q4_K` / `Q6_K` | [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) |
| `Hy-MT3-7B-Q4_K_M.gguf` | 5.15 GB | `Q8_0` / `Q4_K` / `Q6_K` | [tencent/Hy-MT3-7B-GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) |
| `Hy-MT3-7B-IQ2.gguf` | 3.87 GB | `IQ2_S` / `IQ3_S` / `Q4_K` / `Q6_K` / `Q8_0` | [tencent/Hy-MT3-7B-GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) |

Quantized weights are loaded directly from GGUF without expanding the model to F32/F16.

### Quick Start

```bash
hy-mt3-wgpu \
  --model ./Hy-MT3-1.8B-Q8_0.gguf \
  --text "今天天气真好，我们一起去公园散步吧。" \
  --target 英语 \
  --backend wgpu
```

The run prints the translation to stdout and prints the backend in use, token counts, and prefill/decode timings to stderr.

To use any of the official Hy-MT3 prompt templates (terminology, style, delimiter preservation, structured JSON/YAML/XML, or background context), pass the full user message with `--prompt`:

```bash
hy-mt3-wgpu \
  --model ./Hy-MT3-1.8B-Q8_0.gguf \
  --backend wgpu \
  --prompt $'参考下面的翻译：\n混元 翻译成 Hunyuan\n将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n混元是腾讯开发的大模型。'
```

| Option | Description |
|--------|-------------|
| `-m, --model <file>` | Path to a Hy-MT3 `.gguf` file |
| `-t, --text <text>` | Source text translated via the official default prompt template |
| `--prompt <text>` | Raw user prompt (wrapped with the model's official chat template; overrides `--text`) |
| `--target <lang>` | Target language name used with `--text`, default `英语` |
| `--backend <name>` | `cpu` (default) or `wgpu` |
| `--adapter <name>` | Optional GPU adapter substring filter for `--backend wgpu` |
| `--no-fallback` | Disable automatic `wgpu` → `cpu` fallback on GPU failure |
| `--ctx-size <n>` | KV cache capacity in tokens, default `4096` |
| `--max-tokens <n>` | Maximum generated tokens, default `4096` (automatically clamped to `ctx-size - prompt_tokens`) |
| `--temperature <f>` | Sampling temperature, default `0.7` |
| `--top-k <n>` | Top-k sampling cutoff, default `20` |
| `--top-p <f>` | Nucleus sampling threshold, default `0.6` |
| `--repetition-penalty <f>` | Repetition penalty, default `1.05` |
| `--repeat-last-n <n>` | Repetition penalty window in tokens, default `64` |
| `--seed <n>` | PRNG seed, default `42` |
| `--greedy` | Greedy decoding (`temperature = 0`, `top_k = 0`, `top_p = 1.0`) |
| `--ignore-eos` | Continue generating past EOS up to `--max-tokens` |
| `--print-tokens` | Also print generated token IDs |

### Benchmarks & Inspection

Two companion CLI tools are included:

```bash
# Measure prompt (prefill) and token-generation (decode) throughput
hy-mt3-bench -m ./Hy-MT3-1.8B-Q8_0.gguf --backend wgpu \
  --prompt-tokens 128 --max-tokens 64 --ignore-eos --warmup 1 --runs 5 --no-fallback

# Inspect GGUF metadata and per-tensor quantization breakdown
gguf-inspect ./Hy-MT3-7B-IQ2.gguf
```

### Library

```rust
use hy_mt3_wgpu::engine::{BackendKind, GenerationConfig, InferenceEngine, LoadConfig};

let load = LoadConfig {
    backend: BackendKind::Wgpu,
    context_size: 4096,
    adapter_name: None,
    fallback_to_cpu: true,
};
let mut engine = InferenceEngine::load(
    "Hy-MT3-1.8B-Q8_0.gguf",
    load,
    GenerationConfig::default(),
)?;

// Official default translation template
let out = engine.translate("今天天气真好，我们一起去公园散步吧。", "英语")?;
println!("{}", out.text);

// Any custom / official Hy-MT3 prompt (e.g., terminology, batch numbered subtitles)
let mut cfg = engine.generation_config().clone();
cfg.seed = 43;
let out = engine.generate_prompt_with_config(
    "参考下面的翻译：\n混元 翻译成 Hunyuan\n将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n混元是腾讯开发的大模型。",
    &cfg,
)?;
println!("{}", out.text);
```

An `InferenceEngine` is loaded once and reused across calls (each request resets KV state without reloading weights):

* **Official defaults** — `GenerationConfig::default()` matches the official Hy-MT3 1.8B / 7B parameters (`temperature = 0.7`, `top_p = 0.6`, `top_k = 20`, `repetition_penalty = 1.05`, `max_tokens = 4096`) with the official chat template and no default system prompt
* **Per-call overrides** — `set_generation_config`, `generate_with_config`, `generate_prompt_with_config`, and `generate_tokens_with_config` allow changing `seed`, `max_tokens`, or sampling settings per request (useful for retries or mixed tasks)
* **Automatic context clamping** — `max_tokens` is automatically clamped to `context_size - prompt_tokens`, matching `llama.cpp`
* **Automatic CPU fallback** — when `fallback_to_cpu` is enabled, unavailable or lost GPU adapters transparently fall back to the SIMD CPU backend

See `cargo doc` for the full API.

### Why wgpu?

Instead of relying on CUDA, ROCm, or other vendor-specific runtimes, this project uses **wgpu** as a unified GPU abstraction.

This makes it possible to build a single Rust-based translation runtime that runs across different operating systems and GPU vendors, with an optimized pure-Rust SIMD CPU backend built in.

### Project Status

🚧 **Active development**

Performance and hardware compatibility are still being actively optimized and tested across different GPUs and CPUs.

### Related

* [Tencent Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3) — the official model project
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — Qwen3-ASR speech recognition on wgpu
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — word-level timestamps (forced alignment)

### License

Apache-2.0, matching the upstream project.

This repository is an **independent Rust inference implementation** for loading and running the officially released Hy-MT3 GGUF weights — not an official Tencent release, and not affiliated with the original authors. Model weights remain under the terms of their respective owners.
