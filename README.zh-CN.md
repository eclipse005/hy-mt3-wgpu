# Hy-MT3 wgpu

**基于 wgpu 的腾讯 Hy-MT3 多语言翻译（Rust 实现）。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/hy-mt3-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/hy-mt3-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/hy-mt3-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/hy-mt3-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/hy-mt3-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装)

[English](README.md) · **简体中文**

[腾讯 Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3)（GGUF）的轻量级跨平台 Rust 推理实现，使用 [wgpu](https://github.com/gfx-rs/wgpu) 进行 GPU 加速，并内置运行期自适应 SIMD 的纯 CPU 后端。

目标很简单：让 Hy-MT3 **在本地原生运行**，不依赖 Python、CUDA 或外部 C++ 运行时。

### 特性

* 🦀 纯 Rust
* 🎮 wgpu GPU 加速（Vulkan / Metal / DX12）
* 🌍 跨平台 GPU 支持
* 🖥️ Windows / macOS / Linux
* ⚡ 高性能 CPU 后端与自动回退（AVX2+FMA+F16C / AVX-VNNI / 标量回退）
* 📦 离线本地 GGUF 推理
* 🌐 仅支持 4 个官方 GGUF 权重：`Hy-MT3-1.8B-Q8_0`、`Hy-MT3-1.8B-Q4_K_M`、`Hy-MT3-7B-Q4_K_M`、`Hy-MT3-7B-IQ2`
* 🔢 原生量化算子（`Q8_0`、`Q4_K`、`Q6_K`、`IQ2_S`、`IQ3_S`）
* 🎯 对齐官方对话模板与推荐采样参数
* 🧩 CLI + Rust 库

### 安装

作为 Cargo 依赖：

```toml
[dependencies]
hy-mt3-wgpu = { git = "https://github.com/eclipse005/hy-mt3-wgpu.git" }
```

或从源码构建 CLI 与基准工具：

```bash
git clone https://github.com/eclipse005/hy-mt3-wgpu.git
cd hy-mt3-wgpu
cargo build --release --bins   # target/release/hy-mt3-wgpu、hy-mt3-bench、gguf-inspect
```

### 支持的模型与下载

权重**不在**本仓库内。**本项目仅支持以下 4 个官方稠密模型 GGUF 权重**（102 种语言）；不支持 `Hy-MT3-30B-A3B`（MoE）、safetensors / FP8 权重或其他量化格式。

请从 Hugging Face 或 [ModelScope](https://modelscope.cn/collections/Tencent-Hunyuan/Hy-MT3) 下载对应 `.gguf` 文件（版权归腾讯原作者），直接作为 `--model` 参数传入：

| 文件名 | 大小 | 量化构成 | 下载源 |
|--------|-----:|----------|--------|
| `Hy-MT3-1.8B-Q8_0.gguf` | 1.91 GB | `Q8_0` | [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) |
| `Hy-MT3-1.8B-Q4_K_M.gguf` | 1.35 GB | `Q8_0` / `Q4_K` / `Q6_K` | [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) |
| `Hy-MT3-7B-Q4_K_M.gguf` | 5.15 GB | `Q8_0` / `Q4_K` / `Q6_K` | [tencent/Hy-MT3-7B-GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) |
| `Hy-MT3-7B-IQ2.gguf` | 3.87 GB | `IQ2_S` / `IQ3_S` / `Q4_K` / `Q6_K` / `Q8_0` | [tencent/Hy-MT3-7B-GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) |

量化权重直接从 GGUF 原生加载推理，不会将整模型展开为 F32/F16。

### 快速上手

```bash
hy-mt3-wgpu \
  --model ./Hy-MT3-1.8B-Q8_0.gguf \
  --text "今天天气真好，我们一起去公园散步吧。" \
  --target 英语 \
  --backend wgpu
```

运行后译文输出到 stdout，所用后端、token 数量以及 prefill / decode 耗时打印到 stderr。

如需使用官方 Hy-MT3 的术语干预、风格控制、分隔符保留、结构化数据（JSON/YAML/XML）或背景信息等提示词模板，直接通过 `--prompt` 传入完整提示词即可：

```bash
hy-mt3-wgpu \
  --model ./Hy-MT3-1.8B-Q8_0.gguf \
  --backend wgpu \
  --prompt $'参考下面的翻译：\n混元 翻译成 Hunyuan\n将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n混元是腾讯开发的大模型。'
```

| 参数 | 说明 |
|------|------|
| `-m, --model <file>` | Hy-MT3 `.gguf` 模型文件路径 |
| `-t, --text <text>` | 待翻译原文（自动套用官方默认翻译模板） |
| `--prompt <text>` | 原始用户提示词（按模型官方 chat template 封装，覆盖 `--text`） |
| `--target <lang>` | 配合 `--text` 使用的目标语言名称，默认 `英语` |
| `--backend <name>` | `cpu`（默认）或 `wgpu` |
| `--adapter <name>` | `--backend wgpu` 时按子串筛选 GPU 适配器 |
| `--no-fallback` | 禁用 GPU 失败时自动回退到 CPU |
| `--ctx-size <n>` | KV 缓存容量（token 数），默认 `4096` |
| `--max-tokens <n>` | 生成上限（token 数），默认 `4096`（自动截断到 `ctx-size - prompt_tokens`） |
| `--temperature <f>` | 采样温度，默认 `0.7` |
| `--top-k <n>` | Top-k 采样截断，默认 `20` |
| `--top-p <f>` | Nucleus 采样阈值，默认 `0.6` |
| `--repetition-penalty <f>` | 重复惩罚系数，默认 `1.05` |
| `--repeat-last-n <n>` | 重复惩罚窗口（token 数），默认 `64` |
| `--seed <n>` | 随机种子，默认 `42` |
| `--greedy` | 贪心解码（`temperature = 0`、`top_k = 0`、`top_p = 1.0`） |
| `--ignore-eos` | 忽略 EOS，固定生成至 `--max-tokens` |
| `--print-tokens` | 额外打印生成的 token ID |

### 吞吐基准与模型查看

仓库附带两个实用 CLI 工具：

```bash
# 测量 prefill 与 decode 吞吐（同口径精确 token）
hy-mt3-bench -m ./Hy-MT3-1.8B-Q8_0.gguf --backend wgpu \
  --prompt-tokens 128 --max-tokens 64 --ignore-eos --warmup 1 --runs 5 --no-fallback

# 查看 GGUF 元数据与各张量量化构成
gguf-inspect ./Hy-MT3-7B-IQ2.gguf
```

### 作为库使用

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

// 官方默认翻译模板
let out = engine.translate("今天天气真好，我们一起去公园散步吧。", "英语")?;
println!("{}", out.text);

// 透传任意官方提示词（如术语干预、批量编号字幕等），并支持按次覆盖 seed / 采样配置
let mut cfg = engine.generation_config().clone();
cfg.seed = 43;
let out = engine.generate_prompt_with_config(
    "参考下面的翻译：\n混元 翻译成 Hunyuan\n将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n混元是腾讯开发的大模型。",
    &cfg,
)?;
println!("{}", out.text);
```

`InferenceEngine` 只需加载一次即可在循环中反复调用（每次请求自动重置 KV 状态，不重复加载权重）：

* **官方默认对齐** —— `GenerationConfig::default()` 与官方 Hy-MT3 1.8B / 7B 推荐参数一致（`temperature = 0.7`、`top_p = 0.6`、`top_k = 20`、`repetition_penalty = 1.05`、`max_tokens = 4096`），采用官方 chat template 且无默认 system prompt
* **按次覆盖配置** —— 提供 `set_generation_config`、`generate_with_config`、`generate_prompt_with_config` 与 `generate_tokens_with_config`，方便上游在重试时切换 `seed` 或调整采样参数
* **上下文自动截断** —— `max_tokens` 自动截断到 `context_size - prompt_tokens`，与 `llama.cpp` 行为一致
* **自动 CPU 回退** —— 开启 `fallback_to_cpu` 时，无可用 GPU 或设备丢失会自动回退到 SIMD CPU 后端继续完成请求

完整 API 见 `cargo doc`。

### 为什么选择 wgpu？

本项目不依赖 CUDA、ROCm 或其他特定厂商的运行时，而是以 **wgpu** 作为统一的 GPU 抽象层。

这使得同一套 Rust 翻译推理引擎可以覆盖不同平台与不同显卡厂商，同时内置优化过的纯 Rust SIMD CPU 后端。

### 项目状态

🚧 **积极开发中**

性能与硬件兼容性仍在不同显卡与处理器上持续优化与测试。

### 相关项目

* [Tencent Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3) —— 官方模型项目
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) —— 基于 wgpu 的 Qwen3-ASR 语音识别
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) —— 词级时间戳（强制对齐）

### 许可证

Apache-2.0，与上游一致。

本仓库是**独立的 Rust 推理实现**，用于加载并运行官方发布的 Hy-MT3 GGUF 权重，并非腾讯官方发行版，与原作者无隶属关系。模型权重版权归原作者所有。
