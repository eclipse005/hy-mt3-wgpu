# Hy-MT3-WGPU 性能与移植交接文档

更新日期：2026-11-30

当前版本：`0.1.3`

稳定代码提交：`e780467 perf: fuse Hy-MT3 WGPU decode kernels`

工作树状态：本文档提交前为 clean

## 1. 项目目标

将腾讯 Hy-MT3 翻译模型移植为纯 Rust 推理框架：

- CPU 与 wgpu 双后端，不依赖 Python、CUDA、ROCm 或 llama.cpp 运行库。
- 直接读取 GGUF v3，保留量化字节，不把整模型展开成 F32/F16。
- 数值与生成语义对齐 llama.cpp `b12823`，commit `3ab385146`。
- 首批覆盖本地四份模型：
  - `Hy-MT3-1.8B-Q8_0.gguf`
  - `Hy-MT3-1.8B-Q4_K_M.gguf`
  - `Hy-MT3-7B-Q4_K_M.gguf`
  - `Hy-MT3-7B-IQ2.gguf`
- 最终性能目标：在同硬件、同模型、同上下文下，内存/显存和速度超过 llama.cpp 原版。

当前状态：**功能与数值对齐已建立，性能优化已开始，但尚未达到超越 llama.cpp 的目标。**

---

## 2. 当前能力

### 已实现

- GGUF v3 metadata、tensor info、mmap 零拷贝读取。
- GPT-2 BPE tokenizer，从 GGUF vocab/merges 重建。
- Hy-MT3-1.8B 与 7B 两套 chat template，token ID 已与 llama.cpp b12823 对拍。
- Hunyuan-Dense 前向：
  - RMSNorm
  - NeoX RoPE
  - Q/K RMSNorm
  - GQA causal attention
  - SwiGLU FFN
  - tied token embedding / LM head
  - 增量 KV cache
- 量化：
  - F32
  - Q8_0
  - Q4_K
  - Q6_K
  - IQ2_S
  - IQ3_S
- CPU：
  - 激活量化为 Q8_0/Q8_K。
  - 对应整数点积实现。
  - Rayon 行并行。
- WGPU：
  - 量化权重常驻显存。
  - packed activation（scale + int8）。
  - Q8_0 专用整数点积。
  - K/IQ 类型当前仍走反量化后浮点乘加。
  - QKV 融合、Gate/Up 融合。
  - packed F16 KV cache。
  - Attention 每 head 一个 workgroup，score 只计算一次。
  - RMSNorm、RoPE Norm 并行 workgroup 归约。
  - 64 MiB 权重分块上传。
- 采样：
  - repetition penalty
  - top-k
  - top-p
  - temperature
  - greedy O(vocab) 路径
  - 标准 MT19937
- CLI：
  - `hy-mt3-wgpu`
  - `gguf-inspect`
  - `hy-mt3-bench`
  - `logits_probe`
- WGPU 初始化/执行失败时自动回退 CPU，可用 `--no-fallback` 严格测试 WGPU。

### 尚未实现

- 真正高效的批量 prefill GEMM。
- Q4_K/Q6_K/IQ2_S/IQ3_S 的 GPU 整数点积。
- 量化 KV cache（当前为 F16）。
- KV 动态扩容。
- pipeline cache 持久化。
- 跨 GPU 数值一致性矩阵。
- 超过 llama.cpp 的性能目标。

---

## 3. 模型结构

两份模型均为 `hunyuan-dense`，但词表和模板不同。

| 参数 | 1.8B | 7B |
|---|---:|---:|
| layers | 32 | 32 |
| hidden | 2048 | 4096 |
| FFN | 6144 | 14336 |
| Q heads | 16 | 32 |
| KV heads | 4 | 8 |
| head dim | 128 | 128 |
| vocab | 120818 | 128167 |
| context metadata | 262144 | 262144 |
| RoPE base | 11158840 | 11158840 |

关键语义：

- RoPE 先作用于 Q/K，再做 Q/K RMSNorm。
- attention scale 为 `1 / sqrt(head_dim)`。
- FFN 为 `silu(gate) * up`，再经 down projection。
- 没有独立 `output.weight` 时，LM head 复用 `token_embd.weight`。
- GGUF 的 QKV 顺序为 `Q -> K -> V`，Gate/Up 顺序为 `gate -> up`。

---

## 4. 代码结构

### 核心入口

- `src/engine.rs:60`：`InferenceEngine`
- `src/engine.rs:72`：模型、tokenizer、backend 加载
- `src/engine.rs:210`：生成循环
- `src/engine.rs:192`：WGPU -> CPU 回退
- `src/engine.rs:14`：捕获 wgpu panic 并转换为可回退错误

### GGUF / 模型

- `src/gguf/reader.rs:79`：`GgufReader`
- `src/gguf/reader.rs:88`：mmap 打开与 metadata/tensor 解析
- `src/gguf/quant.rs`：GGML type 枚举、block size
- `src/gguf/iq_tables.rs`：从 llama.cpp b12823 提取的 IQ2_S/IQ3_S 码表
- `src/model/mod.rs:10`：`ModelConfig`
- `src/model/mod.rs:67`：`HunyuanDense`
- `src/model/mod.rs:221`：CPU 行并行 linear

### Tokenizer / 采样

- `src/tokenizer.rs:48`：`Tokenizer`
- `src/tokenizer.rs:57`：从 GGUF 重建 BPE
- `src/tokenizer.rs:256`：1.8B chat template
- `src/tokenizer.rs:296`：7B chat template
- `src/sampler.rs`：penalty/top-k/top-p/temperature/greedy

### CPU

- `src/backend/cpu.rs`：Hunyuan-Dense CPU 前向
- `src/backend/quant.rs:196`：Q8_0/Q8_K 激活量化
- `src/backend/quant.rs:287`：Q8_0 整数点积
- `src/backend/quant.rs:317`：Q4_K 整数点积
- `src/backend/quant.rs:393`：IQ2_S 整数点积
- `src/backend/quant.rs:427`：IQ3_S 整数点积

### WGPU

- `src/backend/wgpu/device.rs:67`：device/queue/layout/pipeline
- `src/backend/wgpu/linear.rs:42`：量化 linear、权重分块、packed activation
- `src/backend/wgpu/kv.rs:7`：packed F16 KV cache 与 attention bind group
- `src/backend/wgpu/backend.rs:26`：层编排与 token 前向
- `src/backend/wgpu/backend.rs:325`：decode 主路径
- `src/backend/wgpu/tests.rs`：CPU/WGPU parity 与 microbenchmark
- `src/backend/wgpu_shader.rs:75`：量化反量化
- `src/backend/wgpu_shader.rs:153`：decode linear kernel
- `src/backend/wgpu_activation.rs`：packed activation kernel
- `src/backend/wgpu_ops.rs:48`：RMSNorm
- `src/backend/wgpu_ops.rs:104`：RoPE + QK Norm
- `src/backend/wgpu_ops.rs:129`：packed F16 KV 写入
- `src/backend/wgpu_ops.rs:152`：decode attention
- `src/backend/wgsl_common.rs`：共享 WGSL F16 转换

---

## 5. 当前性能数据

硬件：NVIDIA P104-100，8 GiB VRAM，Windows 11。

Rust：1.99.1。

llama.cpp：b12823 / commit `3ab385146`。

### llama.cpp 基线

| 后端 | 测试 | tokens/s |
|---|---|---:|
| llama.cpp CUDA | pp256 | 2655.49 |
| llama.cpp CUDA | tg128 | 65.07 |
| llama.cpp CPU | pp256 | 166.25 |
| llama.cpp CPU | tg128 | 32.59 |

显存：

- `llama-bench` CUDA 默认上下文峰值约 `2059 MiB`。
- `llama-server --ctx-size 4096 -ngl 99` 峰值约 `2223 MiB`。

### Rust 当前 Release

模型：1.8B Q8_0，prompt 101 tokens，decode 32 tokens。

| 阶段 | 时间 | tokens/s |
|---|---:|---:|
| WGPU prefill | 7737.9 ms | 13.05 |
| WGPU decode | 1765.0 ms | 18.13 |
| CPU prefill | 6216.8 ms | 16.25 |
| CPU decode | 1480.9 ms | 21.61 |

WGPU 显存：

- packed F16 KV、ctx 4096：约 `2376 MiB`。
- 比 llama-server 同上下文高约 `153 MiB`，主要怀疑是大量小 buffer/bind group 的驱动开销。

### 本轮优化历程

| 状态 | WGPU pp | WGPU tg |
|---|---:|---:|
| 初始版本 | 8.59 | 8.17 |
| F16 KV | 7.22 | 5.86 |
| QKV/GateUp 融合 | 7.28 | 5.85 |
| Q8 packed/int dot | 7.28 | 5.79 |
| Attention 每 head 一次计分 | 10.91 | 14.48 |
| RMSNorm/RoPE 并行归约 | 12.75 | 17.82 |
| 当前稳定提交 | 13.05 | 18.13 |

结论：

- decode 已提升约 2.2 倍，但仍比 llama.cpp CUDA 慢约 3.6 倍。
- prefill 仍逐 token 执行，是最大性能缺口。
- 当前 WGPU 在 P104 上甚至略慢于本项目的 CPU decode，说明 kernel/调度仍有明显优化空间。

---

## 6. 数值对齐结果

### Tokenizer

`tests/tokenizer_parity.rs` 已验证：

- 1.8B 模板 token ID 与 llama.cpp b12823 完全一致。
- 7B 模板 token ID 与 llama.cpp b12823 完全一致。

### CPU 量化

- Q8_0/Q4_K/Q6_K/IQ2_S/IQ3_S 的反量化块与 llama.cpp b12823 源码对拍。
- CPU linear 使用 Q8_0/Q8_K 激活量化，点积语义对齐 ggml CPU generic 路径。

### WGPU 单算子

| 算子 | 最大误差 |
|---|---:|
| Q8_0 linear | `1.85e-3` |
| Q6_K linear | `4.77e-7` |
| IQ2_S linear | `7.15e-7` |
| IQ3_S linear | `1.91e-6` |
| RoPE + QK Norm | `1.79e-7` |
| Attention | `1.49e-8` |

### 完整 prompt

1.8B Q8_0、31-token prompt：

- CPU/WGPU top-5 token 一致。
- 最大 logit 差约 `0.373`。
- 贪心输出均为 `The weather`。

四份模型的 CPU 贪心前缀已通过：

- 1.8B Q8_0 / Q4_K_M：`[628, 9969]`
- 7B Q4_K_M / IQ2：`[791, 9282]`

注意：

- 当前标准是“语义与数值对齐”，不是跨 GPU bitwise 一致。
- F16 KV 会带来少量数值漂移，但测试中 top-5 保持一致。
- 随机采样的 RNG 是标准 MT19937，但没有保证与 libstdc++ `uniform_real_distribution<double>` 完全相同的逐 token 序列。

---

## 7. 已知问题

### 7.1 7B WGPU 在 P104/Vulkan Release 下不稳定

现象：

- 1.8B Q8_0/Q4_K_M WGPU 可正常运行。
- 7B IQ2/Q4 在 debug build 可运行。
- 7B 在 Release 下常在第二个 token 附近触发 `Parent device is lost` 或 `async map a buffer`。
- 当前 P104/Vulkan 驱动没有给出明确的 OOM/TDR 原因。
- `InferenceEngine` 会自动回退 CPU，因此最终请求仍能完成。

复现：

```bash
target/release/hy-mt3-wgpu.exe \
  -m D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf \
  -t "今天天气真好，我们一起去公园散步吧。" \
  --target 英语 --backend wgpu --ctx-size 512 \
  --greedy --repetition-penalty 1 --max-tokens 2 \
  --no-fallback
```

不要把 7B WGPU 设备丢失误判为模型或量化错误；先用 CPU 路径验证正确性。

### 7.2 批量 prefill 实验未保留

实验补丁：

```text
target/prefill-experiment.patch
```

该补丁不在 Git 中，`cargo clean` 会删除它。若要继续研究，先复制到仓库外。

实验内容：

- batch linear。
- batch RMSNorm/RoPE/KV/Attention/Silu。
- 后续尝试共享 weight tile。

结果：

- 单层 batch linear 对 32 tokens 比逐 token 快约 3 倍。
- 输出头 batch 只快约 1.5 倍。
- 整体 prefill 没有形成收益。
- 在当前驱动上出现设备丢失。
- 已完整回滚，主分支不受影响。

不要直接 apply 该补丁后继续堆代码；应重新设计 tiled GEMM 与 batch attention。

### 7.3 WGSL subgroup 不可用

- wgpu 30 / Naga 30 不支持 `enable subgroups;`。
- 曾尝试 `subgroupAdd` 优化 Q8，但 shader 解析失败，已回滚。
- 后续不要假设 subgroup API 可用，除非升级并验证 Naga/wgpu。

### 7.4 显存仍高于 llama.cpp

- 当前主要差距不是权重，而是 KV、scratch、activation、params、weight chunk 等 buffer 数量。
- 每个 WgpuLinear 还有独立 activation buffer 和 params buffer。
- 后续可考虑权重 slab、共享 scratch、减少 params buffer。

---

## 8. 给下一个 Agent 的优化优先级

### P0：先建立可信 profiler

在改 kernel 前：

- 用 timestamp query 或分段计时测出：
  - QKV linear
  - O linear
  - Gate/Up linear
  - Down linear
  - LM head
  - Attention
  - Norm/RoPE
  - submit/poll/readback
- 对 1.8B Q8_0 和 Q4_K_M 分别测试。
- 固定 prompt 长度、decode 长度、上下文和 repetitions。

### P1：实现真正的批量 prefill

当前 prefill 是 token-by-token，必须先解决。

推荐设计：

1. **Tiled quantized GEMM**
   - tile 例如 `64 rows x 32 tokens`。
   - weight tile 在 shared memory 中反量化一次。
   - token tile 复用 weight tile。
   - Q8_0 使用 int8 dot，K/IQ 使用块级整数累加。
2. **Batch attention**
   - 第一阶段并行计算所有 `(token, head, key)` score。
   - 第二阶段做 softmax + weighted V。
   - 避免每个输出维度重复计算 Q·K。
3. **Batch KV write**
   - 一次写入整个 prompt chunk。
4. **动态 chunk size**
   - 根据 prompt 长度和剩余上下文选择 16/32/64。
5. **只保留最后 token logits**
   - prefill 不必把整段 vocab logits 全部 readback。

### P1：继续优化 decode

- 将 activation quantization 融合进 producer kernel：
  - RMSNorm 直接产出 Q8/Q8_K activation。
  - Attention 直接产出 O projection 所需 activation。
  - SiLU 直接产出 Down projection 所需 activation。
- 为 Q4_K/Q6_K/IQ2_S/IQ3_S 增加 GPU 整数点积。
- 优化 LM head：
  - 当前 120k/128k 行会造成大量 workgroup。
  - 尝试一行多 token、二维 tile 或分块 vocab。
- 减少每层 dispatch：
  - 当前仍有 QKV、O、GateUp、Down 等独立 linear。
  - 在 driver 稳定前提下逐步融合。
- 如果 subgroup 不可用，使用 shared memory + workgroup reduction，但必须实测 barrier 成本。

### P2：降低显存

- 将多个小权重 buffer 打包为 64/128 MiB slab。
- 共享 activation scratch。
- 减少每层 params buffer。
- 实现 KV grow，避免一开始分配 4096。
- 可选：q8_0 KV cache，但必须重新做 logits/top-k 对拍。

### P2：增强正确性门禁

- 增加 llama-server logits/top-k golden harness。
- 对 Q8_0、Q4_K_M、IQ2 多 prompt、多位置测试。
- 对 greedy 与固定 seed sampling 分别记录。
- 每次性能优化必须重跑：
  - tokenizer parity
  - 量化块 parity
  - 单算子 parity
  - 完整 prompt top-5/logits
  - 四份模型生成 smoke

---

## 9. 常用命令

### 构建

```bash
cd D:/hy-mt3-wgpu
cargo build --release --offline --bins
```

### 测试

```bash
cargo test --offline --lib
cargo test --offline --test tokenizer_parity -- --ignored --nocapture
cargo test --offline --lib backend::wgpu::tests::linear_matches_cpu_dequantized_reference -- --ignored --nocapture
cargo test --offline --lib backend::wgpu::tests::rope_norm_matches_cpu -- --ignored --nocapture
cargo test --offline --lib backend::wgpu::tests::attention_matches_cpu -- --ignored --nocapture
cargo test --offline --lib backend::wgpu::tests::forward_token_matches_cpu -- --ignored --nocapture
cargo test --offline --test cpu_generation -- --ignored --nocapture
```

### 基准

```bash
target/release/hy-mt3-bench.exe \
  -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf \
  --backend wgpu --repeat 8 --max-tokens 32
```

llama.cpp 基线：

```bash
"C:/Users/ADMIN/下载/llama-b12823-bin-win-cuda-12.4-x64/llama-bench.exe" \
  -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf \
  -ngl 99 -p 256 -n 128
```

### 翻译

```bash
target/release/hy-mt3-wgpu.exe \
  -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf \
  -t "今天天气真好，我们一起去公园散步吧。" \
  --target 英语 --backend wgpu --greedy --max-tokens 32
```

---

## 10. 不可破坏的语义约束

后续优化必须保留：

1. GGUF tensor 布局按 `[ne0, ne1, ...]` 解析，weight row 连续。
2. QKV 顺序、Gate/Up 顺序不能交换。
3. RoPE 在 Q/K Norm 之前。
4. Q/K Norm 是 per-head RMSNorm。
5. LM head 默认 tied 到 token embedding。
6. 量化公式、scale/min 打包、IQ grid 索引必须与 b12823 一致。
7. 采样顺序必须保持：
   - repetition penalty
   - top-k
   - top-p
   - temperature
   - distribution sample
8. 不得为了速度把整模型展开成 F32/F16。
9. 每次优化都要有 CPU/WGPU/llama.cpp 三方对拍。
10. 当前回退机制是用户可用性的保障，不要在未验证前删除。

---

## 11. Git 历史

```text
e780467 perf: fuse Hy-MT3 WGPU decode kernels
5713116 feat: add Hy-MT3 CPU and wgpu GGUF inference
```

稳定分支：`master`。

未配置远端，未推送。
