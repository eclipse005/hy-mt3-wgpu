# Hy-MT3-WGPU 交接文档

更新日期：2026-12-02　当前版本：`0.1.3`　最后提交：`02c13d1`

把腾讯 Hy-MT3（GGUF，`hunyuan-dense` 架构）的推理移植为纯 Rust（无 Python / CUDA /
llama.cpp 运行时依赖），后端双份：`cpu`（rayon）与 `wgpu`（Vulkan）。

本文只记录**现状、如何运行、实测数据、不可破坏的约束**。没有优化路线建议——留待接手者
基于当前代码自行测量判断。

---

## 1. 运行环境

| 项 | 值 |
|---|---|
| OS | Windows |
| CPU | Intel Core Ultra 7 265K（20 核：8P + 12E；AVX2 + FMA + F16C + VEX AVX-VNNI） |
| GPU | NVIDIA P104-100（GP104，8 GiB，PCIe 1.1 x4 ≈870 MB/s） |
| 驱动时钟 | SM 1885-1911 MHz / mem 5005 MHz |
| 图形 API | Vulkan，经 wgpu `30.0.1`（后端 `wgpu_core 30.0.2`）+ naga `30.0.2` |
| Rust | edition 2021，`cargo build --release --offline` |
| llama.cpp 基线 | `llama-b12823-bin-win-cuda-12.4-x64`，commit `3ab385146` |

模型（`D:/Hy-MT3/models/`）：

| 文件 | 大小 | 量化构成（`gguf-inspect` 实测） |
|---|---:|---|
| `Hy-MT3-1.8B-Q8_0.gguf` | 1.91 GB | 全 Q8_0 |
| `Hy-MT3-1.8B-Q4_K_M.gguf` | 1.35 GB | attention=Q8_0、gate/up=Q4_K、down/output=Q6_K |
| `Hy-MT3-7B-IQ2.gguf` | 3.87 GB | IQ2_S 64 / IQ3_S 16 / Q4_K 16 / Q6_K 64 / Q8_0 65 / F32 129 |
| `Hy-MT3-7B-Q4_K_M.gguf` | 5.15 GB | 同 1.8B-Q4_K_M 的构成，规模放大 |

---

## 2. 怎么运行

### 构建

```bash
cargo build --release --offline --bins
```

产出 `target/release/`：`hy-mt3-wgpu.exe`（翻译 CLI）、`hy-mt3-bench.exe`（吞吐基准）、
`gguf-inspect.exe`（模型构成）、`logits_probe.exe`（对拍辅助）。

### 翻译（原始 CLI）

```bash
target/release/hy-mt3-wgpu.exe \
  -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf \
  -t "今天天气真好，我们一起去公园散步吧。" \
  --target 英语 --backend wgpu --greedy --max-tokens 32
```

`-t` 是文本，`--prompt` 是原始 prompt；`--backend cpu|wgpu`（默认 `cpu`）；
`--ctx-size`（默认 4096）；`--no-fallback` 关掉 WGPU→CPU 自动回退；
`--print-tokens` 打印 token 与分段耗时。其余采样参数见 `--help`。

### 基准

```bash
# 与 llama-bench -p 128 -n 64 同口径（精确 128 prompt token + 定长 64 decode + 热机 5 轮中位数）
target/release/hy-mt3-bench.exe -m <model.gguf> --backend wgpu \
  --prompt-tokens 128 --max-tokens 64 --ignore-eos --warmup 1 --runs 5 --no-fallback

# 传统翻译句重复模式（冷态单次）
target/release/hy-mt3-bench.exe -m <model.gguf> --backend wgpu \
  --repeat 10 --max-tokens 64 --no-fallback
```

- `--prompt-tokens N` = 构造精确 `N` token 的确定性 prompt（可直接对齐 `llama-bench -p 128/256/512`）；配合 `--ignore-eos` 可固定跑满 `--max-tokens` 步。
- `--warmup N` / `--runs N` = 预热轮次与计测轮次；`runs > 1` 时末尾输出 `summary ... median_prompt_ms / median_decode_ms / median_prompt_tps / median_decode_tps`。
- `--repeat N` = 把中文测试句重复 N 次拼成翻译 prompt。`repeat 1` → 33 token，`repeat 10` → 121 token（1.8B）/ 132 token（7B）。
- `--max-tokens N` = 生成 token 数，**直接决定 `decode_tps`**（KV 变长后每个 token 更慢）。
- 输出单行：`prompt_tokens / generated / load_ms / prompt_ms / decode_ms / prompt_tps / decode_tps`。

### 剖面

```bash
HY_PROFILE=1 target/release/hy-mt3-bench.exe -m <model.gguf> --backend wgpu \
  --repeat 10 --max-tokens 8 --no-fallback
```

`HY_PROFILE` 申请 timestamp query，打印每类算子的毫秒与占比（会插入 300+ 个
`write_timestamp`，绝对时间偏大约 10%，只看比例）。

### 环境变量开关

| 变量 | 作用 |
|---|---|
| `HY_PROFILE=1` | WGPU：逐算子 timestamp 剖面；CPU：打印逐 chunk 各阶段耗时（`gate_up/down/qkv/o/act_tr_q/attn/...`，默认关闭零开销） |
| `HY_NO_SIMD=1` | 强制 CPU 后端走标量回退路径 |
| `HY_NO_VNNI=1` | 禁用 CPU VEX AVX-VNNI `Q8_0` 4×4 路径，强制回退纯 AVX2+FMA+F16C |
| `HY_NO_DP4A=1` | 强制 `dot4I8Packed` 走标量回退路径（`dot4i8`） |
| `HY_NO_GEMM=1` | 强制 prefill 也走 decode kernel（每 workgroup 1 token） |
| `HY_NO_SPLITK=1` | 关掉 Split-K 分片与归约 |
| `HY_NO_SUBGROUP=1` | 强制 ops / decode / MMVQ 走共享内存树归约回退路径 |
| `HY_CHECKED_SHADERS=1` | 启用 naga `ShaderRuntimeChecks::all()` 边界/索引检查（默认 `unchecked()`） |

### 模型构成查询

```bash
target/release/gguf-inspect.exe D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf
```

### llama.cpp 基线（同机同模型）

```bash
# GPU CUDA 基线
"C:/Users/ADMIN/下载/llama-b12823-bin-win-cuda-12.4-x64/llama-bench.exe" \
  -m <model.gguf> -ngl 99 -p 128 -n 64

# 纯 CPU 基线（必须用 -dev none；CUDA 构建下 -ngl 0 仍会触发 PCIe 算子卸载）
"C:/Users/ADMIN/下载/llama-b12823-bin-win-cuda-12.4-x64/llama-bench.exe" \
  -m <model.gguf> -dev none -t 20 -p 128 -n 32 -r 2
```

---

## 3. 当前实测数据

### 3.1 吞吐（2026-12-02，`16a1feb`，本项目 `hy-mt3-bench --backend wgpu`，ctx 4096）

**同口径精确 token 稳态实测**（`--prompt-tokens 128 --max-tokens 64 --ignore-eos --warmup 1 --runs 5` 中位数，`pp256/pp512` 为 `warmup 1, runs 3` 中位数）：

| 模型 | `pp128` (`ms`) | `pp256` (`ms`) | `pp512` (`ms`) | `tg64` decode | vs `llama.cpp` `pp128` | vs `llama.cpp` `tg64` |
|---|---:|---:|---:|---:|---:|---:|
| **1.8B-Q8_0** | **2327.0 t/s** (`55.0`) | **2441.7 t/s** (`104.8`) | **2293.2 t/s** (`223.3`) | **99.1 t/s** | **1.09×** *(快轮 2372.7 = 1.11×)* | **1.58×** |
| **1.8B-Q4_K_M** | **2110.5 t/s** (`60.6`) | **2258.4 t/s** (`113.4`) | **2138.5 t/s** (`239.4`) | **114.8 t/s** | **1.11×** | **1.68×** |
| **7B-Q4_K_M** | **581.8 t/s** (`220.0`) | **595.4 t/s** (`430.0`) | **575.2 t/s** (`890.1`) | **43.7 t/s** | **1.01×** | **1.37×** |
| **7B-IQ2** | **570.0 t/s** (`224.6`) | **588.6 t/s** (`434.9`) | **568.3 t/s** (`901.0`) | **39.2 t/s** | **1.02×** | **1.34×** |

传统 `--repeat` 单进程冷态墙钟对照（较 `494ad79` 提升）：
- `1.8B-Q8_0` (`r10`, 121 tok)：`1339.6 → 2167.0 t/s`（`55.8 ms`，**+61.8%**）
- `1.8B-Q4_K_M` (`r10`, 121 tok)：`1272.1 → 1951.3 t/s`（`62.0 ms`，**+53.4%**）
- `7B-Q4_K_M` (`r9/r10`, 121/132 tok)：`r10 299.0 → 522.0 t/s`（**+74.6%**），`r9` `222.1 ms`
- `7B-IQ2` (`r9/r10`, 121/132 tok)：`r10 292.8 → 508.7 t/s`（**+73.7%**），`r9` `223.3 ms`

> 注：本机 P104-100 仍存在间歇性慢时钟态（冷机或系统抖动时单次 prefill 可能低 ~30-40%），上表为热机稳态值。`pp512` 走两块 `CHUNK = 256`（第二块 KV 长度翻倍、注意力呈 $O(N^2)$ 增长），故略低于 `pp256`。

同机 llama.cpp（`llama-bench -ngl 99 -p 128 -n 64`，2026-07-16 重测）：

| 模型 | pp128 t/s (`ms`) | tg64 t/s |
|---|---:|---:|
| 1.8B-Q8_0 | 2129.30 ± 2.65 (`60.1`) | 62.69 ± 1.73 |
| 1.8B-Q4_K_M | 1909.51 ± 1.15 (`67.0`) | 68.22 ± 0.11 |
| 7B-Q4_K_M | 576.80 ± 0.59 (`221.9`) | 31.87 ± 0.57 |
| 7B-IQ2 | 560.61 ± 0.35 (`228.3`) | 29.31 ± 0.01 |

### 3.1b 纯 CPU 吞吐（2026-12-02，`02c13d1`，`hy-mt3-bench --backend cpu` vs `llama-bench -dev none -t 20`）

同口径精确 token 实测（本项目 `--prompt-tokens 128 --max-tokens 32 --ignore-eos --warmup 1 --runs 3` 中位数；llama.cpp 使用 `ggml-cpu-alderlake.dll` `-dev none -t 20 -p 128 -n 32 -r 2`）：

| 模型 | 优化前 CPU (`pp128`/`tg32`) | `llama.cpp` 纯 CPU (`pp128`/`tg32`) | **本项目纯 CPU (`pp128`/`tg32`)** | **vs `llama.cpp` (`pp128`/`tg32`)** | 较优化前提升 |
|---|---:|---:|---:|---:|---:|
| **1.8B-Q8_0** | `20.1` / `18.8` | `233.61` / `25.48` | **507.01** (`252.5 ms`) / **31.71** | **2.17×** / **1.24×** | 25.2× / 1.69× |
| **1.8B-Q4_K_M** | `8.2` / `8.5` | `393.79` / `32.27` | **600.86** (`213.0 ms`, 峰 `634.2`) / **40.45** | **1.53×** / **1.25×** | 73.3× / 4.76× |
| **7B-Q4_K_M** | `2.5` / `3.0` | `116.64` / `10.56` | **137.21** (`932.9 ms`, 峰 `154.0`) / **12.55** | **1.18×** / **1.19×** | 54.9× / 4.18× |
| **7B-IQ2** | `2.9` / `3.2` | `128.40` / `10.25` | **141.35** (`905.6 ms`, 峰 `155.0`) / **15.14** | **1.10×** / **1.48×** | 48.7× / 4.73× |

`HY_PROFILE=1` 热机单轮 CPU prefill 拆解（`chunk=128, pos=0`）：
- `7B-Q4_K_M`（`820.2 ms`）：`gate_up=380.3 down=201.2 qkv=108.1 o=59.1 act_tr_q=19.8 attn=11.5 qkv_post=9.1 output=8.2 res_ffn=7.5 qkv_q=6.5 res_down=6.2 o_q=2.5`
- `7B-IQ2`（`814.3 ms`）：`gate_up=379.4 down=199.5 qkv=107.5 o=58.6 act_tr_q=19.3 attn=11.6 qkv_post=8.7 output=8.2 res_ffn=7.0 qkv_q=5.9 res_down=5.8 o_q=2.5`

### 3.2 显存（ctx 4096）

本项目数字由上表的 `nvidia-smi --query-gpu=memory.used` 每 200 ms 轮询取峰值，
测前空卡读数为 0 MiB，因此可直接当作进程占用。

llama.cpp 用 `llama-server -c 4096 -ngl 99` 就绪后读一次：1.8B-Q8_0 = 2223 MiB。
其余模型的 llama.cpp 显存读数在连续启动时被上一个进程未释放的显存污染
（读到 7.9 GB 级别），**不可引用**，需要空卡重测。

### 3.3 剖面（`HY_PROFILE=1` 原始输出，`16a1feb`）

1.8B-Q8_0、121 token（`repeat 10`）：

```text
--- HY_PROFILE: token pass 53.515 ms (gaps 0.000 ms) ---
   gate_up:   21.436 ms   40.1%  per_layer=0.670 ms
      down:   11.834 ms   22.1%  per_layer=0.370 ms
       qkv:    6.494 ms   12.1%  per_layer=0.203 ms
         o:    5.310 ms    9.9%  per_layer=0.166 ms
      attn:    2.964 ms    5.5%  per_layer=0.093 ms
      silu:    1.451 ms    2.7%  per_layer=0.045 ms
   res_ffn:    0.970 ms    1.8%  per_layer=0.030 ms
  res_next:    0.959 ms    1.8%  per_layer=0.030 ms
    output:    0.913 ms    1.7%  per_layer=0.029 ms
    rope_q:    0.640 ms    1.2%  per_layer=0.020 ms
   rope_kv:    0.501 ms    0.9%  per_layer=0.016 ms
 init_norm:    0.041 ms    0.1%  per_layer=0.001 ms
```

7B-Q4_K_M、121 token（`repeat 9`）：

```text
--- HY_PROFILE: token pass 218.224 ms (gaps 0.000 ms) ---
   gate_up:  103.024 ms   47.2%  per_layer=3.219 ms
      down:   55.052 ms   25.2%  per_layer=1.720 ms
       qkv:   26.030 ms   11.9%  per_layer=0.813 ms
         o:   18.379 ms    8.4%  per_layer=0.574 ms
      attn:    5.165 ms    2.4%  per_layer=0.161 ms
  res_next:    2.425 ms    1.1%  per_layer=0.076 ms
   res_ffn:    2.371 ms    1.1%  per_layer=0.074 ms
      silu:    2.238 ms    1.0%  per_layer=0.070 ms
    output:    1.896 ms    0.9%  per_layer=0.059 ms
    rope_q:    0.967 ms    0.4%  per_layer=0.030 ms
   rope_kv:    0.628 ms    0.3%  per_layer=0.020 ms
 init_norm:    0.049 ms    0.0%  per_layer=0.002 ms
```

7B-IQ2、121 token（`repeat 9`）：

```text
--- HY_PROFILE: token pass 222.080 ms (gaps 0.000 ms) ---
   gate_up:  109.394 ms   49.3%  per_layer=3.419 ms
      down:   53.181 ms   23.9%  per_layer=1.662 ms
       qkv:   27.207 ms   12.3%  per_layer=0.850 ms
         o:   17.893 ms    8.1%  per_layer=0.559 ms
      attn:    5.157 ms    2.3%  per_layer=0.161 ms
      silu:    2.267 ms    1.0%  per_layer=0.071 ms
    output:    1.908 ms    0.9%  per_layer=0.060 ms
   res_ffn:    1.889 ms    0.9%  per_layer=0.059 ms
  res_next:    1.477 ms    0.7%  per_layer=0.046 ms
    rope_q:    0.994 ms    0.4%  per_layer=0.031 ms
   rope_kv:    0.658 ms    0.3%  per_layer=0.021 ms
 init_norm:    0.054 ms    0.0%  per_layer=0.002 ms
```

---

## 4. 代码结构

```text
src/gguf/          GGUF 读取；quant.rs 是 block 字节布局，iq_tables.rs 是 IQ 网格表
                   （IQ2S_GRID 1024×u64、IQ3S_GRID 512×u32，取自 llama.cpp b12823）
src/model/         模型加载、config、tensor 视图
src/backend/
  cpu.rs           rayon CPU 后端（批处理 prefill CHUNK=128、零分配转置量化、融合 QKV/FFN/Attention）
  cpu_simd.rs      纯 Rust 运行时探测 SIMD 内核（AVX2+FMA+F16C、VEX AVX-VNNI、标量回退）
  quant.rs         dequantize_block / quantize_activation / dot_activated（CPU 参考实现与 32B 对齐块）
  wgsl_common.rs   shader 共用的 f16 转换片段
  wgpu_shader.rs   全部 linear kernel（decode + GEMM）的 WGSL 源码
  wgpu_activation.rs 激活量化 WGSL 源码
  wgpu_ops.rs      rms_norm / residual_norm / rope_norm / kv_write / attention / silu_mul
  wgpu/
    device.rs      WgpuCore：adapter 选择、limits、pipeline 创建、能力探测
    linear.rs      WgpuLinear：权重重排、chunk 切分、kernel/dispatch 选择、Split-K 归约
    backend.rs     WgpuBackend：buffer 分配、每层算子图、forward_chunk
    kv.rs          KvCache（packed F16，K/V 两段连续布局）
    tiles.rs       分块常量的单一来源
    tests.rs       算子对拍与微基准
src/engine.rs      后端封装、WGPU→CPU 回退、生成循环
src/tokenizer.rs   chat template + 分词
src/sampler.rs     repetition penalty → top-k → top-p → temperature → sample
```

### 执行模型

- decode 走 `forward_token`（= `forward_chunk` 传 1 个 token）；prefill 走 `forward_chunk`，
  每次最多 `CHUNK = 4 × GEMM_K_TOKENS = 256` 个 token，非尾块走 `forward_chunk_no_logits`
  跳过 LM head 与 logits 回读；超过 64-token 整块剩余的 `1..=16` 尾 token 自动走 `MMVQ`
  尾块切分（如 `132 = 128 + 4`），`2..=16` token 小批量直接走 8-token `MMVQ`（权重只扫一遍）。
- 5 种 dp4a 格式（Q8_0 / Q4_K / Q6_K / IQ2_S / IQ3_S）统一 `rg16`（16 行重排行组）合并读布局：
  - prefill GEMM 统一 `BM=64 × BT=64`、`WG=128`（4 warp，每线程 `4×8 = 32` 输出），零 bank conflict
    转置 smem（stride 66）；Q8_0 用 `BK=32` 双缓冲 + 10 寄存器 prefetch；Q4_K / Q6_K / IQ2_S / IQ3_S
    用 `BK=64` 零活 prefetch 寄存器结构以抬高 SM 占用率，配合 `TARGET_SPLIT_K_WGS = 384` 与
    `min_sbs_per_split = 8`（`base >= 96`）消除 `down/o/q` wave tail。
  - decode 与 8-token `MMVQ` 统一 `DECODE_ROWS_PER_WG = 16`、`DECODE_LANES_PER_ROW = 16`；
    支持 `Features::SUBGROUP`（`subgroup_size ∈ 16..=64`）时用 4 次 `subgroupShuffleXor` 替代
    4 轮屏障归约（`HY_NO_SUBGROUP=1` 无缝回退 smem 树）。
- 算子融合与开销消除：
  - `rope_kv_write` 融合 K 的 RoPE+RMSNorm 与 K/V 写 KV cache（删去 `key` F32 中转 buffer）。
  - `silu_mul_q8_{0,k_q4k,k_nobsum}`（其中 `silu_mul_q8_0` 256 线程/WG 每 WG 8 块）与
    `residual_norm_q8_{0,k_q4k,k_nobsum}` 以及双量化 `residual_norm_dual_q8_k_{nobsum,q4k}_q8_0`
    将打包激活直接写进共享 `hy-mt3-activation-scratch`（及 7B 混量化 QKV 专用的 1.5 MiB
    `hy-mt3-q8-0-scratch`），下游 linear 走 `record_prequantized`（删去多余 `activated` F32
    缓冲与 7B 每前向 62 次 `norm` 写回与独立量化 dispatch）。
  - 所有层共享 4 块 per-pass uniform buffer，`LinearParams`/`ReduceParams` 做 `Cell` 缓存跳过重复
    `write_buffer`；prefill embedding lookup 走 `rayon` 并行；默认 `ShaderRuntimeChecks::unchecked()`
    （`HY_CHECKED_SHADERS=1` 恢复全检）。
- `attention` 按 token 数分流：`tokens == 1` 走 L2-hot `attention`，`tokens > 1` 走
  `attention_prefill`（`BQ=16, BKV=32`，支持 subgroup softmax 归约与单循环 `pf_q_smem` 复用）。
- 所有 per-token 张量是 `[tokens][stride]` 连续布局，算子用 `workgroup_id.y` 取 token
  （decode / MMVQ 例外：token 维走 `grid.y` / 寄存器复用）。
- LM head 固定 `tokens=1`（只算最后一个 token 的 logits）。

### CPU 后端执行模型

- **运行时特性探测与零硬编码回退**：`cpu_simd.rs` 通过 `is_x86_feature_detected!` 在运行期选择 `AVX2+FMA+F16C` 与 VEX `AVX-VNNI`（`_mm256_dpbusd_avx_epi32`，非 EVEX AVX512-VNNI），`HY_NO_VNNI=1` 强制纯 AVX2，`HY_NO_SIMD=1` 强制标量回退；GGUF mmap 权重绝不全局展开，仅每线程 `TILE_SCRATCH` 持有 ~112 KiB L2 临时瓦片。
- **批处理 prefill（`CPU_CHUNK_SIZE = 128`）与 2D 缓存分块**：
  - K/IQ 量化（`Q4_K`/`Q6_K`/`IQ2_S`/`IQ3_S`）：按 `BM=16 × UNPACK_K_STRIP=16` 每 128 token 仅解包一次权重（`IQ2_S` 偏置 `+64`、`IQ3_S` 偏置 `+16` 彻底消除内层 `VPSIGNB`），外层 `t0` 步进 4、`PackedBsums4`（2.25 KiB）预打包 `bsums/d`、`sc_pair` 配合 `unpacklo/hi_epi64` 1-cycle 取双半块 scale、`c=0` 展开与 `hsum4_epi32` 4-token `__m128` 累加，16 寄存器零溢出；`Q8_0` 在支持 AVX-VNNI 时采用紧凑 36 B/block `q8_ax + q8_d`（`u = w ^ 0x80`）+ 预计算 `neg_bias` 的零 `VPSIGNB` `4×4` 微内核。
  - 其余算子：融合 `linear_qkv_batch_rm` / `dot_activated_gate_up_silu_all`（含 `< 1 ULP` AVX2 `silu_mul_in_place` 与单 token 路径共用以消除 1-ULP 量化跳变）、零堆分配 SSE 4×4 分块 `transpose_and_quantize_batch`、RoPE cos/sin LUT、零分配 SIMD causal attention、以及非尾 chunk 跳过 LM head。
  - `forward_token`（decode）走零溢出双行 `2×1` + `hsum4_epi32` 内核，与 `forward_chunk` 保持一致的逐 superblock 标量 FMA 累加顺序（`forward_chunk_matches_forward_token < 2e-3`）。

### 权重显存布局（改 kernel 前必读）

5 种 dp4a 格式均按 16 行重排行组（`rg16`）排布，使单 warp 32 lane 做全合并 `LDG.128` 读：

| quant | 加载期处理 | qs 每 256 权重 | scale 每 256 权重 |
|---|---|---|---|
| Q8_0 | `repack_q8_0`：`rg16` 按 block 交错 | 32 个 u32 / block（16 B 对齐） | 每 pair 1 个 u32（低 16 位 `d0`、高 16 位 `d1`），每 rg16 8 u32/block |
| Q4_K | `repack_q4_k`：`rg16` 零膨胀，6-bit scale 预解包为 u8 | 128 B（8 个 vec4，按 quarter 存 32 vec4/rg16） | 20 B/行（`d/dmin` + 4 quarter 的预解包 `sc/m`） |
| Q6_K | `repack_q6_k`：**紧凑 6-bit `rg16`**（不再 8-bit 展开，7B 省 ~600 MiB VRAM） | 192 B（每 quarter `ql` 32 vec4 + `qh` 16 vec4 / rg16），kernel 用 `q6_signed` 就地转 `[-32..31]` | 20 B/行（`d_f16` + 4 quarter 的 i8 scale） |
| IQ3_S | `repack_iq3_s`：**自包含单 buffer `rg16`**（零 `weight_scale` 全局读） | 128 B（每 quarter 32 vec4/rg16，每 vec4 内联 `qs_lo/qs_hi/signs/(qh,ls,d)`） | 无独立 scale buffer |
| IQ2_S | `repack_iq2_s`：零膨胀 `rg16` | 64 B（每 quarter 16 vec4/rg16：`[qs0, qs1, signs0, signs1]`） | 20 B/行（`d_f16` + 4 quarter 的 `qh/scales`） |

IQ 网格表**不展开**，两份表放在 `@binding(4)` 的全局只读 buffer
（`tables[0..2048)` = IQ2S_GRID 每项 2 个 u32；`tables[2048..2560)` = IQ3S_GRID 每项 1 个 u32）。
kernel 查到 4 字节打包网格值后，用 SWAR 的 `apply_signs4` 取负再喂 `dot4I8Packed`。

### 激活量化布局

| quant | 每 block word 数 | 布局 |
|---|---|---|
| Q8_0 | 12 u32 / 32 元素 | `[f32 d][3 填充][8 个打包 int8]` |
| Q4_K | 76 u32 / 256 元素 | `vec4[0]=[d,0,0,0]`、`vec4[1..3)`=8 个 **i32** 的 32-元素和、`vec4[3..19)`=256 个 int8 |
| Q6_K / IQ2_S / IQ3_S | 76 u32 / 256 元素 | 同上，但 `vec4[1..3)` 是 **8 个 u32 各装 2 个 i16** 的 16-元素和；IQ kernel 不读 bsum |
| 通用 kernel 回退 | `block_len + 1` u32 | `[f32 d][逐元素 int8]` |

**Q4_K 与 Q6_K 的 bsum 语义故意不同（i32×8 vs i16×16），共用会打崩 Q4_K**
（实测 4.77e-7 → 42306）——这是踩过的坑，不要合并。

### 设备适配（不要写死某块卡）

- `WgpuCore::new` 按 `adapter.limits()` 逐项申请上限，不写死 64 MiB 之类。
- `dot4I8Packed` 无 wgpu feature 可查，用 **error scope 探测**：真建不出 pipeline 就换
  `q8_0_scalar_shader()`（结构相同、点积换标量），并禁用 GEMM；Q4_K/Q6_K/IQ2_S/IQ3_S
  各自独立探测，失败回退到 `generic_shader_source`（逐元素反量化）。
- `Features::SUBGROUP` 按 `adapter.features()` 与 `AdapterInfo.subgroup_{min,max}_size ∈ 16..=64`
  动态探测（不写死特定厂商/架构），不支持或设 `HY_NO_SUBGROUP=1` 时自动走共享内存归约。
- 每 buffer 行数 = `min(单 buffer 字节上限, 单维 dispatch 上限 × 每 WG 行数)`，
  按 quant 区分（通用 kernel 一行一 WG，dp4a `rg16` kernel 16 行一 WG）。
- 所有 5 种 dp4a GEMM 统一 `BM=64 × BT=64`（`WG=128`），Split-K 按 `TARGET_SPLIT_K_WGS = 384`
  与 K 维长度自动决策；常量集中在 `wgpu/tiles.rs`。

---

## 5. 运行时约束（事实，不是建议）

### 5.1 Windows TDR = 2 秒

单次 GPU 提交超过 Windows 的 2 秒 TDR 时限 → 设备丢失，进程打印
`Error: wgpu device lost`。已处理的两处：

1. **加载期上传按层切分并 1 层在途流水化**：`write_buffer` 只进 staging，真正上传统一发生在
   下一次 `submit`。每层末尾先等上一次 `SubmissionIndex` 完成再 `submit([])` 本层
   （`backend.rs`），配合 `rayon` 行级并行 `repack_*` 与单张量零拷贝借用（`linear.rs`），
   既保持单次 submit 仅 1 层（不触发 Windows 2 秒 TDR），又将 CPU 重排与 PCIe 上传重叠，
   7B-Q4_K_M 加载降至 ~11.1 s，7B-IQ2 降至 ~9.3 s。
2. **非全快路径模型的 chunk 收窄到 16**：`backend.rs` 里 `all_fast` 判据逐层检查
   `q/k/v/o/gate/up/down` 是否都能走 dp4a kernel，任一张量走通用 kernel 就把
   `chunk_size()` 压到 16。判据必须看「模型里最慢的那张」，不能只看 `layers[0].q`
   （1.8B-Q4_K_M 的 attention 是 Q8_0，但 FFN 的 down 是 Q6_K）。

7B 在 132 token 时 `prompt_ms ≈ 253-260 ms`、253 token 时 `≈ 430-444 ms`，距离 Windows 2 秒 TDR 余量非常充裕。

### 5.2 显存

7B-Q4_K_M 在 Q6_K 改紧凑 6-bit（−~600 MiB）、共享单块 `activation_scratch` 以及去掉未使用的 `key` / `activated` F32 buffer 后，显存相比 `494ad79` 的 6653 MiB 进一步大幅下降。IQ 类仍保持紧凑压缩布局不展开。

### 5.3 回退

`engine.rs` 的 `catch_wgpu` 捕获 panic 并转成 `wgpu device lost`；`can_fallback` 匹配
`device is lost` / `async map` / `out of memory` / `timed out`，命中就换 CPU 后端重跑。
`--no-fallback` 关掉它——测性能时必须带，否则会把 CPU 数字当 GPU。

---

## 6. 不可破坏的语义约束

1. GGUF tensor 按 `[ne0, ne1, ...]` 解析，weight row 连续。
2. QKV 顺序 Q→K→V，Gate/Up 顺序 gate→up，不得交换。
3. RoPE 在 Q/K Norm **之前**；Q/K Norm 是 per-head RMSNorm。
4. 无 `output.weight` 时 LM head 复用 `token_embd`。
5. 量化公式、scale/min 打包、IQ 网格索引必须与 llama.cpp b12823 一致。
6. 采样顺序：repetition penalty → top-k → top-p → temperature → sample。
7. 不得为速度把整模型展开成 F32/F16。
8. `dot4I8Packed` 路径必须有标量回退。
9. Q4_K / Q6_K 的 bsum 语义不同，不可合并。
10. `tiles.rs` 与 WGSL 里的 `const` 由 `shader_tiles_match_rust` 解析锁死，
    改 shader 常量必须同步 `tiles.rs`；新增 shader 必须加进 `shader_sources_validate`。

---

## 7. 验证门禁

不变量测试（不需要模型 / GPU）：

```bash
cargo build --release --offline --bins     # 注意：cargo test 不会重建 bin
cargo test --release --offline --lib       # 10 passed（含 VNNI / HY_NO_VNNI=1 / HY_NO_SIMD=1 全三档）
```

依赖本机模型与 GPU 的对拍（`--ignored`）：

```bash
cargo test --release --offline --lib activated_dot_matches_dequantized_weights -- --ignored --nocapture
cargo test --release --offline --lib forward_chunk_matches_forward_token       -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::linear_matches_cpu_dequantized_reference -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_gemm_matches_cpu            -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::k_quant_gemm_matches_cpu        -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::iq_gemm_matches_cpu             -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_0_activation_matches_cpu     -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_k_activation_matches_cpu     -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::k_quant_repack_round_trip       -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::iq_repack_round_trip            -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::mmvq_and_tail_split_matches_cpu -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::mixed_quant_fused_qkv_splitk_matches_cpu -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::fused_ops_match_unfused         -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::rope_norm_matches_cpu           -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_matches_cpu           -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_multi_tile_matches_cpu -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_prefill_matches_cpu   -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_token_matches_cpu       -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_chunk_matches_cpu       -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_chunk_no_logits_matches_single_chunk -- --ignored --nocapture
cargo test --release --offline --test tokenizer_parity -- --ignored --nocapture
cargo test --release --offline --test cpu_generation   -- --ignored --nocapture
```

当前阈值（不要放宽）：

- 单算子 linear / GEMM：`max_diff ≤ 2e-3`（实测多在 1e-7 ~ 2e-6；唯一例外是
  `blk.0.attn_q` 的 Q8_0 路径 1.85e-3，因为对该张量构造的输入刻意含 .5 边界）。
- 激活量化探针：`d_mismatch = bsum_mismatch = q_mismatch = 0`（Q8_0 允许 ≤8 个
  量化噪声位，因为 SPIR-V 只保证 1/d 精确到 2.5 ulp）。
- `rope ≤ 1.8e-7`，`attention < 1e-4`。
- `forward_token_matches_cpu`：top-1 一致，`full max_diff < 0.6`。
- `forward_chunk_matches_cpu`：chunk 路径对 CPU 的偏差不得大于逐 token 路径
  （两者都允许个别前缀上 top-5 漂移，这是 GPU/CPU 量化路径的固有差异）。

最近一次全绿记录（`ba5e904` / `5e5820f`）：

```text
blk.0.attn_q.weight Q8_0 max_diff=0.0018456876
token_embd.weight Q6_K max_diff=0.00000047683716
blk.0.ffn_gate.weight Q4_K max_diff=0.00000047683716
blk.0.ffn_down.weight Q6_K max_diff=0.0000009536743
blk.0.ffn_gate.weight IQ2_S max_diff=0.00000035762787
blk.2.ffn_down.weight IQ3_S max_diff=0.0000014305115
```

---

## 8. 测量约定（踩过的坑）

1. **`cargo test --lib` 不会重建 `target/release/*.exe`**。测性能前先
   `cargo build --release --bins`，否则量到的是旧二进制（曾因此误报 24937 t/s）。
2. **prefill 必须用长 prompt 比**。成本 = 每 chunk 读一遍全部权重 + B×算力。
   `repeat 1`（33 token）时每 token 摊 65 MB 权重，`repeat 10`（121 token）只摊 17 MB。
   拿 33 token 的数字比 llama.cpp 的 `pp128` 会得出错误结论。
3. **`decode_tps` 随生成长度下降**（KV 变长）。同一模型 16 token 生成 84 t/s、
   64 token 生成 77 t/s。比 llama.cpp 的 `tg64` 必须用 `--max-tokens 64`。
4. **纯 ALU 微基准不可信**：驱动会把循环优化掉，曾报出 56 TMAC/s（硬件峰值 ≈4.9）。
   要 ALU 结论请看真实 kernel 的剖面。
5. 本机运行间波动 5-10%，结论取多次中位数。
6. `tests.rs` 里的 `q8_gemm_case` 会让 token 0 的偏差偏大（输入刻意含 .5 边界），
   断言只看 `per_token[1..]`。
7. **llama.cpp 纯 CPU 对比必须用 `-dev none -t <N>`**：CUDA 构建版本下 `-ngl 0` 仍会通过 PCIe 卸载部分算子（曾使 1.8B-Q4_K_M 虚低至 `85.7 t/s`，真实纯 CPU 为 `393.8 t/s`）。

---

## 9. 已实测的负结果（原始数据，供判断）

| 方案 | 实测 | 备注 |
|---|---|---|
| GEMM 走 shared memory + 双缓冲 | `token_embd` 2.25 → 1.18 TMAC/s | 只搬数据没减操作数取用，多 64 次 barrier |
| BT=16 变体（翻倍 workgroup 治 wave tail） | `attn_q` 0.57→0.54、`down` 0.84→0.76 TMAC/s | 每线程只剩 2 token，权重 vec4 复用 4→2 |
| 8 行 × 8 token tile（BM=128） | 101 token 917 vs 1169；131 token 876 vs 1047 t/s | 60 个累加器 ≈160 reg/线程，occupancy 掉 |
| CHUNK=256（8 个 token tile） | 853 vs 857 t/s | 4 个 tile 已够 |
| 把激活量化并进 producer 算子 | +3.5 t/s（86.6 vs 84.0） | 收益极小 |
| 把 IQ 网格表搬进 `var<workgroup>` | 未采用 | 2 KiB / 8 KiB 整表可常驻 L1；搬 smem 会引入 bank conflict 与 occupancy 损失 |
| Split-K 用在 31 token | 负收益（101 token 才正收益） | 已加阈值 `tokens >= 64` |
| SPIR-V `OpSDotAccSat`（带饱和累加） | 6.03 vs 7.63 TMAC/s（`OpSDot + OpIAdd`） | 饱和指令在 Vulkan 驱动上更慢，放弃 |
| `64×128`/`128×64`/`128×128` `WG=256` Q8_0 GEMM | 慢于 `64×64 WG=128` | 寄存器/smem 压力使占用率下降 |
| Q6_K GEMM 展开 `v4=0..3` 循环 | 7B Q6_K 慢 6~16% | 跨 `v4` 提前发射 load 打掉占用率，保持运行时循环 |
| Q6_K / IQ2_S `i32` 分半合并累加（16 `isum` 寄存器） | 7B 慢 9.5~36% | 额外 16 活寄存器 + `IMUL` + 权重二次 LDS，回退 |
| Q8_0 `BK=64` 零 prefetch（去掉 `BK=32` 双缓冲） | 1.8B-Q8_0 55.8 → 68.2 ms（−22%） | Q8_0 仅 10 prefetch 寄存器且权重带宽占比最高，保持双缓冲 |
| `residual_norm` 删 `norm_buf[4096]` 改回读 `output0` | 7B `res_next` 1.46 → 1.71 ms | Pass 2 无屏障，smem `norm_buf` 快于 L2 回读，保留 `norm_buf` |
| CPU：`1×8` 寄存器分块 | 25-26 活 YMM 严重溢出 | 改用零溢出 `2×4` + `hsum4_epi32`（2 个 `__m128` 累加器） |
| CPU：2-row 外层 / 128-token 内层解包 | 7B L2 激活流高达 300 GB（95 t/s 封顶） | 改为 2D 分块 `BM=16 × KB=16`、`t0` 外层步进 4 |
| CPU：`UNPACK_K_STRIP=4` + `pack_act_k4` 拷贝 `qs` | 7B 慢 35–48 ms | 冗余拷贝 `qs` 且 4× strip 切分开销大于 Arrow Lake 3-4 MiB L2 读延迟，改为 `UNPACK_K_STRIP=16` 且只预打包 2.25 KiB `PackedBsums4` |
| CPU：K/IQ `VPDPBUSD × 2 + VPACKSSDW` 与 `bm=8` 融合 `gate_up` | 7B-Q4_K_M `979 vs 820 ms`（慢 19%） | 按行分段导致 `x0..x3` 加载翻倍且双内联膨胀；K/IQ 保持纯 AVX2 `2×4`（且通用无 VNNI 依赖），仅 `Q8_0` 用 VNNI `4×4` |

---

## 10. 最近提交

```text
02c13d1 perf(cpu): AVX2+FMA+F16C and VEX AVX-VNNI tiled CPU backend surpassing llama.cpp
3d5b25f docs: update HANDOFF with Phase 5 exact pp128/256/512 + tg64 verified benchmarks (16a1feb)
16a1feb perf: 256-thread silu_mul_q8_0, dual-quant Q8_K+Q8_0 residual fusion, bank-conflict-free w_sc_smem, and exact-token bench
3d22478 docs: update HANDOFF with Round 2 verified architecture and benchmarks (8f2d71e)
8f2d71e perf: portable subgroup reductions, zero-prefetch K/IQ GEMMs, mixed-Q8K fusion, and Split-K tuning
6ea7553 perf: single-pass norms, fused rope_kv_write and silu/residual quantization, shared per-pass uniforms
4d5f28a perf: IQ2_S and IQ3_S rg16 coalesced layout, WG=128 prefetch GEMMs, and unified 16-row decode/MMVQ
62b5a5c perf: Q4_K BK=32 double-buffered and compact 6-bit Q6_K WG=128 GEMMs with rg16 coalesced layout
421c807 perf: Q8_0 BK=32 double-buffered WG=128 GEMM, rg16 coalesced layout, and unchecked shader runtime checks
4dc22ee perf: add 8-token MMVQ small-batch kernels and GEMM tail-split dispatch
a0c93d6 perf: share activation scratch, raise CHUNK to 256, skip mid-chunk logits, enable mixed-quant Split-K
9ce9a3a docs: update HANDOFF with measured post-optimization state (494ad79)
494ad79 perf: parallelize weight repacking with rayon, pipeline layer uploads, and fix Q8_K activation test
eb52b70 perf: tiled FlashAttention prefill kernel (BQ=16, BKV=32) and remove dead score buffer
7d3012d perf: bank-conflict-free LDS.128 transposed smem for Q8_0 narrow and wide GEMMs
be45767 perf: bank-conflict-free LDS.128 transposed smem for Q4_K/Q6_K/IQ2_S/IQ3_S GEMMs
be818de perf: cooperative smem tiled GEMM (64x64) for Q4_K prefill
5c8c45e perf: cooperative smem tiled GEMM (64x64) for IQ2_S/IQ3_S and small-token decode fallback
aba3b48 perf: cooperative smem tiled GEMM (64x64) for Q6_K prefill
70e3518 docs: rewrite HANDOFF as a factual state record for handover
5e5820f fix: flush weight uploads per layer so 7B models stop losing the device
ba5e904 perf: dp4a kernels for IQ2_S and IQ3_S (Gemini Step 6)
ee04bd3 perf: Q6_K dp4a kernels and per-quant sub-block-sum semantics (Step 5)
7370f13 perf: dp4a kernels for Q4_K plus mixed-quant fused linears (Step 4)
2b02c29 fix: keep non-Q8_0 chunks inside the Windows TDR budget
0f66211 perf: gate split-K on token count; reject the 8x8 tile on measured data
51325bc perf: flash online-softmax attention with hardware f16 unpack (Step 2)
d20034a perf: split-K GEMM for small-row tensors (Step 1)
115e465 docs: rewrite HANDOFF with measured state, gates and rejected experiments
dcf7f0d perf: amortize weight reads over a bigger chunk and order dispatch for L2
44db1ef perf: pick the GEMM tile from the workgroup count it can still fill
9c63c73 perf: 16-byte aligned Q8_0 layout with vec4 kernel loads
ea4177b gpu: make device setup and kernel selection capability-driven
6b54b27 perf: tiled Q8_0 prefill GEMM reusing weights across tokens
b294a13 perf: batch prefill chunks across a token dimension
2a7eb97 perf: widen Q8_0 dp4a inner loop to 4 words per lane
416ddd2 perf: run Q8_0 decode linear with dot4I8Packed
```

---

## 11. 已知限制（事实）

1. **GPU 与纯 CPU 双后端的 prefill 与 decode 均已在 4 个模型上以精确同口径全面超越 llama.cpp**：WGPU 对比 CUDA（`pp128` **1.01–1.11×**，`tg64` **1.34–1.68×**，见 §3.1）；纯 Rust CPU 对比 `llama-bench -dev none -t 20`（`pp128` **1.10–2.17×**，`tg32` **1.19–1.48×**，见 §3.1b）。WGSL 当前仅暴露 2-arg `dot4I8Packed`（`OpSDot + OpIAdd`，本机 Vulkan 屋顶 `7.63 TMAC/s` vs 硬件 `IDP4A` `12.85 TMAC/s`），当前 5 套 GEMM 已达 `4.2–5.0 TMAC/s`，逼近标准 WGSL 可移植上限。
2. **7B 加载时间**：8.3–11.9 s，已逼近 PCIe 1.1 x4（≈870 MB/s）传输与磁盘读取之和的物理下限。
3. **显存对比表不完整**：llama.cpp 侧只有 1.8B-Q8_0 一个可信读数（2223 MiB），其余需空卡重测。
