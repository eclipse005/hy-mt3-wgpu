# Hy-MT3-WGPU 交接文档

更新日期：2026-12-01　当前版本：`0.1.3`　最后提交：`494ad79`

把腾讯 Hy-MT3（GGUF，`hunyuan-dense` 架构）的推理移植为纯 Rust（无 Python / CUDA /
llama.cpp 运行时依赖），后端双份：`cpu`（rayon）与 `wgpu`（Vulkan）。

本文只记录**现状、如何运行、实测数据、不可破坏的约束**。没有优化路线建议——留待接手者
基于当前代码自行测量判断。

---

## 1. 运行环境

| 项 | 值 |
|---|---|
| OS | Windows |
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
target/release/hy-mt3-bench.exe -m <model.gguf> --backend wgpu \
  --repeat 10 --max-tokens 64 --no-fallback
```

- `--repeat N` = 把中文测试句重复 N 次拼成 prompt。`repeat 1` → 33 token，
  `repeat 10` → 121 token（1.8B）/ 132 token（7B）。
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
| `HY_PROFILE=1` | 打开逐算子 timestamp 剖面 |
| `HY_NO_DP4A=1` | 强制 `dot4I8Packed` 走标量回退路径（`dot4i8`） |
| `HY_NO_GEMM=1` | 强制 prefill 也走 decode kernel（每 workgroup 1 token） |
| `HY_NO_SPLITK=1` | 关掉 Split-K 分片与归约 |

### 模型构成查询

```bash
target/release/gguf-inspect.exe D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf
```

### llama.cpp 基线（同机同模型）

```bash
"C:/Users/ADMIN/下载/llama-b12823-bin-win-cuda-12.4-x64/llama-bench.exe" \
  -m <model.gguf> -ngl 99 -p 128 -n 64
```

---

## 3. 当前实测数据

### 3.1 吞吐（2026-12-01，`494ad79`，本项目 `hy-mt3-bench --backend wgpu`，ctx 4096）

长 prompt（`--repeat 10`，`--max-tokens 64`，暖缓存/热机稳态实测）：

| 模型 | prompt token | prefill t/s | decode t/s | load ms | 较 `5e5820f` prefill 提升 |
|---|---:|---:|---:|---:|---:|
| 1.8B-Q8_0 | 121 | 1339.6 | 80.4 | 5090 | +9.6% |
| 1.8B-Q4_K_M | 121 | 1272.1 | 86.8 | 4105 | +97.3%（热机 993 → 1272） |
| 7B-Q4_K_M | 132 | 299.0 | 37.9 | 11080 | +45.4%（load −50.5%） |
| 7B-IQ2 | 132 | 292.8 | 31.6 | 9317 | +90.0%（1.90×） |

> 注：本机 P104-100 存在间歇性慢时钟态（冷机或系统抖动时单次 prefill 可能低 ~30-40%），上表为热机稳态值；显存相比 `5e5820f` 额外省去未使用的 `hy-mt3-attention-scores`（1.8B −12 MiB / 7B −58 MiB）。

同机 llama.cpp（`llama-bench -ngl 99 -p 128 -n 64`，2026-07-16 重测）：

| 模型 | pp128 t/s | tg64 t/s |
|---|---:|---:|
| 1.8B-Q8_0 | 2129.30 ± 2.65 | 62.69 ± 1.73 |
| 1.8B-Q4_K_M | 1909.51 ± 1.15 | 68.22 ± 0.11 |
| 7B-Q4_K_M | 576.80 ± 0.59 | 31.87 ± 0.57 |
| 7B-IQ2 | 560.61 ± 0.35 | 29.31 ± 0.01 |

比值（本项目 `494ad79` / llama.cpp，注意本项目 prompt 是 121/132 token 而非 128）：

| 模型 | prefill | decode |
|---|---:|---:|
| 1.8B-Q8_0 | 0.63x | 1.28x |
| 1.8B-Q4_K_M | 0.67x | 1.27x |
| 7B-Q4_K_M | 0.52x | 1.19x |
| 7B-IQ2 | 0.52x | 1.08x |

### 3.2 显存（ctx 4096）

本项目数字由上表的 `nvidia-smi --query-gpu=memory.used` 每 200 ms 轮询取峰值，
测前空卡读数为 0 MiB，因此可直接当作进程占用。

llama.cpp 用 `llama-server -c 4096 -ngl 99` 就绪后读一次：1.8B-Q8_0 = 2223 MiB。
其余模型的 llama.cpp 显存读数在连续启动时被上一个进程未释放的显存污染
（读到 7.9 GB 级别），**不可引用**，需要空卡重测。

### 3.3 剖面（`HY_PROFILE=1` 原始输出，`494ad79`）

1.8B-Q8_0、121 token（`repeat 10`）：

```text
--- HY_PROFILE: token pass 86.650 ms (gaps 0.000 ms) ---
   gate_up:   35.114 ms   40.5%  per_layer=1.097 ms
      down:   20.679 ms   23.9%  per_layer=0.646 ms
       qkv:   10.815 ms   12.5%  per_layer=0.338 ms
         o:    7.856 ms    9.1%  per_layer=0.246 ms
        kv:    6.313 ms    7.3%  per_layer=0.197 ms
```

7B-IQ2、128 token 首块（`repeat 10`，132 token 含 4 token 尾块总 `prompt_ms = 459.0 ms`）：

```text
--- HY_PROFILE: token pass 342.381 ms (gaps -0.000 ms) ---
   gate_up:  165.659 ms   48.4%  per_layer=5.177 ms
      down:   90.273 ms   26.4%  per_layer=2.821 ms
       qkv:   38.541 ms   11.3%  per_layer=1.204 ms
         o:   24.836 ms    7.3%  per_layer=0.776 ms
        kv:   11.332 ms    3.3%  per_layer=0.354 ms
      silu:    2.867 ms    0.8%  per_layer=0.090 ms
   res_ffn:    2.165 ms    0.6%  per_layer=0.068 ms
  res_next:    2.149 ms    0.6%  per_layer=0.067 ms
    output:    1.944 ms    0.6%  per_layer=0.061 ms
    rope_q:    1.862 ms    0.5%  per_layer=0.058 ms
    rope_k:    0.690 ms    0.2%  per_layer=0.022 ms
 init_norm:    0.063 ms    0.0%  per_layer=0.002 ms
```

---

## 4. 代码结构

```text
src/gguf/          GGUF 读取；quant.rs 是 block 字节布局，iq_tables.rs 是 IQ 网格表
                   （IQ2S_GRID 1024×u64、IQ3S_GRID 512×u32，取自 llama.cpp b12823）
src/model/         模型加载、config、tensor 视图
src/backend/
  cpu.rs           rayon CPU 后端
  quant.rs         dequantize_block / quantize_activation / dot_activated（CPU 参考实现）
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
  每次最多 `CHUNK = 4 × GEMM_TOKENS = 128` 个 token。
- 所有 dp4a 格式（Q8_0 / Q4_K / Q6_K / IQ2_S / IQ3_S）的 prefill GEMM 均采用 256 线程、
  `BT=64`（`GEMM_K_TOKENS=64`）、转置 `[v4][idx]` 步长 66/130 零冲突 `LDS.128` 协作共享内存分块，
  配交错 token 映射（`lt_t = token_slot + t*16`）；`tokens < GEMM_MIN_TOKENS`（8）时回退
  decode kernel 避免 64-token 尾块空转。
- `attention` 按 token 数分流：`tokens == 1` 走原有 L2-hot `attention`，`tokens > 1` 走
  `attention_prefill`（`BQ=16, BKV=32`，256 线程合并装载 K/V 复用于 16 个 query token）；
  已移除未使用的全局 `scores` buffer。
- 所有 per-token 张量是 `[tokens][stride]` 连续布局，算子用 `workgroup_id.y` 取 token
  （decode kernel 例外：一个 workgroup 一个 token，token 维走 grid.y）。
- 每块一次 submit + 一次 logits 读回（只读最后一个 token 的 hidden 过 LM head）。
- LM head 固定 `tokens=1`（只算最后一个 token 的 logits）。

### 权重显存布局（改 kernel 前必读）

| quant | 加载期处理 | qs 每 256 权重 | scale 每 256 权重 |
|---|---|---|---|
| Q8_0 | `repack_q8_0`：按 pair 分段 | 32 个 u32（16 B 对齐） | 每 pair 1 个 u32（低 16 位 `d0`、高 16 位 `d1`），stride 补到 4 的倍数 |
| Q4_K | `repack_q4_k`：原样拆两段，零膨胀 | 128 B（8 个 vec4） | 16 B（4 个 u32：首字装 `d` 与 `dmin`，后 12 B 是 scales） |
| Q6_K | `repack_q6_k`：**展开成 8-bit** | 256 B（64 个 u32，每 u32 4 个 8-bit） | 20 B（5 个 u32：`d_f16` + 16 个 i8 scale）；210 B → 274 B，+30% |
| IQ3_S | `repack_iq3_s`：拆 qs/signs/scales | 96 B（qs 64 + signs 32） | 16 B（`d_f16`、scales、qh[0..4]、qh[4..8]）；110 → 112 B |
| IQ2_S | `repack_iq2_s` | 64 B（qs 32 + signs 32） | 20 B（`d_f16`、qh[0..8]、scales[0..8]）；82 → 84 B |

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
- 每 buffer 行数 = `min(单 buffer 字节上限, 单维 dispatch 上限 × 每 WG 行数)`，
  按 quant 区分（通用 kernel 一行一 WG，dp4a kernel 八行一 WG）。
- GEMM 变体（narrow BM=64 / wide BM=128）按「这次 dispatch 能铺出多少 workgroup」选，
  不看行数绝对值；常量集中在 `wgpu/tiles.rs`。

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

7B 在 132 token 时 `prompt_ms ≈ 441-453 ms`，距离 Windows 2 秒 TDR 余量充裕。

### 5.2 显存

7B-Q4_K_M 峰值 6653 MiB / 8192 MiB。Q6_K 的 8-bit 展开（+30%）只作用于 Q6_K 张量。
IQ 类**不能**用这条展开路线（会从 2.7 bpw 涨到 8 bpw）。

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
cargo test  --offline --lib                # 3 passed（shader naga 校验 / tiles 一致性 / sampler）
```

依赖本机模型与 GPU 的对拍（`--ignored`）：

```bash
cargo test --release --offline --lib backend::wgpu::tests::linear_matches_cpu_dequantized_reference -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_gemm_matches_cpu            -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::k_quant_gemm_matches_cpu        -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::iq_gemm_matches_cpu             -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_0_activation_matches_cpu     -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_k_activation_matches_cpu     -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::k_quant_repack_round_trip       -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::rope_norm_matches_cpu           -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_matches_cpu           -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_multi_tile_matches_cpu -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_prefill_matches_cpu   -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_token_matches_cpu       -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_chunk_matches_cpu       -- --ignored --nocapture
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

---

## 10. 最近提交

```text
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

1. **prefill 仍落后 llama.cpp 0.52-0.67x**（已从 0.27-0.57x 大幅收窄），decode 领先 1.08-1.28x（见 §3.1）。
2. **7B 加载时间**：9.3-11.1 s，已逼近 PCIe 1.1 x4（≈870 MB/s）传输与磁盘读取之和的物理下限。
3. 网格表搬 smem 的可能性只做了静态估算，没有实测（但协作 `BT=64` 解包已将 IQ 查表频率降低 16-32×，7B-IQ2 `gate_up` 已达 ~3.0 TMAC/s）。
4. 显存对比表不完整：llama.cpp 侧只有 1.8B-Q8_0 一个可信读数（2223 MiB），
   其余需空卡重测。
