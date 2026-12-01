# Hy-MT3-WGPU 交接文档

更新日期：2026-12-01　当前版本：`0.1.3`

本项目是把腾讯 Hy-MT3（`hunyuan-dense`）翻译模型移植为纯 Rust 推理框架
（无 Python / CUDA / llama.cpp 运行时依赖），CPU 与 wgpu 双后端。

---

## 1. 目标与当前位置

最终目标：**同硬件、同模型、同上下文下，速度与显存都超过 llama.cpp**。

参考基线（本机实测，`llama-bench` b12823 / commit `3ab385146`，P104-100 8 GiB）：

| 测试 | llama.cpp CUDA |
|---|---:|
| pp128 | 2153 t/s |
| pp256 | 2662 t/s |
| tg128 | 62.5 t/s |

当前状态（Hy-MT3-1.8B-Q8_0，同一台机器）：

| 指标 | 本项目 | 对比 |
|---|---:|---|
| decode（tg） | **82-92 t/s** | 比 llama.cpp 快约 35% |
| prefill @101 token | **855 t/s** | 差 2.5x |
| prefill @31 token | ~690 t/s | 见 §5 的测量约定 |
| 首个 token 延迟（31 token prompt） | 45 ms | — |
| 显存（ctx 4096，packed F16 KV） | ~2376 MiB | llama-server 2223 MiB |

结论：**decode 已超越；prefill 还差 2.5x，是当前唯一的主战场。**

---

## 2. 架构现状

### 执行模型

- decode 走 `forward_token`（等价于 chunk=1）；prefill 走 `forward_chunk`，
  每块最多 `CHUNK = 4 × GEMM_TOKEN_TILE = 128` 个 token。
- 所有 per-token 张量都是 `[tokens][stride]` 连续布局，算子按
  `workgroup_id.y` 取 token（decode kernel 例外，它一个 workgroup 一个 token）。
- 每块只有一次 submit + 一次 483 KB logits 读回（只读最后一个 token）。

### Q8_0 量化布局（性能关键，改前先读）

权重拆两个 binding、全部 16 字节对齐：

```text
qs    : 每行 4·num_pairs 个 vec4 = [pair0 block0 8字][pair0 block1 8字][pair1 block0 8字]...
scale : 每 pair 一个 u32（d0 | d1<<16），行步长 scales_stride（补齐到 4 的倍数）
```

激活：每 32 元素 **12 个 u32** = `[f32 scale][3 填充][8 个打包 int8]`，
qs 落在 16 字节边界上，所以两边都能用 `vec4<u32>` 一次 load 16 字节。

### 算子

| 入口 | 位置 | 说明 |
|---|---|---|
| `linear_q8_dp4a` | `wgpu_shader.rs` | decode（每 workgroup 8 行、1 warp/行，2 lane 摊一个 block） |
| `linear_q8_gemm` | 同上 | prefill（每线程 4 行 × 4 token，BM=64 / BT=32） |
| `linear_q8_gemm_wide` | 同上 | 同上但每线程 8 行（BM=128），行数够多时用 |
| `linear`（通用） | 同上 | F32/F16/Q4_K/Q6_K/IQ2_S/IQ3_S，直接读 GGUF 原始字节 |
| `rms_norm` / `residual_norm` / `rope_norm` / `kv_write` / `attention` / `silu_mul` | `wgpu_ops.rs` | 全部带 token 维 |
| `quantize_activation` | `wgpu_activation.rs` | Q8_0 用 12 word 布局，K/IQ 用 `[d][256]` 布局 |

**RoPE 在 Q/K Norm 之前；Q/K Norm 是 per-head RMSNorm；QKV 顺序 Q→K→V；
Gate/Up 顺序 gate→up；无 `output.weight` 时 LM head 复用 `token_embd`。**

### 设备适配（不要写死某块卡）

- `WgpuCore::new` 按 `adapter.limits()` 逐项申请（单 buffer 上限、单维 dispatch
  上限、shared 大小、immediate 大小），不再是 `Limits::default()` 的 WebGPU 下限。
- **`dot4I8Packed` 用 error scope 探测**：真建不出 pipeline 就换
  `q8_0_scalar_shader()`（结构相同、点积换成标量）并禁用 GEMM。
  `HY_NO_DP4A=1` 可强制该路径；实测回退后 prefill/ decode 分别 68.8 / 47.3 t/s。
- 权重 buffer 大小 = `min(单 buffer 字节上限, 单维 dispatch 上限 × 每 WG 行数)`，
  按 quant 区分（通用 kernel 一行一 WG，Q8_0 八行一 WG）。
- 分块常量集中在 `wgpu/tiles.rs`；`shader_tiles_match_rust` 解析 WGSL 源码锁一致性。
- GEMM 变体选择看「这个 dispatch 还能铺出多少 workgroup」，不看行数绝对值。

---

## 3. 验证门禁（每次改动都要跑）

```bash
cargo build --release --offline --bins          # 注意：cargo test 不重建 bin
cargo test  --offline --lib                     # 不变量测试（shader 校验 / tiles 一致性 / sampler）
cargo test  --offline --lib backend::wgpu::tests::shader_sources_validate -- --nocapture
cargo test  --offline --lib backend::wgpu::tests::shader_tiles_match_rust  -- --nocapture
```

依赖本机模型 / GPU 的对拍（`--ignored`）：

```bash
cargo test --release --offline --lib backend::wgpu::tests::q8_0_activation_matches_cpu  -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::linear_matches_cpu_dequantized_reference -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::q8_gemm_matches_cpu          -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::rope_norm_matches_cpu        -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::attention_matches_cpu        -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_token_matches_cpu    -- --ignored --nocapture
cargo test --release --offline --lib backend::wgpu::tests::forward_chunk_matches_cpu    -- --ignored --nocapture
cargo test --release --offline --test tokenizer_parity -- --ignored --nocapture
cargo test --release --offline --test cpu_generation   -- --ignored --nocapture
```

判定标准（沿用，不要放宽）：

- 单算子：Q8_0 linear ≤ 2e-3；rope ≤ 1.8e-7；attention 通过。
- `forward_token_matches_cpu`：完整 prompt top-5 一致、`max_diff < 0.6`。
- `forward_chunk_matches_cpu`：chunk 路径对 CPU 的偏差 **不得大于** 逐 token 路径
  （两者都允许在个别前缀上让 top-5 漂移，这是 GPU 与 CPU 量化路径的固有差异）。

性能测量：

```bash
HY_PROFILE=1 target/release/hy-mt3-bench.exe -m .../Hy-MT3-1.8B-Q8_0.gguf \
  --backend wgpu --repeat 1 --max-tokens 16 --no-fallback     # 逐算子 timestamp 剖面
cargo test --release --offline --lib backend::wgpu::tests::q8_gemm_microbenchmark -- --ignored --nocapture
target/release/hy-mt3-bench.exe -m ... --backend wgpu --repeat 8 --max-tokens 8   # 长 prompt 才反映真实 amortization
```

---

## 4. 测量约定（踩过的坑，务必遵守）

1. **`cargo test --lib` 不会重建 `target/release/hy-mt3-bench.exe`**。
   测性能前一定先 `cargo build --release --bins`，否则量到的是旧二进制
   （曾因此误报 24937 t/s 的"用量子加速"）。
2. **prefill 必须用长 prompt 比**。成本 = 每 chunk 读一遍全部权重 + B×计算量，
   31 token 时每 token 摊 61 MB 权重，256 token 时只摊 7.4 MB。拿 31 token 的
   数字去比 llama.cpp 的 `pp256` 会得出完全错误的结论。
3. **纯 ALU 微基准（dp4a / FMA 循环）不可信**：驱动会把循环优化掉，
   曾报出 56 TMAC/s（硬件峰值 ≈4.9）。需要 ALU 结论时用真实 kernel 的剖面。
4. `HY_PROFILE=1` 会插入 300+ 个 timestamp write，绝对时间偏大约 10%，
   只看比例即可。
5. 本机 GPU 时钟稳定（1911 MHz SM / 5005 MHz mem / P0 / 138 W），
   但有 5-10% 的运行间波动，结论要取多次中位数。

---

## 5. 已实测否定的方案（不要再重复）

| 方案 | 实测 | 结论 |
|---|---|---|
| 共享内存分块 + 双缓冲 GEMM | `token_embd` 2.25 → 1.18 TMAC/s | 没有减少操作数取用次数，只是搬到 smem，还多 64 次 barrier |
| BT=16 变体（翻倍 workgroup 治 wave tail） | `attn_q` 0.57→0.54、`down` 0.84→0.76 | 每线程只剩 2 token，权重 vec4 复用从 4 降到 2 |
| CHUNK=256（8 个 token tile） | 853 vs 857 t/s | 4 个 tile 已够 |
| 把 tied LM head 复制一份到 GPU | — | 不存在此问题：CPU 走 mmap 查表，GPU 只有一份 |
| `4x8BitPackedSignedAccelerated=false` 假设 | dp4a 实测可用 | GP104 支持 packed int8 dot |

---

## 6. 当前剖面与瓶颈定位（1.8B Q8_0，101 token chunk）

```text
gate_up  33%   down 29%   qkv 11%   o 11%   kv(attention) 9%   其余 7%
```

- linear 占 83%，折算有效带宽只有 16 GB/s（权重已能被 L2 接住），
  **已不是带宽瓶颈，是算力/延迟瓶颈**。
- 各形状 TMAC/s（31 token，microbenchmark）：`token_embd` 2.25、`ffn_gate` 1.05、
  `ffn_down` 0.82、`attn_q` 0.50。llama.cpp 折算约 4.0-5.0。
- `down`/`o`/`qkv` 行数只有 2048-3072 → workgroup 只有 32-96 个，
  跑不满一波（wave tail）。

---

## 7. 下一步（按收益排序）

1. **小行张量做 K 维切分**：`down`/`o`/`qkv` 的 workgroup 数不够，按 K 切成
   2-4 段 + 一次轻量累加归约，是唯一通用解法（试过用更多 token tile 绕过，反效果）。
2. **找 "复用 vs 寄存器" 的第三个点**：现在 `4 行 × 4 token`（16 累加器 ≈ 60 寄存器）
   和 `8 行 × 4 token`（32 累加器 ≈ 100 寄存器）都测过；下一步试
   `8 行 × 8 token`（64 累加器）配 BM=128，看 occupancy 掉多少、复用涨多少。
3. **batch attention（online softmax）**：`kv` 已占 9%，上下文越长越糟；
   现在 score 落全局 `scores`、V 阶段每输出 lane 重算 `exp()`、GQA 4 个 query
   head 重读同一份 K/V。
4. **减少每层 dispatch 数**：现在每层 10-14 次，其中 4 次是激活量化。
   实测把量化并进 producer 只值 +3.5 t/s（86.6 vs 84.0），优先级低。
5. **显存**：把权重打包成 slab、KV 按需扩容、pipeline cache 持久化。

---

## 8. 不可破坏的语义约束

1. GGUF tensor 布局按 `[ne0, ne1, ...]` 解析，weight row 连续。
2. QKV 顺序、Gate/Up 顺序不能交换。
3. RoPE 在 Q/K Norm 之前；Q/K Norm 是 per-head RMSNorm。
4. LM head 默认 tied 到 token embedding。
5. 量化公式、scale/min 打包、IQ grid 索引必须与 llama.cpp b12823 一致。
6. 采样顺序：repetition penalty → top-k → top-p → temperature → sample。
7. 不得为了速度把整模型展开成 F32/F16。
8. 每次优化都要有 CPU / WGPU / llama.cpp 三方对拍。
9. 回退机制（WGPU → CPU）是用户可用性保障，未验证前不要删。
10. `dot4I8Packed` 路径必须有标量回退（见 §2 设备适配）。

---

## 9. 常用命令

```bash
# 构建 / 测试 / 基准
cargo build --release --offline --bins
cargo test  --offline --lib
target/release/hy-mt3-bench.exe -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf \
  --backend wgpu --repeat 8 --max-tokens 8 --no-fallback

# llama.cpp 基线（同长度对比！）
"C:/Users/ADMIN/下载/llama-b12823-bin-win-cuda-12.4-x64/llama-bench.exe" \
  -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf -ngl 99 -p 128 -n 128

# 翻译
target/release/hy-mt3-wgpu.exe -m D:/Hy-MT3/models/Hy-MT3-1.8B-Q8_0.gguf \
  -t "今天天气真好，我们一起去公园散步吧。" --target 英语 --backend wgpu \
  --greedy --max-tokens 32
```

四份待覆盖模型：`Hy-MT3-1.8B-Q8_0`、`Hy-MT3-1.8B-Q4_K_M`、`Hy-MT3-7B-Q4_K_M`、`Hy-MT3-7B-IQ2`
（7B 在 WGPU 下曾出现 device lost，先用 CPU 路径验证正确性，别误判成量化错误）。

---

## 10. 关键提交（本轮优化史）

```text
dcf7f0d perf: amortize weight reads over a bigger chunk and order dispatch for L2   prefill 700 -> 855
44db1ef perf: pick the GEMM tile from the workgroup count it can still fill
9c63c73 perf: 16-byte aligned Q8_0 layout with vec4 kernel loads                    prefill 455 -> 705
02fcfe4 test: add dp4a throughput probe and record baseline findings
a429be2 perf: add a wide prefill GEMM tile plus GEMM benchmarks                     prefill 430 -> 458
6b54b27 perf: tiled Q8_0 prefill GEMM reusing weights across tokens                 prefill 145 -> 430
b294a13 perf: batch prefill chunks across a token dimension                         prefill 63 -> 145
2a7eb97 perf: widen Q8_0 dp4a inner loop to 4 words per lane                        decode 71 -> 84
dce71d5 perf: widen norm/rope workgroups                                            decode 67 -> 71
416ddd2 perf: run Q8_0 decode linear with dot4I8Packed                              decode 18 -> 67
afdc40d docs: add performance and porting handoff
e780467 perf: fuse Hy-MT3 WGPU decode kernels
5713116 feat: add Hy-MT3 CPU and wgpu GGUF inference
```
