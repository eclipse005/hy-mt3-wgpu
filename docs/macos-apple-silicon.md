# macOS / Apple Silicon performance

Measured on an M4 base (10-core GPU, 16 GB) against the same engine on the
P104-100/Vulkan machine the kernels were tuned on. Everything below is a
`hy-mt3-bench` run; the commands are at the bottom.

## Measured matrix

1.8B checkpoints, 128-token prompt, 16 generated tokens, median of warm runs:

| checkpoint | backend | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| `Hy-MT3-1.8B-Q4_K_M` | wgpu (Metal) | 34.7 | 20.7 |
| `Hy-MT3-1.8B-Q4_K_M` | cpu | 8.7 | 6.4 |
| `Hy-MT3-1.8B-Q8_0` | wgpu (Metal) | 27.8 | 22.8 |
| `Hy-MT3-1.8B-Q8_0` | **cpu** | **151.9** | **43.7** |

`Q8_0` on the CPU is the fastest configuration on this Mac today: **5.5x the
GPU's prefill and 1.9x its decode**. The same weights through the CPU and GPU
backends produce the same translation, so this is a scheduling choice, not a
quality one (`Q4_K_M` differs from `Q8_0` by the usual quantization drift).

## What the GPU is actually doing

* Prefill is a real GEMM (one chunk of up to 256 tokens, `step=256`,
  `all_fast=true`), not a per-token loop: the cost is linear in tokens at
  ~29 ms/token because the kernel is **compute-bound at ~125 GFLOP/s**
  (Q4_K) / ~100 GFLOP/s (Q8) — 3-4% of this GPU's measured 3.25 TFLOP/s f32
  peak, against ~1 TFLOP/s the same kernel reaches on the P104.
* Decode reads 1.35 GB (Q4) / 1.91 GB (Q8) of weights per token at ~29-40 GB/s.
  The M4's GPU can sustain ~90 GB/s on a GEMV (measured with the
  cohere-transcribe engine), so there is a ~2-3x headroom there as well.
* Forcing the matrix-vector path for prefill (`HY_NO_GEMM=1`) is **1.46x faster**
  (52 vs 35 tok/s) than the GEMM kernel on Metal, which is the clearest sign
  that the fix is in the kernel, not in the dispatch logic. It is not the
  default because it changes the low bits of the logits and can flip a word
  ("pick up" vs "buy"), which violates the project's output-alignment rule.

## Why the CPU wins for `Q8_0`

The Q8 block layout is 32 values + one `f16` scale, so a scalar dot is a
straight loop over `i8 * q8` blocks with one multiply per block scale; LLVM
vectorizes it well. `Q4_K`'s super-block unpacking is the opposite — ~10 bit
operations per weight — which is why the same CPU drops to 8.7/6.4 tok/s on
`Q4_K_M` (its SIMD kernels are AVX2/VNNI only, so an M-series CPU runs the
scalar path).

## Roadmap (in order of expected gain)

1. **Metal GEMM tile retune** (bit-identical if the K traversal stays in
   super-block order): the kernel is written for `BM=64 x BT=64 x 128 threads`
   with a 66-`vec4` shared stride tuned for NVIDIA banks. Re-deriving the
   swizzle/thread map for Apple's 32-lane SIMD is the single biggest win
   available (target ~1 TFLOP/s, i.e. 8x the current prefill).
2. **NEON for the CPU quantized dots** (`cpu_simd.rs` is AVX2/VNNI only):
   mirror the scalar block arithmetic lane-for-lane, as the cohere engine now
   does, to bring `Q4_K_M` on CPU from 6.4 up toward the Q8 figure.
3. **GEMV row mapping for Metal**: the decode kernel reaches ~40 GB/s where the
   hardware does ~90; a 16-row-per-workgroup map tuned for 32-lane SIMD is the
   likely culprit.

## 7B

`Hy-MT3-7B-Q4_K_M` (5.15 GB) and `Hy-MT3-7B-IQ2` (3.87 GB) are the other two
official checkpoints; run the same bench on them once they are on disk. On a
16 GB Mac the Q4 file leaves ~9 GB for the KV cache and the OS; `IQ2` is the
safer choice for long contexts. The 30B-A3B MoE checkpoint is not supported by
this engine.

## Reproduce

```bash
hy-mt3-bench -m Hy-MT3-1.8B-Q8_0.gguf --backend wgpu --prompt-tokens 128 --max-tokens 16 --ignore-eos --warmup 1 --runs 2
hy-mt3-bench -m Hy-MT3-1.8B-Q8_0.gguf --backend cpu  --prompt-tokens 128 --max-tokens 16 --ignore-eos --warmup 1 --runs 2
HY_DEBUG_PATHS=1 ...   # prints the prefill chunk/step and the dp4a capability flags
```
