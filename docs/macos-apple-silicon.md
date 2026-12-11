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
| `Hy-MT3-7B-IQ2` | wgpu (Metal) | 10.6 | 9.3 |
| `Hy-MT3-7B-IQ2` | cpu | 2.4 | 2.6 |
| `Hy-MT3-7B-Q4_K_M` | wgpu (Metal) | 8.2 | 9.5 |
| `Hy-MT3-7B-Q4_K_M` | cpu | 1.6 | 1.7 |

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
* Decode streams at **~40 GB/s** on this GPU: `Q8_0` moves 1.91 GB/token in
  ~46 ms (41 GB/s) and `7B-IQ2` 3.87 GB in ~107 ms (36 GB/s). `Q4_K_M`'s
  1.35 GB takes the same ~46 ms as `Q8_0`, i.e. 29 GB/s — so that pair was a
  coincidence, not a fixed cost. The same GPU sustains ~90 GB/s in the
  cohere engine, so the GEMV's memory path, not the dispatch count, is the
  gap. (A token records ~290 dispatches at ~42 us each, about 12 ms, which
  fits inside the 46 without explaining it.)
* Shrinking the activation staging tile (`HY_TILE_BLOCKS=16/32`) changes
  nothing, and the subgroup reduction path adds ~2% — both ruled out.
* The shared-memory **stride is not the Metal limiter either**. The Q4_K
  prefill GEMM's 66-vec4 stride was re-derived for Apple's 32-lane SIMD as
  `HY_GEMM_PAD=64/65/66/68/72/80` (pure padding — the values, and therefore
  the translation, are untouched): 35.69–35.96 prefill and 20.64–21.29 decode
  tok/s, all inside the run noise. `HY_NO_SPLITK=1` (36.10/20.66),
  `HY_NO_SUBGROUP=1` (35.89/20.63) and `HY_TILE_BLOCKS=16` (35.65/21.15) are
  likewise neutral; `HY_NO_DP4A=1` collapses to 12.00/8.66, so the dp4a dot is
  doing the work. The prefill's 3–4% of peak is the dequant+dot microkernel
  itself; a bank-geometry retune cannot reach the 1 TFLOP/s target.
* Forcing the matrix-vector path for prefill (`HY_NO_GEMM=1`) is **1.46x faster**
  (52 vs 35 tok/s) than the GEMM kernel on Metal, which is the clearest sign
  that the fix is in the kernel, not in the dispatch logic. It is not the
  default because it changes the low bits of the logits and can flip a word
  ("pick up" vs "buy"), which violates the project's output-alignment rule.

## The NEON Q4_K/Q6_K dots (roadmap #2, landed)

`cpu_simd.rs` had AVX2/VNNI kernels only, so an M-series CPU ran the scalar
`dot_q4_k_scalar` / `dot_q6_k_scalar` loops. `dot_q4_k_n_neon` /
`dot_q6_k_n_neon` (and their `2xn` forms, used by the single-token FFN) now
mirror the scalar association exactly:

* the integer part is a residue-class dot (`position % 8`), produced with
  `vdotq_s32` after a `vqtbl2q_s8` permute (Q4_K) or two `vmull_s8` + a
  half-add (Q6_K, per 16-value sub-block), with the 6-bit scale applied inside
  the integer sum;
* the float part is `sums[lane] += d * aux[lane]` and `sumf -= dmin * sumi`
  in block order, as a separate multiply and add (never an FMA), then the
  lanes added in order.

Random-block unit tests (`neon_q4k_*` / `neon_q6k_*`) assert `to_bits()`
equality against the scalar functions for N = 1 and 4, and three translations
are byte-identical between the NEON path, `HY_NO_SIMD=1`, and the wgpu GEMM.

`Hy-MT3-1.8B-Q4_K_M`, 128-token prompt, 16 generated, warm:

| backend | prefill tok/s | decode tok/s |
|---|---:|---:|
| cpu, scalar (`HY_NO_SIMD=1`) | 8.3 | 5.8 |
| **cpu, NEON** | **42.5** | **10.5** |

The CPU prefill is now faster than wgpu's 35.7 on this Mac. `Q8_0` stays on
the LLVM-vectorized scalar loop (already 151.9/43.7); the NEON dispatch is
Q4_K/Q6_K only.

## Why the CPU wins for `Q8_0`

The Q8 block layout is 32 values + one `f16` scale, so a scalar dot is a
straight loop over `i8 * q8` blocks with one multiply per block scale; LLVM
vectorizes it well. `Q4_K`'s super-block unpacking is the opposite — ~10 bit
operations per weight — which is why the same CPU drops to 8.7/6.4 tok/s on
`Q4_K_M` (its SIMD kernels are AVX2/VNNI only, so an M-series CPU runs the
scalar path).

### The decode dispatch audit (rope fusion)

The single-token layer is ten dispatches: `qkv, rope_q, rope_kv, attn, o,
res_ffn, gate_up, silu, down, res_next`. The activation quantize is already
fused into the residual/silu kernels (`record_prequantized`), so every linear
but layer 0's `qkv` skips its quantize dispatch; layer 0's is one extra
dispatch per token (~0.04 ms).

Fusing `rope_q` and `rope_kv` (24 dispatches/token) into one kernel was built
and validated: the fused kernel writes bit-identical query and KV buffers
against the two originals at the model's dims (16 heads, 4 KV heads, head_dim
128), and the full model translation is byte-identical. It is still **slower**
-- 19.60 against 20.01 decode tok/s, fused winning 1 of 6 interleaved pairs --
because the combined pipeline carries both branches' register/branch footprint
while the two specialised kernels keep their occupancy. Reverted.

### The decode 32-row grouping (neutral)

The Q4_K single-token decode kernel maps 16 rows per workgroup (2 lanes per
row, 8 warps) and reduces each row's 16 partial sums with a fixed stride
8/4/2/1 tree. Grouping two rg16 row groups into one 32-row workgroup keeps
that map and tree exactly — the two passes use the same lanes and partial
slots, and the x staging tile is filled once for both — so the translation
stays byte-identical. It is still slightly slower: 20.04 against 20.31 decode
tok/s (median of six interleaved pairs, 32-row winning 2/6). Halving the
workgroup count halves the number of resident row groups, so the doubled work
per group does not buy any extra latency hiding. Reverted.

### What is order-locked, and what is not

`HY_GEMM_PAD` only changes padding, so it is free to retune (and measured
neutral). The two remaining ideas are not free:

* **Decode row map.** A row's result is 16 partial sums (8 warps x 2 halves)
  tree-reduced in a fixed order. A 32-lane-per-row map changes which terms each
  partial sums, so the last bits move -- the same class of change as
  `HY_NO_GEMM`, which is **1.46x faster** (52.1 vs 35.7 prefill tok/s, 21.8 vs
  20.7 decode) but flips a word on the gate ("pick up" vs "buy"). The plain
  sentence used in `README` happens to match under both, so a small smoke test
  is not a gate.
* **Prefill microkernel.** BM/BT/thread-map changes keep each output's K order
  (those are bit-identical in principle), but every measured variant -- shared
  stride, split-K, subgroup reduction, staging tile -- is neutral, so the 3-4%
  of peak is the dequant+dot inner loop itself, not the geometry. The larger
  map was built too: a 256-thread / BM=128 Q4_K prefill GEMM (eight warps
  one-to-one on eight rg16 loads, separate weight/activation shared strides,
  same per-output K-block and sub-block scale order) measured **35.66-35.68
  prefill / 20.63-20.66 decode** against 35.7/20.5, with a byte-identical
  translation. The extra row parallelism buys nothing. The same 128-row map on
  Q6_K (`down_proj`, the last K-quant shader on the 64-row tile) measured
  34.8-34.9 against 34.7-35.1 for the 64-row form in the same session -- also
  neutral. Vectorising the m-term
  -- four scalar f32 mul+sub per row per token become one vec4 multiply and
  subtract per four tokens, the same per-component operations -- measured
  34.9-35.1 prefill against 35.7 and was reverted (translation identical).

So the fast path already exists (`HY_NO_GEMM=1`); using it is an
output-alignment decision, not a kernel tweak.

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
