//! Portable SIMD kernels for the CPU backend.
//!
//! Runtime feature detection selects the fastest supported path (AVX2 + FMA +
//! F16C, plus VEX AVX-VNNI when available on x86_64, with `HY_NO_SIMD=1`
//! forcing scalar fallback). Every SIMD dot kernel preserves exact integer dot
//! accumulation; the only difference from scalar is floating-point accumulation
//! order across blocks.

use std::cell::RefCell;
use std::sync::OnceLock;

use anyhow::{bail, Result};

use crate::backend::quant::{
    dequantize_block, dot_iq2_s_scalar, dot_iq3_s_scalar, dot_q4_k_scalar, dot_q6_k_scalar,
    dot_q8_0_scalar, quantize_activation as scalar_quantize, quantize_q8_0_block_scalar,
    quantize_q8_k_block_scalar, Q8_0Block, Q8_KBlock, QuantActivation,
};
use crate::gguf::{QuantType, IQ2S_GRID, IQ3S_GRID};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdLevel {
    Scalar,
    Avx2Fma,
    Avx2Vnni,
}

impl SimdLevel {
    #[allow(dead_code)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2Fma => "avx2+fma+f16c",
            Self::Avx2Vnni => "avx2+fma+f16c+avxvnni",
        }
    }
}

static LEVEL: OnceLock<SimdLevel> = OnceLock::new();

#[inline]
pub(crate) fn simd_level() -> SimdLevel {
    *LEVEL.get_or_init(|| {
        if std::env::var_os("HY_NO_SIMD").is_some() {
            return SimdLevel::Scalar;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
            {
                if is_x86_feature_detected!("avxvnni") && std::env::var_os("HY_NO_VNNI").is_none() {
                    return SimdLevel::Avx2Vnni;
                }
                return SimdLevel::Avx2Fma;
            }
        }
        SimdLevel::Scalar
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn cvt_f16_f32(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn roundtrip_f16_f32(val: f32) -> f32 {
    let h = _mm_cvtps_ph(_mm_set_ss(val), _MM_FROUND_TO_NEAREST_INT);
    _mm_cvtss_f32(_mm_cvtph_ps(h))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(s128, 0b01_00_11_10);
    let sums = _mm_add_epi32(s128, shuf);
    let shuf2 = _mm_shuffle_epi32(sums, 0b00_00_00_01);
    _mm_cvtsi128_si32(_mm_add_epi32(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_epi32(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
    let h01 = _mm256_hadd_epi32(v0, v1);
    let h23 = _mm256_hadd_epi32(v2, v3);
    let h0123 = _mm256_hadd_epi32(h01, h23);
    _mm_add_epi32(
        _mm256_castsi256_si128(h0123),
        _mm256_extracti128_si256(h0123, 1),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let m = _mm_max_ps(lo, hi);
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0b01_01_01_01));
    _mm_cvtss_f32(m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sign_vec_u32(
    signs_u32: u32,
    shuf_mask: __m256i,
    bit_mask: __m256i,
    ones8: __m256i,
) -> __m256i {
    let bcast = _mm256_set1_epi32(signs_u32 as i32);
    let shuf = _mm256_shuffle_epi8(bcast, shuf_mask);
    let eq = _mm256_cmpeq_epi8(_mm256_and_si256(shuf, bit_mask), bit_mask);
    _mm256_or_si256(eq, ones8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sign_shuf_mask() -> __m256i {
    _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sign_bit_mask() -> __m256i {
    _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64)
}

// ---------------------------------------------------------------------------
// F32 vector helpers (used by attention, RMSNorm, residual add, RoPE)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) fn dot_f32_bytes_scalar(a: &[u8], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, value) in a.chunks_exact(4).zip(b) {
        sum += f32::from_le_bytes(chunk.try_into().unwrap()) * *value;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(a: &[u8], b: &[f32]) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let n = b.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm256_loadu_ps(ap.add(i * 4).cast::<f32>());
        let w1 = _mm256_loadu_ps(ap.add((i + 8) * 4).cast::<f32>());
        let v0 = _mm256_loadu_ps(bp.add(i));
        let v1 = _mm256_loadu_ps(bp.add(i + 8));
        acc0 = _mm256_fmadd_ps(w0, v0, acc0);
        acc1 = _mm256_fmadd_ps(w1, v1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let w0 = _mm256_loadu_ps(ap.add(i * 4).cast::<f32>());
        let v0 = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(w0, v0, acc0);
        i += 8;
    }
    let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += f32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap()) * b[i];
        i += 1;
    }
    sum
}

#[cfg(test)]
pub(crate) fn dot_f32_bytes(a: &[u8], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return dot_f32_bytes_avx2(a, b);
        }
    }
    dot_f32_bytes_scalar(a, b)
}

#[inline]
pub(crate) fn dot_f32_slices_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        sum += *x * *y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_slices_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[inline]
pub(crate) fn dot_f32_slices(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return dot_f32_slices_avx2(a, b);
        }
    }
    dot_f32_slices_scalar(a, b)
}

#[inline]
pub(crate) fn axpy_f32_scalar(out: &mut [f32], w: f32, v: &[f32]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o += w * *x;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(out: &mut [f32], w: f32, v: &[f32]) {
    let n = out.len().min(v.len());
    let op = out.as_mut_ptr();
    let vp = v.as_ptr();
    let wide = _mm256_set1_ps(w);
    let mut i = 0;
    while i + 16 <= n {
        let o0 = _mm256_loadu_ps(op.add(i));
        let o1 = _mm256_loadu_ps(op.add(i + 8));
        let x0 = _mm256_loadu_ps(vp.add(i));
        let x1 = _mm256_loadu_ps(vp.add(i + 8));
        _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wide, x0, o0));
        _mm256_storeu_ps(op.add(i + 8), _mm256_fmadd_ps(wide, x1, o1));
        i += 16;
    }
    while i + 8 <= n {
        let o0 = _mm256_loadu_ps(op.add(i));
        let x0 = _mm256_loadu_ps(vp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wide, x0, o0));
        i += 8;
    }
    while i < n {
        *op.add(i) += w * *vp.add(i);
        i += 1;
    }
}

#[inline]
pub(crate) fn axpy_f32(out: &mut [f32], w: f32, v: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            axpy_f32_avx2(out, w, v);
            return;
        }
    }
    axpy_f32_scalar(out, w, v);
}

#[inline]
pub(crate) fn add_assign_f32_scalar(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_assign_f32_avx2(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let d1 = _mm256_loadu_ps(dp.add(i + 8));
        let s0 = _mm256_loadu_ps(sp.add(i));
        let s1 = _mm256_loadu_ps(sp.add(i + 8));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, s0));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_add_ps(d1, s1));
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let s0 = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, s0));
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[inline]
pub(crate) fn add_assign_f32(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            add_assign_f32_avx2(dst, src);
            return;
        }
    }
    add_assign_f32_scalar(dst, src);
}

/// Fast `< 1 ULP` AVX2+FMA `gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_in_place_avx2(gate: &mut [f32], up: &[f32]) {
    let n = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_ptr = up.as_ptr();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let min_x = _mm256_set1_ps(-87.336544f32);
    let max_x = _mm256_set1_ps(87.68f32);
    let log2e = _mm256_set1_ps(1.44269504088896341f32);
    let ln2_hi = _mm256_set1_ps(0.693359375f32);
    let ln2_lo = _mm256_set1_ps(-2.12194440e-4f32);
    let c5 = _mm256_set1_ps(1.9875691500e-4f32);
    let c4 = _mm256_set1_ps(1.3981999507e-3f32);
    let c3 = _mm256_set1_ps(8.3334519073e-3f32);
    let c2 = _mm256_set1_ps(4.1665795894e-2f32);
    let c1 = _mm256_set1_ps(1.6666665459e-1f32);
    let c0 = _mm256_set1_ps(5.0000001201e-1f32);
    let bias127 = _mm256_set1_epi32(127);

    let mut i = 0;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gp.add(i));
        let u = _mm256_loadu_ps(up_ptr.add(i));
        let ng = _mm256_sub_ps(zero, g);
        let x = _mm256_min_ps(_mm256_max_ps(ng, min_x), max_x);
        let kf = _mm256_round_ps(
            _mm256_mul_ps(x, log2e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, x));
        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, c0);
        let poly = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
        let ki = _mm256_cvtps_epi32(kf);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, bias127), 23));
        let ex = _mm256_mul_ps(poly, pow2);
        let valid = _mm256_cmp_ps(ng, max_x, _CMP_LE_OQ);
        let silu = _mm256_and_ps(_mm256_div_ps(g, _mm256_add_ps(one, ex)), valid);
        _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(silu, u));
        i += 8;
    }
    while i < n {
        let gv = *gp.add(i);
        *gp.add(i) = (gv / (1.0 + (-gv).exp())) * *up_ptr.add(i);
        i += 1;
    }
}

#[inline]
pub(crate) fn silu_mul_in_place(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            silu_mul_in_place_avx2(gate, up);
            return;
        }
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        *g = (gv / (1.0 + (-gv).exp())) * u;
    }
}

/// Transposes `n` rows (multiple of 4, `n <= 256`) x 4 contiguous columns from
/// row-major `src_rm[r0..r0+n][t0..t0+4]` into `dst[0..4][0..n]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x_f32_sse(
    src_rm: &[f32],
    r0: usize,
    t_count: usize,
    t0: usize,
    n: usize,
    dst: &mut [[f32; 256]; 4],
) {
    debug_assert!(n <= 256 && n.is_multiple_of(4));
    let sp = src_rm.as_ptr().add(r0 * t_count + t0);
    let d0 = dst[0].as_mut_ptr();
    let d1 = dst[1].as_mut_ptr();
    let d2 = dst[2].as_mut_ptr();
    let d3 = dst[3].as_mut_ptr();
    let mut j = 0;
    while j < n {
        let p = sp.add(j * t_count);
        let r0v = _mm_loadu_ps(p);
        let r1v = _mm_loadu_ps(p.add(t_count));
        let r2v = _mm_loadu_ps(p.add(2 * t_count));
        let r3v = _mm_loadu_ps(p.add(3 * t_count));
        let t01l = _mm_unpacklo_ps(r0v, r1v);
        let t01h = _mm_unpackhi_ps(r0v, r1v);
        let t23l = _mm_unpacklo_ps(r2v, r3v);
        let t23h = _mm_unpackhi_ps(r2v, r3v);
        _mm_storeu_ps(d0.add(j), _mm_movelh_ps(t01l, t23l));
        _mm_storeu_ps(d1.add(j), _mm_movehl_ps(t23l, t01l));
        _mm_storeu_ps(d2.add(j), _mm_movelh_ps(t01h, t23h));
        _mm_storeu_ps(d3.add(j), _mm_movehl_ps(t23h, t01h));
        j += 4;
    }
}

#[inline]
pub(crate) fn transpose_4x_f32_to_blocks(
    src_rm: &[f32],
    r0: usize,
    t_count: usize,
    t0: usize,
    n: usize,
    dst: &mut [[f32; 256]; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar && n.is_multiple_of(4) {
            transpose_4x_f32_sse(src_rm, r0, t_count, t0, n, dst);
            return;
        }
    }
    for j in 0..n {
        let base = (r0 + j) * t_count + t0;
        dst[0][j] = src_rm[base];
        dst[1][j] = src_rm[base + 1];
        dst[2][j] = src_rm[base + 2];
        dst[3][j] = src_rm[base + 3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_avx2(input: &[f32], weight: &[f32], eps: f32, output: &mut [f32]) {
    let n = input.len().min(weight.len()).min(output.len());
    let sum = dot_f32_slices_avx2(&input[..n], &input[..n]);
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    let ip = input.as_ptr();
    let wp = weight.as_ptr();
    let op = output.as_mut_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let x0 = _mm256_loadu_ps(ip.add(i));
        let x1 = _mm256_loadu_ps(ip.add(i + 8));
        let w0 = _mm256_loadu_ps(wp.add(i));
        let w1 = _mm256_loadu_ps(wp.add(i + 8));
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_mul_ps(x0, vinv), w0));
        _mm256_storeu_ps(op.add(i + 8), _mm256_mul_ps(_mm256_mul_ps(x1, vinv), w1));
        i += 16;
    }
    while i + 8 <= n {
        let x0 = _mm256_loadu_ps(ip.add(i));
        let w0 = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_mul_ps(x0, vinv), w0));
        i += 8;
    }
    while i < n {
        *op.add(i) = *ip.add(i) * inv * *wp.add(i);
        i += 1;
    }
}

pub(crate) fn rms_norm_f32(input: &[f32], weight: &[f32], eps: f32, output: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            rms_norm_avx2(input, weight, eps, output);
            return;
        }
    }
    let sum: f32 = input.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum / input.len() as f32 + eps).sqrt();
    for ((out, value), w) in output.iter_mut().zip(input).zip(weight) {
        *out = *value * inv * *w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_in_place_avx2(input: &mut [f32], weight: &[f32], eps: f32) {
    let n = input.len().min(weight.len());
    let sum = dot_f32_slices_avx2(&input[..n], &input[..n]);
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    let ip = input.as_mut_ptr();
    let wp = weight.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let x0 = _mm256_loadu_ps(ip.add(i));
        let x1 = _mm256_loadu_ps(ip.add(i + 8));
        let w0 = _mm256_loadu_ps(wp.add(i));
        let w1 = _mm256_loadu_ps(wp.add(i + 8));
        _mm256_storeu_ps(ip.add(i), _mm256_mul_ps(x0, _mm256_mul_ps(vinv, w0)));
        _mm256_storeu_ps(ip.add(i + 8), _mm256_mul_ps(x1, _mm256_mul_ps(vinv, w1)));
        i += 16;
    }
    while i + 8 <= n {
        let x0 = _mm256_loadu_ps(ip.add(i));
        let w0 = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(ip.add(i), _mm256_mul_ps(x0, _mm256_mul_ps(vinv, w0)));
        i += 8;
    }
    while i < n {
        *ip.add(i) *= inv * *wp.add(i);
        i += 1;
    }
}

pub(crate) fn rms_norm_in_place_f32(input: &mut [f32], weight: &[f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            rms_norm_in_place_avx2(input, weight, eps);
            return;
        }
    }
    let sum: f32 = input.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum / input.len() as f32 + eps).sqrt();
    for (value, w) in input.iter_mut().zip(weight) {
        *value *= inv * *w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rope_head_lut_avx2(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let lp = head.as_mut_ptr();
    let rp = lp.add(half);
    let cp = cos.as_ptr();
    let sp = sin.as_ptr();
    let mut i = 0;
    while i + 8 <= half {
        let l = _mm256_loadu_ps(lp.add(i));
        let r = _mm256_loadu_ps(rp.add(i));
        let c = _mm256_loadu_ps(cp.add(i));
        let s = _mm256_loadu_ps(sp.add(i));
        let nl = _mm256_fnmadd_ps(r, s, _mm256_mul_ps(l, c));
        let nr = _mm256_fmadd_ps(l, s, _mm256_mul_ps(r, c));
        _mm256_storeu_ps(lp.add(i), nl);
        _mm256_storeu_ps(rp.add(i), nr);
        i += 8;
    }
    while i < half {
        let l = *lp.add(i);
        let r = *rp.add(i);
        let c = *cp.add(i);
        let s = *sp.add(i);
        *lp.add(i) = l * c - r * s;
        *rp.add(i) = r * c + l * s;
        i += 1;
    }
}

pub(crate) fn rope_apply_lut(
    input: &mut [f32],
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            for head in 0..heads {
                let base = head * head_dim;
                rope_head_lut_avx2(&mut input[base..base + head_dim], cos, sin);
            }
            return;
        }
    }
    for head in 0..heads {
        let base = head * head_dim;
        for i in 0..half {
            let l = input[base + i];
            let r = input[base + i + half];
            let c = cos[i];
            let s = sin[i];
            input[base + i] = l * c - r * s;
            input[base + i + half] = r * c + l * s;
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD activation quantization (Q8_0 & Q8_K)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn quantize_q8_0_block_avx2_into(p: *const f32, dst: &mut Q8_0Block) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let half_round = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
    let lo_clamp = _mm256_set1_epi32(-127);
    let hi_clamp = _mm256_set1_epi32(127);

    let v0 = _mm256_loadu_ps(p);
    let v1 = _mm256_loadu_ps(p.add(8));
    let v2 = _mm256_loadu_ps(p.add(16));
    let v3 = _mm256_loadu_ps(p.add(24));
    let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
    let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
    let amax = hmax_ps(_mm256_max_ps(m01, m23));
    let d = amax / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let vid = _mm256_set1_ps(id);

    let quant8 = |v: __m256| -> __m256i {
        let s = _mm256_mul_ps(v, vid);
        let adj = _mm256_or_ps(_mm256_and_ps(s, sign_mask), half_round);
        let q = _mm256_cvttps_epi32(_mm256_add_ps(s, adj));
        _mm256_min_epi32(_mm256_max_epi32(q, lo_clamp), hi_clamp)
    };
    let q0 = quant8(v0);
    let q1 = quant8(v1);
    let q2 = quant8(v2);
    let q3 = quant8(v3);

    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0b11_01_10_00);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0b11_01_10_00);
    let b01 = _mm_packs_epi16(
        _mm256_castsi256_si128(p01),
        _mm256_extracti128_si256(p01, 1),
    );
    let b23 = _mm_packs_epi16(
        _mm256_castsi256_si128(p23),
        _mm256_extracti128_si256(p23, 1),
    );
    _mm_storeu_si128(dst.qs.as_mut_ptr() as *mut __m128i, b01);
    _mm_storeu_si128(dst.qs.as_mut_ptr().add(16) as *mut __m128i, b23);
    dst.d = roundtrip_f16_f32(d);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_q8_0_avx2(input: &[f32]) -> Vec<Q8_0Block> {
    let n_blocks = input.len() / 32;
    let mut blocks = vec![Q8_0Block::ZERO; n_blocks];
    let ptr = input.as_ptr();
    for b in 0..n_blocks {
        quantize_q8_0_block_avx2_into(ptr.add(b * 32), blocks.get_unchecked_mut(b));
    }
    blocks
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn quantize_q8_k_block_avx2_into(base: *const f32, dst: &mut Q8_KBlock) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let lo_clamp = _mm256_set1_epi32(-127);
    let hi_clamp = _mm256_set1_epi32(127);

    let mut m0 = _mm256_setzero_ps();
    let mut m1 = _mm256_setzero_ps();
    let mut m2 = _mm256_setzero_ps();
    let mut m3 = _mm256_setzero_ps();
    let mut i = 0;
    while i < 256 {
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(base.add(i)), abs_mask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(base.add(i + 8)), abs_mask));
        m2 = _mm256_max_ps(m2, _mm256_and_ps(_mm256_loadu_ps(base.add(i + 16)), abs_mask));
        m3 = _mm256_max_ps(m3, _mm256_and_ps(_mm256_loadu_ps(base.add(i + 24)), abs_mask));
        i += 32;
    }
    let amax = hmax_ps(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
    if amax == 0.0 {
        *dst = Q8_KBlock::ZERO;
        return;
    }
    let vamax = _mm256_set1_ps(amax);
    let mut signed_max = amax;
    let mut idx = 0;
    while idx < 256 {
        let v = _mm256_loadu_ps(base.add(idx));
        let cmp = _mm256_cmp_ps(_mm256_and_ps(v, abs_mask), vamax, _CMP_EQ_OQ);
        let mask = _mm256_movemask_ps(cmp);
        if mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            signed_max = *base.add(idx + lane);
            break;
        }
        idx += 8;
    }

    let iscale = -127.0 / signed_max;
    let viscale = _mm256_set1_ps(iscale);
    let qptr = dst.qs.as_mut_ptr();
    for sub in 0..16 {
        let p = base.add(sub * 16);
        let q0 = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), viscale)),
                lo_clamp,
            ),
            hi_clamp,
        );
        let q1 = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), viscale)),
                lo_clamp,
            ),
            hi_clamp,
        );
        *dst.bsums.get_unchecked_mut(sub) = hsum_epi32(_mm256_add_epi32(q0, q1));
        let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0b11_01_10_00);
        let p8 = _mm_packs_epi16(
            _mm256_castsi256_si128(p16),
            _mm256_extracti128_si256(p16, 1),
        );
        _mm_storeu_si128(qptr.add(sub * 16) as *mut __m128i, p8);
    }
    dst.d = 1.0 / iscale;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_q8_k_avx2(input: &[f32]) -> Vec<Q8_KBlock> {
    let n_blocks = input.len() / 256;
    let mut blocks = vec![Q8_KBlock::ZERO; n_blocks];
    let ptr = input.as_ptr();
    for b in 0..n_blocks {
        quantize_q8_k_block_avx2_into(ptr.add(b * 256), blocks.get_unchecked_mut(b));
    }
    blocks
}

#[inline]
pub(crate) fn quantize_q8_0_block_into(src: &[f32; 32], dst: &mut Q8_0Block) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            quantize_q8_0_block_avx2_into(src.as_ptr(), dst);
            return;
        }
    }
    *dst = quantize_q8_0_block_scalar(src);
}

#[inline]
pub(crate) fn quantize_q8_k_block_into(src: &[f32; 256], dst: &mut Q8_KBlock) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            quantize_q8_k_block_avx2_into(src.as_ptr(), dst);
            return;
        }
    }
    *dst = quantize_q8_k_block_scalar(src);
}

pub(crate) fn quantize_activation(input: &[f32], weight: QuantType) -> Result<QuantActivation> {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            match weight {
                QuantType::F32 | QuantType::F16 => return Ok(QuantActivation::F32),
                QuantType::Q8_0 => {
                    if !input.len().is_multiple_of(32) {
                        bail!("Q8_0 activation length must be divisible by 32");
                    }
                    return Ok(QuantActivation::Q8_0(quantize_q8_0_avx2(input)));
                }
                QuantType::Q4_K | QuantType::Q6_K | QuantType::IQ2_S | QuantType::IQ3_S => {
                    if !input.len().is_multiple_of(256) {
                        bail!("Q8_K activation length must be divisible by 256");
                    }
                    return Ok(QuantActivation::Q8_K(quantize_q8_k_avx2(input)));
                }
                _ => {}
            }
        }
    }
    scalar_quantize(input, weight)
}

// ---------------------------------------------------------------------------
// dot_row (F32 / F16 weights with F32 activations)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2(bytes: &[u8], x: &[f32]) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let n = x.len();
    let bp = bytes.as_ptr();
    let xp = x.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let b0 = _mm_loadu_si128(bp.add(i * 2) as *const __m128i);
        let b1 = _mm_loadu_si128(bp.add((i + 8) * 2) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(b0), _mm256_loadu_ps(xp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(b1), _mm256_loadu_ps(xp.add(i + 8)), acc1);
        i += 16;
    }
    while i + 8 <= n {
        let b0 = _mm_loadu_si128(bp.add(i * 2) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(b0), _mm256_loadu_ps(xp.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += cvt_f16_f32(u16::from_le_bytes([*bp.add(i * 2), *bp.add(i * 2 + 1)])) * *xp.add(i);
        i += 1;
    }
    sum
}

pub(crate) fn dot_row(quant: QuantType, bytes: &[u8], x: &[f32]) -> Result<f32> {
    if !x.len().is_multiple_of(quant.block_len())
        || bytes.len() != x.len() / quant.block_len() * quant.block_bytes()
    {
        bail!(
            "invalid {quant} dot size: {} bytes for {} values",
            bytes.len(),
            x.len()
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            match quant {
                QuantType::F32 => return Ok(dot_f32_bytes_avx2(bytes, x)),
                QuantType::F16 => return Ok(dot_f16_avx2(bytes, x)),
                _ => {}
            }
        }
    }
    let mut block = [0.0f32; 256];
    let mut sum = 0.0f32;
    for (index, values) in x.chunks_exact(quant.block_len()).enumerate() {
        let start = index * quant.block_bytes();
        dequantize_block(
            quant,
            &bytes[start..start + quant.block_bytes()],
            &mut block[..quant.block_len()],
        )?;
        for j in 0..quant.block_len() {
            sum += block[j] * values[j];
        }
    }
    Ok(sum)
}

// ---------------------------------------------------------------------------
// Q8_0 (1x1, 2x1, 1x4, 2x4 — AVX2+FMA+F16C and VEX AVX-VNNI)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_n_avx2<const N: usize>(bytes: &[u8], blocks: [&[Q8_0Block]; N]) -> [f32; N] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 34);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [0.0f32; N];
    let wp = bytes.as_ptr();
    let bptrs: [*const Q8_0Block; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wblock = wp.add(index * 34);
        let dw = cvt_f16_f32(u16::from_le_bytes([*wblock, *wblock.add(1)]));
        let w = _mm256_loadu_si256(wblock.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(w, w);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let x = _mm256_load_si256(blk.qs.as_ptr() as *const __m256i);
            let sy = _mm256_sign_epi8(x, w);
            let p = _mm256_maddubs_epi16(ax, sy);
            let f = _mm256_madd_epi16(p, ones16);
            acc[t] = (hsum_epi32(f) as f32).mul_add(dw * blk.d, acc[t]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot_q8_0_n_vnni<const N: usize>(bytes: &[u8], blocks: [&[Q8_0Block]; N]) -> [f32; N] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 34);
    let zero = _mm256_setzero_si256();
    let mut acc = [0.0f32; N];
    let wp = bytes.as_ptr();
    let bptrs: [*const Q8_0Block; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wblock = wp.add(index * 34);
        let dw = cvt_f16_f32(u16::from_le_bytes([*wblock, *wblock.add(1)]));
        let w = _mm256_loadu_si256(wblock.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(w, w);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let x = _mm256_load_si256(blk.qs.as_ptr() as *const __m256i);
            let sy = _mm256_sign_epi8(x, w);
            let f = _mm256_dpbusd_avx_epi32(zero, ax, sy);
            acc[t] = (hsum_epi32(f) as f32).mul_add(dw * blk.d, acc[t]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_2xn_avx2<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_0Block]; N],
) -> [[f32; N]; 2] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(row0.len(), n_blocks * 34);
    debug_assert_eq!(row1.len(), n_blocks * 34);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = [0.0f32; N];
    let mut acc1 = [0.0f32; N];
    let wp0 = row0.as_ptr();
    let wp1 = row1.as_ptr();
    let bptrs: [*const Q8_0Block; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb0 = wp0.add(index * 34);
        let wb1 = wp1.add(index * 34);
        let dw0 = cvt_f16_f32(u16::from_le_bytes([*wb0, *wb0.add(1)]));
        let dw1 = cvt_f16_f32(u16::from_le_bytes([*wb1, *wb1.add(1)]));
        let w0 = _mm256_loadu_si256(wb0.add(2) as *const __m256i);
        let w1 = _mm256_loadu_si256(wb1.add(2) as *const __m256i);
        let ax0 = _mm256_sign_epi8(w0, w0);
        let ax1 = _mm256_sign_epi8(w1, w1);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let x = _mm256_load_si256(blk.qs.as_ptr() as *const __m256i);
            let bd = blk.d;
            let f0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(x, w0)), ones16);
            let f1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(x, w1)), ones16);
            acc0[t] = (hsum_epi32(f0) as f32).mul_add(dw0 * bd, acc0[t]);
            acc1[t] = (hsum_epi32(f1) as f32).mul_add(dw1 * bd, acc1[t]);
        }
    }
    [acc0, acc1]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot_q8_0_2xn_vnni<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_0Block]; N],
) -> [[f32; N]; 2] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(row0.len(), n_blocks * 34);
    debug_assert_eq!(row1.len(), n_blocks * 34);
    let zero = _mm256_setzero_si256();
    let mut acc0 = [0.0f32; N];
    let mut acc1 = [0.0f32; N];
    let wp0 = row0.as_ptr();
    let wp1 = row1.as_ptr();
    let bptrs: [*const Q8_0Block; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb0 = wp0.add(index * 34);
        let wb1 = wp1.add(index * 34);
        let dw0 = cvt_f16_f32(u16::from_le_bytes([*wb0, *wb0.add(1)]));
        let dw1 = cvt_f16_f32(u16::from_le_bytes([*wb1, *wb1.add(1)]));
        let w0 = _mm256_loadu_si256(wb0.add(2) as *const __m256i);
        let w1 = _mm256_loadu_si256(wb1.add(2) as *const __m256i);
        let ax0 = _mm256_sign_epi8(w0, w0);
        let ax1 = _mm256_sign_epi8(w1, w1);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let x = _mm256_load_si256(blk.qs.as_ptr() as *const __m256i);
            let bd = blk.d;
            let f0 = _mm256_dpbusd_avx_epi32(zero, ax0, _mm256_sign_epi8(x, w0));
            let f1 = _mm256_dpbusd_avx_epi32(zero, ax1, _mm256_sign_epi8(x, w1));
            acc0[t] = (hsum_epi32(f0) as f32).mul_add(dw0 * bd, acc0[t]);
            acc1[t] = (hsum_epi32(f1) as f32).mul_add(dw1 * bd, acc1[t]);
        }
    }
    [acc0, acc1]
}

fn dot_q8_0_n<const N: usize>(
    quant: QuantType,
    bytes: &[u8],
    blocks: [&[Q8_0Block]; N],
) -> Result<[f32; N]> {
    if quant != QuantType::Q8_0 || bytes.len() != blocks[0].len() * 34 {
        bail!("invalid Q8_0 activated dot");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match simd_level() {
            SimdLevel::Avx2Vnni => return Ok(dot_q8_0_n_vnni::<N>(bytes, blocks)),
            SimdLevel::Avx2Fma => return Ok(dot_q8_0_n_avx2::<N>(bytes, blocks)),
            SimdLevel::Scalar => {}
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        out[t] = dot_q8_0_scalar(quant, bytes, blocks[t])?;
    }
    Ok(out)
}

fn dot_q8_0_2xn<const N: usize>(
    quant: QuantType,
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_0Block]; N],
) -> Result<[[f32; N]; 2]> {
    if quant != QuantType::Q8_0
        || row0.len() != blocks[0].len() * 34
        || row1.len() != blocks[0].len() * 34
    {
        bail!("invalid Q8_0 activated dot");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match simd_level() {
            SimdLevel::Avx2Vnni => return Ok(dot_q8_0_2xn_vnni::<N>(row0, row1, blocks)),
            SimdLevel::Avx2Fma => return Ok(dot_q8_0_2xn_avx2::<N>(row0, row1, blocks)),
            SimdLevel::Scalar => {}
        }
    }
    let mut out = [[0.0f32; N]; 2];
    for t in 0..N {
        out[0][t] = dot_q8_0_scalar(quant, row0, blocks[t])?;
        out[1][t] = dot_q8_0_scalar(quant, row1, blocks[t])?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Q4_K (1x1, 2x1, 1x4, 2x4 — zero-spill AVX2+FMA+F16C, SIMD bsums)
// ---------------------------------------------------------------------------

#[inline]
unsafe fn unpack_q4_k_scales(s: *const u8) -> ([i16; 8], [i32; 8]) {
    let s0 = *s;
    let s1 = *s.add(1);
    let s2 = *s.add(2);
    let s3 = *s.add(3);
    let s4 = *s.add(4);
    let s5 = *s.add(5);
    let s6 = *s.add(6);
    let s7 = *s.add(7);
    let s8 = *s.add(8);
    let s9 = *s.add(9);
    let s10 = *s.add(10);
    let s11 = *s.add(11);
    let sc = [
        (s0 & 63) as i16,
        (s1 & 63) as i16,
        (s2 & 63) as i16,
        (s3 & 63) as i16,
        ((s8 & 0x0f) | ((s0 >> 6) << 4)) as i16,
        ((s9 & 0x0f) | ((s1 >> 6) << 4)) as i16,
        ((s10 & 0x0f) | ((s2 >> 6) << 4)) as i16,
        ((s11 & 0x0f) | ((s3 >> 6) << 4)) as i16,
    ];
    let mn = [
        (s4 & 63) as i32,
        (s5 & 63) as i32,
        (s6 & 63) as i32,
        (s7 & 63) as i32,
        ((s8 >> 4) | ((s4 >> 6) << 4)) as i32,
        ((s9 >> 4) | ((s5 >> 6) << 4)) as i32,
        ((s10 >> 4) | ((s6 >> 6) << 4)) as i32,
        ((s11 >> 4) | ((s7 >> 6) << 4)) as i32,
    ];
    (sc, mn)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_k_n_simd<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> [f32; N] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 144);
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut acc = [0.0f32; N];
    let wp = bytes.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb = wp.add(index * 144);
        let dw = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)]));
        let dmin_w = cvt_f16_f32(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
        let (sc, mn) = unpack_q4_k_scales(wb.add(4));
        let quants = wb.add(16);

        let mut aux = [_mm256_setzero_si256(); N];
        for pair in 0..4 {
            let raw = _mm256_loadu_si256(quants.add(pair * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
            let sc_lo = _mm256_set1_epi16(sc[pair * 2]);
            let sc_hi = _mm256_set1_epi16(sc[pair * 2 + 1]);
            let qs_off = pair * 64;
            for t in 0..N {
                let qp = (*bptrs[t].add(index)).qs.as_ptr().add(qs_off);
                let m_lo = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(lo, _mm256_load_si256(qp as *const __m256i)),
                    sc_lo,
                );
                let m_hi = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(hi, _mm256_load_si256(qp.add(32) as *const __m256i)),
                    sc_hi,
                );
                aux[t] = _mm256_add_epi32(aux[t], _mm256_add_epi32(m_lo, m_hi));
            }
        }

        let mn16 = pack_bsc16([
            mn[0] as i16, mn[0] as i16, mn[1] as i16, mn[1] as i16,
            mn[2] as i16, mn[2] as i16, mn[3] as i16, mn[3] as i16,
            mn[4] as i16, mn[4] as i16, mn[5] as i16, mn[5] as i16,
            mn[6] as i16, mn[6] as i16, mn[7] as i16, mn[7] as i16,
        ]);
        let mn_v = _mm256_loadu_si256(mn16.as_ptr() as *const __m256i);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let b0 = _mm256_load_si256(blk.bsums.as_ptr() as *const __m256i);
            let b1 = _mm256_load_si256(blk.bsums.as_ptr().add(8) as *const __m256i);
            let m32 = _mm256_madd_epi16(_mm256_packs_epi32(b0, b1), mn_v);
            let bd = blk.d;
            acc[t] = (hsum_epi32(aux[t]) as f32).mul_add(dw * bd, acc[t]);
            acc[t] = (-(hsum_epi32(m32) as f32)).mul_add(dmin_w * bd, acc[t]);
        }
    }
    acc
}

/// Zero-spill dual-row Q4_K kernel (`2 rows × N tokens`, N = 1 or 4).
/// Each activation vector is loaded once into a YMM register and multiplied
/// against both weight rows, halving L1D load pressure.
/// NEON Q4_K dot that mirrors `dot_q4_k_scalar`'s association exactly.
///
/// The scalar accumulates each block's 256 products into **eight residue
/// classes** (`position % 8`, with the 6-bit sub-block scale applied inside the
/// integer sum), then does `sums[lane] += d * aux[lane]` and
/// `sumf -= dmin * sumi` in block order and finally adds the eight lanes in
/// order. Integer sums are exact, so the residue classes can be produced with
/// `vdotq_s32` (the products are permuted into residue-major order with
/// `vqtbl2q_s8`) without changing a bit; the floating-point steps below are
/// deliberately a separate multiply and add (never an FMA) so they round
/// exactly like the scalar's `+= d * x`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_k_n_neon<const N: usize>(
    bytes: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [f32; N] {
    use std::arch::aarch64::*;
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 144);
    // Output byte j of a permuted group is value (j / 4) + (j % 4) * 8 of the
    // group, i.e. residue (j / 4) with its four positions in order.
    let index: [u8; 32] = std::array::from_fn(|j| ((j / 4) + (j % 4) * 8) as u8);
    let idx_lo = vld1q_u8(index.as_ptr());
    let idx_hi = vld1q_u8(index.as_ptr().add(16));
    let mask0f = vdupq_n_u8(0x0f);
    let mut sums = [[0.0f32; 8]; N];
    let mut sumf = [0.0f32; N];
    let wp = bytes.as_ptr();
    for index in 0..n_blocks {
        let wb = wp.add(index * 144);
        let dw = half::f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let dminw = half::f16::from_bits(u16::from_le_bytes([*wb.add(2), *wb.add(3)])).to_f32();
        // Same 6-bit fields as `scale_min_q4`, unpacked once for all eight
        // groups and all N tokens instead of 24 calls per block.
        let (sc8, mn8) = unpack_q4_k_scales(wb.add(4));
        let quants = wb.add(16);
        for t in 0..N {
            let blk = &*blocks[t].as_ptr().add(index);
            let mut acc_lo = vdupq_n_s32(0);
            let mut acc_hi = vdupq_n_s32(0);
            for g in 0..8usize {
                let scale = sc8[g] as i32;
                let qbase = (g / 2) * 32;
                let raw0 = vld1q_u8(quants.add(qbase));
                let raw1 = vld1q_u8(quants.add(qbase + 16));
                let (q40, q41) = if g % 2 == 0 {
                    (vandq_u8(raw0, mask0f), vandq_u8(raw1, mask0f))
                } else {
                    (vshrq_n_u8(raw0, 4), vshrq_n_u8(raw1, 4))
                };
                let q8p = blk.qs.as_ptr().add(g * 32);
                let q80 = vld1q_s8(q8p);
                let q81 = vld1q_s8(q8p.add(16));
                let w0 = vreinterpretq_s8_u8(q40);
                let w1 = vreinterpretq_s8_u8(q41);
                let a_lo = vqtbl2q_s8(int8x16x2_t(q80, q81), idx_lo);
                let a_hi = vqtbl2q_s8(int8x16x2_t(q80, q81), idx_hi);
                let b_lo = vqtbl2q_s8(int8x16x2_t(w0, w1), idx_lo);
                let b_hi = vqtbl2q_s8(int8x16x2_t(w0, w1), idx_hi);
                let dot_lo = vdotq_s32(vdupq_n_s32(0), a_lo, b_lo);
                let dot_hi = vdotq_s32(vdupq_n_s32(0), a_hi, b_hi);
                let sc = vdupq_n_s32(scale as i32);
                acc_lo = vmlaq_s32(acc_lo, dot_lo, sc);
                acc_hi = vmlaq_s32(acc_hi, dot_hi, sc);
            }
            let mut sumi = 0i32;
            for g in 0..16usize {
                sumi += blk.bsums[g] * mn8[g / 2];
            }
            let d = dw * blk.d;
            let dmin = dminw * blk.d;
            let s_lo = vcvtq_f32_s32(acc_lo);
            let s_hi = vcvtq_f32_s32(acc_hi);
            let prev_lo = vld1q_f32(sums[t].as_ptr());
            let prev_hi = vld1q_f32(sums[t].as_ptr().add(4));
            vst1q_f32(
                sums[t].as_mut_ptr(),
                vaddq_f32(prev_lo, vmulq_n_f32(s_lo, d)),
            );
            vst1q_f32(
                sums[t].as_mut_ptr().add(4),
                vaddq_f32(prev_hi, vmulq_n_f32(s_hi, d)),
            );
            sumf[t] = sumf[t] - dmin * (sumi as f32);
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        let mut s = sumf[t];
        for lane in 0..8usize {
            s += sums[t][lane];
        }
        out[t] = s;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_k_2xn_simd<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [[f32; N]; 2] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(row0.len(), n_blocks * 144);
    debug_assert_eq!(row1.len(), n_blocks * 144);
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut acc0 = [0.0f32; N];
    let mut acc1 = [0.0f32; N];
    let wp0 = row0.as_ptr();
    let wp1 = row1.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb0 = wp0.add(index * 144);
        let wb1 = wp1.add(index * 144);
        let (sc0, mn0) = unpack_q4_k_scales(wb0.add(4));
        let (sc1, mn1) = unpack_q4_k_scales(wb1.add(4));
        let q0p = wb0.add(16);
        let q1p = wb1.add(16);

        let mut aux0 = [_mm256_setzero_si256(); N];
        let mut aux1 = [_mm256_setzero_si256(); N];

        for pair in 0..4 {
            let raw0 = _mm256_loadu_si256(q0p.add(pair * 32) as *const __m256i);
            let raw1 = _mm256_loadu_si256(q1p.add(pair * 32) as *const __m256i);
            let lo0 = _mm256_and_si256(raw0, mask0f);
            let lo1 = _mm256_and_si256(raw1, mask0f);
            let s0_lo = _mm256_set1_epi16(sc0[pair * 2]);
            let s1_lo = _mm256_set1_epi16(sc1[pair * 2]);
            let qs_off = pair * 64;
            for t in 0..N {
                let x = _mm256_load_si256(
                    (*bptrs[t].add(index)).qs.as_ptr().add(qs_off) as *const __m256i,
                );
                aux0[t] = _mm256_add_epi32(
                    aux0[t],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(lo0, x), s0_lo),
                );
                aux1[t] = _mm256_add_epi32(
                    aux1[t],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, x), s1_lo),
                );
            }
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f);
            let s0_hi = _mm256_set1_epi16(sc0[pair * 2 + 1]);
            let s1_hi = _mm256_set1_epi16(sc1[pair * 2 + 1]);
            for t in 0..N {
                let x = _mm256_load_si256(
                    (*bptrs[t].add(index)).qs.as_ptr().add(qs_off + 32) as *const __m256i,
                );
                aux0[t] = _mm256_add_epi32(
                    aux0[t],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(hi0, x), s0_hi),
                );
                aux1[t] = _mm256_add_epi32(
                    aux1[t],
                    _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, x), s1_hi),
                );
            }
        }

        let dw0 = cvt_f16_f32(u16::from_le_bytes([*wb0, *wb0.add(1)]));
        let dmin0 = cvt_f16_f32(u16::from_le_bytes([*wb0.add(2), *wb0.add(3)]));
        let dw1 = cvt_f16_f32(u16::from_le_bytes([*wb1, *wb1.add(1)]));
        let dmin1 = cvt_f16_f32(u16::from_le_bytes([*wb1.add(2), *wb1.add(3)]));
        let mn0_16 = pack_bsc16([
            mn0[0] as i16, mn0[0] as i16, mn0[1] as i16, mn0[1] as i16,
            mn0[2] as i16, mn0[2] as i16, mn0[3] as i16, mn0[3] as i16,
            mn0[4] as i16, mn0[4] as i16, mn0[5] as i16, mn0[5] as i16,
            mn0[6] as i16, mn0[6] as i16, mn0[7] as i16, mn0[7] as i16,
        ]);
        let mn1_16 = pack_bsc16([
            mn1[0] as i16, mn1[0] as i16, mn1[1] as i16, mn1[1] as i16,
            mn1[2] as i16, mn1[2] as i16, mn1[3] as i16, mn1[3] as i16,
            mn1[4] as i16, mn1[4] as i16, mn1[5] as i16, mn1[5] as i16,
            mn1[6] as i16, mn1[6] as i16, mn1[7] as i16, mn1[7] as i16,
        ]);
        let mn0_v = _mm256_loadu_si256(mn0_16.as_ptr() as *const __m256i);
        let mn1_v = _mm256_loadu_si256(mn1_16.as_ptr() as *const __m256i);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let b0 = _mm256_load_si256(blk.bsums.as_ptr() as *const __m256i);
            let b1 = _mm256_load_si256(blk.bsums.as_ptr().add(8) as *const __m256i);
            let b16 = _mm256_packs_epi32(b0, b1);
            let bd = blk.d;
            let m0 = _mm256_madd_epi16(b16, mn0_v);
            let m1 = _mm256_madd_epi16(b16, mn1_v);
            let s4 = hsum4_epi32(aux0[t], m0, aux1[t], m1);
            acc0[t] = (_mm_cvtsi128_si32(s4) as f32).mul_add(dw0 * bd, acc0[t]);
            acc0[t] = (-(_mm_extract_epi32(s4, 1) as f32)).mul_add(dmin0 * bd, acc0[t]);
            acc1[t] = (_mm_extract_epi32(s4, 2) as f32).mul_add(dw1 * bd, acc1[t]);
            acc1[t] = (-(_mm_extract_epi32(s4, 3) as f32)).mul_add(dmin1 * bd, acc1[t]);
        }
    }
    [acc0, acc1]
}

/// `HY_NO_SIMD=1` caches disabled for the process; the dispatch is per row and
/// token, so this must never touch the environment in the hot path.
#[cfg(target_arch = "aarch64")]
fn neon_disabled() -> bool {
    static NO: OnceLock<bool> = OnceLock::new();
    *NO.get_or_init(|| std::env::var_os("HY_NO_SIMD").is_some())
}

fn dot_q4_k_n<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> Result<[f32; N]> {
    if bytes.len() != blocks[0].len() * 144 {
        bail!("invalid Q4_K activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_q4_k_n_simd::<N>(bytes, blocks));
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if std::arch::is_aarch64_feature_detected!("dotprod") && !neon_disabled() {
            return Ok(dot_q4_k_n_neon::<N>(bytes, blocks));
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        out[t] = dot_q4_k_scalar(bytes, blocks[t])?;
    }
    Ok(out)
}

/// Two-row NEON Q4_K dot: both rows use the same block association as
/// [`dot_q4_k_n_neon`], so each value is bit-identical to the scalar path.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_k_2xn_neon<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [[f32; N]; 2] {
    [
        dot_q4_k_n_neon::<N>(row0, blocks),
        dot_q4_k_n_neon::<N>(row1, blocks),
    ]
}

fn dot_q4_k_2xn<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> Result<[[f32; N]; 2]> {
    if row0.len() != blocks[0].len() * 144 || row1.len() != blocks[0].len() * 144 {
        bail!("invalid Q4_K activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_q4_k_2xn_simd::<N>(row0, row1, blocks));
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if std::arch::is_aarch64_feature_detected!("dotprod") && !neon_disabled() {
            return Ok(dot_q4_k_2xn_neon::<N>(row0, row1, blocks));
        }
    }
    let mut out = [[0.0f32; N]; 2];
    for t in 0..N {
        out[0][t] = dot_q4_k_scalar(row0, blocks[t])?;
        out[1][t] = dot_q4_k_scalar(row1, blocks[t])?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Q6_K (1x1, 2x1, 1x4, 2x4 — zero-spill AVX2+FMA+F16C, SIMD bias fold)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_unpack_quadrant(
    ql: *const u8,
    qh: *const u8,
    half: usize,
    q: usize,
    mask0f: __m256i,
    mask30: __m256i,
) -> __m256i {
    let qhv = _mm256_loadu_si256(qh.add(half * 32) as *const __m256i);
    match q {
        0 => {
            let ql0 = _mm256_loadu_si256(ql.add(half * 64) as *const __m256i);
            _mm256_or_si256(
                _mm256_and_si256(ql0, mask0f),
                _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask30),
            )
        }
        1 => {
            let ql1 = _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i);
            _mm256_or_si256(
                _mm256_and_si256(ql1, mask0f),
                _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask30),
            )
        }
        2 => {
            let ql0 = _mm256_loadu_si256(ql.add(half * 64) as *const __m256i);
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f),
                _mm256_and_si256(qhv, mask30),
            )
        }
        _ => {
            let ql1 = _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i);
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f),
                _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask30),
            )
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q6_k_n_simd<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> [f32; N] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 210);
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask30 = _mm256_set1_epi8(0x30);
    let mut acc = [0.0f32; N];
    let wp = bytes.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb = wp.add(index * 210);
        let ql = wb;
        let qh = wb.add(128);
        let scales_ptr = wb.add(192);
        let dw = cvt_f16_f32(u16::from_le_bytes([*wb.add(208), *wb.add(209)]));
        let sc: [i32; 16] = std::array::from_fn(|i| *scales_ptr.add(i) as i8 as i32);

        let mut aux = [_mm256_setzero_si256(); N];
        for half in 0..2 {
            for q in 0..4 {
                let qv = q6_unpack_quadrant(ql, qh, half, q, mask0f, mask30);
                let sb = half * 8 + q * 2;
                let scv = _mm256_set_m128i(
                    _mm_set1_epi16(sc[sb + 1] as i16),
                    _mm_set1_epi16(sc[sb] as i16),
                );
                let x_off = half * 128 + q * 32;
                for t in 0..N {
                    let x = _mm256_load_si256(
                        (*bptrs[t].add(index)).qs.as_ptr().add(x_off) as *const __m256i,
                    );
                    aux[t] = _mm256_add_epi32(
                        aux[t],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qv, x), scv),
                    );
                }
            }
        }

        let bsc16 = pack_bsc16(std::array::from_fn(|i| (sc[i] as i16) * 32));
        let bsc_v = _mm256_loadu_si256(bsc16.as_ptr() as *const __m256i);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let b0 = _mm256_load_si256(blk.bsums.as_ptr() as *const __m256i);
            let b1 = _mm256_load_si256(blk.bsums.as_ptr().add(8) as *const __m256i);
            let bias = _mm256_madd_epi16(_mm256_packs_epi32(b0, b1), bsc_v);
            let net = _mm256_sub_epi32(aux[t], bias);
            acc[t] = (hsum_epi32(net) as f32).mul_add(dw * blk.d, acc[t]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q6_k_2xn_simd<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [[f32; N]; 2] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(row0.len(), n_blocks * 210);
    debug_assert_eq!(row1.len(), n_blocks * 210);
    let mask0f = _mm256_set1_epi8(0x0f);
    let mask30 = _mm256_set1_epi8(0x30);
    let mut acc0 = [0.0f32; N];
    let mut acc1 = [0.0f32; N];
    let wp0 = row0.as_ptr();
    let wp1 = row1.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb0 = wp0.add(index * 210);
        let wb1 = wp1.add(index * 210);
        let ql0 = wb0;
        let qh0 = wb0.add(128);
        let ql1 = wb1;
        let qh1 = wb1.add(128);
        let sc0: [i32; 16] = std::array::from_fn(|i| *wb0.add(192 + i) as i8 as i32);
        let sc1: [i32; 16] = std::array::from_fn(|i| *wb1.add(192 + i) as i8 as i32);

        let mut aux0 = [_mm256_setzero_si256(); N];
        let mut aux1 = [_mm256_setzero_si256(); N];

        for half in 0..2 {
            for q in 0..4 {
                let qv0 = q6_unpack_quadrant(ql0, qh0, half, q, mask0f, mask30);
                let qv1 = q6_unpack_quadrant(ql1, qh1, half, q, mask0f, mask30);
                let sb = half * 8 + q * 2;
                let scv0 = _mm256_set_m128i(
                    _mm_set1_epi16(sc0[sb + 1] as i16),
                    _mm_set1_epi16(sc0[sb] as i16),
                );
                let scv1 = _mm256_set_m128i(
                    _mm_set1_epi16(sc1[sb + 1] as i16),
                    _mm_set1_epi16(sc1[sb] as i16),
                );
                let x_off = half * 128 + q * 32;
                for t in 0..N {
                    let x = _mm256_load_si256(
                        (*bptrs[t].add(index)).qs.as_ptr().add(x_off) as *const __m256i,
                    );
                    aux0[t] = _mm256_add_epi32(
                        aux0[t],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qv0, x), scv0),
                    );
                    aux1[t] = _mm256_add_epi32(
                        aux1[t],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(qv1, x), scv1),
                    );
                }
            }
        }

        let dw0 = cvt_f16_f32(u16::from_le_bytes([*wb0.add(208), *wb0.add(209)]));
        let dw1 = cvt_f16_f32(u16::from_le_bytes([*wb1.add(208), *wb1.add(209)]));
        let bsc0_16 = pack_bsc16(std::array::from_fn(|i| (sc0[i] as i16) * 32));
        let bsc1_16 = pack_bsc16(std::array::from_fn(|i| (sc1[i] as i16) * 32));
        let bsc0_v = _mm256_loadu_si256(bsc0_16.as_ptr() as *const __m256i);
        let bsc1_v = _mm256_loadu_si256(bsc1_16.as_ptr() as *const __m256i);
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            let b0 = _mm256_load_si256(blk.bsums.as_ptr() as *const __m256i);
            let b1 = _mm256_load_si256(blk.bsums.as_ptr().add(8) as *const __m256i);
            let b16 = _mm256_packs_epi32(b0, b1);
            let bd = blk.d;
            let bias0 = _mm256_madd_epi16(b16, bsc0_v);
            let bias1 = _mm256_madd_epi16(b16, bsc1_v);
            let net0 = _mm256_sub_epi32(aux0[t], bias0);
            let net1 = _mm256_sub_epi32(aux1[t], bias1);
            acc0[t] = (hsum_epi32(net0) as f32).mul_add(dw0 * bd, acc0[t]);
            acc1[t] = (hsum_epi32(net1) as f32).mul_add(dw1 * bd, acc1[t]);
        }
    }
    [acc0, acc1]
}

/// NEON Q6_K dot with the scalar's exact association: one 8-lane residue
/// accumulator per block, `sums[lane] += d * aux[lane]` in block order, then
/// the lanes added in order. The 6-bit unpack is built once per row per block
/// (`q`) and each 16-value sub-block contributes its two-residue sums
/// multiplied by its signed scale, which is exact integer arithmetic.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q6_k_n_neon<const N: usize>(
    bytes: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [f32; N] {
    use std::arch::aarch64::*;
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 210);
    let mut sums = [[0.0f32; 8]; N];
    let mut sumf = [0.0f32; N];
    let mut q = [0i8; 256];
    let wp = bytes.as_ptr();
    for index in 0..n_blocks {
        let wb = wp.add(index * 210);
        let ql = wb;
        let qh = wb.add(128);
        let scales = wb.add(192);
        let dw = half::f16::from_bits(u16::from_le_bytes([*wb.add(208), *wb.add(209)])).to_f32();
        for position in 0..256usize {
            let half = position / 128;
            let within = position % 128;
            let lane = within % 32;
            let quadrant = within / 32;
            let ql_index = half * 64 + if quadrant % 2 == 0 { lane } else { lane + 32 };
            let qh_index = half * 32 + lane;
            let low = if quadrant < 2 {
                *ql.add(ql_index) & 0x0f
            } else {
                *ql.add(ql_index) >> 4
            };
            let high_shift = quadrant * 2;
            let bits = (*qh.add(qh_index) >> high_shift) & 3;
            q[position] = ((low | (bits << 4)) as i8) - 32;
        }
        for t in 0..N {
            let blk = &*blocks[t].as_ptr().add(index);
            let mut acc_lo = vdupq_n_s32(0);
            let mut acc_hi = vdupq_n_s32(0);
            for sub in 0..16usize {
                let scale = *scales.add(sub) as i8 as i32;
                let qv = vld1q_s8(q.as_ptr().add(sub * 16));
                let xv = vld1q_s8(blk.qs.as_ptr().add(sub * 16));
                // positions 0..7 and 8..15; residue r = r and r+8.
                let a = vmull_s8(vget_low_s8(qv), vget_low_s8(xv));
                let b = vmull_s8(vget_high_s8(qv), vget_high_s8(xv));
                let s16 = vaddq_s16(a, b);
                let sc = vdupq_n_s32(scale);
                acc_lo = vmlaq_s32(acc_lo, vmovl_s16(vget_low_s16(s16)), sc);
                acc_hi = vmlaq_s32(acc_hi, vmovl_s16(vget_high_s16(s16)), sc);
            }
            let d = dw * blk.d;
            let s_lo = vcvtq_f32_s32(acc_lo);
            let s_hi = vcvtq_f32_s32(acc_hi);
            let prev_lo = vld1q_f32(sums[t].as_ptr());
            let prev_hi = vld1q_f32(sums[t].as_ptr().add(4));
            vst1q_f32(
                sums[t].as_mut_ptr(),
                vaddq_f32(prev_lo, vmulq_n_f32(s_lo, d)),
            );
            vst1q_f32(
                sums[t].as_mut_ptr().add(4),
                vaddq_f32(prev_hi, vmulq_n_f32(s_hi, d)),
            );
            let _ = &mut sumf[t];
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        let mut s = sumf[t];
        for lane in 0..8usize {
            s += sums[t][lane];
        }
        out[t] = s;
    }
    out
}

fn dot_q6_k_n<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> Result<[f32; N]> {
    if bytes.len() != blocks[0].len() * 210 {
        bail!("invalid Q6_K activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_q6_k_n_simd::<N>(bytes, blocks));
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if std::arch::is_aarch64_feature_detected!("neon") && !neon_disabled() {
            return Ok(dot_q6_k_n_neon::<N>(bytes, blocks));
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        out[t] = dot_q6_k_scalar(bytes, blocks[t])?;
    }
    Ok(out)
}

/// Two-row NEON Q6_K dot (both rows use the scalar association).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q6_k_2xn_neon<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [[f32; N]; 2] {
    [
        dot_q6_k_n_neon::<N>(row0, blocks),
        dot_q6_k_n_neon::<N>(row1, blocks),
    ]
}

fn dot_q6_k_2xn<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> Result<[[f32; N]; 2]> {
    if row0.len() != blocks[0].len() * 210 || row1.len() != blocks[0].len() * 210 {
        bail!("invalid Q6_K activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_q6_k_2xn_simd::<N>(row0, row1, blocks));
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if std::arch::is_aarch64_feature_detected!("neon") && !neon_disabled() {
            return Ok(dot_q6_k_2xn_neon::<N>(row0, row1, blocks));
        }
    }
    let mut out = [[0.0f32; N]; 2];
    for t in 0..N {
        out[0][t] = dot_q6_k_scalar(row0, blocks[t])?;
        out[1][t] = dot_q6_k_scalar(row1, blocks[t])?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// IQ2_S (1x1, 2x1, 1x4, 2x4 — zero-spill AVX2+FMA+F16C)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_s_unpack_subblock(
    wblock: *const u8,
    b: usize,
    shuf_mask: __m256i,
    bit_mask: __m256i,
    ones8: __m256i,
) -> (__m256i, __m256i, __m256i) {
    let qs = wblock.add(2 + b * 4);
    let signs = wblock.add(34 + b * 4);
    let qhv = *wblock.add(66 + b) as usize;
    let s = *wblock.add(74 + b);
    let ls1 = 1 + 2 * (s & 0x0f) as i16;
    let ls2 = 1 + 2 * (s >> 4) as i16;
    let sc16 = _mm256_set_m128i(_mm_set1_epi16(ls2), _mm_set1_epi16(ls1));

    let i0 = *qs as usize | ((qhv << 8) & 0x300);
    let i1 = *qs.add(1) as usize | ((qhv << 6) & 0x300);
    let i2 = *qs.add(2) as usize | ((qhv << 4) & 0x300);
    let i3 = *qs.add(3) as usize | ((qhv << 2) & 0x300);
    let grid = _mm256_set_epi64x(
        *IQ2S_GRID.get_unchecked(i3) as i64,
        *IQ2S_GRID.get_unchecked(i2) as i64,
        *IQ2S_GRID.get_unchecked(i1) as i64,
        *IQ2S_GRID.get_unchecked(i0) as i64,
    );
    let signs_u32 = u32::from_le_bytes([*signs, *signs.add(1), *signs.add(2), *signs.add(3)]);
    let sg = sign_vec_u32(signs_u32, shuf_mask, bit_mask, ones8);
    (grid, sg, sc16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq2_s_n_simd<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> [f32; N] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 82);
    let shuf_mask = sign_shuf_mask();
    let bit_mask = sign_bit_mask();
    let ones8 = _mm256_set1_epi8(1);
    let mut acc = [0.0f32; N];
    let wp = bytes.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb = wp.add(index * 82);
        let dw = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)])) * 0.125;
        let mut aux = [_mm256_setzero_si256(); N];
        for b in 0..8 {
            let (grid, sg, sc16) = iq2_s_unpack_subblock(wb, b, shuf_mask, bit_mask, ones8);
            let x_off = b * 32;
            for t in 0..N {
                let x = _mm256_load_si256(
                    (*bptrs[t].add(index)).qs.as_ptr().add(x_off) as *const __m256i,
                );
                let p = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(x, sg));
                aux[t] = _mm256_add_epi32(aux[t], _mm256_madd_epi16(p, sc16));
            }
        }
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            acc[t] = (hsum_epi32(aux[t]) as f32).mul_add(dw * blk.d, acc[t]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq2_s_2xn_simd<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [[f32; N]; 2] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(row0.len(), n_blocks * 82);
    debug_assert_eq!(row1.len(), n_blocks * 82);
    let shuf_mask = sign_shuf_mask();
    let bit_mask = sign_bit_mask();
    let ones8 = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let mut acc0 = [0.0f32; N];
    let mut acc1 = [0.0f32; N];
    let wp0 = row0.as_ptr();
    let wp1 = row1.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb0 = wp0.add(index * 82);
        let wb1 = wp1.add(index * 82);
        let mut aux0 = [_mm256_setzero_si256(); N];
        let mut aux1 = [_mm256_setzero_si256(); N];
        for b in 0..8 {
            let x_off = b * 32;
            let xs: [__m256i; N] = std::array::from_fn(|t| {
                _mm256_load_si256((*bptrs[t].add(index)).qs.as_ptr().add(x_off) as *const __m256i)
            });
            let (grid0, sg0, sc0) = iq2_s_unpack_subblock(wb0, b, shuf_mask, bit_mask, ones8);
            for t in 0..N {
                let p = _mm256_maddubs_epi16(grid0, _mm256_sign_epi8(xs[t], sg0));
                aux0[t] = _mm256_add_epi32(aux0[t], _mm256_madd_epi16(p, sc0));
            }
            let (grid1, sg1, sc1) = iq2_s_unpack_subblock(wb1, b, shuf_mask, bit_mask, ones8);
            for t in 0..N {
                let p = _mm256_maddubs_epi16(grid1, _mm256_sign_epi8(xs[t], sg1));
                aux1[t] = _mm256_add_epi32(aux1[t], _mm256_madd_epi16(p, sc1));
            }
        }
        let dw0 = cvt_f16_f32(u16::from_le_bytes([*wb0, *wb0.add(1)])) * 0.125;
        let dw1 = cvt_f16_f32(u16::from_le_bytes([*wb1, *wb1.add(1)])) * 0.125;
        for t in 0..N {
            let bd = (*bptrs[t].add(index)).d;
            let s4 = hsum4_epi32(aux0[t], aux1[t], zero, zero);
            acc0[t] = (_mm_cvtsi128_si32(s4) as f32).mul_add(dw0 * bd, acc0[t]);
            acc1[t] = (_mm_extract_epi32(s4, 1) as f32).mul_add(dw1 * bd, acc1[t]);
        }
    }
    [acc0, acc1]
}

fn dot_iq2_s_n<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> Result<[f32; N]> {
    if bytes.len() != blocks[0].len() * 82 {
        bail!("invalid IQ2_S activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_iq2_s_n_simd::<N>(bytes, blocks));
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        out[t] = dot_iq2_s_scalar(bytes, blocks[t])?;
    }
    Ok(out)
}

fn dot_iq2_s_2xn<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> Result<[[f32; N]; 2]> {
    if row0.len() != blocks[0].len() * 82 || row1.len() != blocks[0].len() * 82 {
        bail!("invalid IQ2_S activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_iq2_s_2xn_simd::<N>(row0, row1, blocks));
        }
    }
    let mut out = [[0.0f32; N]; 2];
    for t in 0..N {
        out[0][t] = dot_iq2_s_scalar(row0, blocks[t])?;
        out[1][t] = dot_iq2_s_scalar(row1, blocks[t])?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// IQ3_S (1x1, 2x1, 1x4, 2x4 — zero-spill AVX2+FMA+F16C)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq3_s_unpack_half(
    wblock: *const u8,
    b: usize,
    half: usize,
    shuf_mask: __m256i,
    bit_mask: __m256i,
    ones8: __m256i,
) -> (__m256i, __m256i, __m256i) {
    let packed = *wblock.add(106 + b);
    let nibble = if half == 0 { packed & 0x0f } else { packed >> 4 };
    let sc16 = _mm256_set1_epi16(1 + 2 * nibble as i16);

    let qhv = *wblock.add(66 + b * 2 + half) as usize;
    let qb = wblock.add(2 + b * 16 + half * 8);
    let g0 = *IQ3S_GRID.get_unchecked(*qb as usize | ((qhv << 8) & 0x100)) as i32;
    let g1 = *IQ3S_GRID.get_unchecked(*qb.add(1) as usize | ((qhv << 7) & 0x100)) as i32;
    let g2 = *IQ3S_GRID.get_unchecked(*qb.add(2) as usize | ((qhv << 6) & 0x100)) as i32;
    let g3 = *IQ3S_GRID.get_unchecked(*qb.add(3) as usize | ((qhv << 5) & 0x100)) as i32;
    let g4 = *IQ3S_GRID.get_unchecked(*qb.add(4) as usize | ((qhv << 4) & 0x100)) as i32;
    let g5 = *IQ3S_GRID.get_unchecked(*qb.add(5) as usize | ((qhv << 3) & 0x100)) as i32;
    let g6 = *IQ3S_GRID.get_unchecked(*qb.add(6) as usize | ((qhv << 2) & 0x100)) as i32;
    let g7 = *IQ3S_GRID.get_unchecked(*qb.add(7) as usize | ((qhv << 1) & 0x100)) as i32;
    let grid = _mm256_set_epi32(g7, g6, g5, g4, g3, g2, g1, g0);

    let sb = wblock.add(74 + b * 8 + half * 4);
    let signs_u32 = u32::from_le_bytes([*sb, *sb.add(1), *sb.add(2), *sb.add(3)]);
    let sg = sign_vec_u32(signs_u32, shuf_mask, bit_mask, ones8);
    (grid, sg, sc16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq3_s_n_simd<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> [f32; N] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(bytes.len(), n_blocks * 110);
    let shuf_mask = sign_shuf_mask();
    let bit_mask = sign_bit_mask();
    let ones8 = _mm256_set1_epi8(1);
    let mut acc = [0.0f32; N];
    let wp = bytes.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb = wp.add(index * 110);
        let dw = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)]));
        let mut aux = [_mm256_setzero_si256(); N];
        for b in 0..4 {
            for half in 0..2 {
                let (grid, sg, sc16) = iq3_s_unpack_half(wb, b, half, shuf_mask, bit_mask, ones8);
                let x_off = b * 64 + half * 32;
                for t in 0..N {
                    let x = _mm256_load_si256(
                        (*bptrs[t].add(index)).qs.as_ptr().add(x_off) as *const __m256i,
                    );
                    let p = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(x, sg));
                    aux[t] = _mm256_add_epi32(aux[t], _mm256_madd_epi16(p, sc16));
                }
            }
        }
        for t in 0..N {
            let blk = &*bptrs[t].add(index);
            acc[t] = (hsum_epi32(aux[t]) as f32).mul_add(dw * blk.d, acc[t]);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq3_s_2xn_simd<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> [[f32; N]; 2] {
    let n_blocks = blocks[0].len();
    debug_assert_eq!(row0.len(), n_blocks * 110);
    debug_assert_eq!(row1.len(), n_blocks * 110);
    let shuf_mask = sign_shuf_mask();
    let bit_mask = sign_bit_mask();
    let ones8 = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let mut acc0 = [0.0f32; N];
    let mut acc1 = [0.0f32; N];
    let wp0 = row0.as_ptr();
    let wp1 = row1.as_ptr();
    let bptrs: [*const Q8_KBlock; N] = std::array::from_fn(|t| blocks[t].as_ptr());

    for index in 0..n_blocks {
        let wb0 = wp0.add(index * 110);
        let wb1 = wp1.add(index * 110);
        let mut aux0 = [_mm256_setzero_si256(); N];
        let mut aux1 = [_mm256_setzero_si256(); N];
        for b in 0..4 {
            for half in 0..2 {
                let x_off = b * 64 + half * 32;
                let xs: [__m256i; N] = std::array::from_fn(|t| {
                    _mm256_load_si256(
                        (*bptrs[t].add(index)).qs.as_ptr().add(x_off) as *const __m256i,
                    )
                });
                let (grid0, sg0, sc0) =
                    iq3_s_unpack_half(wb0, b, half, shuf_mask, bit_mask, ones8);
                for t in 0..N {
                    let p = _mm256_maddubs_epi16(grid0, _mm256_sign_epi8(xs[t], sg0));
                    aux0[t] = _mm256_add_epi32(aux0[t], _mm256_madd_epi16(p, sc0));
                }
                let (grid1, sg1, sc1) =
                    iq3_s_unpack_half(wb1, b, half, shuf_mask, bit_mask, ones8);
                for t in 0..N {
                    let p = _mm256_maddubs_epi16(grid1, _mm256_sign_epi8(xs[t], sg1));
                    aux1[t] = _mm256_add_epi32(aux1[t], _mm256_madd_epi16(p, sc1));
                }
            }
        }
        let dw0 = cvt_f16_f32(u16::from_le_bytes([*wb0, *wb0.add(1)]));
        let dw1 = cvt_f16_f32(u16::from_le_bytes([*wb1, *wb1.add(1)]));
        for t in 0..N {
            let bd = (*bptrs[t].add(index)).d;
            let s4 = hsum4_epi32(aux0[t], aux1[t], zero, zero);
            acc0[t] = (_mm_cvtsi128_si32(s4) as f32).mul_add(dw0 * bd, acc0[t]);
            acc1[t] = (_mm_extract_epi32(s4, 1) as f32).mul_add(dw1 * bd, acc1[t]);
        }
    }
    [acc0, acc1]
}

fn dot_iq3_s_n<const N: usize>(bytes: &[u8], blocks: [&[Q8_KBlock]; N]) -> Result<[f32; N]> {
    if bytes.len() != blocks[0].len() * 110 {
        bail!("invalid IQ3_S activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_iq3_s_n_simd::<N>(bytes, blocks));
        }
    }
    let mut out = [0.0f32; N];
    for t in 0..N {
        out[t] = dot_iq3_s_scalar(bytes, blocks[t])?;
    }
    Ok(out)
}

fn dot_iq3_s_2xn<const N: usize>(
    row0: &[u8],
    row1: &[u8],
    blocks: [&[Q8_KBlock]; N],
) -> Result<[[f32; N]; 2]> {
    if row0.len() != blocks[0].len() * 110 || row1.len() != blocks[0].len() * 110 {
        bail!("invalid IQ3_S activated dot size");
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if simd_level() != SimdLevel::Scalar {
            return Ok(dot_iq3_s_2xn_simd::<N>(row0, row1, blocks));
        }
    }
    let mut out = [[0.0f32; N]; 2];
    for t in 0..N {
        out[0][t] = dot_iq3_s_scalar(row0, blocks[t])?;
        out[1][t] = dot_iq3_s_scalar(row1, blocks[t])?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2D cache-tiled L1/L2-resident unpacked GEMM (BM=16 rows x KB strip, t0 outer)
// Unpacks each weight row ONCE per K-strip while keeping 4 activations (10 KiB)
// locked in L1D across all 16 unpacked rows (8x less L2 activation traffic).
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
const UNPACK_BM: usize = 16;
#[cfg(target_arch = "x86_64")]
const UNPACK_K_STRIP: usize = 16; // 16 super-blocks = 4096 cols -> 1 strip on 1.8B/7B hidden, 112 KiB L2-hot!
#[cfg(target_arch = "x86_64")]
const UNPACK_Q8_STRIP: usize = 64; // 64 Q8_0 blocks = 2048 cols -> 36 KiB compact VNNI L1D-hot!

#[cfg(target_arch = "x86_64")]
#[inline]
fn make_sc_pair(s0: i16, s1: i16, s2: i16, s3: i16) -> [i16; 16] {
    [s0, s0, s0, s0, s2, s2, s2, s2, s1, s1, s1, s1, s3, s3, s3, s3]
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct UnpackedKBlock {
    qs: [u8; 256],          // offset 0:   32B aligned
    sc_pair: [[i16; 16]; 4], // offset 256: 4x 32B-aligned VPMADDWD scale pairs for p=0..4
    bsc16: [i16; 16],       // offset 384: 32B aligned, stored in _mm256_packs_epi32 lane order!
    d: f32,                 // offset 416
    dmin: f32,              // offset 420
}

#[cfg(target_arch = "x86_64")]
impl UnpackedKBlock {
    const ZERO: Self = Self {
        qs: [0; 256],
        sc_pair: [[0; 16]; 4],
        bsc16: [0; 16],
        d: 0.0,
        dmin: 0.0,
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn pack_bsc16(bsc: [i16; 16]) -> [i16; 16] {
    [
        bsc[0], bsc[1], bsc[2], bsc[3], bsc[8], bsc[9], bsc[10], bsc[11],
        bsc[4], bsc[5], bsc[6], bsc[7], bsc[12], bsc[13], bsc[14], bsc[15],
    ]
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct AlignedU8x32([u8; 32]);

#[cfg(target_arch = "x86_64")]
impl AlignedU8x32 {
    const ZERO: Self = Self([0; 32]);
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct UnpackedQ8Block {
    w: [i8; 32],   // offset 0:  original signed weight (AVX2 non-VNNI)
    ax: [u8; 32],  // offset 32: |w| (AVX2 non-VNNI)
    d: f32,        // offset 64
}

#[cfg(target_arch = "x86_64")]
impl UnpackedQ8Block {
    const ZERO: Self = Self {
        w: [0; 32],
        ax: [0; 32],
        d: 0.0,
    };
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct PackedBsums4 {
    p16: [__m256i; 4],
    bd4: __m128,
}

#[cfg(target_arch = "x86_64")]
impl PackedBsums4 {
    unsafe fn zero() -> Self {
        Self {
            p16: [_mm256_setzero_si256(); 4],
            bd4: _mm_setzero_ps(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
struct TileScratch {
    k_blocks: Vec<UnpackedKBlock>,
    k_bsums4: Vec<PackedBsums4>,
    q8_blocks: Vec<UnpackedQ8Block>,
    q8_ax: Vec<AlignedU8x32>,
    q8_d: Vec<f32>,
    q8_neg_bias: Vec<__m256i>,
}

#[cfg(target_arch = "x86_64")]
impl TileScratch {
    const fn new() -> Self {
        Self {
            k_blocks: Vec::new(),
            k_bsums4: Vec::new(),
            q8_blocks: Vec::new(),
            q8_ax: Vec::new(),
            q8_d: Vec::new(),
            q8_neg_bias: Vec::new(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static TILE_SCRATCH: RefCell<TileScratch> = const { RefCell::new(TileScratch::new()) };
}

thread_local! {
    static FALLBACK_UP_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Precomputes packed `bsums` (`p16[4]`) and `bd4` (only 2.25 KiB for 16 super-blocks,
/// zero `qs` copying!) once per 4-token tile, amortized across all 16 weight rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn precompute_k_bsums4(
    blocks: [&[Q8_KBlock]; 4],
    sb_start: usize,
    sb_count: usize,
    dst: &mut [PackedBsums4],
) {
    let b0p = blocks[0].as_ptr().add(sb_start);
    let b1p = blocks[1].as_ptr().add(sb_start);
    let b2p = blocks[2].as_ptr().add(sb_start);
    let b3p = blocks[3].as_ptr().add(sb_start);
    for k in 0..sb_count {
        let blk0 = &*b0p.add(k);
        let blk1 = &*b1p.add(k);
        let blk2 = &*b2p.add(k);
        let blk3 = &*b3p.add(k);
        let out = dst.get_unchecked_mut(k);
        out.p16[0] = _mm256_packs_epi32(
            _mm256_load_si256(blk0.bsums.as_ptr() as *const __m256i),
            _mm256_load_si256(blk0.bsums.as_ptr().add(8) as *const __m256i),
        );
        out.p16[1] = _mm256_packs_epi32(
            _mm256_load_si256(blk1.bsums.as_ptr() as *const __m256i),
            _mm256_load_si256(blk1.bsums.as_ptr().add(8) as *const __m256i),
        );
        out.p16[2] = _mm256_packs_epi32(
            _mm256_load_si256(blk2.bsums.as_ptr() as *const __m256i),
            _mm256_load_si256(blk2.bsums.as_ptr().add(8) as *const __m256i),
        );
        out.p16[3] = _mm256_packs_epi32(
            _mm256_load_si256(blk3.bsums.as_ptr() as *const __m256i),
            _mm256_load_si256(blk3.bsums.as_ptr().add(8) as *const __m256i),
        );
        out.bd4 = _mm_set_ps(blk3.d, blk2.d, blk1.d, blk0.d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack_k_strip(
    quant: QuantType,
    row: &[u8],
    sb_start: usize,
    sb_count: usize,
    dst: &mut [UnpackedKBlock],
) {
    let wp = row.as_ptr();
    match quant {
        QuantType::Q4_K => {
            let mask0f = _mm256_set1_epi8(0x0f);
            for k in 0..sb_count {
                let wb = wp.add((sb_start + k) * 144);
                let out = dst.get_unchecked_mut(k);
                out.d = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)]));
                out.dmin = cvt_f16_f32(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
                let (sc, mn) = unpack_q4_k_scales(wb.add(4));
                let qp = wb.add(16);
                for pair in 0..4 {
                    let raw = _mm256_loadu_si256(qp.add(pair * 32) as *const __m256i);
                    let lo = _mm256_and_si256(raw, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
                    _mm256_store_si256(out.qs.as_mut_ptr().add(pair * 64) as *mut __m256i, lo);
                    _mm256_store_si256(out.qs.as_mut_ptr().add(pair * 64 + 32) as *mut __m256i, hi);
                }
                let mut bsc = [0i16; 16];
                for p in 0..4 {
                    out.sc_pair[p] = make_sc_pair(sc[p * 2], sc[p * 2], sc[p * 2 + 1], sc[p * 2 + 1]);
                }
                for g in 0..8 {
                    bsc[g * 2] = mn[g] as i16;
                    bsc[g * 2 + 1] = mn[g] as i16;
                }
                out.bsc16 = pack_bsc16(bsc);
            }
        }
        QuantType::Q6_K => {
            let mask0f = _mm256_set1_epi8(0x0f);
            let mask30 = _mm256_set1_epi8(0x30);
            for k in 0..sb_count {
                let wb = wp.add((sb_start + k) * 210);
                let out = dst.get_unchecked_mut(k);
                out.d = cvt_f16_f32(u16::from_le_bytes([*wb.add(208), *wb.add(209)]));
                out.dmin = 0.0;
                let ql = wb;
                let qh = wb.add(128);
                let sp = wb.add(192);
                let mut bsc = [0i16; 16];
                for p in 0..4 {
                    let s0 = *sp.add(p * 4) as i8 as i16;
                    let s1 = *sp.add(p * 4 + 1) as i8 as i16;
                    let s2 = *sp.add(p * 4 + 2) as i8 as i16;
                    let s3 = *sp.add(p * 4 + 3) as i8 as i16;
                    out.sc_pair[p] = make_sc_pair(s0, s1, s2, s3);
                    bsc[p * 4] = s0 * 32;
                    bsc[p * 4 + 1] = s1 * 32;
                    bsc[p * 4 + 2] = s2 * 32;
                    bsc[p * 4 + 3] = s3 * 32;
                }
                out.bsc16 = pack_bsc16(bsc);
                for half in 0..2 {
                    let ql0 = _mm256_loadu_si256(ql.add(half * 64) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i);
                    let qhv = _mm256_loadu_si256(qh.add(half * 32) as *const __m256i);
                    let q0 = _mm256_or_si256(
                        _mm256_and_si256(ql0, mask0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask30),
                    );
                    let q1 = _mm256_or_si256(
                        _mm256_and_si256(ql1, mask0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask30),
                    );
                    let q2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f),
                        _mm256_and_si256(qhv, mask30),
                    );
                    let q3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f),
                        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask30),
                    );
                    let base = half * 128;
                    _mm256_store_si256(out.qs.as_mut_ptr().add(base) as *mut __m256i, q0);
                    _mm256_store_si256(out.qs.as_mut_ptr().add(base + 32) as *mut __m256i, q1);
                    _mm256_store_si256(out.qs.as_mut_ptr().add(base + 64) as *mut __m256i, q2);
                    _mm256_store_si256(out.qs.as_mut_ptr().add(base + 96) as *mut __m256i, q3);
                }
            }
        }
        QuantType::IQ2_S => {
            let shuf_mask = sign_shuf_mask();
            let bit_mask = sign_bit_mask();
            let ones8 = _mm256_set1_epi8(1);
            let bias64 = _mm256_set1_epi8(64);
            for k in 0..sb_count {
                let wb = wp.add((sb_start + k) * 82);
                let out = dst.get_unchecked_mut(k);
                out.d = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)])) * 0.125;
                out.dmin = 0.0;
                let mut bsc = [0i16; 16];
                let mut sc_tmp = [0i16; 16];
                for b in 0..8 {
                    let (grid, sg, _) = iq2_s_unpack_subblock(wb, b, shuf_mask, bit_mask, ones8);
                    let u = _mm256_add_epi8(_mm256_sign_epi8(grid, sg), bias64);
                    _mm256_store_si256(out.qs.as_mut_ptr().add(b * 32) as *mut __m256i, u);
                    let s = *wb.add(74 + b);
                    let ls1 = 1 + 2 * (s & 0x0f) as i16;
                    let ls2 = 1 + 2 * (s >> 4) as i16;
                    sc_tmp[b * 2] = ls1;
                    sc_tmp[b * 2 + 1] = ls2;
                    bsc[b * 2] = ls1 * 64;
                    bsc[b * 2 + 1] = ls2 * 64;
                }
                for p in 0..4 {
                    out.sc_pair[p] = make_sc_pair(
                        sc_tmp[p * 4],
                        sc_tmp[p * 4 + 1],
                        sc_tmp[p * 4 + 2],
                        sc_tmp[p * 4 + 3],
                    );
                }
                out.bsc16 = pack_bsc16(bsc);
            }
        }
        QuantType::IQ3_S => {
            let shuf_mask = sign_shuf_mask();
            let bit_mask = sign_bit_mask();
            let ones8 = _mm256_set1_epi8(1);
            let bias16 = _mm256_set1_epi8(16);
            for k in 0..sb_count {
                let wb = wp.add((sb_start + k) * 110);
                let out = dst.get_unchecked_mut(k);
                out.d = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)]));
                out.dmin = 0.0;
                let mut bsc = [0i16; 16];
                for b in 0..4 {
                    let packed = *wb.add(106 + b);
                    let ls0 = 1 + 2 * (packed & 0x0f) as i16;
                    let ls1 = 1 + 2 * (packed >> 4) as i16;
                    out.sc_pair[b] = make_sc_pair(ls0, ls0, ls1, ls1);
                    bsc[b * 4] = ls0 * 16;
                    bsc[b * 4 + 1] = ls0 * 16;
                    bsc[b * 4 + 2] = ls1 * 16;
                    bsc[b * 4 + 3] = ls1 * 16;
                    for half in 0..2 {
                        let c = b * 2 + half;
                        let (grid, sg, _) =
                            iq3_s_unpack_half(wb, b, half, shuf_mask, bit_mask, ones8);
                        let u = _mm256_add_epi8(_mm256_sign_epi8(grid, sg), bias16);
                        _mm256_store_si256(out.qs.as_mut_ptr().add(c * 32) as *mut __m256i, u);
                    }
                }
                out.bsc16 = pack_bsc16(bsc);
            }
        }
        _ => unreachable!("unsupported K/IQ unpack quant"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sc_from_pair<const UNIFORM_SC32: bool>(r: &UnpackedKBlock, c: usize) -> __m256i {
    let sp = r.sc_pair.get_unchecked(c >> 1);
    let idx = (c & 1) * 4;
    if UNIFORM_SC32 {
        _mm256_set1_epi16(*sp.get_unchecked(idx))
    } else {
        let pv = _mm256_load_si256(sp.as_ptr() as *const __m256i);
        if (c & 1) == 0 {
            _mm256_unpacklo_epi64(pv, pv)
        } else {
            _mm256_unpackhi_epi64(pv, pv)
        }
    }
}

/// Zero-spill `2x4` AVX2 unpacked K/IQ kernel (`IQ2_S` and non-VNNI AVX2):
/// uses 1-cycle `unpacklo/hi_epi64(sc_pair[p])` for dual-half scales, `c=0` peeling,
/// precomputed `PackedBsums4`, and `hsum4_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_k_2x4_strip_avx2<const HAS_DMIN: bool, const UNIFORM_SC32: bool>(
    u0: &[UnpackedKBlock],
    u1: &[UnpackedKBlock],
    blocks: [&[Q8_KBlock]; 4],
    bsums4: &[PackedBsums4],
    sb_start: usize,
    sb_count: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    first_strip: bool,
) {
    let mut acc0 = if first_strip {
        _mm_setzero_ps()
    } else {
        _mm_loadu_ps(out0.as_ptr())
    };
    let mut acc1 = if first_strip {
        _mm_setzero_ps()
    } else {
        _mm_loadu_ps(out1.as_ptr())
    };
    let b0p = blocks[0].as_ptr().add(sb_start);
    let b1p = blocks[1].as_ptr().add(sb_start);
    let b2p = blocks[2].as_ptr().add(sb_start);
    let b3p = blocks[3].as_ptr().add(sb_start);

    for k in 0..sb_count {
        let r0 = u0.get_unchecked(k);
        let r1 = u1.get_unchecked(k);
        let q0p = (*b0p.add(k)).qs.as_ptr();
        let q1p = (*b1p.add(k)).qs.as_ptr();
        let q2p = (*b2p.add(k)).qs.as_ptr();
        let q3p = (*b3p.add(k)).qs.as_ptr();

        let (mut a0_0, mut a0_1, mut a0_2, mut a0_3, mut a1_0, mut a1_1, mut a1_2, mut a1_3) = {
            let w0 = _mm256_load_si256(r0.qs.as_ptr() as *const __m256i);
            let w1 = _mm256_load_si256(r1.qs.as_ptr() as *const __m256i);
            let s0 = sc_from_pair::<UNIFORM_SC32>(r0, 0);
            let s1 = sc_from_pair::<UNIFORM_SC32>(r1, 0);
            let x0 = _mm256_load_si256(q0p as *const __m256i);
            let a0_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), s0);
            let a1_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x0), s1);
            let x1 = _mm256_load_si256(q1p as *const __m256i);
            let a0_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x1), s0);
            let a1_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), s1);
            let x2 = _mm256_load_si256(q2p as *const __m256i);
            let a0_2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x2), s0);
            let a1_2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x2), s1);
            let x3 = _mm256_load_si256(q3p as *const __m256i);
            let a0_3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x3), s0);
            let a1_3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x3), s1);
            (a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3)
        };

        for c in 1..8 {
            let off = c * 32;
            let w0 = _mm256_load_si256(r0.qs.as_ptr().add(off) as *const __m256i);
            let w1 = _mm256_load_si256(r1.qs.as_ptr().add(off) as *const __m256i);
            let s0 = sc_from_pair::<UNIFORM_SC32>(r0, c);
            let s1 = sc_from_pair::<UNIFORM_SC32>(r1, c);

            let x0 = _mm256_load_si256(q0p.add(off) as *const __m256i);
            a0_0 = _mm256_add_epi32(a0_0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), s0));
            a1_0 = _mm256_add_epi32(a1_0, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x0), s1));

            let x1 = _mm256_load_si256(q1p.add(off) as *const __m256i);
            a0_1 = _mm256_add_epi32(a0_1, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x1), s0));
            a1_1 = _mm256_add_epi32(a1_1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), s1));

            let x2 = _mm256_load_si256(q2p.add(off) as *const __m256i);
            a0_2 = _mm256_add_epi32(a0_2, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x2), s0));
            a1_2 = _mm256_add_epi32(a1_2, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x2), s1));

            let x3 = _mm256_load_si256(q3p.add(off) as *const __m256i);
            a0_3 = _mm256_add_epi32(a0_3, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x3), s0));
            a1_3 = _mm256_add_epi32(a1_3, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x3), s1));
        }

        let bsc0 = _mm256_load_si256(r0.bsc16.as_ptr() as *const __m256i);
        let bsc1 = _mm256_load_si256(r1.bsc16.as_ptr() as *const __m256i);
        let bs = bsums4.get_unchecked(k);
        let p16_0 = bs.p16[0];
        let p16_1 = bs.p16[1];
        let p16_2 = bs.p16[2];
        let p16_3 = bs.p16[3];
        let bd4 = bs.bd4;

        if HAS_DMIN {
            let sum4_0 = hsum4_epi32(a0_0, a0_1, a0_2, a0_3);
            let sum4_1 = hsum4_epi32(a1_0, a1_1, a1_2, a1_3);
            let m4_0 = hsum4_epi32(
                _mm256_madd_epi16(p16_0, bsc0),
                _mm256_madd_epi16(p16_1, bsc0),
                _mm256_madd_epi16(p16_2, bsc0),
                _mm256_madd_epi16(p16_3, bsc0),
            );
            let m4_1 = hsum4_epi32(
                _mm256_madd_epi16(p16_0, bsc1),
                _mm256_madd_epi16(p16_1, bsc1),
                _mm256_madd_epi16(p16_2, bsc1),
                _mm256_madd_epi16(p16_3, bsc1),
            );
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_0), _mm_mul_ps(_mm_set1_ps(r0.d), bd4), acc0);
            acc0 = _mm_fnmadd_ps(_mm_cvtepi32_ps(m4_0), _mm_mul_ps(_mm_set1_ps(r0.dmin), bd4), acc0);
            acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_1), _mm_mul_ps(_mm_set1_ps(r1.d), bd4), acc1);
            acc1 = _mm_fnmadd_ps(_mm_cvtepi32_ps(m4_1), _mm_mul_ps(_mm_set1_ps(r1.dmin), bd4), acc1);
        } else {
            let sum4_0 = hsum4_epi32(
                _mm256_sub_epi32(a0_0, _mm256_madd_epi16(p16_0, bsc0)),
                _mm256_sub_epi32(a0_1, _mm256_madd_epi16(p16_1, bsc0)),
                _mm256_sub_epi32(a0_2, _mm256_madd_epi16(p16_2, bsc0)),
                _mm256_sub_epi32(a0_3, _mm256_madd_epi16(p16_3, bsc0)),
            );
            let sum4_1 = hsum4_epi32(
                _mm256_sub_epi32(a1_0, _mm256_madd_epi16(p16_0, bsc1)),
                _mm256_sub_epi32(a1_1, _mm256_madd_epi16(p16_1, bsc1)),
                _mm256_sub_epi32(a1_2, _mm256_madd_epi16(p16_2, bsc1)),
                _mm256_sub_epi32(a1_3, _mm256_madd_epi16(p16_3, bsc1)),
            );
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_0), _mm_mul_ps(_mm_set1_ps(r0.d), bd4), acc0);
            acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_1), _mm_mul_ps(_mm_set1_ps(r1.d), bd4), acc1);
        }
    }

    _mm_storeu_ps(out0.as_mut_ptr(), acc0);
    _mm_storeu_ps(out1.as_mut_ptr(), acc1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_k_2x1_strip<const HAS_DMIN: bool, const UNIFORM_SC32: bool>(
    u0: &[UnpackedKBlock],
    u1: &[UnpackedKBlock],
    blocks: &[Q8_KBlock],
    sb_start: usize,
    sb_count: usize,
    out0: &mut f32,
    out1: &mut f32,
    first_strip: bool,
) {
    let mut acc0 = if first_strip { 0.0 } else { *out0 };
    let mut acc1 = if first_strip { 0.0 } else { *out1 };
    let bp = blocks.as_ptr().add(sb_start);

    for k in 0..sb_count {
        let r0 = u0.get_unchecked(k);
        let r1 = u1.get_unchecked(k);
        let blk = &*bp.add(k);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        for c in 0..8 {
            let off = c * 32;
            let w0 = _mm256_load_si256(r0.qs.as_ptr().add(off) as *const __m256i);
            let w1 = _mm256_load_si256(r1.qs.as_ptr().add(off) as *const __m256i);
            let s0 = sc_from_pair::<UNIFORM_SC32>(r0, c);
            let s1 = sc_from_pair::<UNIFORM_SC32>(r1, c);
            let x = _mm256_load_si256(blk.qs.as_ptr().add(off) as *const __m256i);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x), s0));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x), s1));
        }
        let p16 = _mm256_packs_epi32(
            _mm256_load_si256(blk.bsums.as_ptr() as *const __m256i),
            _mm256_load_si256(blk.bsums.as_ptr().add(8) as *const __m256i),
        );
        let bias0 = _mm256_madd_epi16(p16, _mm256_load_si256(r0.bsc16.as_ptr() as *const __m256i));
        let bias1 = _mm256_madd_epi16(p16, _mm256_load_si256(r1.bsc16.as_ptr() as *const __m256i));
        let bd = blk.d;
        if HAS_DMIN {
            acc0 = (hsum_epi32(a0) as f32).mul_add(r0.d * bd, acc0);
            acc0 = (-(hsum_epi32(bias0) as f32)).mul_add(r0.dmin * bd, acc0);
            acc1 = (hsum_epi32(a1) as f32).mul_add(r1.d * bd, acc1);
            acc1 = (-(hsum_epi32(bias1) as f32)).mul_add(r1.dmin * bd, acc1);
        } else {
            acc0 = (hsum_epi32(_mm256_sub_epi32(a0, bias0)) as f32).mul_add(r0.d * bd, acc0);
            acc1 = (hsum_epi32(_mm256_sub_epi32(a1, bias1)) as f32).mul_add(r1.d * bd, acc1);
        }
    }
    *out0 = acc0;
    *out1 = acc1;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_k_1x4_strip_avx2<const HAS_DMIN: bool, const UNIFORM_SC32: bool>(
    u0: &[UnpackedKBlock],
    blocks: [&[Q8_KBlock]; 4],
    bsums4: &[PackedBsums4],
    sb_start: usize,
    sb_count: usize,
    out0: &mut [f32],
    first_strip: bool,
) {
    let mut acc0 = if first_strip {
        _mm_setzero_ps()
    } else {
        _mm_loadu_ps(out0.as_ptr())
    };
    let b0p = blocks[0].as_ptr().add(sb_start);
    let b1p = blocks[1].as_ptr().add(sb_start);
    let b2p = blocks[2].as_ptr().add(sb_start);
    let b3p = blocks[3].as_ptr().add(sb_start);

    for k in 0..sb_count {
        let r0 = u0.get_unchecked(k);
        let q0p = (*b0p.add(k)).qs.as_ptr();
        let q1p = (*b1p.add(k)).qs.as_ptr();
        let q2p = (*b2p.add(k)).qs.as_ptr();
        let q3p = (*b3p.add(k)).qs.as_ptr();
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a0_2 = _mm256_setzero_si256();
        let mut a0_3 = _mm256_setzero_si256();
        for c in 0..8 {
            let off = c * 32;
            let w0 = _mm256_load_si256(r0.qs.as_ptr().add(off) as *const __m256i);
            let s0 = sc_from_pair::<UNIFORM_SC32>(r0, c);
            a0_0 = _mm256_add_epi32(a0_0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_load_si256(q0p.add(off) as *const __m256i)), s0));
            a0_1 = _mm256_add_epi32(a0_1, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_load_si256(q1p.add(off) as *const __m256i)), s0));
            a0_2 = _mm256_add_epi32(a0_2, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_load_si256(q2p.add(off) as *const __m256i)), s0));
            a0_3 = _mm256_add_epi32(a0_3, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_load_si256(q3p.add(off) as *const __m256i)), s0));
        }
        let bsc0 = _mm256_load_si256(r0.bsc16.as_ptr() as *const __m256i);
        let bs = bsums4.get_unchecked(k);
        let bd4 = bs.bd4;
        if HAS_DMIN {
            let sum4_0 = hsum4_epi32(a0_0, a0_1, a0_2, a0_3);
            let m4_0 = hsum4_epi32(
                _mm256_madd_epi16(bs.p16[0], bsc0),
                _mm256_madd_epi16(bs.p16[1], bsc0),
                _mm256_madd_epi16(bs.p16[2], bsc0),
                _mm256_madd_epi16(bs.p16[3], bsc0),
            );
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_0), _mm_mul_ps(_mm_set1_ps(r0.d), bd4), acc0);
            acc0 = _mm_fnmadd_ps(_mm_cvtepi32_ps(m4_0), _mm_mul_ps(_mm_set1_ps(r0.dmin), bd4), acc0);
        } else {
            let sum4_0 = hsum4_epi32(
                _mm256_sub_epi32(a0_0, _mm256_madd_epi16(bs.p16[0], bsc0)),
                _mm256_sub_epi32(a0_1, _mm256_madd_epi16(bs.p16[1], bsc0)),
                _mm256_sub_epi32(a0_2, _mm256_madd_epi16(bs.p16[2], bsc0)),
                _mm256_sub_epi32(a0_3, _mm256_madd_epi16(bs.p16[3], bsc0)),
            );
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_0), _mm_mul_ps(_mm_set1_ps(r0.d), bd4), acc0);
        }
    }
    _mm_storeu_ps(out0.as_mut_ptr(), acc0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_k_1x1_strip<const HAS_DMIN: bool, const UNIFORM_SC32: bool>(
    u0: &[UnpackedKBlock],
    blocks: &[Q8_KBlock],
    sb_start: usize,
    sb_count: usize,
    out0: &mut f32,
    first_strip: bool,
) {
    let mut acc0 = if first_strip { 0.0 } else { *out0 };
    let bp = blocks.as_ptr().add(sb_start);
    for k in 0..sb_count {
        let r0 = u0.get_unchecked(k);
        let blk = &*bp.add(k);
        let mut a0 = _mm256_setzero_si256();
        for c in 0..8 {
            let off = c * 32;
            let w0 = _mm256_load_si256(r0.qs.as_ptr().add(off) as *const __m256i);
            let s0 = sc_from_pair::<UNIFORM_SC32>(r0, c);
            let x = _mm256_load_si256(blk.qs.as_ptr().add(off) as *const __m256i);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x), s0));
        }
        let p16 = _mm256_packs_epi32(
            _mm256_load_si256(blk.bsums.as_ptr() as *const __m256i),
            _mm256_load_si256(blk.bsums.as_ptr().add(8) as *const __m256i),
        );
        let bias0 = _mm256_madd_epi16(p16, _mm256_load_si256(r0.bsc16.as_ptr() as *const __m256i));
        let bd = blk.d;
        if HAS_DMIN {
            acc0 = (hsum_epi32(a0) as f32).mul_add(r0.d * bd, acc0);
            acc0 = (-(hsum_epi32(bias0) as f32)).mul_add(r0.dmin * bd, acc0);
        } else {
            acc0 = (hsum_epi32(_mm256_sub_epi32(a0, bias0)) as f32).mul_add(r0.d * bd, acc0);
        }
    }
    *out0 = acc0;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_k_tile_simd<const HAS_DMIN: bool, const UNIFORM_SC32: bool>(
    quant: QuantType,
    tensor_data: &[u8],
    row_stride: usize,
    row_start: usize,
    row_count: usize,
    activations: &[QuantActivation],
    out_rm: &mut [f32],
) {
    let t_count = activations.len();
    let n_blocks = match &activations[0] {
        QuantActivation::Q8_K(b) => b.len(),
        _ => unreachable!(),
    };

    TILE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let need_u = UNPACK_BM * UNPACK_K_STRIP;
        if scratch.k_blocks.len() < need_u {
            scratch.k_blocks.resize(need_u, UnpackedKBlock::ZERO);
        }
        if scratch.k_bsums4.len() < UNPACK_K_STRIP {
            scratch.k_bsums4.resize(UNPACK_K_STRIP, PackedBsums4::zero());
        }
        let TileScratch {
            k_blocks,
            k_bsums4,
            ..
        } = &mut *scratch;

        let mut r_off = 0;
        while r_off < row_count {
            let bm = (row_count - r_off).min(UNPACK_BM);
            let out_tile = &mut out_rm[r_off * t_count..(r_off + bm) * t_count];

            let mut sb_start = 0;
            while sb_start < n_blocks {
                let first_strip = sb_start == 0;
                let sb_count = (n_blocks - sb_start).min(UNPACK_K_STRIP);
                for r in 0..bm {
                    let row_idx = row_start + r_off + r;
                    let row_bytes = &tensor_data[row_idx * row_stride..(row_idx + 1) * row_stride];
                    unpack_k_strip(
                        quant,
                        row_bytes,
                        sb_start,
                        sb_count,
                        &mut k_blocks[r * UNPACK_K_STRIP..(r + 1) * UNPACK_K_STRIP],
                    );
                }

                let mut t0 = 0;
                while t0 + 4 <= t_count {
                    let refs: [&[Q8_KBlock]; 4] =
                        std::array::from_fn(|i| match &activations[t0 + i] {
                            QuantActivation::Q8_K(b) => b.as_slice(),
                            _ => unreachable!(),
                        });
                    precompute_k_bsums4(refs, sb_start, sb_count, k_bsums4);
                    let mut r = 0;
                    while r + 2 <= bm {
                        let (row0_out, rest) =
                            out_tile[r * t_count..(r + 2) * t_count].split_at_mut(t_count);
                        dot_unpacked_k_2x4_strip_avx2::<HAS_DMIN, UNIFORM_SC32>(
                            &k_blocks[r * UNPACK_K_STRIP..],
                            &k_blocks[(r + 1) * UNPACK_K_STRIP..],
                            refs,
                            k_bsums4,
                            sb_start,
                            sb_count,
                            &mut row0_out[t0..t0 + 4],
                            &mut rest[t0..t0 + 4],
                            first_strip,
                        );
                        r += 2;
                    }
                    if r < bm {
                        dot_unpacked_k_1x4_strip_avx2::<HAS_DMIN, UNIFORM_SC32>(
                            &k_blocks[r * UNPACK_K_STRIP..],
                            refs,
                            k_bsums4,
                            sb_start,
                            sb_count,
                            &mut out_tile[r * t_count + t0..r * t_count + t0 + 4],
                            first_strip,
                        );
                    }
                    t0 += 4;
                }
                while t0 < t_count {
                    let b = match &activations[t0] {
                        QuantActivation::Q8_K(b) => b.as_slice(),
                        _ => unreachable!(),
                    };
                    let mut r = 0;
                    while r + 2 <= bm {
                        let (row0_out, rest) =
                            out_tile[r * t_count..(r + 2) * t_count].split_at_mut(t_count);
                        dot_unpacked_k_2x1_strip::<HAS_DMIN, UNIFORM_SC32>(
                            &k_blocks[r * UNPACK_K_STRIP..],
                            &k_blocks[(r + 1) * UNPACK_K_STRIP..],
                            b,
                            sb_start,
                            sb_count,
                            &mut row0_out[t0],
                            &mut rest[t0],
                            first_strip,
                        );
                        r += 2;
                    }
                    if r < bm {
                        dot_unpacked_k_1x1_strip::<HAS_DMIN, UNIFORM_SC32>(
                            &k_blocks[r * UNPACK_K_STRIP..],
                            b,
                            sb_start,
                            sb_count,
                            &mut out_tile[r * t_count + t0],
                            first_strip,
                        );
                    }
                    t0 += 1;
                }
                sb_start += sb_count;
            }
            r_off += bm;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack_q8_vnni_strip(
    row: &[u8],
    b_start: usize,
    b_count: usize,
    dst_ax: &mut [AlignedU8x32],
    dst_d: &mut [f32],
) {
    let wp = row.as_ptr();
    let flip = _mm256_set1_epi8(-128i8);
    for k in 0..b_count {
        let wb = wp.add((b_start + k) * 34);
        *dst_d.get_unchecked_mut(k) = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)]));
        let w = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        _mm256_store_si256(
            dst_ax.get_unchecked_mut(k).0.as_mut_ptr() as *mut __m256i,
            _mm256_xor_si256(w, flip),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack_q8_avx2_strip(
    row: &[u8],
    b_start: usize,
    b_count: usize,
    dst: &mut [UnpackedQ8Block],
) {
    let wp = row.as_ptr();
    for k in 0..b_count {
        let wb = wp.add((b_start + k) * 34);
        let out = dst.get_unchecked_mut(k);
        out.d = cvt_f16_f32(u16::from_le_bytes([*wb, *wb.add(1)]));
        let w = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(w, w);
        _mm256_store_si256(out.w.as_mut_ptr() as *mut __m256i, w);
        _mm256_store_si256(out.ax.as_mut_ptr() as *mut __m256i, ax);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn precompute_q8_neg_bias<const N: usize>(
    blocks: [&[Q8_0Block]; N],
    b_start: usize,
    b_count: usize,
    neg_bias: &mut [__m256i],
) {
    let zero = _mm256_setzero_si256();
    let c128 = _mm256_set1_epi8(-128i8);
    let bptrs: [*const Q8_0Block; N] = std::array::from_fn(|t| blocks[t].as_ptr().add(b_start));
    for k in 0..b_count {
        for t in 0..N {
            let x = _mm256_load_si256((*bptrs[t].add(k)).qs.as_ptr() as *const __m256i);
            let pos = _mm256_dpbusd_avx_epi32(zero, c128, x);
            *neg_bias.get_unchecked_mut(k * N + t) = _mm256_sub_epi32(zero, pos);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_q8_2x4_avx2(
    u0: &[UnpackedQ8Block],
    u1: &[UnpackedQ8Block],
    blocks: [&[Q8_0Block]; 4],
    b_start: usize,
    b_count: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    first_strip: bool,
) {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out0.as_ptr()) };
    let mut acc1 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out1.as_ptr()) };
    let b0p = blocks[0].as_ptr().add(b_start);
    let b1p = blocks[1].as_ptr().add(b_start);
    let b2p = blocks[2].as_ptr().add(b_start);
    let b3p = blocks[3].as_ptr().add(b_start);

    for k in 0..b_count {
        let r0 = u0.get_unchecked(k);
        let r1 = u1.get_unchecked(k);
        let w0 = _mm256_load_si256(r0.w.as_ptr() as *const __m256i);
        let ax0 = _mm256_load_si256(r0.ax.as_ptr() as *const __m256i);
        let w1 = _mm256_load_si256(r1.w.as_ptr() as *const __m256i);
        let ax1 = _mm256_load_si256(r1.ax.as_ptr() as *const __m256i);
        let blk0 = &*b0p.add(k);
        let blk1 = &*b1p.add(k);
        let blk2 = &*b2p.add(k);
        let blk3 = &*b3p.add(k);
        let x0 = _mm256_load_si256(blk0.qs.as_ptr() as *const __m256i);
        let x1 = _mm256_load_si256(blk1.qs.as_ptr() as *const __m256i);
        let x2 = _mm256_load_si256(blk2.qs.as_ptr() as *const __m256i);
        let x3 = _mm256_load_si256(blk3.qs.as_ptr() as *const __m256i);
        let f0_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(x0, w0)), ones16);
        let f0_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(x1, w0)), ones16);
        let f0_2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(x2, w0)), ones16);
        let f0_3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(x3, w0)), ones16);
        let f1_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(x0, w1)), ones16);
        let f1_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(x1, w1)), ones16);
        let f1_2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(x2, w1)), ones16);
        let f1_3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(x3, w1)), ones16);
        let bd4 = _mm_set_ps(blk3.d, blk2.d, blk1.d, blk0.d);
        acc0 = _mm_fmadd_ps(
            _mm_cvtepi32_ps(hsum4_epi32(f0_0, f0_1, f0_2, f0_3)),
            _mm_mul_ps(_mm_set1_ps(r0.d), bd4),
            acc0,
        );
        acc1 = _mm_fmadd_ps(
            _mm_cvtepi32_ps(hsum4_epi32(f1_0, f1_1, f1_2, f1_3)),
            _mm_mul_ps(_mm_set1_ps(r1.d), bd4),
            acc1,
        );
    }
    _mm_storeu_ps(out0.as_mut_ptr(), acc0);
    _mm_storeu_ps(out1.as_mut_ptr(), acc1);
}

/// Zero-VPSIGNB, zero-spill `4x4` `Q8_0` VEX AVX-VNNI kernel using compact 36B/block
/// (`q8_ax` + `q8_d`, 18 KiB L1D footprint) and `hsum4_epi32` (`__m128` accumulators).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_unpacked_q8_4x4_vnni(
    ax_base: &[AlignedU8x32],
    d_base: &[f32],
    blocks: [&[Q8_0Block]; 4],
    neg_bias: &[__m256i],
    b_start: usize,
    b_count: usize,
    out_tile: &mut [f32],
    t_count: usize,
    t0: usize,
    first_strip: bool,
) {
    let mut acc0 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out_tile.as_ptr().add(t0)) };
    let mut acc1 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out_tile.as_ptr().add(t_count + t0)) };
    let mut acc2 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out_tile.as_ptr().add(2 * t_count + t0)) };
    let mut acc3 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out_tile.as_ptr().add(3 * t_count + t0)) };

    let u0 = ax_base.as_ptr();
    let u1 = u0.add(UNPACK_Q8_STRIP);
    let u2 = u0.add(2 * UNPACK_Q8_STRIP);
    let u3 = u0.add(3 * UNPACK_Q8_STRIP);
    let d0 = d_base.as_ptr();
    let d1 = d0.add(UNPACK_Q8_STRIP);
    let d2 = d0.add(2 * UNPACK_Q8_STRIP);
    let d3 = d0.add(3 * UNPACK_Q8_STRIP);
    let b0p = blocks[0].as_ptr().add(b_start);
    let b1p = blocks[1].as_ptr().add(b_start);
    let b2p = blocks[2].as_ptr().add(b_start);
    let b3p = blocks[3].as_ptr().add(b_start);

    for k in 0..b_count {
        let blk0 = &*b0p.add(k);
        let blk1 = &*b1p.add(k);
        let blk2 = &*b2p.add(k);
        let blk3 = &*b3p.add(k);
        let x0 = _mm256_load_si256(blk0.qs.as_ptr() as *const __m256i);
        let x1 = _mm256_load_si256(blk1.qs.as_ptr() as *const __m256i);
        let x2 = _mm256_load_si256(blk2.qs.as_ptr() as *const __m256i);
        let x3 = _mm256_load_si256(blk3.qs.as_ptr() as *const __m256i);
        let nb0 = *neg_bias.get_unchecked(k * 4);
        let nb1 = *neg_bias.get_unchecked(k * 4 + 1);
        let nb2 = *neg_bias.get_unchecked(k * 4 + 2);
        let nb3 = *neg_bias.get_unchecked(k * 4 + 3);
        let bd4 = _mm_set_ps(blk3.d, blk2.d, blk1.d, blk0.d);

        macro_rules! step_row {
            ($up:expr, $dp:expr, $acc:expr) => {{
                let uv = _mm256_load_si256((*$up.add(k)).0.as_ptr() as *const __m256i);
                let h01 = _mm256_hadd_epi32(
                    _mm256_dpbusd_avx_epi32(nb0, uv, x0),
                    _mm256_dpbusd_avx_epi32(nb1, uv, x1),
                );
                let h23 = _mm256_hadd_epi32(
                    _mm256_dpbusd_avx_epi32(nb2, uv, x2),
                    _mm256_dpbusd_avx_epi32(nb3, uv, x3),
                );
                let h0123 = _mm256_hadd_epi32(h01, h23);
                let sum4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1),
                );
                $acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(_mm_set1_ps(*$dp.add(k)), bd4), $acc);
            }};
        }
        step_row!(u0, d0, acc0);
        step_row!(u1, d1, acc1);
        step_row!(u2, d2, acc2);
        step_row!(u3, d3, acc3);
    }

    _mm_storeu_ps(out_tile.as_mut_ptr().add(t0), acc0);
    _mm_storeu_ps(out_tile.as_mut_ptr().add(t_count + t0), acc1);
    _mm_storeu_ps(out_tile.as_mut_ptr().add(2 * t_count + t0), acc2);
    _mm_storeu_ps(out_tile.as_mut_ptr().add(3 * t_count + t0), acc3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_unpacked_q8_2x4_vnni(
    ax0: &[AlignedU8x32],
    d0: &[f32],
    ax1: &[AlignedU8x32],
    d1: &[f32],
    blocks: [&[Q8_0Block]; 4],
    neg_bias: &[__m256i],
    b_start: usize,
    b_count: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    first_strip: bool,
) {
    let mut acc0 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out0.as_ptr()) };
    let mut acc1 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out1.as_ptr()) };
    let b0p = blocks[0].as_ptr().add(b_start);
    let b1p = blocks[1].as_ptr().add(b_start);
    let b2p = blocks[2].as_ptr().add(b_start);
    let b3p = blocks[3].as_ptr().add(b_start);

    for k in 0..b_count {
        let u0v = _mm256_load_si256(ax0.get_unchecked(k).0.as_ptr() as *const __m256i);
        let u1v = _mm256_load_si256(ax1.get_unchecked(k).0.as_ptr() as *const __m256i);
        let blk0 = &*b0p.add(k);
        let blk1 = &*b1p.add(k);
        let blk2 = &*b2p.add(k);
        let blk3 = &*b3p.add(k);
        let x0 = _mm256_load_si256(blk0.qs.as_ptr() as *const __m256i);
        let x1 = _mm256_load_si256(blk1.qs.as_ptr() as *const __m256i);
        let x2 = _mm256_load_si256(blk2.qs.as_ptr() as *const __m256i);
        let x3 = _mm256_load_si256(blk3.qs.as_ptr() as *const __m256i);
        let nb0 = *neg_bias.get_unchecked(k * 4);
        let nb1 = *neg_bias.get_unchecked(k * 4 + 1);
        let nb2 = *neg_bias.get_unchecked(k * 4 + 2);
        let nb3 = *neg_bias.get_unchecked(k * 4 + 3);
        let bd4 = _mm_set_ps(blk3.d, blk2.d, blk1.d, blk0.d);

        let sum4_0 = hsum4_epi32(
            _mm256_dpbusd_avx_epi32(nb0, u0v, x0),
            _mm256_dpbusd_avx_epi32(nb1, u0v, x1),
            _mm256_dpbusd_avx_epi32(nb2, u0v, x2),
            _mm256_dpbusd_avx_epi32(nb3, u0v, x3),
        );
        let sum4_1 = hsum4_epi32(
            _mm256_dpbusd_avx_epi32(nb0, u1v, x0),
            _mm256_dpbusd_avx_epi32(nb1, u1v, x1),
            _mm256_dpbusd_avx_epi32(nb2, u1v, x2),
            _mm256_dpbusd_avx_epi32(nb3, u1v, x3),
        );
        acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_0), _mm_mul_ps(_mm_set1_ps(*d0.get_unchecked(k)), bd4), acc0);
        acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_1), _mm_mul_ps(_mm_set1_ps(*d1.get_unchecked(k)), bd4), acc1);
    }
    _mm_storeu_ps(out0.as_mut_ptr(), acc0);
    _mm_storeu_ps(out1.as_mut_ptr(), acc1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_unpacked_q8_1x4_vnni(
    ax0: &[AlignedU8x32],
    d0: &[f32],
    blocks: [&[Q8_0Block]; 4],
    neg_bias: &[__m256i],
    b_start: usize,
    b_count: usize,
    out0: &mut [f32],
    first_strip: bool,
) {
    let mut acc0 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out0.as_ptr()) };
    let b0p = blocks[0].as_ptr().add(b_start);
    let b1p = blocks[1].as_ptr().add(b_start);
    let b2p = blocks[2].as_ptr().add(b_start);
    let b3p = blocks[3].as_ptr().add(b_start);
    for k in 0..b_count {
        let u0v = _mm256_load_si256(ax0.get_unchecked(k).0.as_ptr() as *const __m256i);
        let blk0 = &*b0p.add(k);
        let blk1 = &*b1p.add(k);
        let blk2 = &*b2p.add(k);
        let blk3 = &*b3p.add(k);
        let sum4 = hsum4_epi32(
            _mm256_dpbusd_avx_epi32(*neg_bias.get_unchecked(k * 4), u0v, _mm256_load_si256(blk0.qs.as_ptr() as *const __m256i)),
            _mm256_dpbusd_avx_epi32(*neg_bias.get_unchecked(k * 4 + 1), u0v, _mm256_load_si256(blk1.qs.as_ptr() as *const __m256i)),
            _mm256_dpbusd_avx_epi32(*neg_bias.get_unchecked(k * 4 + 2), u0v, _mm256_load_si256(blk2.qs.as_ptr() as *const __m256i)),
            _mm256_dpbusd_avx_epi32(*neg_bias.get_unchecked(k * 4 + 3), u0v, _mm256_load_si256(blk3.qs.as_ptr() as *const __m256i)),
        );
        let bd4 = _mm_set_ps(blk3.d, blk2.d, blk1.d, blk0.d);
        acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(_mm_set1_ps(*d0.get_unchecked(k)), bd4), acc0);
    }
    _mm_storeu_ps(out0.as_mut_ptr(), acc0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_q8_1x4_avx2(
    u0: &[UnpackedQ8Block],
    blocks: [&[Q8_0Block]; 4],
    b_start: usize,
    b_count: usize,
    out0: &mut [f32],
    first_strip: bool,
) {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = if first_strip { _mm_setzero_ps() } else { _mm_loadu_ps(out0.as_ptr()) };
    let b0p = blocks[0].as_ptr().add(b_start);
    let b1p = blocks[1].as_ptr().add(b_start);
    let b2p = blocks[2].as_ptr().add(b_start);
    let b3p = blocks[3].as_ptr().add(b_start);
    for k in 0..b_count {
        let r0 = u0.get_unchecked(k);
        let w0 = _mm256_load_si256(r0.w.as_ptr() as *const __m256i);
        let ax0 = _mm256_load_si256(r0.ax.as_ptr() as *const __m256i);
        let blk0 = &*b0p.add(k);
        let blk1 = &*b1p.add(k);
        let blk2 = &*b2p.add(k);
        let blk3 = &*b3p.add(k);
        let sum4 = hsum4_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(blk0.qs.as_ptr() as *const __m256i), w0)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(blk1.qs.as_ptr() as *const __m256i), w0)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(blk2.qs.as_ptr() as *const __m256i), w0)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(blk3.qs.as_ptr() as *const __m256i), w0)), ones16),
        );
        let bd4 = _mm_set_ps(blk3.d, blk2.d, blk1.d, blk0.d);
        acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(_mm_set1_ps(r0.d), bd4), acc0);
    }
    _mm_storeu_ps(out0.as_mut_ptr(), acc0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_unpacked_q8_1x1_vnni(
    ax0: &[AlignedU8x32],
    d0: &[f32],
    blocks: &[Q8_0Block],
    neg_bias: &[__m256i],
    b_start: usize,
    b_count: usize,
    out0: &mut f32,
    first_strip: bool,
) {
    let mut acc0 = if first_strip { 0.0 } else { *out0 };
    let bp = blocks.as_ptr().add(b_start);
    for k in 0..b_count {
        let u0v = _mm256_load_si256(ax0.get_unchecked(k).0.as_ptr() as *const __m256i);
        let blk = &*bp.add(k);
        let x = _mm256_load_si256(blk.qs.as_ptr() as *const __m256i);
        let f = _mm256_dpbusd_avx_epi32(*neg_bias.get_unchecked(k), u0v, x);
        acc0 = (hsum_epi32(f) as f32).mul_add(*d0.get_unchecked(k) * blk.d, acc0);
    }
    *out0 = acc0;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_unpacked_q8_1x1_avx2(
    u0: &[UnpackedQ8Block],
    blocks: &[Q8_0Block],
    b_start: usize,
    b_count: usize,
    out0: &mut f32,
    first_strip: bool,
) {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = if first_strip { 0.0 } else { *out0 };
    let bp = blocks.as_ptr().add(b_start);
    for k in 0..b_count {
        let r0 = u0.get_unchecked(k);
        let w0 = _mm256_load_si256(r0.w.as_ptr() as *const __m256i);
        let ax0 = _mm256_load_si256(r0.ax.as_ptr() as *const __m256i);
        let blk = &*bp.add(k);
        let x = _mm256_load_si256(blk.qs.as_ptr() as *const __m256i);
        let f = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(x, w0)), ones16);
        acc0 = (hsum_epi32(f) as f32).mul_add(r0.d * blk.d, acc0);
    }
    *out0 = acc0;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn eval_q8_rows_4_vnni(
    q8_ax: &[AlignedU8x32],
    q8_d: &[f32],
    bm: usize,
    refs: [&[Q8_0Block]; 4],
    q8_neg_bias: &[__m256i],
    b_start: usize,
    b_count: usize,
    out_tile: &mut [f32],
    t_count: usize,
    t0: usize,
    first_strip: bool,
) {
    let mut r = 0;
    while r + 4 <= bm {
        dot_unpacked_q8_4x4_vnni(
            &q8_ax[r * UNPACK_Q8_STRIP..],
            &q8_d[r * UNPACK_Q8_STRIP..],
            refs,
            q8_neg_bias,
            b_start,
            b_count,
            &mut out_tile[r * t_count..(r + 4) * t_count],
            t_count,
            t0,
            first_strip,
        );
        r += 4;
    }
    while r + 2 <= bm {
        let (row0_out, rest) = out_tile[r * t_count..(r + 2) * t_count].split_at_mut(t_count);
        dot_unpacked_q8_2x4_vnni(
            &q8_ax[r * UNPACK_Q8_STRIP..],
            &q8_d[r * UNPACK_Q8_STRIP..],
            &q8_ax[(r + 1) * UNPACK_Q8_STRIP..],
            &q8_d[(r + 1) * UNPACK_Q8_STRIP..],
            refs,
            q8_neg_bias,
            b_start,
            b_count,
            &mut row0_out[t0..t0 + 4],
            &mut rest[t0..t0 + 4],
            first_strip,
        );
        r += 2;
    }
    if r < bm {
        dot_unpacked_q8_1x4_vnni(
            &q8_ax[r * UNPACK_Q8_STRIP..],
            &q8_d[r * UNPACK_Q8_STRIP..],
            refs,
            q8_neg_bias,
            b_start,
            b_count,
            &mut out_tile[r * t_count + t0..r * t_count + t0 + 4],
            first_strip,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_q8_rows_4_avx2(
    q8_blocks: &[UnpackedQ8Block],
    bm: usize,
    refs: [&[Q8_0Block]; 4],
    b_start: usize,
    b_count: usize,
    out_tile: &mut [f32],
    t_count: usize,
    t0: usize,
    first_strip: bool,
) {
    let mut r = 0;
    while r + 2 <= bm {
        let (row0_out, rest) = out_tile[r * t_count..(r + 2) * t_count].split_at_mut(t_count);
        dot_unpacked_q8_2x4_avx2(
            &q8_blocks[r * UNPACK_Q8_STRIP..],
            &q8_blocks[(r + 1) * UNPACK_Q8_STRIP..],
            refs,
            b_start,
            b_count,
            &mut row0_out[t0..t0 + 4],
            &mut rest[t0..t0 + 4],
            first_strip,
        );
        r += 2;
    }
    if r < bm {
        dot_unpacked_q8_1x4_avx2(
            &q8_blocks[r * UNPACK_Q8_STRIP..],
            refs,
            b_start,
            b_count,
            &mut out_tile[r * t_count + t0..r * t_count + t0 + 4],
            first_strip,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_tile_simd(
    tensor_data: &[u8],
    row_stride: usize,
    row_start: usize,
    row_count: usize,
    activations: &[QuantActivation],
    out_rm: &mut [f32],
    use_vnni: bool,
) {
    let t_count = activations.len();
    let n_blocks = match &activations[0] {
        QuantActivation::Q8_0(b) => b.len(),
        _ => unreachable!(),
    };

    TILE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let need_u = UNPACK_BM * UNPACK_Q8_STRIP;
        if use_vnni {
            if scratch.q8_ax.len() < need_u {
                scratch.q8_ax.resize(need_u, AlignedU8x32::ZERO);
            }
            if scratch.q8_d.len() < need_u {
                scratch.q8_d.resize(need_u, 0.0);
            }
            let need_nb = UNPACK_Q8_STRIP * 4;
            if scratch.q8_neg_bias.len() < need_nb {
                scratch.q8_neg_bias.resize(need_nb, _mm256_setzero_si256());
            }
        } else if scratch.q8_blocks.len() < need_u {
            scratch.q8_blocks.resize(need_u, UnpackedQ8Block::ZERO);
        }
        let TileScratch {
            q8_blocks,
            q8_ax,
            q8_d,
            q8_neg_bias,
            ..
        } = &mut *scratch;

        let mut r_off = 0;
        while r_off < row_count {
            let bm = (row_count - r_off).min(UNPACK_BM);
            let out_tile = &mut out_rm[r_off * t_count..(r_off + bm) * t_count];

            let mut b_start = 0;
            while b_start < n_blocks {
                let first_strip = b_start == 0;
                let b_count = (n_blocks - b_start).min(UNPACK_Q8_STRIP);
                for r in 0..bm {
                    let row_idx = row_start + r_off + r;
                    let row_bytes = &tensor_data[row_idx * row_stride..(row_idx + 1) * row_stride];
                    if use_vnni {
                        unpack_q8_vnni_strip(
                            row_bytes,
                            b_start,
                            b_count,
                            &mut q8_ax[r * UNPACK_Q8_STRIP..(r + 1) * UNPACK_Q8_STRIP],
                            &mut q8_d[r * UNPACK_Q8_STRIP..(r + 1) * UNPACK_Q8_STRIP],
                        );
                    } else {
                        unpack_q8_avx2_strip(
                            row_bytes,
                            b_start,
                            b_count,
                            &mut q8_blocks[r * UNPACK_Q8_STRIP..(r + 1) * UNPACK_Q8_STRIP],
                        );
                    }
                }

                let mut t0 = 0;
                while t0 + 4 <= t_count {
                    let refs: [&[Q8_0Block]; 4] =
                        std::array::from_fn(|i| match &activations[t0 + i] {
                            QuantActivation::Q8_0(b) => b.as_slice(),
                            _ => unreachable!(),
                        });
                    if use_vnni {
                        precompute_q8_neg_bias::<4>(refs, b_start, b_count, q8_neg_bias);
                        eval_q8_rows_4_vnni(
                            q8_ax,
                            q8_d,
                            bm,
                            refs,
                            q8_neg_bias,
                            b_start,
                            b_count,
                            out_tile,
                            t_count,
                            t0,
                            first_strip,
                        );
                    } else {
                        eval_q8_rows_4_avx2(
                            q8_blocks,
                            bm,
                            refs,
                            b_start,
                            b_count,
                            out_tile,
                            t_count,
                            t0,
                            first_strip,
                        );
                    }
                    t0 += 4;
                }
                while t0 < t_count {
                    let b = match &activations[t0] {
                        QuantActivation::Q8_0(b) => b.as_slice(),
                        _ => unreachable!(),
                    };
                    if use_vnni {
                        precompute_q8_neg_bias::<1>([b], b_start, b_count, q8_neg_bias);
                        for r in 0..bm {
                            dot_unpacked_q8_1x1_vnni(
                                &q8_ax[r * UNPACK_Q8_STRIP..],
                                &q8_d[r * UNPACK_Q8_STRIP..],
                                b,
                                q8_neg_bias,
                                b_start,
                                b_count,
                                &mut out_tile[r * t_count + t0],
                                first_strip,
                            );
                        }
                    } else {
                        for r in 0..bm {
                            dot_unpacked_q8_1x1_avx2(
                                &q8_blocks[r * UNPACK_Q8_STRIP..],
                                b,
                                b_start,
                                b_count,
                                &mut out_tile[r * t_count + t0],
                                first_strip,
                            );
                        }
                    }
                    t0 += 1;
                }
                b_start += b_count;
            }
            r_off += bm;
        }
    });
}

/// Evaluates `row_count` consecutive rows starting at `row_start` against all `T`
/// activations, writing row-major `[row_count][T]` into `out_rm`.
/// For `T >= 8` on AVX2+, unpacks tiles of 16 rows x K-strip once into L1/L2 and
/// iterates outer over 4-token blocks so 4 activations stay L1D-hot across all 16 rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_activated_rows_all(
    quant: QuantType,
    tensor_data: &[u8],
    row_stride: usize,
    row_start: usize,
    row_count: usize,
    inputs: &[f32],
    cols: usize,
    activations: &[QuantActivation],
    out_rm: &mut [f32],
) -> Result<()> {
    let t_count = activations.len();
    debug_assert_eq!(out_rm.len(), row_count * t_count);
    if row_count == 0 || t_count == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if t_count >= 8 {
        let level = simd_level();
        if level != SimdLevel::Scalar {
            match &activations[0] {
                QuantActivation::Q8_0(b) => {
                    if quant != QuantType::Q8_0 || row_stride != b.len() * 34 {
                        bail!("invalid Q8_0 activated dot");
                    }
                    unsafe {
                        dot_q8_tile_simd(
                            tensor_data,
                            row_stride,
                            row_start,
                            row_count,
                            activations,
                            out_rm,
                            level == SimdLevel::Avx2Vnni,
                        );
                    }
                    return Ok(());
                }
                QuantActivation::Q8_K(b) => {
                    if row_stride != b.len() * quant.block_bytes() {
                        bail!("invalid {quant} activated dot size");
                    }
                    unsafe {
                        match quant {
                            QuantType::Q4_K => dot_k_tile_simd::<true, true>(
                                quant,
                                tensor_data,
                                row_stride,
                                row_start,
                                row_count,
                                activations,
                                out_rm,
                            ),
                            QuantType::IQ3_S => dot_k_tile_simd::<false, true>(
                                quant,
                                tensor_data,
                                row_stride,
                                row_start,
                                row_count,
                                activations,
                                out_rm,
                            ),
                            QuantType::Q6_K | QuantType::IQ2_S => dot_k_tile_simd::<false, false>(
                                quant,
                                tensor_data,
                                row_stride,
                                row_start,
                                row_count,
                                activations,
                                out_rm,
                            ),
                            other => bail!("no Q8_K dot kernel for {other}"),
                        }
                    }
                    return Ok(());
                }
                QuantActivation::F32 => {}
            }
        }
    }

    let mut t0 = 0;
    while t0 + 4 <= t_count {
        let mut r = 0;
        while r + 2 <= row_count {
            let r0 = row_start + r;
            let row0 = &tensor_data[r0 * row_stride..(r0 + 1) * row_stride];
            let row1 = &tensor_data[(r0 + 1) * row_stride..(r0 + 2) * row_stride];
            let vals = dot_activated_2x4(quant, row0, row1, inputs, cols, activations, t0)?;
            out_rm[r * t_count + t0..r * t_count + t0 + 4].copy_from_slice(&vals[0]);
            out_rm[(r + 1) * t_count + t0..(r + 1) * t_count + t0 + 4].copy_from_slice(&vals[1]);
            r += 2;
        }
        if r < row_count {
            let r0 = row_start + r;
            let row0 = &tensor_data[r0 * row_stride..(r0 + 1) * row_stride];
            let vals = dot_activated_4(quant, row0, inputs, cols, activations, t0)?;
            out_rm[r * t_count + t0..r * t_count + t0 + 4].copy_from_slice(&vals);
        }
        t0 += 4;
    }
    while t0 < t_count {
        let inp = &inputs[t0 * cols..(t0 + 1) * cols];
        let act = &activations[t0];
        let mut r = 0;
        while r + 2 <= row_count {
            let r0 = row_start + r;
            let row0 = &tensor_data[r0 * row_stride..(r0 + 1) * row_stride];
            let row1 = &tensor_data[(r0 + 1) * row_stride..(r0 + 2) * row_stride];
            let vals = dot_activated_2x1(quant, row0, row1, inp, act)?;
            out_rm[r * t_count + t0] = vals[0];
            out_rm[(r + 1) * t_count + t0] = vals[1];
            r += 2;
        }
        if r < row_count {
            let r0 = row_start + r;
            let row0 = &tensor_data[r0 * row_stride..(r0 + 1) * row_stride];
            out_rm[r * t_count + t0] = dot_activated(quant, row0, inp, act)?;
        }
        t0 += 1;
    }
    Ok(())
}

/// Fused batched `silu(gate(x)) * up(x)` writing row-major `[row_count][T]` into `out_rm`.
/// Evaluates full `BM=16` sequential tiles for `gate` and `up`, then runs AVX2 `silu_mul_in_place`
/// while both L2-resident row chunks are hot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_activated_gate_up_silu_all(
    gq: QuantType,
    g_data: &[u8],
    g_stride: usize,
    uq: QuantType,
    u_data: &[u8],
    u_stride: usize,
    row_start: usize,
    row_count: usize,
    inputs: &[f32],
    cols: usize,
    acts_gate: &[QuantActivation],
    acts_up: &[QuantActivation],
    out_rm: &mut [f32],
) -> Result<()> {
    let t_count = acts_gate.len();
    debug_assert_eq!(out_rm.len(), row_count * t_count);
    if row_count == 0 || t_count == 0 {
        return Ok(());
    }
    let need = row_count * t_count;
    FALLBACK_UP_SCRATCH.with(|cell| -> Result<()> {
        let mut up_buf = cell.borrow_mut();
        if up_buf.len() < need {
            up_buf.resize(need, 0.0);
        }
        let u_slice = &mut up_buf[..need];
        dot_activated_rows_all(
            gq, g_data, g_stride, row_start, row_count, inputs, cols, acts_gate, out_rm,
        )?;
        dot_activated_rows_all(
            uq, u_data, u_stride, row_start, row_count, inputs, cols, acts_up, u_slice,
        )?;
        silu_mul_in_place(out_rm, u_slice);
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Public crate dispatchers (1x1, 2x1, 1x4, 2x4)
// ---------------------------------------------------------------------------

pub(crate) fn dot_activated(
    quant: QuantType,
    bytes: &[u8],
    input: &[f32],
    activation: &QuantActivation,
) -> Result<f32> {
    match activation {
        QuantActivation::F32 => dot_row(quant, bytes, input),
        QuantActivation::Q8_0(blocks) => Ok(dot_q8_0_n::<1>(quant, bytes, [blocks.as_slice()])?[0]),
        QuantActivation::Q8_K(blocks) => match quant {
            QuantType::Q4_K => Ok(dot_q4_k_n::<1>(bytes, [blocks.as_slice()])?[0]),
            QuantType::Q6_K => Ok(dot_q6_k_n::<1>(bytes, [blocks.as_slice()])?[0]),
            QuantType::IQ2_S => Ok(dot_iq2_s_n::<1>(bytes, [blocks.as_slice()])?[0]),
            QuantType::IQ3_S => Ok(dot_iq3_s_n::<1>(bytes, [blocks.as_slice()])?[0]),
            other => bail!("no Q8_K dot kernel for {other}"),
        },
    }
}

pub(crate) fn dot_activated_2x1(
    quant: QuantType,
    row0: &[u8],
    row1: &[u8],
    input: &[f32],
    activation: &QuantActivation,
) -> Result<[f32; 2]> {
    match activation {
        QuantActivation::F32 => Ok([dot_row(quant, row0, input)?, dot_row(quant, row1, input)?]),
        QuantActivation::Q8_0(blocks) => {
            let v = dot_q8_0_2xn::<1>(quant, row0, row1, [blocks.as_slice()])?;
            Ok([v[0][0], v[1][0]])
        }
        QuantActivation::Q8_K(blocks) => {
            let v = match quant {
                QuantType::Q4_K => dot_q4_k_2xn::<1>(row0, row1, [blocks.as_slice()])?,
                QuantType::Q6_K => dot_q6_k_2xn::<1>(row0, row1, [blocks.as_slice()])?,
                QuantType::IQ2_S => dot_iq2_s_2xn::<1>(row0, row1, [blocks.as_slice()])?,
                QuantType::IQ3_S => dot_iq3_s_2xn::<1>(row0, row1, [blocks.as_slice()])?,
                other => bail!("no Q8_K dot kernel for {other}"),
            };
            Ok([v[0][0], v[1][0]])
        }
    }
}

pub(crate) fn dot_activated_4(
    quant: QuantType,
    bytes: &[u8],
    inputs: &[f32],
    cols: usize,
    activations: &[QuantActivation],
    offset: usize,
) -> Result<[f32; 4]> {
    match &activations[offset] {
        QuantActivation::F32 => {
            let mut out = [0.0f32; 4];
            for t in 0..4 {
                let start = (offset + t) * cols;
                out[t] = dot_row(quant, bytes, &inputs[start..start + cols])?;
            }
            Ok(out)
        }
        QuantActivation::Q8_0(_) => {
            let refs: [&[Q8_0Block]; 4] = std::array::from_fn(|t| match &activations[offset + t] {
                QuantActivation::Q8_0(b) => b.as_slice(),
                _ => unreachable!("activation quant mismatch"),
            });
            dot_q8_0_n::<4>(quant, bytes, refs)
        }
        QuantActivation::Q8_K(_) => {
            let refs: [&[Q8_KBlock]; 4] = std::array::from_fn(|t| match &activations[offset + t] {
                QuantActivation::Q8_K(b) => b.as_slice(),
                _ => unreachable!("activation quant mismatch"),
            });
            match quant {
                QuantType::Q4_K => dot_q4_k_n::<4>(bytes, refs),
                QuantType::Q6_K => dot_q6_k_n::<4>(bytes, refs),
                QuantType::IQ2_S => dot_iq2_s_n::<4>(bytes, refs),
                QuantType::IQ3_S => dot_iq3_s_n::<4>(bytes, refs),
                other => bail!("no Q8_K dot kernel for {other}"),
            }
        }
    }
}

pub(crate) fn dot_activated_2x4(
    quant: QuantType,
    row0: &[u8],
    row1: &[u8],
    inputs: &[f32],
    cols: usize,
    activations: &[QuantActivation],
    offset: usize,
) -> Result<[[f32; 4]; 2]> {
    match &activations[offset] {
        QuantActivation::F32 => {
            let mut out = [[0.0f32; 4]; 2];
            for t in 0..4 {
                let start = (offset + t) * cols;
                let inp = &inputs[start..start + cols];
                out[0][t] = dot_row(quant, row0, inp)?;
                out[1][t] = dot_row(quant, row1, inp)?;
            }
            Ok(out)
        }
        QuantActivation::Q8_0(_) => {
            let refs: [&[Q8_0Block]; 4] = std::array::from_fn(|t| match &activations[offset + t] {
                QuantActivation::Q8_0(b) => b.as_slice(),
                _ => unreachable!("activation quant mismatch"),
            });
            dot_q8_0_2xn::<4>(quant, row0, row1, refs)
        }
        QuantActivation::Q8_K(_) => {
            let refs: [&[Q8_KBlock]; 4] = std::array::from_fn(|t| match &activations[offset + t] {
                QuantActivation::Q8_K(b) => b.as_slice(),
                _ => unreachable!("activation quant mismatch"),
            });
            match quant {
                QuantType::Q4_K => dot_q4_k_2xn::<4>(row0, row1, refs),
                QuantType::Q6_K => dot_q6_k_2xn::<4>(row0, row1, refs),
                QuantType::IQ2_S => dot_iq2_s_2xn::<4>(row0, row1, refs),
                QuantType::IQ3_S => dot_iq3_s_2xn::<4>(row0, row1, refs),
                other => bail!("no Q8_K dot kernel for {other}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::quant::dequantize_block as ref_dequant;

    fn scalar_dot(quant: QuantType, bytes: &[u8], x: &[f32]) -> f32 {
        let mut block = [0.0f32; 256];
        let mut sum = 0.0f32;
        for (index, values) in x.chunks_exact(quant.block_len()).enumerate() {
            let start = index * quant.block_bytes();
            ref_dequant(
                quant,
                &bytes[start..start + quant.block_bytes()],
                &mut block[..quant.block_len()],
            )
            .unwrap();
            for j in 0..quant.block_len() {
                sum += block[j] * values[j];
            }
        }
        sum
    }

    #[test]
    fn vector_helpers_match_scalar() {
        let a_f32: Vec<f32> = (0..131)
            .map(|i| ((i * 31 % 201) as f32 - 100.0) / 7.0)
            .collect();
        let a_bytes: Vec<u8> = a_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b: Vec<f32> = (0..131).map(|i| (i % 17) as f32 - 8.0).collect();

        let expected_dot = dot_f32_bytes_scalar(&a_bytes, &b);
        assert!((dot_f32_bytes(&a_bytes, &b) - expected_dot).abs() < 1e-3);
        assert!((dot_f32_slices(&a_f32, &b) - dot_f32_slices_scalar(&a_f32, &b)).abs() < 1e-3);

        let mut out1 = vec![1.25f32; 131];
        let mut out2 = out1.clone();
        axpy_f32_scalar(&mut out1, 0.375, &b);
        axpy_f32(&mut out2, 0.375, &b);
        for (x, y) in out1.iter().zip(&out2) {
            assert!((x - y).abs() < 1e-5);
        }

        let mut add1 = a_f32.clone();
        let mut add2 = a_f32.clone();
        add_assign_f32_scalar(&mut add1, &b);
        add_assign_f32(&mut add2, &b);
        for (x, y) in add1.iter().zip(&add2) {
            assert!((x - y).abs() < 1e-6);
        }

        let mut norm_out = vec![0.0f32; 131];
        rms_norm_f32(&a_f32, &b, 1e-5, &mut norm_out);
        let sum: f32 = a_f32.iter().map(|v| v * v).sum();
        let inv = 1.0 / (sum / a_f32.len() as f32 + 1e-5).sqrt();
        for (i, v) in norm_out.iter().enumerate() {
            assert!((v - a_f32[i] * inv * b[i]).abs() < 1e-4);
        }

        let mut ip = a_f32.clone();
        rms_norm_in_place_f32(&mut ip, &b, 1e-5);
        for (x, y) in ip.iter().zip(&norm_out) {
            assert!((x - y).abs() < 1e-4);
        }

        let head_dim = 128;
        let heads = 4;
        let cos: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).cos()).collect();
        let sin: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut v_simd: Vec<f32> = (0..heads * head_dim)
            .map(|i| ((i * 19 % 97) as f32 - 48.0) / 11.0)
            .collect();
        let mut v_ref = v_simd.clone();
        rope_apply_lut(&mut v_simd, heads, head_dim, &cos, &sin);
        for h in 0..heads {
            let base = h * head_dim;
            for i in 0..64 {
                let l = v_ref[base + i];
                let r = v_ref[base + i + 64];
                v_ref[base + i] = l * cos[i] - r * sin[i];
                v_ref[base + i + 64] = r * cos[i] + l * sin[i];
            }
        }
        for (x, y) in v_simd.iter().zip(&v_ref) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn f32_f16_dot_row_matches_scalar() {
        let x: Vec<f32> = (0..64).map(|i| ((i * 7) % 31) as f32 / 4.0 - 4.0).collect();
        let f32_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(
            (dot_row(QuantType::F32, &f32_bytes, &x).unwrap()
                - scalar_dot(QuantType::F32, &f32_bytes, &x))
            .abs()
                < 1e-4
        );
        let f16_bytes: Vec<u8> = x
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        assert!(
            (dot_row(QuantType::F16, &f16_bytes, &x).unwrap()
                - scalar_dot(QuantType::F16, &f16_bytes, &x))
            .abs()
                < 1e-3
        );
    }

    #[test]
    fn quantization_matches_scalar_including_edge_cases() {
        let mut input: Vec<f32> = (0..512)
            .map(|i| (((i * 37) % 201) as f32 - 100.0) / 13.0)
            .collect();
        let mut edge = vec![0.0f32; 512];
        edge[0] = 127.0;
        edge[1] = 0.5;
        edge[2] = 1.5;
        edge[3] = 2.5;
        edge[4] = -0.5;
        edge[5] = -1.5;
        edge[6] = -127.0;
        edge[7] = 126.5;
        edge[8] = 0.49999997;
        edge[9] = -0.49999997;
        input.extend_from_slice(&edge);

        for quant in [
            QuantType::Q8_0,
            QuantType::Q4_K,
            QuantType::Q6_K,
            QuantType::IQ2_S,
            QuantType::IQ3_S,
        ] {
            let expected = scalar_quantize(&input, quant).unwrap();
            let actual = quantize_activation(&input, quant).unwrap();
            match (&expected, &actual) {
                (QuantActivation::Q8_0(e), QuantActivation::Q8_0(a)) => {
                    assert_eq!(e.len(), a.len());
                    for (eb, ab) in e.iter().zip(a) {
                        assert_eq!(eb.qs, ab.qs, "Q8_0 qs mismatch");
                        assert_eq!(eb.d.to_bits(), ab.d.to_bits(), "Q8_0 d mismatch");
                    }
                }
                (QuantActivation::Q8_K(e), QuantActivation::Q8_K(a)) => {
                    assert_eq!(e.len(), a.len());
                    for (eb, ab) in e.iter().zip(a) {
                        assert_eq!(eb.qs, ab.qs, "Q8_K qs mismatch");
                        assert_eq!(eb.bsums, ab.bsums, "Q8_K bsums mismatch");
                        assert!((eb.d - ab.d).abs() < 1e-6);
                    }
                }
                _ => panic!("activation type mismatch"),
            }
        }
    }

    #[test]
    fn q8_0_2x4_and_2x1_match_scalar_including_min_i8() {
        let blocks = 3;
        let cols = blocks * 32;
        let mut row0 = vec![0u8; blocks * 34];
        let mut row1 = vec![0u8; blocks * 34];
        for b in 0..blocks {
            row0[b * 34..b * 34 + 2].copy_from_slice(
                &half::f16::from_f32(0.03125 * (b + 1) as f32)
                    .to_bits()
                    .to_le_bytes(),
            );
            row1[b * 34..b * 34 + 2].copy_from_slice(
                &half::f16::from_f32(0.0625 * (b + 1) as f32)
                    .to_bits()
                    .to_le_bytes(),
            );
            for j in 0..32 {
                row0[b * 34 + 2 + j] = if j % 7 == 0 {
                    0x80
                } else {
                    ((j * 11 + b * 7) % 256) as u8
                };
                row1[b * 34 + 2 + j] = if j % 5 == 0 {
                    0x80
                } else {
                    ((j * 19 + b * 13 + 3) % 256) as u8
                };
            }
        }
        let mut inputs = vec![0.0f32; 4 * cols];
        let mut acts = Vec::with_capacity(4);
        for t in 0..4 {
            for j in 0..cols {
                inputs[t * cols + j] = ((j * 17 + t * 13) % 251) as f32 / 8.0 - 15.0;
            }
            acts.push(quantize_activation(&inputs[t * cols..(t + 1) * cols], QuantType::Q8_0).unwrap());
        }
        let r2x4 = dot_activated_2x4(QuantType::Q8_0, &row0, &row1, &inputs, cols, &acts, 0).unwrap();
        let r1x4_0 = dot_activated_4(QuantType::Q8_0, &row0, &inputs, cols, &acts, 0).unwrap();
        for t in 0..4 {
            let refs = match &acts[t] {
                QuantActivation::Q8_0(b) => b.as_slice(),
                _ => unreachable!(),
            };
            let e0 = dot_q8_0_scalar(QuantType::Q8_0, &row0, refs).unwrap();
            let e1 = dot_q8_0_scalar(QuantType::Q8_0, &row1, refs).unwrap();
            let r2x1 = dot_activated_2x1(
                QuantType::Q8_0,
                &row0,
                &row1,
                &inputs[t * cols..(t + 1) * cols],
                &acts[t],
            )
            .unwrap();
            assert!((r2x4[0][t] - e0).abs() < 1e-3);
            assert!((r2x4[1][t] - e1).abs() < 1e-3);
            assert!((r1x4_0[t] - e0).abs() < 1e-3);
            assert!((r2x1[0] - e0).abs() < 1e-3);
            assert!((r2x1[1] - e1).abs() < 1e-3);
        }

        // Also test 2D cache-tiled dot_activated_rows_all with T = 13 and 3 rows (odd count!)
        let t_big = 13;
        let mut big_in = vec![0.0f32; t_big * cols];
        let mut big_acts = Vec::with_capacity(t_big);
        for t in 0..t_big {
            for j in 0..cols {
                big_in[t * cols + j] = ((j * 17 + t * 19) % 251) as f32 / 8.0 - 15.0;
            }
            big_acts.push(quantize_activation(&big_in[t * cols..(t + 1) * cols], QuantType::Q8_0).unwrap());
        }
        let mut mat = Vec::with_capacity(3 * row0.len());
        mat.extend_from_slice(&row0);
        mat.extend_from_slice(&row1);
        mat.extend_from_slice(&row0);
        let mut out_rm = vec![0.0f32; 3 * t_big];
        dot_activated_rows_all(
            QuantType::Q8_0,
            &mat,
            row0.len(),
            0,
            3,
            &big_in,
            cols,
            &big_acts,
            &mut out_rm,
        )
        .unwrap();
        for t in 0..t_big {
            let refs = match &big_acts[t] {
                QuantActivation::Q8_0(b) => b.as_slice(),
                _ => unreachable!(),
            };
            let e0 = dot_q8_0_scalar(QuantType::Q8_0, &row0, refs).unwrap();
            let e1 = dot_q8_0_scalar(QuantType::Q8_0, &row1, refs).unwrap();
            assert!((out_rm[t] - e0).abs() < 1e-3, "q8_0 rows_all r0 t{t}");
            assert!((out_rm[t_big + t] - e1).abs() < 1e-3, "q8_0 rows_all r1 t{t}");
            assert!((out_rm[2 * t_big + t] - e0).abs() < 1e-3, "q8_0 rows_all r2 t{t}");
        }
    }

    #[test]
    fn k_and_iq_2x4_and_2x1_match_scalar() {
        let blocks = 2;
        let cols = blocks * 256;
        let mut inputs = vec![0.0f32; 4 * cols];
        let mut acts = Vec::with_capacity(4);
        for t in 0..4 {
            for j in 0..cols {
                inputs[t * cols + j] = (((j * 23 + t * 31) % 101) as f32 - 50.0) / 16.0;
            }
            acts.push(quantize_activation(&inputs[t * cols..(t + 1) * cols], QuantType::Q4_K).unwrap());
        }

        let cases: [(QuantType, usize, fn(&[u8], &[Q8_KBlock]) -> Result<f32>); 4] = [
            (QuantType::Q4_K, 144, dot_q4_k_scalar),
            (QuantType::Q6_K, 210, dot_q6_k_scalar),
            (QuantType::IQ2_S, 82, dot_iq2_s_scalar),
            (QuantType::IQ3_S, 110, dot_iq3_s_scalar),
        ];

        for (quant, block_bytes, scalar_fn) in cases {
            let make_row = |seed: usize| -> Vec<u8> {
                let mut bytes = vec![0u8; blocks * block_bytes];
                for b in 0..blocks {
                    let o = b * block_bytes;
                    for i in 0..block_bytes {
                        bytes[o + i] = ((i * (17 + seed) + b * 29 + 7 * seed) % 256) as u8;
                    }
                    if quant == QuantType::Q6_K {
                        bytes[o + 208..o + 210]
                            .copy_from_slice(&half::f16::from_f32(0.03125).to_bits().to_le_bytes());
                    } else {
                        bytes[o..o + 2]
                            .copy_from_slice(&half::f16::from_f32(0.125).to_bits().to_le_bytes());
                        if quant == QuantType::Q4_K {
                            bytes[o + 2..o + 4]
                                .copy_from_slice(&half::f16::from_f32(0.0625).to_bits().to_le_bytes());
                        }
                    }
                }
                bytes
            };
            let row0 = make_row(1);
            let row1 = make_row(3);
            let r2x4 = dot_activated_2x4(quant, &row0, &row1, &inputs, cols, &acts, 0).unwrap();
            let r1x4_0 = dot_activated_4(quant, &row0, &inputs, cols, &acts, 0).unwrap();
            for t in 0..4 {
                let refs = match &acts[t] {
                    QuantActivation::Q8_K(b) => b.as_slice(),
                    _ => unreachable!(),
                };
                let e0 = scalar_fn(&row0, refs).unwrap();
                let e1 = scalar_fn(&row1, refs).unwrap();
                let r2x1 = dot_activated_2x1(
                    quant,
                    &row0,
                    &row1,
                    &inputs[t * cols..(t + 1) * cols],
                    &acts[t],
                )
                .unwrap();
                assert!((r2x4[0][t] - e0).abs() < 1e-3, "{quant} 2x4 r0 t{t}");
                assert!((r2x4[1][t] - e1).abs() < 1e-3, "{quant} 2x4 r1 t{t}");
                assert!((r1x4_0[t] - e0).abs() < 1e-3, "{quant} 1x4 t{t}");
                assert!((r2x1[0] - e0).abs() < 1e-3, "{quant} 2x1 r0 t{t}");
                assert!((r2x1[1] - e1).abs() < 1e-3, "{quant} 2x1 r1 t{t}");
            }

            // Exercise K-stripped L1-unpacked path (T = 13 >= 8, 18 super-blocks > UNPACK_K_STRIP=16)
            let big_blocks = 18;
            let big_cols = big_blocks * 256;
            let t_big = 13;
            let make_big_row = |seed: usize| -> Vec<u8> {
                let mut bytes = vec![0u8; big_blocks * block_bytes];
                for b in 0..big_blocks {
                    let o = b * block_bytes;
                    for i in 0..block_bytes {
                        bytes[o + i] = ((i * (13 + seed) + b * 29 + 5 * seed) % 256) as u8;
                    }
                    if quant == QuantType::Q6_K {
                        bytes[o + 208..o + 210]
                            .copy_from_slice(&half::f16::from_f32(0.03125).to_bits().to_le_bytes());
                    } else {
                        bytes[o..o + 2]
                            .copy_from_slice(&half::f16::from_f32(0.125).to_bits().to_le_bytes());
                        if quant == QuantType::Q4_K {
                            bytes[o + 2..o + 4]
                                .copy_from_slice(&half::f16::from_f32(0.0625).to_bits().to_le_bytes());
                        }
                    }
                }
                bytes
            };
            let br0 = make_big_row(2);
            let br1 = make_big_row(5);
            let mut mat = Vec::with_capacity(3 * br0.len());
            mat.extend_from_slice(&br0);
            mat.extend_from_slice(&br1);
            mat.extend_from_slice(&br0);
            let mut big_in = vec![0.0f32; t_big * big_cols];
            let mut big_acts = Vec::with_capacity(t_big);
            for t in 0..t_big {
                for j in 0..big_cols {
                    big_in[t * big_cols + j] = (((j * 23 + t * 31) % 101) as f32 - 50.0) / 16.0;
                }
                big_acts.push(quantize_activation(&big_in[t * big_cols..(t + 1) * big_cols], quant).unwrap());
            }
            let mut out_rm = vec![0.0f32; 3 * t_big];
            dot_activated_rows_all(
                quant,
                &mat,
                br0.len(),
                0,
                3,
                &big_in,
                big_cols,
                &big_acts,
                &mut out_rm,
            )
            .unwrap();
            for t in 0..t_big {
                let refs = match &big_acts[t] {
                    QuantActivation::Q8_K(b) => b.as_slice(),
                    _ => unreachable!(),
                };
                let e0 = scalar_fn(&br0, refs).unwrap();
                let e1 = scalar_fn(&br1, refs).unwrap();
                assert!((out_rm[t] - e0).abs() < 5e-3, "{quant} rows_all r0 t{t}: {} vs {e0}", out_rm[t]);
                assert!((out_rm[t_big + t] - e1).abs() < 5e-3, "{quant} rows_all r1 t{t}: {} vs {e1}", out_rm[t_big + t]);
                assert!((out_rm[2 * t_big + t] - e0).abs() < 5e-3, "{quant} rows_all r2 t{t}");
            }
            let mut fused_rm = vec![0.0f32; 3 * t_big];
            dot_activated_gate_up_silu_all(
                quant,
                &mat,
                br0.len(),
                quant,
                &mat,
                br0.len(),
                0,
                3,
                &big_in,
                big_cols,
                &big_acts,
                &big_acts,
                &mut fused_rm,
            )
            .unwrap();
            for i in 0..3 * t_big {
                let g = out_rm[i];
                let expected = (g / (1.0 + (-g).exp())) * g;
                assert!(
                    (fused_rm[i] - expected).abs() < 1e-4 * expected.abs().max(1.0),
                    "{quant} fused gate_up i={i}: {} vs {expected}",
                    fused_rm[i]
                );
            }
        }
    }

    #[test]
    fn silu_mul_and_block_quantize_match_scalar() {
        let mut gate: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.5).collect();
        gate.extend_from_slice(&[-120.0, -88.0, -87.68, -87.3, 87.3, 88.0, 120.0]);
        let up: Vec<f32> = (0..gate.len()).map(|i| ((i * 13 % 41) as f32 - 20.0) * 0.1).collect();
        let expected: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        silu_mul_in_place(&mut gate, &up);
        for (i, (&got, &exp)) in gate.iter().zip(&expected).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5 * exp.abs().max(1.0),
                "silu_mul mismatch at {i}: got={got}, exp={exp}"
            );
        }

        let vals256: [f32; 256] =
            std::array::from_fn(|i| (((i * 37) % 199) as f32 - 99.0) * 0.07);
        let mut got_k = Q8_KBlock::ZERO;
        quantize_q8_k_block_into(&vals256, &mut got_k);
        let ref_k = quantize_q8_k_block_scalar(&vals256);
        assert_eq!(got_k.qs, ref_k.qs);
        assert_eq!(got_k.bsums, ref_k.bsums);
        assert_eq!(got_k.d, ref_k.d);

        let vals32: [f32; 32] = std::array::from_fn(|i| (((i * 29) % 97) as f32 - 48.0) * 0.13);
        let mut got_0 = Q8_0Block::ZERO;
        quantize_q8_0_block_into(&vals32, &mut got_0);
        let ref_0 = quantize_q8_0_block_scalar(&vals32);
        assert_eq!(got_0.qs, ref_0.qs);
        assert_eq!(got_0.d, ref_0.d);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_q4k_tests {
    use super::*;

    fn rng(state: &mut u32) -> u8 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 24) as u8
    }

    #[test]
    fn neon_q4k_matches_scalar_bit_for_bit() {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod not detected"
        );
        let mut state = 0x1234_5678u32;
        for n in [1usize, 4] {
            for _ in 0..32 {
                let n_blocks = 8usize;
                let mut bytes = vec![0u8; n_blocks * 144];
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = rng(&mut state);
                }
                for blk in 0..n_blocks {
                    let w = &mut bytes[blk * 144..(blk + 1) * 144];
                    // finite f16 d/dmin: 0.5 and 0.25
                    w[0] = 0x00;
                    w[1] = 0x38;
                    w[2] = 0x00;
                    w[3] = 0x34;
                }
                let blocks: Vec<Q8_KBlock> = (0..n)
                    .map(|t| {
                        let mut blk = Q8_KBlock::ZERO;
                        for q in blk.qs.iter_mut() {
                            *q = rng(&mut state) as i8;
                        }
                        for s in blk.bsums.iter_mut() {
                            *s = rng(&mut state) as i32 - 128;
                        }
                        blk.d = 0.001 * (t as f32 + 1.0);
                        blk
                    })
                    .collect();
                let refs: Vec<&[Q8_KBlock]> = blocks.iter().map(std::slice::from_ref).collect();
                match n {
                    1 => {
                        let want = dot_q4_k_scalar(&bytes, refs[0]).unwrap();
                        let got = unsafe {
                            dot_q4_k_n_neon::<1>(&bytes, [refs[0]])
                        }[0];
                        assert_eq!(want.to_bits(), got.to_bits(), "N=1");
                    }
                    _ => {
                        let want0 = dot_q4_k_scalar(&bytes, refs[0]).unwrap();
                        let want1 = dot_q4_k_scalar(&bytes, refs[1]).unwrap();
                        let want2 = dot_q4_k_scalar(&bytes, refs[2]).unwrap();
                        let want3 = dot_q4_k_scalar(&bytes, refs[3]).unwrap();
                        let got = unsafe {
                            dot_q4_k_n_neon::<4>(&bytes, [refs[0], refs[1], refs[2], refs[3]])
                        };
                        assert_eq!(want0.to_bits(), got[0].to_bits(), "N=4 t0");
                        assert_eq!(want1.to_bits(), got[1].to_bits(), "N=4 t1");
                        assert_eq!(want2.to_bits(), got[2].to_bits(), "N=4 t2");
                        assert_eq!(want3.to_bits(), got[3].to_bits(), "N=4 t3");
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_q6k_tests {
    use super::*;

    fn rng(state: &mut u32) -> u8 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 24) as u8
    }

    #[test]
    fn neon_q6k_matches_scalar_bit_for_bit() {
        let mut state = 0x9e37_79b9u32;
        for n in [1usize, 4] {
            for _ in 0..32 {
                let n_blocks = 6usize;
                let mut bytes = vec![0u8; n_blocks * 210];
                for b in bytes.iter_mut() {
                    *b = rng(&mut state);
                }
                for blk in 0..n_blocks {
                    let w = &mut bytes[blk * 210..(blk + 1) * 210];
                    w[208] = 0x00;
                    w[209] = 0x3c; // d = 1.0
                }
                let blocks: Vec<Q8_KBlock> = (0..n)
                    .map(|t| {
                        let mut blk = Q8_KBlock::ZERO;
                        for q in blk.qs.iter_mut() {
                            *q = rng(&mut state) as i8;
                        }
                        for s in blk.bsums.iter_mut() {
                            *s = rng(&mut state) as i32 - 128;
                        }
                        blk.d = 0.001 * (t as f32 + 1.0);
                        blk
                    })
                    .collect();
                let refs: Vec<&[Q8_KBlock]> = blocks.iter().map(std::slice::from_ref).collect();
                if n == 1 {
                    let want = dot_q6_k_scalar(&bytes, refs[0]).unwrap();
                    let got = unsafe { dot_q6_k_n_neon::<1>(&bytes, [refs[0]]) }[0];
                    assert_eq!(want.to_bits(), got.to_bits(), "N=1");
                } else {
                    let got = unsafe {
                        dot_q6_k_n_neon::<4>(&bytes, [refs[0], refs[1], refs[2], refs[3]])
                    };
                    for t in 0..4 {
                        let want = dot_q6_k_scalar(&bytes, refs[t]).unwrap();
                        assert_eq!(want.to_bits(), got[t].to_bits(), "N=4 t{t}");
                    }
                }
            }
        }
    }
}
