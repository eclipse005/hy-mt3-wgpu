use anyhow::{bail, Result};
use half::f16;

use crate::gguf::{QuantType, IQ2S_GRID, IQ3S_GRID};

#[inline]
fn f16_at(bytes: &[u8], offset: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

#[inline]
fn scale_min_q4(scales: &[u8], index: usize) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 63, scales[index + 4] & 63)
    } else {
        (
            (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
            (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
        )
    }
}

pub(crate) fn dequantize_block(quant: QuantType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match quant {
        QuantType::F32 => {
            for (i, value) in out.iter_mut().enumerate() {
                *value = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        QuantType::F16 => {
            for (i, value) in out.iter_mut().enumerate() {
                *value = f16_at(bytes, i * 2);
            }
        }
        QuantType::Q8_0 => {
            let scale = f16_at(bytes, 0);
            for i in 0..32 {
                out[i] = bytes[2 + i] as i8 as f32 * scale;
            }
        }
        QuantType::Q4_K => {
            let scale = f16_at(bytes, 0);
            let min = f16_at(bytes, 2);
            let scales = &bytes[4..16];
            let quants = &bytes[16..144];
            for group in 0..4 {
                let (sc0, m0) = scale_min_q4(scales, group * 2);
                let (sc1, m1) = scale_min_q4(scales, group * 2 + 1);
                let d0 = scale * sc0 as f32;
                let d1 = scale * sc1 as f32;
                let m0 = min * m0 as f32;
                let m1 = min * m1 as f32;
                let base = group * 64;
                let qbase = group * 32;
                for lane in 0..32 {
                    let q = quants[qbase + lane];
                    out[base + lane] = d0 * (q & 0x0f) as f32 - m0;
                    out[base + 32 + lane] = d1 * (q >> 4) as f32 - m1;
                }
            }
        }
        QuantType::Q6_K => {
            let ql = &bytes[0..128];
            let qh = &bytes[128..192];
            let scales = &bytes[192..208];
            let scale = f16_at(bytes, 208);
            for half in 0..2 {
                let ql = &ql[half * 64..(half + 1) * 64];
                let qh = &qh[half * 32..(half + 1) * 32];
                let scales = &scales[half * 8..(half + 1) * 8];
                for lane in 0..32 {
                    let sub = lane / 16;
                    let q1 = ((ql[lane] & 0x0f) | ((qh[lane] & 3) << 4)) as i8 - 32;
                    let q2 = ((ql[lane + 32] & 0x0f) | (((qh[lane] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3) << 4)) as i8 - 32;
                    let base = half * 128;
                    out[base + lane] = scale * scales[sub] as i8 as f32 * q1 as f32;
                    out[base + 32 + lane] = scale * scales[sub + 2] as i8 as f32 * q2 as f32;
                    out[base + 64 + lane] = scale * scales[sub + 4] as i8 as f32 * q3 as f32;
                    out[base + 96 + lane] = scale * scales[sub + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
        QuantType::IQ2_S => {
            let scale = f16_at(bytes, 0);
            let qs = &bytes[2..66];
            let qh = &bytes[66..74];
            let scales = &bytes[74..82];
            let signs = &bytes[34..66];
            for block32 in 0..8 {
                let d0 = scale * (0.5 + (scales[block32] & 0x0f) as f32) * 0.25;
                let d1 = scale * (0.5 + (scales[block32] >> 4) as f32) * 0.25;
                for lane in 0..4 {
                    let index = qs[block32 * 4 + lane] as usize
                        | (((qh[block32] as usize) << (8 - 2 * lane)) & 0x300);
                    let grid = IQ2S_GRID[index].to_le_bytes();
                    let sign = signs[block32 * 4 + lane];
                    let d = if lane / 2 == 0 { d0 } else { d1 };
                    for j in 0..8 {
                        out[block32 * 32 + lane * 8 + j] =
                            d * grid[j] as f32 * if sign & (1 << j) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        QuantType::IQ3_S => {
            let scale = f16_at(bytes, 0);
            let qs = &bytes[2..66];
            let qh = &bytes[66..74];
            let signs = &bytes[74..106];
            let scales = &bytes[106..110];
            for block64 in 0..4 {
                let packed = scales[block64];
                let qs = &qs[block64 * 16..(block64 + 1) * 16];
                let qh = &qh[block64 * 2..(block64 + 1) * 2];
                let signs = &signs[block64 * 8..(block64 + 1) * 8];
                for half in 0..2 {
                    let d = if half == 0 {
                        scale * (1.0 + 2.0 * (packed & 0x0f) as f32)
                    } else {
                        scale * (1.0 + 2.0 * (packed >> 4) as f32)
                    };
                    for lane in 0..4 {
                        let index0 = qs[half * 8 + lane * 2] as usize
                            | (((qh[half] as usize) << (8 - 2 * lane)) & 0x100);
                        let index1 = qs[half * 8 + lane * 2 + 1] as usize
                            | (((qh[half] as usize) << (7 - 2 * lane)) & 0x100);
                        let grid0 = IQ3S_GRID[index0].to_le_bytes();
                        let grid1 = IQ3S_GRID[index1].to_le_bytes();
                        let sign = signs[half * 4 + lane];
                        let base = block64 * 64 + half * 32 + lane * 8;
                        for j in 0..4 {
                            out[base + j] =
                                d * grid0[j] as f32 * if sign & (1 << j) != 0 { -1.0 } else { 1.0 };
                            out[base + 4 + j] = d
                                * grid1[j] as f32
                                * if sign & (1 << (j + 4)) != 0 {
                                    -1.0
                                } else {
                                    1.0
                                };
                        }
                    }
                }
            }
        }
        other => bail!("dequantization for {other} is not implemented"),
    }
    Ok(())
}

pub(crate) fn dequantize_row(quant: QuantType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !out.len().is_multiple_of(quant.block_len())
        || bytes.len() != out.len() / quant.block_len() * quant.block_bytes()
    {
        bail!(
            "invalid {quant} row size: {} bytes for {} values",
            bytes.len(),
            out.len()
        );
    }
    let mut block = [0.0f32; 256];
    for (index, values) in out.chunks_mut(quant.block_len()).enumerate() {
        let start = index * quant.block_bytes();
        let bytes = &bytes[start..start + quant.block_bytes()];
        dequantize_block(quant, bytes, &mut block[..quant.block_len()])?;
        values.copy_from_slice(&block[..quant.block_len()]);
    }
    Ok(())
}

#[allow(non_camel_case_types)]
#[derive(Debug)]
pub(crate) enum QuantActivation {
    F32,
    Q8_0(Vec<Q8_0Block>),
    Q8_K(Vec<Q8_KBlock>),
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Q8_0Block {
    pub(crate) d: f32,
    pub(crate) qs: [i8; 32],
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Q8_KBlock {
    pub(crate) d: f32,
    pub(crate) qs: [i8; 256],
    pub(crate) bsums: [i32; 16],
}

pub(crate) fn quantize_activation(input: &[f32], weight: QuantType) -> Result<QuantActivation> {
    match weight {
        QuantType::F32 | QuantType::F16 => Ok(QuantActivation::F32),
        QuantType::Q8_0 => {
            if !input.len().is_multiple_of(32) {
                bail!("Q8_0 activation length must be divisible by 32");
            }
            let mut blocks = Vec::with_capacity(input.len() / 32);
            for values in input.as_chunks::<32>().0 {
                let amax = values
                    .iter()
                    .fold(0.0f32, |max, value| max.max(value.abs()));
                let d = amax / 127.0;
                let id = if d == 0.0 { 0.0 } else { 1.0 / d };
                let mut qs = [0i8; 32];
                for (q, value) in qs.iter_mut().zip(values) {
                    *q = (value * id).round() as i8;
                }
                blocks.push(Q8_0Block {
                    d: f16::from_f32(d).to_f32(),
                    qs,
                });
            }
            Ok(QuantActivation::Q8_0(blocks))
        }
        QuantType::Q4_K | QuantType::Q6_K | QuantType::IQ2_S | QuantType::IQ3_S => {
            if !input.len().is_multiple_of(256) {
                bail!("Q8_K activation length must be divisible by 256");
            }
            let mut blocks = Vec::with_capacity(input.len() / 256);
            for values in input.as_chunks::<256>().0 {
                let mut amax = 0.0f32;
                let mut max = 0.0f32;
                for value in values {
                    let ax = value.abs();
                    if ax > amax {
                        amax = ax;
                        max = *value;
                    }
                }
                if amax == 0.0 {
                    blocks.push(Q8_KBlock {
                        d: 0.0,
                        qs: [0; 256],
                        bsums: [0; 16],
                    });
                    continue;
                }
                let iscale = -127.0 / max;
                let mut qs = [0i8; 256];
                for (q, value) in qs.iter_mut().zip(values) {
                    *q = nearest_int(iscale * value).min(127) as i8;
                }
                let mut bsums = [0i32; 16];
                for (index, sum) in bsums.iter_mut().enumerate() {
                    *sum = qs[index * 16..(index + 1) * 16]
                        .iter()
                        .map(|value| *value as i32)
                        .sum();
                }
                blocks.push(Q8_KBlock {
                    d: 1.0 / iscale,
                    qs,
                    bsums,
                });
            }
            Ok(QuantActivation::Q8_K(blocks))
        }
        other => bail!("activation quantization for {other} is not implemented"),
    }
}

#[inline]
fn nearest_int(value: f32) -> i32 {
    let bits = (value + 12582912.0).to_bits();
    ((bits & 0x007fffff) as i32) - 0x00400000
}

pub(crate) fn dot_activated(
    quant: QuantType,
    bytes: &[u8],
    input: &[f32],
    activation: &QuantActivation,
) -> Result<f32> {
    match activation {
        QuantActivation::F32 => dot_row(quant, bytes, input),
        QuantActivation::Q8_0(blocks) => dot_q8_0(quant, bytes, blocks),
        QuantActivation::Q8_K(blocks) => dot_q8_k(quant, bytes, blocks),
    }
}

fn dot_q8_0(quant: QuantType, bytes: &[u8], blocks: &[Q8_0Block]) -> Result<f32> {
    if quant != QuantType::Q8_0 || bytes.len() != blocks.len() * 34 {
        bail!("invalid Q8_0 activated dot");
    }
    let mut sum = 0.0f32;
    for (index, block) in blocks.iter().enumerate() {
        let weight = &bytes[index * 34..(index + 1) * 34];
        let d = f16_at(weight, 0);
        let mut sumi = 0i32;
        for lane in 0..32 {
            sumi += weight[2 + lane] as i8 as i32 * block.qs[lane] as i32;
        }
        sum += sumi as f32 * (d * block.d);
    }
    Ok(sum)
}

fn dot_q8_k(quant: QuantType, bytes: &[u8], blocks: &[Q8_KBlock]) -> Result<f32> {
    if bytes.len() != blocks.len() * quant.block_bytes() {
        bail!("invalid {quant} activated dot size");
    }
    match quant {
        QuantType::Q4_K => dot_q4_k(bytes, blocks),
        QuantType::Q6_K => dot_q6_k(bytes, blocks),
        QuantType::IQ2_S => dot_iq2_s(bytes, blocks),
        QuantType::IQ3_S => dot_iq3_s(bytes, blocks),
        other => bail!("no Q8_K dot kernel for {other}"),
    }
}

fn dot_q4_k(bytes: &[u8], blocks: &[Q8_KBlock]) -> Result<f32> {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (index, block) in blocks.iter().enumerate() {
        let weight = &bytes[index * 144..(index + 1) * 144];
        let d = f16_at(weight, 0) * block.d;
        let dmin = f16_at(weight, 2) * block.d;
        let scales = &weight[4..16];
        let quants = &weight[16..144];
        let mut aux32 = [0i32; 8];
        for group in 0..8 {
            let (scale, _) = scale_min_q4(scales, group);
            let qbase = (group / 2) * 32;
            for lane in 0..32 {
                let q = if group % 2 == 0 {
                    quants[qbase + lane] & 0x0f
                } else {
                    quants[qbase + lane] >> 4
                };
                let position = group * 32 + lane;
                aux32[position % 8] += block.qs[position] as i32 * q as i32 * scale as i32;
            }
        }
        let mut sumi = 0i32;
        for group in 0..16 {
            let (_, min) = scale_min_q4(scales, group / 2);
            sumi += block.bsums[group] * min as i32;
        }
        for lane in 0..8 {
            sums[lane] += d * aux32[lane] as f32;
        }
        sumf -= dmin * sumi as f32;
    }
    for value in sums {
        sumf += value;
    }
    Ok(sumf)
}

fn dot_q6_k(bytes: &[u8], blocks: &[Q8_KBlock]) -> Result<f32> {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (index, block) in blocks.iter().enumerate() {
        let weight = &bytes[index * 210..(index + 1) * 210];
        let ql = &weight[0..128];
        let qh = &weight[128..192];
        let scales = &weight[192..208];
        let d = f16_at(weight, 208) * block.d;
        let mut aux32 = [0i32; 8];
        for position in 0..256 {
            let half = position / 128;
            let within = position % 128;
            let lane = within % 32;
            let quadrant = within / 32;
            let ql_index = half * 64 + if quadrant % 2 == 0 { lane } else { lane + 32 };
            let qh_index = half * 32 + lane;
            let low = if quadrant < 2 {
                ql[ql_index] & 0x0f
            } else {
                ql[ql_index] >> 4
            };
            let high_shift = quadrant * 2;
            let q = ((low | (((qh[qh_index] >> high_shift) & 3) << 4)) as i8 - 32) as i32;
            let scale = scales[position / 16] as i8 as i32;
            aux32[position % 8] += block.qs[position] as i32 * q * scale;
        }
        for lane in 0..8 {
            sums[lane] += d * aux32[lane] as f32;
        }
    }
    for value in sums {
        sumf += value;
    }
    Ok(sumf)
}

fn dot_iq2_s(bytes: &[u8], blocks: &[Q8_KBlock]) -> Result<f32> {
    let mut sumf = 0.0f32;
    for (index, block) in blocks.iter().enumerate() {
        let weight = &bytes[index * 82..(index + 1) * 82];
        let d = f16_at(weight, 0) * block.d;
        let qs = &weight[2..66];
        let qh = &weight[66..74];
        let scales = &weight[74..82];
        let signs = &weight[34..66];
        let mut bsum = 0i32;
        for block32 in 0..8 {
            let ls1 = 1 + 2 * (scales[block32] & 0x0f) as i32;
            let ls2 = 1 + 2 * (scales[block32] >> 4) as i32;
            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;
            for lane in 0..4 {
                let grid_index = qs[block32 * 4 + lane] as usize
                    | (((qh[block32] as usize) << (8 - 2 * lane)) & 0x300);
                let grid = IQ2S_GRID[grid_index].to_le_bytes();
                let sign = signs[block32 * 4 + lane];
                let sum = if lane < 2 { &mut sumi1 } else { &mut sumi2 };
                for j in 0..8 {
                    *sum += block.qs[block32 * 32 + lane * 8 + j] as i32
                        * grid[j] as i32
                        * if sign & (1 << j) != 0 { -1 } else { 1 };
                }
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
        }
        sumf += d * bsum as f32;
    }
    Ok(sumf * 0.125)
}

fn dot_iq3_s(bytes: &[u8], blocks: &[Q8_KBlock]) -> Result<f32> {
    let mut sumf = 0.0f32;
    for (index, block) in blocks.iter().enumerate() {
        let weight = &bytes[index * 110..(index + 1) * 110];
        let d = f16_at(weight, 0) * block.d;
        let qs = &weight[2..66];
        let qh = &weight[66..74];
        let signs = &weight[74..106];
        let scales = &weight[106..110];
        let mut bsum = 0i32;
        for block64 in 0..4 {
            let packed = scales[block64];
            let ls1 = 1 + 2 * (packed & 0x0f) as i32;
            let ls2 = 1 + 2 * (packed >> 4) as i32;
            for half in 0..2 {
                let ls = if half == 0 { ls1 } else { ls2 };
                let mut sumi = 0i32;
                for lane in 0..4 {
                    let index0 = qs[block64 * 16 + half * 8 + lane * 2] as usize
                        | (((qh[block64 * 2 + half] as usize) << (8 - 2 * lane)) & 0x100);
                    let index1 = qs[block64 * 16 + half * 8 + lane * 2 + 1] as usize
                        | (((qh[block64 * 2 + half] as usize) << (7 - 2 * lane)) & 0x100);
                    let grid0 = IQ3S_GRID[index0].to_le_bytes();
                    let grid1 = IQ3S_GRID[index1].to_le_bytes();
                    let sign = signs[block64 * 8 + half * 4 + lane];
                    let base = block64 * 64 + half * 32 + lane * 8;
                    for j in 0..4 {
                        sumi += grid0[j] as i32
                            * block.qs[base + j] as i32
                            * if sign & (1 << j) != 0 { -1 } else { 1 };
                        sumi += grid1[j] as i32
                            * block.qs[base + 4 + j] as i32
                            * if sign & (1 << (j + 4)) != 0 { -1 } else { 1 };
                    }
                }
                bsum += sumi * ls;
            }
        }
        sumf += d * bsum as f32;
    }
    Ok(sumf)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufReader;

    #[test]
    #[ignore = "requires local Hy-MT3 GGUF models"]
    fn activated_dot_matches_dequantized_weights() {
        for (path, name) in [
            (
                "D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf",
                "blk.0.attn_q.weight",
            ),
            (
                "D:/Hy-MT3/models/Hy-MT3-1.8B-Q4_K_M.gguf",
                "token_embd.weight",
            ),
            (
                "D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf",
                "blk.0.ffn_gate.weight",
            ),
            (
                "D:/Hy-MT3/models/Hy-MT3-7B-IQ2.gguf",
                "blk.2.ffn_down.weight",
            ),
        ] {
            let reader = GgufReader::open(path).unwrap();
            let tensor = reader.tensor(name).unwrap();
            let input: Vec<f32> = (0..tensor.cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 23.0)
                .collect();
            let activation = quantize_activation(&input, tensor.quant).unwrap();
            let mut weights = vec![0.0; tensor.cols];
            dequantize_row(
                tensor.quant,
                reader.row_data(name, 0).unwrap(),
                &mut weights,
            )
            .unwrap();
            let mut reconstructed = vec![0.0; tensor.cols];
            match &activation {
                QuantActivation::Q8_K(blocks) => {
                    for (block, values) in blocks.iter().zip(reconstructed.chunks_exact_mut(256)) {
                        for (value, q) in values.iter_mut().zip(block.qs) {
                            *value = q as f32 * block.d;
                        }
                    }
                }
                QuantActivation::Q8_0(blocks) => {
                    for (block, values) in blocks.iter().zip(reconstructed.chunks_exact_mut(32)) {
                        for (value, q) in values.iter_mut().zip(block.qs) {
                            *value = q as f32 * block.d;
                        }
                    }
                }
                QuantActivation::F32 => unreachable!(),
            }
            let expected: f32 = weights.iter().zip(&reconstructed).map(|(w, x)| w * x).sum();
            let actual = dot_activated(
                tensor.quant,
                reader.row_data(name, 0).unwrap(),
                &input,
                &activation,
            )
            .unwrap();
            println!(
                "{name} {} expected={expected} actual={actual} diff={}",
                tensor.quant,
                actual - expected
            );
            assert!(
                (actual - expected).abs() <= expected.abs() * 2e-4 + 1e-4,
                "{name}"
            );
        }
    }
}
