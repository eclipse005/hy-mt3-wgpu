use std::collections::VecDeque;

use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub ignore_eos: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.6,
            repetition_penalty: 1.05,
            repeat_last_n: 64,
            seed: 42,
            ignore_eos: false,
        }
    }
}

#[derive(Debug, Clone)]
struct Candidate {
    id: u32,
    logit: f32,
}

pub struct Sampler {
    config: GenerationConfig,
    history: VecDeque<u32>,
    rng: Mt19937,
}

impl Sampler {
    pub fn new(config: GenerationConfig) -> Result<Self> {
        if !config.temperature.is_finite() || config.temperature < 0.0 {
            bail!("temperature must be finite and non-negative");
        }
        if !config.top_p.is_finite() || !(0.0..=1.0).contains(&config.top_p) {
            bail!("top_p must be in 0..=1");
        }
        if !config.repetition_penalty.is_finite() || config.repetition_penalty <= 0.0 {
            bail!("repetition_penalty must be finite and positive");
        }
        Ok(Self {
            rng: Mt19937::new(config.seed as u32),
            history: VecDeque::with_capacity(config.repeat_last_n),
            config,
        })
    }

    pub fn reset(&mut self, seed: u64) {
        self.history.clear();
        self.rng = Mt19937::new(seed as u32);
    }

    pub fn accept(&mut self, token: u32) {
        self.push(token);
    }

    pub fn sample(&mut self, logits: &[f32], eos_token: u32, ignore_eos: bool) -> Result<u32> {
        if logits.is_empty() {
            bail!("cannot sample an empty logits vector");
        }
        let mut candidates: Vec<Candidate> = logits
            .iter()
            .enumerate()
            .map(|(id, logit)| Candidate {
                id: id as u32,
                logit: if id as u32 == eos_token && ignore_eos {
                    f32::NEG_INFINITY
                } else {
                    *logit
                },
            })
            .collect();

        if self.config.repetition_penalty != 1.0
            && self.config.repeat_last_n > 0
            && !self.history.is_empty()
        {
            let mut seen: Vec<u32> = self.history.iter().copied().collect();
            seen.sort_unstable();
            seen.dedup();
            for id in seen {
                if let Some(candidate) = candidates.get_mut(id as usize) {
                    candidate.logit = if candidate.logit <= 0.0 {
                        candidate.logit * self.config.repetition_penalty
                    } else {
                        candidate.logit / self.config.repetition_penalty
                    };
                }
            }
        }

        if self.config.temperature == 0.0 {
            let token = candidates
                .iter()
                .max_by(|a, b| a.logit.total_cmp(&b.logit).then_with(|| b.id.cmp(&a.id)))
                .expect("non-empty candidates")
                .id;
            self.push(token);
            return Ok(token);
        }

        if self.config.top_k > 0 && self.config.top_k < candidates.len() {
            let count = self.config.top_k;
            candidates.select_nth_unstable_by(count - 1, |a, b| {
                b.logit.total_cmp(&a.logit).then_with(|| a.id.cmp(&b.id))
            });
            candidates.truncate(count);
            candidates
                .sort_unstable_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| a.id.cmp(&b.id)));
        }

        if self.config.top_p < 1.0 {
            candidates
                .sort_unstable_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| a.id.cmp(&b.id)));
            let probabilities = softmax(&candidates);
            let mut cumulative = 0.0f64;
            let mut keep = candidates.len();
            for (index, probability) in probabilities.iter().enumerate() {
                cumulative += probability;
                if cumulative >= self.config.top_p as f64 {
                    keep = index + 1;
                    break;
                }
            }
            candidates.truncate(keep);
        }

        if candidates.len() == 1 {
            let token = candidates[0].id;
            self.push(token);
            return Ok(token);
        }

        for candidate in &mut candidates {
            candidate.logit /= self.config.temperature;
        }
        let probabilities = softmax(&candidates);
        let target = self.rng.uniform_double() * probabilities.iter().sum::<f64>();
        let mut cumulative = 0.0;
        let mut selected = candidates.last().expect("non-empty candidates").id;
        for (candidate, probability) in candidates.iter().zip(&probabilities) {
            cumulative += probability;
            if cumulative >= target {
                selected = candidate.id;
                break;
            }
        }
        self.push(selected);
        Ok(selected)
    }

    fn push(&mut self, token: u32) {
        if self.config.repeat_last_n == 0 {
            return;
        }
        if self.history.len() == self.config.repeat_last_n {
            self.history.pop_front();
        }
        self.history.push_back(token);
    }
}

fn softmax(candidates: &[Candidate]) -> Vec<f64> {
    let max = candidates
        .iter()
        .map(|candidate| candidate.logit)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities: Vec<f64> = candidates
        .iter()
        .map(|candidate| (candidate.logit - max).exp() as f64)
        .collect();
    let sum: f64 = probabilities.iter().sum();
    for probability in &mut probabilities {
        *probability /= sum;
    }
    probabilities
}

struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for index in 1..624 {
            state[index] = 1812433253u32
                .wrapping_mul(state[index - 1] ^ (state[index - 1] >> 30))
                .wrapping_add(index as u32);
        }
        Self { state, index: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for index in 0..624 {
                let y =
                    (self.state[index] & 0x80000000) | (self.state[(index + 1) % 624] & 0x7fffffff);
                self.state[index] = self.state[(index + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut value = self.state[self.index];
        self.index += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680;
        value ^= (value << 15) & 0xefc60000;
        value ^= value >> 18;
        value
    }

    fn uniform_double(&mut self) -> f64 {
        let high = self.next_u32() >> 5;
        let low = self.next_u32() >> 6;
        (high as f64 * 67108864.0 + low as f64) / 9007199254740992.0
    }
}

#[cfg(test)]
mod tests {
    use super::{GenerationConfig, Mt19937, Sampler};

    #[test]
    fn mt19937_matches_standard_seed() {
        let mut rng = Mt19937::new(5489);
        assert_eq!(rng.next_u32(), 3499211612);
        assert_eq!(rng.next_u32(), 581869302);
        assert_eq!(rng.next_u32(), 3890346734);
    }

    #[test]
    fn repetition_penalty_applies_once_per_unique_history_token() {
        let config = GenerationConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 2.0,
            repeat_last_n: 8,
            ..GenerationConfig::default()
        };
        let mut sampler = Sampler::new(config).unwrap();
        // Token 0 appears twice in history; penalty must still be applied once (4.0 -> 2.0).
        sampler.accept(0);
        sampler.accept(0);
        // Token 2 has negative logit (-1.0 -> -2.0).
        sampler.accept(2);
        let logits = [4.0, 2.5, -1.0];
        let picked = sampler.sample(&logits, 99, false).unwrap();
        assert_eq!(picked, 1);

        // If token 0 were penalized twice (4.0 -> 1.0), token 1 (1.5) would win; once gives 2.0 > 1.5.
        sampler.reset(42);
        sampler.accept(0);
        sampler.accept(0);
        let logits_once = [4.0, 1.5, -1.0];
        let picked_once = sampler.sample(&logits_once, 99, false).unwrap();
        assert_eq!(picked_once, 0);
    }
}
