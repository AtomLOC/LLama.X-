//! Sampling: greedy, temperature, top-k, top-p (nucleus) and a small
//! repetition penalty. Self contained RNG so the crate stays dependency free.

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, repeat_penalty: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k, top_p, repeat_penalty, seed: seed | 1 }
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.seed;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.seed = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &mut [f32], recent: &[u32]) -> u32 {
        if !recent.is_empty() && self.repeat_penalty != 1.0 {
            for &t in recent {
                let i = t as usize;
                if i < logits.len() {
                    let v = logits[i];
                    logits[i] = if v > 0.0 { v / self.repeat_penalty } else { v * self.repeat_penalty };
                }
            }
        }
        if self.temp <= 0.0 {
            return argmax(logits);
        }
        for v in logits.iter_mut() {
            *v /= self.temp;
        }
        // top-k
        if self.top_k > 0 && self.top_k < logits.len() {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.select_nth_unstable_by(self.top_k, |&a, &b| {
                logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let keep = &order[..self.top_k];
            let mut keep_sorted = keep.to_vec();
            keep_sorted.sort_unstable_by(|&a, &b| {
                logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            return self.filter_and_draw(logits, &keep_sorted);
        }
        let order = {
            let mut o: Vec<usize> = (0..logits.len()).collect();
            o.sort_unstable_by(|&a, &b| {
                logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            o
        };
        self.filter_and_draw(logits, &order)
    }

    fn filter_and_draw(&mut self, logits: &mut [f32], order: &[usize]) -> u32 {
        let max = logits[order[0]];
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(order.len());
        let mut total = 0.0f32;
        for &i in order {
            let p = (logits[i] - max).exp();
            total += p;
            probs.push((i, p));
            if self.top_p < 1.0 && p / total > self.top_p && total > 0.0 {
                // keep drawing mass until we have covered top_p
            }
        }
        // top-p: keep the smallest prefix whose normalized mass exceeds top_p
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            let mut cut = probs.len();
            for (n, (_, p)) in probs.iter().enumerate() {
                acc += p / total;
                if acc >= self.top_p {
                    cut = n + 1;
                    break;
                }
            }
            probs.truncate(cut);
            total = probs.iter().map(|(_, p)| *p).sum();
        }
        let mut r = self.next_f32() * total;
        for (i, p) in &probs {
            r -= p;
            if r <= 0.0 {
                return *i as u32;
            }
        }
        probs.last().map(|(i, _)| *i as u32).unwrap_or(0)
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, v) in x.iter().enumerate() {
        if *v > bv {
            bv = *v;
            best = i;
        }
    }
    best as u32
}
