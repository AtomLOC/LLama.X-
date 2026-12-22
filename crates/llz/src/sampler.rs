//! Sampling: greedy, temperature, top-k, top-p (nucleus) and a small
//! repetition penalty. Self contained RNG so the crate stays dependency free.

use std::cmp::Ordering;

/// How many of the most recent tokens the repetition penalty looks at. This is
/// llama.cpp's default `repeat_last_n`: a window, not the whole history, so a
/// long prompt cannot suppress the words it happens to use.
const REPEAT_WINDOW: usize = 64;

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    /// The surviving logits, largest first, with their token ids.
    cand: Vec<(f32, usize)>,
    /// Unnormalized probability of each entry of `cand` that is still in play.
    probs: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, repeat_penalty: f32, seed: u64) -> Sampler {
        Sampler {
            temp,
            top_k,
            top_p,
            repeat_penalty,
            seed: seed | 1,
            cand: Vec::new(),
            probs: Vec::new(),
        }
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

    /// Pick the next token. `logits` is penalized in place, and is not meaningful
    /// to the caller afterwards.
    pub fn sample(&mut self, logits: &mut [f32], recent: &[u32]) -> u32 {
        self.penalize(logits, recent);
        if self.temp <= 0.0 {
            return argmax(logits);
        }
        if self.top_k > 0 && self.top_k < logits.len() {
            top_candidates(logits, self.top_k, &mut self.cand);
        } else {
            sorted_candidates(logits, &mut self.cand);
        }
        if self.cand.is_empty() {
            // Every logit is NaN, so there is nothing to sample from.
            return argmax(logits);
        }
        // Dividing by the temperature keeps the order chosen above, so it only has
        // to touch the candidates, not the whole vocabulary.
        for c in self.cand.iter_mut() {
            c.0 /= self.temp;
        }
        self.draw()
    }

    /// Divide each positive logit (multiply each negative one) by the penalty, once
    /// per distinct token in the window. Counting repeats would compound: a word
    /// seen ten times would lose 1.1^10 of its score.
    fn penalize(&self, logits: &mut [f32], recent: &[u32]) {
        if self.repeat_penalty == 1.0 {
            return;
        }
        let window = &recent[recent.len().saturating_sub(REPEAT_WINDOW)..];
        for (j, &t) in window.iter().enumerate() {
            if window[..j].contains(&t) {
                continue;
            }
            if let Some(v) = logits.get_mut(t as usize) {
                *v = if *v > 0.0 { *v / self.repeat_penalty } else { *v * self.repeat_penalty };
            }
        }
    }

    /// Draw from `self.cand` (scaled logits, largest first): softmax over the
    /// candidates, the nucleus when top-p is set, then one uniform draw.
    fn draw(&mut self) -> u32 {
        let max = self.cand[0].0;
        self.probs.clear();
        let mut total = 0.0f32;
        for &(v, i) in &self.cand {
            let p = (v - max).exp();
            total += p;
            self.probs.push((i, p));
        }
        // top-p: keep the smallest prefix whose normalized mass reaches top_p
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            let mut cut = self.probs.len();
            for (n, (_, p)) in self.probs.iter().enumerate() {
                acc += p / total;
                if acc >= self.top_p {
                    cut = n + 1;
                    break;
                }
            }
            self.probs.truncate(cut);
            total = self.probs.iter().map(|(_, p)| *p).sum();
        }
        let mut r = self.next_f32() * total;
        for &(i, p) in &self.probs {
            r -= p;
            if r <= 0.0 {
                return i as u32;
            }
        }
        self.probs.last().map_or(0, |&(i, _)| i as u32)
    }
}

/// The `k` largest logits, largest first, into `out`. A tie goes to the lower
/// token id, so the result depends only on the logits. NaN never qualifies.
///
/// One pass over the vocabulary against a list of `k` entries, rather than a sort
/// of all of it: once the list is full, most logits lose to its last entry with a
/// single comparison. Requires `0 < k < logits.len()`.
fn top_candidates(logits: &[f32], k: usize, out: &mut Vec<(f32, usize)>) {
    debug_assert!(k > 0);
    out.clear();
    for (i, &v) in logits.iter().enumerate() {
        if out.len() == k && v.partial_cmp(&out[k - 1].0) != Some(Ordering::Greater) {
            continue;
        }
        if v.is_nan() {
            continue;
        }
        // After every entry at least as large: this id is higher than theirs, so
        // it loses a tie.
        let at = out.partition_point(|&(x, _)| x >= v);
        out.insert(at, (v, i));
        out.truncate(k);
    }
}

/// Every non-NaN logit, largest first, ties in token-id order.
fn sorted_candidates(logits: &[f32], out: &mut Vec<(f32, usize)>) {
    out.clear();
    out.extend(logits.iter().enumerate().filter(|(_, v)| !v.is_nan()).map(|(i, &v)| (v, i)));
    out.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1)));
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
