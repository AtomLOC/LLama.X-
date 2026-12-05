//! SentencePiece-style BPE tokenizer built from the GGUF vocabulary.

use crate::gguf::Gguf;
use std::collections::HashMap;

const TYPE_NORMAL: u32 = 1;
const TYPE_UNKNOWN: u32 = 2;
const TYPE_CONTROL: u32 = 3;
const TYPE_BYTE: u32 = 6;

#[derive(Clone)]
pub struct Tokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    types: Vec<u32>,
    pub bos: u32,
    pub eos: u32,
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub model: String,
    /// Control / user-defined pieces the text may spell directly, longest
    /// first. Greedy byte-level matching otherwise splits `<|im_end|>` into
    /// ordinary pieces (`?<`, `|i`, ...), which changes the prompt ids.
    specials: Vec<(String, u32)>,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.str("tokenizer.ggml.model").unwrap_or("llama").to_string();
        let tokens = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or("GGUF has no tokenizer.ggml.tokens")?;
        let id_to_piece: Vec<String> = tokens
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let scores: Vec<f32> = g
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0; id_to_piece.len()]);
        let types: Vec<u32> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_u32().unwrap_or(TYPE_NORMAL)).collect())
            .unwrap_or_else(|| vec![TYPE_NORMAL; id_to_piece.len()]);

        let mut piece_to_id = HashMap::with_capacity(id_to_piece.len());
        for (i, p) in id_to_piece.iter().enumerate() {
            piece_to_id.entry(p.clone()).or_insert(i as u32);
        }

        let mut specials: Vec<(String, u32)> = id_to_piece
            .iter()
            .enumerate()
            .filter(|(i, p)| !p.is_empty() && matches!(types.get(*i), Some(&t) if t == TYPE_CONTROL || t == 4))
            .map(|(i, p)| (p.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos = g.u32("tokenizer.ggml.bos_token_id").unwrap_or(1);
        let eos = g
            .u32("tokenizer.ggml.eos_token_id")
            .or_else(|| g.u32("tokenizer.ggml.eot_token_id"))
            .unwrap_or(2);
        Ok(Tokenizer {
            id_to_piece,
            piece_to_id,
            scores,
            types,
            bos,
            eos,
            add_bos: g.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()).unwrap_or(true),
            add_space_prefix: true,
            model,
            specials,
        })
    }

    // Public accessor kept for tooling that reports the vocab table size.
    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn token_type(&self, id: u32) -> u32 {
        *self.types.get(id as usize).unwrap_or(&TYPE_NORMAL)
    }

    pub fn is_eog(&self, id: u32) -> bool {
        id == self.eos
    }

    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        if self.specials.is_empty() {
            self.encode_raw(text, out, self.add_bos);
            return;
        }
        let mut tmp: Vec<u32> = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if let Some((piece, id)) = self.specials.iter().find(|(p, _)| rest.starts_with(p.as_str())) {
                tmp.push(*id);
                rest = &rest[piece.len()..];
                continue;
            }
            let cut = self
                .specials
                .iter()
                .filter_map(|(p, _)| rest.find(p.as_str()))
                .min()
                .unwrap_or(rest.len());
            let (span, tail) = rest.split_at(cut);
            self.encode_raw(span, &mut tmp, false);
            rest = tail;
        }
        if self.add_bos {
            tmp.insert(0, self.bos);
        }
        out.extend(tmp);
    }

    fn encode_raw(&self, text: &str, out: &mut Vec<u32>, bos: bool) {
        if self.model == "gpt2" {
            self.encode_byte_level(text, out);
            return;
        }
        let mut buf = String::with_capacity(text.len() + 1);
        let mut words: Vec<String> = Vec::new();
        if self.add_space_prefix && !text.is_empty() {
            buf.push('\u{2581}');
        }
        let mut last_space = true;
        for ch in text.chars() {
            if ch == ' ' {
                last_space = true;
                buf.push('\u{2581}');
                continue;
            }
            if last_space {
                words.push(std::mem::take(&mut buf));
                last_space = false;
            }
            buf.push(ch);
        }
        words.push(buf);
        for w in words {
            if !w.is_empty() {
                self.encode_word(&w, out);
            }
        }
        if out.is_empty() {
            out.push(self.bos);
        }
        if bos {
            out.insert(0, self.bos);
        }
    }

    /// Greedy-BPE over characters: repeatedly merge the adjacent pair whose
    /// merged piece has the highest score.
    fn encode_word(&self, word: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best: Option<(usize, f32)> = None;
            let mut key = String::new();
            for i in 0..syms.len() - 1 {
                key.clear();
                key.push_str(&syms[i]);
                key.push_str(&syms[i + 1]);
                if let Some(&id) = self.piece_to_id.get(&key) {
                    let sc = self.scores[id as usize];
                    if best.map(|(_, b)| sc > b).unwrap_or(true) {
                        best = Some((i, sc));
                    }
                }
            }
            match best {
                Some((i, _)) => {
                    let merged = format!("{}{}", syms[i], syms[i + 1]);
                    syms[i] = merged;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
        for s in syms {
            match self.piece_to_id.get(&s) {
                Some(&id) => out.push(id),
                None => self.push_bytes(&s, out),
            }
        }
    }

    fn push_bytes(&self, s: &str, out: &mut Vec<u32>) {
        for b in s.as_bytes() {
            let key = format!("<0x{b:02X}>");
            if let Some(&id) = self.piece_to_id.get(&key) {
                out.push(id);
            } else if let Some(&id) = self.piece_to_id.get(&key.to_lowercase()) {
                out.push(id);
            } else {
                out.extend(self.byte_level_fallback(*b));
            }
        }
    }

    fn byte_level_fallback(&self, b: u8) -> Vec<u32> {
        let key = format!("<0x{b:02X}>");
        match self.piece_to_id.get(&key) {
            Some(&id) => vec![id],
            None => vec![self.bos],
        }
    }

    /// Byte-level BPE (GPT-2 style) used by some small GGUF models.
    fn encode_byte_level(&self, text: &str, out: &mut Vec<u32>) {
        let mut buf = String::new();
        for b in text.bytes() {
            let c = b as char;
            // gpt2 byte-to-unicode: printable ranges map to themselves; note the
            // 173 gap (0xAD soft hyphen) between the second and third ranges.
            let mapped = if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
                c
            } else {
                let n = b as u32;
                char::from_u32(256 + n).unwrap_or(c)
            };
            buf.push(mapped);
        }
        let mut key = String::new();
        let mut i = 0;
        let chars: Vec<char> = buf.chars().collect();
        while i < chars.len() {
            let mut matched = 0;
            for len in (1..=16).rev() {
                if i + len > chars.len() {
                    continue;
                }
                key.clear();
                key.extend(&chars[i..i + len]);
                if self.piece_to_id.contains_key(&key) {
                    matched = len;
                    break;
                }
            }
            if matched > 0 {
                key.clear();
                key.extend(&chars[i..i + matched]);
                out.push(self.piece_to_id[&key]);
                i += matched;
            } else {
                self.push_bytes(&chars[i].to_string(), out);
                i += 1;
            }
        }
        if out.is_empty() {
            out.push(self.bos);
        }
    }

    pub fn decode(&self, ids: &[u32], skip_first_space: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for (n, &id) in ids.iter().enumerate() {
            let Some(piece) = self.id_to_piece.get(id as usize) else { continue };
            let ty = self.token_type(id);
            if ty == TYPE_CONTROL || ty == TYPE_UNKNOWN {
                continue;
            }
            if ty == TYPE_BYTE || (piece.len() == 6 && piece.starts_with("<0x")) {
                if let Some(hex) = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                    if let Ok(v) = u8::from_str_radix(hex, 16) {
                        bytes.push(v);
                        continue;
                    }
                }
            }
            let mut s = piece.replace('\u{2581}', " ");
            if self.model == "gpt2" {
                bytes.extend(decode_byte_level(&s));
                continue;
            }
            if n == 0 && skip_first_space && s.starts_with(' ') {
                s.remove(0);
            }
            bytes.extend(s.as_bytes());
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn piece(&self, id: u32) -> &str {
        self.id_to_piece.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }
}

fn decode_byte_level(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        if cp >= 256 {
            out.push((cp - 256) as u8);
        } else {
            out.push(cp as u8);
        }
    }
    out
}
