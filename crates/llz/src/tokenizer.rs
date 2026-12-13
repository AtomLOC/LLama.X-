//! Tokenizer built from the GGUF vocabulary: SentencePiece-style BPE, and the
//! byte-level (GPT-2) BPE that llama.cpp calls `gpt2`.

use crate::gguf::Gguf;
use crate::unicode::{is_letter, is_number, is_punctuation};
use std::collections::HashMap;

const TYPE_NORMAL: u32 = 1;
const TYPE_UNKNOWN: u32 = 2;
const TYPE_CONTROL: u32 = 3;
const TYPE_USER_DEFINED: u32 = 4;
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
    /// Byte-level BPE only: merge rank by (left, right), lowest merges first.
    merges: HashMap<String, HashMap<String, u32>>,
    pre: Pre,
}

/// How byte-level BPE cuts text into words before merging, after
/// `tokenizer.ggml.pre`. Each variant is one of llama.cpp's split patterns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pre {
    /// llama.cpp's fallback when the file names no pre-tokenizer: punctuation
    /// runs, GPT-2's pattern, number runs, then digit triples, in that order.
    Default,
    /// GPT-2's pattern alone.
    Gpt2,
    /// SmolLM: every number character on its own, then GPT-2's pattern.
    SmolLm,
    /// Qwen2/Qwen3 and DeepSeek-R1-Qwen.
    Qwen2,
    /// Llama 3: Qwen2's pattern with numbers in groups of up to three.
    Llama3,
}

impl Pre {
    fn from_name(name: Option<&str>) -> Pre {
        match name {
            Some("qwen2" | "deepseek-r1-qwen") => Pre::Qwen2,
            Some("llama-bpe" | "llama3") => Pre::Llama3,
            Some("smollm") => Pre::SmolLm,
            Some("gpt-2") => Pre::Gpt2,
            _ => Pre::Default,
        }
    }

    pub fn split<'a>(self, text: &'a str) -> Vec<&'a str> {
        match self {
            Pre::Default => {
                let mut out = split_with(text, |s| {
                    let n = run(s, usize::MAX, |c| is_punctuation(c) || "$+<=>^~|".contains(c));
                    (n > 0).then_some(n)
                });
                out = out.into_iter().flat_map(split_gpt2).collect();
                out = resplit(out, |s| {
                    let n = run(s, usize::MAX, is_number);
                    (n > 0).then_some(n)
                });
                resplit(out, |s| {
                    let n = run(s, 3, |c| c.is_ascii_digit());
                    (n == 3).then_some(n)
                })
            }
            Pre::Gpt2 => split_gpt2(text),
            Pre::SmolLm => {
                let digits = resplit(vec![text], |s| {
                    let n = run(s, 1, is_number);
                    (n > 0).then_some(n)
                });
                digits.into_iter().flat_map(split_gpt2).collect()
            }
            Pre::Qwen2 => split_qwen(text, 1),
            Pre::Llama3 => split_qwen(text, 3),
        }
    }
}

/// Bytes of the leading characters that satisfy `f`, at most `max` of them.
fn run(s: &str, max: usize, f: impl Fn(char) -> bool) -> usize {
    s.chars().take(max).take_while(|&c| f(c)).map(char::len_utf8).sum()
}

fn other(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

fn newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// `\s+(?!\S)`: a whitespace run, leaving its last character to the word that
/// follows. `None` when that would leave nothing.
fn trailing_space(s: &str, ws: usize) -> Option<usize> {
    if ws == s.len() {
        return Some(ws);
    }
    let last = s[..ws].chars().next_back()?.len_utf8();
    (ws > last).then_some(ws - last)
}

/// `'s|'t|'re|'ve|'m|'ll|'d`, matched at the start of `s`.
fn contraction(s: &str, any_case: bool) -> Option<usize> {
    let rest = s.strip_prefix('\'')?.as_bytes();
    ["s", "t", "re", "ve", "m", "ll", "d"].iter().find_map(|w| {
        let head = rest.get(..w.len())?;
        let hit = head == w.as_bytes() || (any_case && head.eq_ignore_ascii_case(w.as_bytes()));
        hit.then_some(w.len() + 1)
    })
}

/// Walk `text`, cutting a piece wherever `matcher` matches. Text it does not
/// match stays together as its own piece, as in llama.cpp.
fn split_with<'a>(text: &'a str, matcher: impl Fn(&str) -> Option<usize>) -> Vec<&'a str> {
    let mut out = Vec::new();
    let (mut i, mut gap) = (0, 0);
    while i < text.len() {
        match matcher(&text[i..]) {
            Some(n) => {
                if gap < i {
                    out.push(&text[gap..i]);
                }
                out.push(&text[i..i + n]);
                i += n;
                gap = i;
            }
            None => i += text[i..].chars().next().map_or(1, char::len_utf8),
        }
    }
    if gap < text.len() {
        out.push(&text[gap..]);
    }
    out
}

/// Apply one more pattern to each piece the previous one produced.
fn resplit<'a>(pieces: Vec<&'a str>, matcher: impl Fn(&str) -> Option<usize>) -> Vec<&'a str> {
    pieces.into_iter().flat_map(|p| split_with(p, &matcher)).collect()
}

/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`
fn split_gpt2(text: &str) -> Vec<&str> {
    split_with(text, |s| {
        if let Some(n) = contraction(s, false) {
            return Some(n);
        }
        let space = usize::from(s.starts_with(' '));
        let body = &s[space..];
        for class in [is_letter as fn(char) -> bool, is_number, other] {
            let n = run(body, usize::MAX, class);
            if n > 0 {
                return Some(space + n);
            }
        }
        let ws = run(s, usize::MAX, char::is_whitespace);
        if ws == 0 {
            None
        } else {
            trailing_space(s, ws)
        }
    })
}

/// `(?i)contraction|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,digits}|`
/// ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_qwen(text: &str, digits: usize) -> Vec<&str> {
    split_with(text, |s| {
        if let Some(n) = contraction(s, true) {
            return Some(n);
        }
        let first = s.chars().next()?;
        // A word, with at most one leading character that is not a newline,
        // letter or number.
        let lead = if newline(first) || is_letter(first) || is_number(first) { 0 } else { first.len_utf8() };
        let word = run(&s[lead..], usize::MAX, is_letter);
        if word > 0 {
            return Some(lead + word);
        }
        let number = run(s, digits, is_number);
        if number > 0 {
            return Some(number);
        }
        let space = usize::from(first == ' ');
        let punct = run(&s[space..], usize::MAX, other);
        if punct > 0 {
            let n = space + punct;
            return Some(n + run(&s[n..], usize::MAX, newline));
        }
        let ws = run(s, usize::MAX, char::is_whitespace);
        if ws == 0 {
            return None;
        }
        if let Some(last) = s[..ws].rfind(newline) {
            return Some(last + 1);
        }
        trailing_space(s, ws).or(Some(ws))
    })
}

/// GPT-2 writes every byte as a printable character: printable bytes stand for
/// themselves and the other 68 are numbered in order from U+0100.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut extra = 0;
    for (b, slot) in out.iter_mut().enumerate() {
        let printable = matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let cp = if printable {
            b as u32
        } else {
            extra += 1;
            255 + extra
        };
        *slot = char::from_u32(cp).expect("below U+0200");
    }
    out
}

/// The inverse of `byte_chars`; text outside the alphabet is kept as UTF-8.
fn unmap_bytes(piece: &str, out: &mut Vec<u8>) {
    let table = byte_chars();
    for ch in piece.chars() {
        match table.iter().position(|&c| c == ch) {
            Some(b) => out.push(b as u8),
            None => out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes()),
        }
    }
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
        let byte_level = model == "gpt2";
        let mut merges: HashMap<String, HashMap<String, u32>> = HashMap::new();
        if byte_level {
            let list = g
                .get("tokenizer.ggml.merges")
                .and_then(|v| v.as_array())
                .ok_or("GGUF has no tokenizer.ggml.merges, which a gpt2 tokenizer needs")?;
            for (rank, m) in list.iter().enumerate() {
                if let Some((a, b)) = m.as_str().and_then(|m| m.split_once(' ')) {
                    merges.entry(a.to_string()).or_default().entry(b.to_string()).or_insert(rank as u32);
                }
            }
        }
        Ok(Tokenizer {
            id_to_piece,
            piece_to_id,
            scores,
            types,
            bos,
            eos,
            // As in llama.cpp: SentencePiece vocabularies add BOS unless the file
            // says otherwise, byte-level ones only when it asks.
            add_bos: g.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()).unwrap_or(!byte_level),
            add_space_prefix: true,
            model,
            specials,
            merges,
            pre: Pre::from_name(g.str("tokenizer.ggml.pre")),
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
        if self.add_bos || tmp.is_empty() {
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

    /// Byte-level BPE: split into words, spell each word's bytes in the GPT-2
    /// alphabet, then merge the lowest-ranked adjacent pair until none is left.
    fn encode_byte_level(&self, text: &str, out: &mut Vec<u32>) {
        let table = byte_chars();
        let mut word = String::new();
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for chunk in self.pre.split(text) {
            word.clear();
            parts.clear();
            for b in chunk.bytes() {
                let start = word.len();
                word.push(table[b as usize]);
                parts.push((start, word.len()));
            }
            loop {
                let best = parts
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, p)| {
                        let right = self.merges.get(&word[p[0].0..p[0].1])?;
                        Some((*right.get(&word[p[1].0..p[1].1])?, i))
                    })
                    .min();
                let Some((_, i)) = best else { break };
                parts[i].1 = parts[i + 1].1;
                parts.remove(i + 1);
            }
            for &(a, b) in &parts {
                // Every single byte is in a well-formed vocabulary; a symbol
                // that is not has no id to stand for it.
                if let Some(&id) = self.piece_to_id.get(&word[a..b]) {
                    out.push(id);
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_first_space: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_first_space)).into_owned()
    }

    /// The bytes behind `ids`. One token may hold only part of a character, so
    /// streaming callers join these before reading them as text.
    pub fn decode_bytes(&self, ids: &[u32], skip_first_space: bool) -> Vec<u8> {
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
            if self.model == "gpt2" {
                // User-defined pieces are stored as plain text.
                if ty == TYPE_USER_DEFINED {
                    bytes.extend(piece.as_bytes());
                } else {
                    unmap_bytes(piece, &mut bytes);
                }
                continue;
            }
            let mut s = piece.replace('\u{2581}', " ");
            if n == 0 && skip_first_space && s.starts_with(' ') {
                s.remove(0);
            }
            bytes.extend(s.as_bytes());
        }
        bytes
    }

    pub fn piece(&self, id: u32) -> &str {
        self.id_to_piece.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }
}

/// Turns a stream of token bytes into text, holding back an unfinished
/// character until the rest of it arrives.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let keep = match std::str::from_utf8(&self.pending) {
            Ok(_) => 0,
            // Walk past invalid bytes to see whether the tail is merely cut off.
            Err(_) => {
                let mut at = 0;
                loop {
                    match std::str::from_utf8(&self.pending[at..]) {
                        Ok(_) => break 0,
                        Err(e) => match e.error_len() {
                            Some(bad) => at += e.valid_up_to() + bad,
                            None => break self.pending.len() - at - e.valid_up_to(),
                        },
                    }
                }
            }
        };
        let ready = self.pending.len() - keep;
        let text = String::from_utf8_lossy(&self.pending[..ready]).into_owned();
        self.pending.drain(..ready);
        text
    }

    /// Whatever is still held when the stream ends.
    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}
