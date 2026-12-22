//! Unit tests for the host-side pieces that do not need a model on disk.

use crate::gguf::{Gguf, Value};
use crate::json::Json;
use crate::tensor::{f16_to_f32, f32_to_f16};
use crate::{expand_template, plan_stages, positional, stage_values, ANSWER_TPL, LOOP_TPL, OUTPUT_TPL, REASONER_TPL};

#[test]
fn json_roundtrip() {
    let src = r#"{"arch":"llama","layers":4,"fused":true,"schedule":["a","b"],"x":-1.5}"#;
    let v = Json::parse(src).expect("parse");
    assert_eq!(v.get("arch").and_then(|v| v.as_str()), Some("llama"));
    assert_eq!(v.get("layers").and_then(|v| v.as_usize()), Some(4));
    assert_eq!(v.get("fused").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(v.get("schedule").and_then(|v| v.as_arr()).map(|a| a.len()), Some(2));
    let again = Json::parse(&v.stringify(0).expect("stringifies")).expect("reparse");
    assert_eq!(again, v);
}

#[test]
fn f16_roundtrip_is_lossless_for_representable_values() {
    for &v in &[0.0f32, 1.0, -2.5, 0.0625, 1024.0, 65504.0] {
        let h = f32_to_f16(v);
        assert_eq!(f16_to_f32(h), v, "value {v}");
    }
    // rounding, not truncation
    let h = f32_to_f16(0.1);
    assert!((f16_to_f32(h) - 0.1).abs() < 1e-3);
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// `expect_err` would need `Debug` on a struct that owns the whole file image.
fn parse_err(b: Vec<u8>) -> String {
    match Gguf::parse(b) {
        Ok(_) => panic!("expected the parser to reject this image"),
        Err(e) => e,
    }
}

/// A `.quf` image with one Q4_0+Q8_0 weight, and a residual offset the caller
/// controls so the range check can be exercised.
fn tiny_quf(res_off: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"QUF1");
    b.extend_from_slice(&1u32.to_le_bytes()); // QUF version
    b.extend_from_slice(&0u32.to_le_bytes()); // scheme quf12
    b.extend_from_slice(&1u64.to_le_bytes()); // tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // kv
    put_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut b, "llama");
    put_str(&mut b, "w");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&32u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&2u32.to_le_bytes()); // q4_0 base
    b.extend_from_slice(&8u32.to_le_bytes()); // q8_0 residual
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&res_off.to_le_bytes());
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b.resize(b.len() + 18 + 34, 0);
    b
}

/// Build a minimal but well formed GGUF image in memory.
fn tiny_gguf() -> Vec<u8> {
    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes()); // tensors
    b.extend_from_slice(&2u64.to_le_bytes()); // kv pairs

    put_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut b, "llama");

    put_str(&mut b, "llama.block_count");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&7u32.to_le_bytes());

    put_str(&mut b, "w");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // f32
    b.extend_from_slice(&0u64.to_le_bytes()); // offset

    while b.len() % 32 != 0 {
        b.push(0);
    }
    for v in [1.0f32, 2.0, 3.0, 4.0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn gguf_header_and_tensor_are_parsed() {
    let g = Gguf::parse(tiny_gguf()).expect("parse gguf");
    assert_eq!(g.version, 3);
    assert_eq!(g.arch(), "llama");
    assert_eq!(g.u32("llama.block_count"), Some(7));
    let t = g.tensor("w").expect("tensor w");
    assert_eq!(t.cols(), 4);
    assert_eq!(t.rows(), 1);
    let bytes = g.tensor_bytes(t);
    let v: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(v, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(matches!(g.get("general.architecture"), Some(Value::Str(_))));
}

/// The reader treats model files as untrusted. A lying count or an offset past
/// the end must come back as an error, not an allocation or a slice panic.
#[test]
fn crafted_headers_are_rejected_without_panicking() {
    // A tensor count no file of this size could hold.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(1u64 << 60).to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    assert!(Gguf::parse(b).is_err(), "huge tensor count must be rejected");

    // A metadata array claiming u64::MAX elements from an empty buffer.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    put_str(&mut b, "x");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    let err = parse_err(b);
    assert!(err.contains("cannot fit"), "unexpected error: {err}");

    // An unknown metadata type used to panic; it must be a clean error now.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    put_str(&mut b, "x");
    b.extend_from_slice(&99u32.to_le_bytes());
    assert!(Gguf::parse(b).is_err(), "unknown value type must be rejected");

    // A block format whose columns are not a multiple of 32 cannot be sized.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    put_str(&mut b, "w");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&33u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&2u32.to_le_bytes()); // q4_0
    b.extend_from_slice(&0u64.to_le_bytes());
    let err = parse_err(b);
    assert!(err.contains("multiple of 32"), "unexpected error: {err}");

    // A metadata key whose declared length runs past the end of the file. The
    // per-item reads have to be checked, not just the item count.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1_000_000u64.to_le_bytes());
    b.resize(b.len() + 16, 0);
    let err = parse_err(b);
    assert!(err.contains("truncated"), "unexpected error: {err}");

    // A tensor record claiming a million dimensions: the GGUF path needs the
    // same cap the QUF path has, or the dims loop reads past the file.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    put_str(&mut b, "w");
    b.extend_from_slice(&1_000_000u32.to_le_bytes());
    b.resize(b.len() + 32, 0);
    let err = parse_err(b);
    assert!(err.contains("dimensions"), "unexpected error: {err}");

    // An array of two f64 elements cannot fit in two remaining bytes even
    // though it can fit in "some" bytes: the count check must use the real
    // element width, or the reader walks off the end.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    put_str(&mut b, "x");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&12u32.to_le_bytes()); // f64 elements
    b.extend_from_slice(&2u64.to_le_bytes());
    b.resize(b.len() + 2, 0);
    let err = parse_err(b);
    assert!(err.contains("cannot fit"), "unexpected error: {err}");
}

fn gguf_with_alignment(a: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    put_str(&mut b, "general.alignment");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&a.to_le_bytes());
    b
}

/// Alignment is a divisor and a shift amount, so only a small power of two may
/// reach it: zero divides, a huge value overflows the align-up.
#[test]
fn alignment_must_be_a_small_power_of_two() {
    assert!(Gguf::parse(gguf_with_alignment(32)).is_ok());
    for bad in [0u32, 3, 1 << 20] {
        let e = parse_err(gguf_with_alignment(bad));
        assert!(e.contains("power of two"), "alignment {bad} was accepted: {e}");
    }
}

/// `open` is the path every command takes, so a bad file has to arrive as a
/// message the CLI can print — not a panic, which discards the reason and the
/// exit status.
#[test]
fn open_reports_bad_files_instead_of_panicking() {
    let mut path = std::env::temp_dir();
    path.push(format!("llz-corrupt-{}.gguf", std::process::id()));
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(1u64 << 60).to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    std::fs::write(&path, &b).unwrap();

    let name = path.to_str().unwrap().to_string();
    let err = match Gguf::open(&name) {
        Ok(_) => panic!("a header claiming 2^60 tensors was accepted"),
        Err(e) => e,
    };
    assert!(err.contains("cannot fit"), "unexpected message: {err}");
    let _ = std::fs::remove_file(&path);

    // A missing file is an error with a reason, not a panic either.
    match Gguf::open("llz-no-such-model.gguf") {
        Ok(_) => panic!("a missing file opened"),
        Err(e) => assert!(!e.is_empty(), "error message should say why"),
    }
}

/// The base is reserved for the whole context, the residual lives in an arena
/// holding only kept rows, and each row owns a slot that points into it.
#[test]
fn kv_iquf_reserves_base_and_sparsifies_residuals() {
    use crate::model::NO_RES;
    let row = 192; // 6 blocks: one cached K row in smolLM
    let slots = 4 * 4; // one u32 slot per context row
    let mut c = crate::model::KvIquf::new(4, row, None);
    assert_eq!(c.bytes(), 4 * 108 + slots, "base and slots are reserved");
    assert_eq!(c.res_bytes(), 0);
    c.write(0, &[0.5; 192]);
    assert_eq!(c.bytes(), 4 * 108 + slots + 60, "the arena follows written rows");
    c.write(1, &[0.25; 192]);
    assert_eq!(c.bytes(), 4 * 108 + slots + 120);
    assert_eq!(c.res_at(), &[0, 1, NO_RES, NO_RES], "slots name arena rows");
    let d = c.clone();
    assert_eq!(d.bytes(), c.bytes(), "a clone owns the same rows");

    // A threshold only rejects a row when the base alone is good enough, and a
    // rejected row takes no arena bytes at all.
    let mut loose = crate::model::KvIquf::new(1, row, Some(1.0));
    loose.write(0, &[0.5; 192]); // exactly representable in q4_0
    assert_eq!(loose.rows_kept(), 0, "a loose threshold must drop the residual");
    assert_eq!(loose.res_bytes(), 0, "a dropped residual frees its bytes");
    assert_eq!(loose.res_at(), &[NO_RES]);

    let mut tight = crate::model::KvIquf::new(1, row, Some(0.0));
    let ramp: Vec<f32> = (0..row).map(|i| i as f32 * 0.1).collect();
    tight.write(0, &ramp); // q4_0 cannot follow a ramp
    assert_eq!(tight.rows_kept(), 1, "any nonzero base error keeps the residual");
    assert_eq!(tight.res_bytes(), 60);

    // Mixed rows: the arena holds the kept row only and its slot says which.
    let mut mixed = crate::model::KvIquf::new(2, row, Some(0.02));
    mixed.write(0, &[0.5; 192]); // clean: dropped
    mixed.write(1, &ramp); // ramp: kept
    assert_eq!(mixed.res_bytes(), 60, "only the kept row is in the arena");
    assert_eq!(mixed.res_at(), &[NO_RES, 0], "the dropped row has no slot");
}

/// A file that parses but lacks a tensor decode needs must fail with the name
/// of that tensor, not panic on the first token.

#[test]
fn missing_tensors_are_named_at_load() {
    let names = crate::model::required_names(2);
    assert_eq!(names.len(), 2 + 2 * 9);
    assert!(names.contains(&"token_embd.weight".to_string()));
    assert!(names.contains(&"blk.1.ffn_down.weight".to_string()));
    // output.weight is optional (tied embeddings), so it must not be demanded.
    assert!(!names.contains(&"output.weight".to_string()));

    let empty: std::collections::HashMap<String, crate::tensor::Tensor> = std::collections::HashMap::new();
    let err = crate::model::require_tensors(&empty, 1).unwrap_err();
    assert!(err.contains("missing tensor `token_embd.weight`"), "{err}");
}

#[test]
fn attention_bias_of_the_wrong_length_is_rejected_at_load() {
    use crate::tensor::{Tensor, Weight};
    let tensor = |name: &str, rows: usize, cols: usize| {
        let t = Tensor { name: name.into(), rows, cols, w: Weight::F32(vec![0.0; rows * cols]) };
        (name.to_string(), t)
    };
    let mut tensors: std::collections::HashMap<_, _> =
        crate::model::required_names(1).iter().map(|n| tensor(n, 4, 4)).collect();
    tensors.extend([tensor("blk.0.attn_q.bias", 1, 4)]);
    crate::model::require_tensors(&tensors, 1).expect("a bias as long as the projection");

    tensors.extend([tensor("blk.0.attn_q.bias", 1, 3)]);
    let err = crate::model::require_tensors(&tensors, 1).unwrap_err();
    assert!(err.contains("`blk.0.attn_q.bias` holds 3 values"), "{err}");
}

#[test]
fn split_patterns_cut_where_llama_cpp_does() {
    use crate::tokenizer::Pre;
    assert_eq!(Pre::Qwen2.split("I'M at 42, ok?\n\n  x"), ["I", "'M", " at", " ", "4", "2", ",", " ok", "?\n\n", " ", " x"]);
    assert_eq!(Pre::Llama3.split("12345"), ["123", "45"]);
    assert_eq!(Pre::Gpt2.split("a —b"), ["a", " —", "b"]);
    // The fallback peels punctuation off first, so the space stays behind.
    assert_eq!(Pre::Default.split("a —b"), ["a", " ", "—", "b"]);
    assert_eq!(Pre::SmolLm.split("in 2024"), ["in", " ", "2", "0", "2", "4"]);
    // A combining vowel sign is not a letter.
    assert_eq!(Pre::Qwen2.split("कि"), ["क", "ि"]);
}

#[test]
fn a_character_split_across_tokens_is_held_until_whole() {
    let mut s = crate::tokenizer::Utf8Stream::default();
    assert_eq!(s.push(b"a\xE2\x80"), "a");
    assert_eq!(s.push(b"\x99b"), "\u{2019}b");
    assert_eq!(s.push(b"\xFF\xC3"), "\u{FFFD}");
    assert_eq!(s.push(b"\xA9"), "é");
    assert_eq!(s.push(b"\xC3"), "");
    assert_eq!(s.finish(), "\u{FFFD}");
}

#[test]
fn quf_container_parses_and_rejects_out_of_range_streams() {
    let g = Gguf::parse(tiny_quf(18)).expect("valid quf");
    assert_eq!(g.quf, Some(0));
    assert_eq!(g.tensors.len(), 2);
    let base = g.tensor("w.quf.base").expect("base stream");
    assert_eq!(g.tensor_bytes(base).len(), 18);
    let res = g.tensor("w.quf.res").expect("residual stream");
    assert_eq!(g.tensor_bytes(res).len(), 34);

    let err = parse_err(tiny_quf(1 << 40));
    assert!(err.contains("but the file is"), "unexpected error: {err}");
}

#[test]
fn bf16_gemv_matches_the_dequantized_reference() {
    use crate::backend::cpu::{gemv_ref, Cpu};
    use crate::tensor::{Tensor, Weight};

    // Enough rows to split across the pool. 52 columns is six full 8-lane vectors
    // and a 4-lane tail, so the kernel's scalar remainder runs as well.
    let (rows, cols) = (300usize, 52usize);
    let mut raw = Vec::with_capacity(rows * cols * 2);
    for i in 0..rows * cols {
        let v = ((i as f32) * 0.173).sin() * 0.5;
        raw.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.37).cos()).collect();
    let t = Tensor { name: "t".into(), rows, cols, w: Weight::Bf16(raw.into()) };

    // Float weights need no quantized scratch, so an empty slice is correct here.
    let cpu = Cpu::new(4);
    let mut got = vec![0f32; rows];
    cpu.gemv(&t, &x, &mut got, &mut []);
    let mut want = vec![0f32; rows];
    gemv_ref(&t, &x, &mut want);
    for (r, (g, e)) in got.iter().zip(&want).enumerate() {
        assert!((g - e).abs() <= 1e-4 * e.abs().max(1.0), "bf16 row {r}: {g} vs {e}");
    }
}

#[test]
fn quantized_gemv_matches_dequantized_reference() {
    use crate::backend::cpu::{quantize_q4_0, Cpu};
    use crate::tensor::{Tensor, Weight};

    let (rows, cols) = (8usize, 64usize);
    let mut seed = 99u64;
    let mut rnd = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let t = Tensor { name: "t".into(), rows, cols, w: Weight::Q4_0(quantize_q4_0(&w).into()) };

    let cpu = Cpu::new(2);
    let mut y = vec![0.0f32; rows];
    let mut scratch = vec![0u8; cols / 32 * 34];
    cpu.gemv(&t, &x, &mut y, &mut scratch);

    // reference: dequantize the stored weights, dot with the same input
    let mut mag = 0.0f32;
    for (r, yr) in y.iter().enumerate() {
        let row = t.row_f32(r);
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
            mag += (row[c] * x[c]).abs();
        }
        assert!(
            (*yr - acc).abs() <= 0.02 * (mag / rows as f32) * cols as f32 + 1e-2,
            "row {r}: {} vs {acc}",
            *yr
        );
    }
}

#[test]
fn sampler_is_deterministic_and_respects_top_k() {
    use crate::sampler::Sampler;
    let mut logits = vec![0.0f32; 16];
    logits[3] = 5.0;
    logits[7] = 1.0;
    let mut s = Sampler::new(0.8, 2, 1.0, 1.0, 42);
    for _ in 0..32 {
        let t = s.sample(&mut logits.clone(), &[]);
        assert!(t == 3 || t == 7, "top-k let {t} through");
    }
    let mut greedy = Sampler::new(0.0, 0, 1.0, 1.0, 1);
    assert_eq!(greedy.sample(&mut logits.clone(), &[]), 3);
}

/// A token repeated in the penalty window is penalized once, not once per copy.
/// Token 1 starts ahead of token 2 (2.0 vs 1.7). One penalty leaves it ahead
/// (2.0 / 1.1 = 1.82); five compounded penalties would drop it below (0.91).
#[test]
fn repeat_penalty_counts_each_recent_token_once() {
    use crate::sampler::Sampler;
    let logits = vec![0.0f32, 2.0, 1.7];
    let mut greedy = Sampler::new(0.0, 0, 1.0, 1.1, 1);
    assert_eq!(greedy.sample(&mut logits.clone(), &[1, 1, 1, 1, 1]), 1);
}

/// Only the last 64 tokens are penalized. Token 2 (1.7) is penalized to 1.55
/// when it is in the window, which loses to token 1 (1.6); outside the window it
/// keeps 1.7 and wins.
#[test]
fn repeat_penalty_looks_back_64_tokens_only() {
    use crate::sampler::Sampler;
    let logits = vec![0.0f32, 1.6, 1.7];
    let mut greedy = Sampler::new(0.0, 0, 1.0, 1.1, 1);
    let mut outside = vec![2u32];
    outside.extend_from_slice(&[0; 64]);
    assert_eq!(greedy.sample(&mut logits.clone(), &outside), 2);
    let mut inside = vec![2u32];
    inside.extend_from_slice(&[0; 63]);
    assert_eq!(greedy.sample(&mut logits.clone(), &inside), 1);
}

/// NaN logits are never chosen, whether the top-k list is full or not.
#[test]
fn nan_logits_are_never_sampled() {
    use crate::sampler::Sampler;
    let logits = vec![f32::NAN, 1.0, f32::NAN, 0.5];
    let mut s = Sampler::new(0.8, 2, 1.0, 1.0, 9);
    let mut s_all = Sampler::new(0.8, 0, 1.0, 1.0, 9);
    for _ in 0..64 {
        let t = s.sample(&mut logits.clone(), &[]);
        assert!(t == 1 || t == 3, "sampled a NaN logit: {t}");
        let u = s_all.sample(&mut logits.clone(), &[]);
        assert!(u == 1 || u == 3, "sampled a NaN logit: {u}");
    }
    assert_eq!(Sampler::new(0.8, 2, 1.0, 1.0, 9).sample(&mut [f32::NAN; 4], &[]), 0);
}

/// Top-p keeps the smallest prefix that reaches its mass, so a token holding
/// nearly all of it is the only one ever drawn.
#[test]
fn top_p_keeps_the_nucleus_only() {
    use crate::sampler::Sampler;
    let mut logits = vec![0.0f32; 32];
    logits[5] = 12.0;
    for seed in 1..=64u64 {
        let mut s = Sampler::new(1.0, 0, 0.5, 1.0, seed);
        assert_eq!(s.sample(&mut logits.clone(), &[]), 5);
    }
}

/// Decode attention spreads heads over the pool once the context is long enough.
/// Each head is independent, so 300 positions must give the same logits bit for bit
/// on one thread and on four.
#[test]
fn parallel_decode_attention_is_bit_identical_to_serial() {
    use crate::model::{Model, Runner};
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tiny-q4_0-quf12r.quf");
    let run = |threads: usize| -> Vec<u32> {
        let model = Model::load(tiny, threads).expect("tiny fixture loads");
        let vocab = model.cfg.vocab;
        let mut r = Runner::new(model, 320).expect("tiny runner builds");
        let n = 300;
        for i in 0..n {
            r.forward(((i * 7) % vocab) as u32, i + 1 == n);
        }
        r.s.logits.iter().map(|v| v.to_bits()).collect()
    };
    assert_eq!(run(1), run(4));
}

/// A QUF pair must reconstruct closer than its base stream alone, and the
/// base-only path must produce exactly the base format's answer.
#[test]
fn quf_pair_refines_its_base_and_base_only_matches_it() {
    use crate::backend::cpu::{quantize_q4_0, quf_dequant, quf_encode, Cpu};
    use crate::tensor::{Quf, Tensor, Weight};

    let (rows, cols) = (64usize, 64usize);
    let mut seed = 7u64;
    let mut rnd = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();

    let scheme = Quf::Q12R;
    let mut base = Vec::new();
    let mut res = Vec::new();
    for r in 0..rows {
        let (b, rr) = quf_encode(&w[r * cols..(r + 1) * cols], scheme);
        base.extend_from_slice(&b);
        res.extend_from_slice(&rr);
    }
    let t = Tensor {
        name: "q".into(),
        rows,
        cols,
        w: Weight::Quf { scheme, base: Box::new(Weight::Q4_0(base.clone().into())), res: Box::new(Weight::Q8_0(res.clone().into())) },
    };

    // Pair error versus base-only error on the same weights.
    let b = quantize_q4_0(&w);
    let mut back = vec![0.0f32; cols];
    let mut pair_se = 0.0f64;
    let mut base_se = 0.0f64;
    let mut mag = 0.0f64;
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let bb = &base[r * (cols / 32 * 18)..(r + 1) * (cols / 32 * 18)];
        let rr = &res[r * (cols / 32 * 34)..(r + 1) * (cols / 32 * 34)];
        quf_dequant(bb, rr, &mut back, scheme);
        for i in 0..cols {
            pair_se += ((back[i] - row[i]) as f64).powi(2);
            mag += (row[i] as f64).powi(2);
        }
        crate::backend::cpu::dequant_q4_0(&b[r * (cols / 32 * 18)..(r + 1) * (cols / 32 * 18)], &mut back);
        for i in 0..cols {
            base_se += ((back[i] - row[i]) as f64).powi(2);
        }
    }
    let pair_rel = (pair_se / mag).sqrt();
    let base_rel = (base_se / mag).sqrt();
    assert!(pair_rel * 3.0 < base_rel, "pair {pair_rel} vs base {base_rel}");

    // The fused kernel and the base-only path.
    let cpu = Cpu::new(2);
    let mut y = vec![0.0f32; rows];
    let mut scratch = vec![0u8; cols / 32 * 34];
    cpu.gemv(&t, &x, &mut y, &mut scratch);
    let mut worst = 0.0f32;
    for (r, yr) in y.iter().enumerate() {
        let row = t.row_f32(r);
        let acc: f32 = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        worst = worst.max((*yr - acc).abs());
    }
    assert!(worst < 0.05, "fused gemv off by {worst}");

    let mut cpu_base = Cpu::new(2);
    cpu_base.quf_base_only = true;
    let mut yb = vec![0.0f32; rows];
    cpu_base.gemv(&t, &x, &mut yb, &mut scratch);
    let t4 = Tensor { name: "b".into(), rows, cols, w: Weight::Q4_0(b.clone().into()) };
    let mut y4 = vec![0.0f32; rows];
    cpu_base.gemv(&t4, &x, &mut y4, &mut scratch);
    for r in 0..rows {
        assert!((yb[r] - y4[r]).abs() < 1e-4, "base-only path diverged on row {r}");
    }
}

#[test]
fn fused_multi_gemv_is_bit_identical_to_separate_calls() {
    // q/k/v share one activation, so the fused dispatch decides the row split
    // for all three matrices at once. That changes which thread walks which row,
    // which must not change a single bit: the per-row dot order is untouched.
    use crate::backend::cpu::{quantize_q4_0, quantize_q8_0, Cpu};
    use crate::tensor::{Tensor, Weight};
    let cols = 96; // three blocks
    let rows = [5usize, 3, 7];
    let mut seed = 0x5eed_1234u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / 128.0 - 1.0
    };
    let x: Vec<f32> = (0..cols).map(|_| next()).collect();
    // One Q4_0, one Q8_0, one Q4_0: the fused round has to handle a mix.
    let mut mk = |r: usize, q8: bool| -> Tensor {
        let w: Vec<f32> = (0..r * cols).map(|_| next()).collect();
        let w = if q8 { Weight::Q8_0(quantize_q8_0(&w).into()) } else { Weight::Q4_0(quantize_q4_0(&w).into()) };
        Tensor { name: format!("t{r}"), rows: r, cols, w }
    };
    let ts = [mk(rows[0], false), mk(rows[1], true), mk(rows[2], false)];

    for threads in [1usize, 3] {
        let cpu = Cpu::new(threads);
        let mut xq = vec![0u8; cols / 32 * 34];
        cpu.quantize_act(&x, &mut xq);

        let mut sep: Vec<Vec<f32>> = rows.iter().map(|r| vec![0.0f32; *r]).collect();
        for (t, y) in ts.iter().zip(sep.iter_mut()) {
            cpu.gemv_prepared(t, &xq, y);
        }
        let mut fused: Vec<Vec<f32>> = rows.iter().map(|r| vec![0.0f32; *r]).collect();
        let mut outs: Vec<&mut [f32]> = fused.iter_mut().map(|v| v.as_mut_slice()).collect();
        let refs: Vec<&Tensor> = ts.iter().collect();
        cpu.gemv_multi_prepared(&refs, &xq, &mut outs);

        for (m, (a, b)) in sep.iter().zip(fused.iter()).enumerate() {
            for r in 0..a.len() {
                assert_eq!(
                    a[r], b[r],
                    "matrix {m} row {r} at {threads} thread(s): fused result is not bit-identical"
                );
            }
        }
    }
}

#[test]
fn quf_tensors_fall_back_instead_of_panicking() {
    // A `.quf` tensor reports its *base* format from `dtype()`, so probing the
    // dtype in the paired/fused GEMV entry points sent it down a path that only
    // understands a single raw block stream. Running a `.quf` model panicked with
    // `raw blocks` while every unit test stayed green, so this test goes through
    // both new entry points with a QUF tensor on purpose.
    use crate::backend::cpu::{quantize_q4_0, quf_encode, Cpu};
    use crate::tensor::Quf;
    use crate::tensor::{Tensor, Weight};

    let (rows, cols) = (6usize, 64usize);
    let mut seed = 0xabcdef01u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / 256.0 - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let x2: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let (base, res) = quf_encode(&w, Quf::Q12R);
    let t = Tensor {
        name: "quf".into(),
        rows,
        cols,
        w: Weight::Quf {
            scheme: Quf::Q12R,
            base: Box::new(Weight::Q4_0(base.into())),
            res: Box::new(Weight::Q8_0(res.into())),
        },
    };

    let cpu = Cpu::new(2);
    let mut scratch = vec![0u8; cols / 32 * 34];
    let mut scratch2 = vec![0u8; cols / 32 * 34];

    // paired entry point: two single calls, bit for bit
    let (mut a, mut b) = (vec![0.0f32; rows], vec![0.0f32; rows]);
    let (mut pa, mut pb) = (vec![0.0f32; rows], vec![0.0f32; rows]);
    cpu.gemv(&t, &x, &mut a, &mut scratch);
    cpu.gemv(&t, &x2, &mut b, &mut scratch2);
    cpu.gemv_pair(&t, &x, &x2, &mut pa, &mut pb, &mut scratch, &mut scratch2);
    assert_eq!(a, pa, "gemv_pair must fall back to the single path for QUF");
    assert_eq!(b, pb, "gemv_pair must fall back to the single path for QUF");

    // fused entry point: one prepared call, bit for bit
    let mut xq = vec![0u8; cols / 32 * 34];
    cpu.quantize_act(&x, &mut xq);
    let mut one = vec![0.0f32; rows];
    cpu.gemv_prepared(&t, &xq, &mut one);
    let mut fused = vec![0.0f32; rows];
    {
        let mut outs: Vec<&mut [f32]> = vec![fused.as_mut_slice()];
        cpu.gemv_multi_prepared(&[&t], &xq, &mut outs);
    }
    assert_eq!(one, fused, "gemv_multi_prepared must fall back for QUF");

    // and a plain Q4_0 tensor still takes the fused path with equal results
    let t4 = Tensor { name: "q4".into(), rows, cols, w: Weight::Q4_0(quantize_q4_0(&w).into()) };
    let mut one4 = vec![0.0f32; rows];
    cpu.gemv_prepared(&t4, &xq, &mut one4);
    let mut fused4 = vec![0.0f32; rows];
    {
        let mut outs: Vec<&mut [f32]> = vec![fused4.as_mut_slice()];
        cpu.gemv_multi_prepared(&[&t4], &xq, &mut outs);
    }
    assert_eq!(one4, fused4, "fused path changed a Q4_0 result");
    // quad entry point: four single calls, bit for bit, on a plain Q4_0
    // tensor; a QUF tensor must fall back rather than panic.
    {
        let x3: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        let x4: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        let (mut y0, mut y1, mut y2v, mut y3v) =
            (vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows]);
        let (mut q0, mut q1, mut q2, mut q3) =
            (vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows]);
        let mut s0 = vec![0u8; cols / 32 * 34];
        let mut s1 = vec![0u8; cols / 32 * 34];
        let mut s2 = vec![0u8; cols / 32 * 34];
        let mut s3 = vec![0u8; cols / 32 * 34];
        cpu.gemv(&t4, &x, &mut y0, &mut s0);
        cpu.gemv(&t4, &x2, &mut y1, &mut s1);
        cpu.gemv(&t4, &x3, &mut y2v, &mut s2);
        cpu.gemv(&t4, &x4, &mut y3v, &mut s3);
        cpu.gemv_quad(
            &t4,
            &[&x, &x2, &x3, &x4],
            &mut [q0.as_mut_slice(), q1.as_mut_slice(), q2.as_mut_slice(), q3.as_mut_slice()],
            &mut [s0.as_mut_slice(), s1.as_mut_slice(), s2.as_mut_slice(), s3.as_mut_slice()],
        );
        assert_eq!(y0, q0, "gemv_quad changed token 0");
        assert_eq!(y1, q1, "gemv_quad changed token 1");
        assert_eq!(y2v, q2, "gemv_quad changed token 2");
        assert_eq!(y3v, q3, "gemv_quad changed token 3");
        // QUF falls back, it does not panic.
        cpu.gemv_quad(
            &t,
            &[&x, &x2, &x3, &x4],
            &mut [q0.as_mut_slice(), q1.as_mut_slice(), q2.as_mut_slice(), q3.as_mut_slice()],
            &mut [s0.as_mut_slice(), s1.as_mut_slice(), s2.as_mut_slice(), s3.as_mut_slice()],
        );
        cpu.gemv(&t, &x, &mut y0, &mut s0);
        assert_eq!(y0, q0, "gemv_quad must fall back to the single path for QUF");
    }

}


#[test]
fn batched_prefill_matches_one_token_at_a_time() {
    // Several matrices against a batch wider than one kernel pass. Each output
    // must equal the single-vector result exactly: batching changes how often
    // the weights are read, not the arithmetic.
    use crate::backend::cpu::{quantize_q4_0, quantize_q8_0, Cpu};
    use crate::gguf::DType;
    use crate::tensor::{Tensor, Weight};

    let cols = 512usize;
    let n = 11usize;
    let mut seed = 0xfeed_abcd_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / 200.0 - 1.0
    };
    let x: Vec<f32> = (0..n * cols).map(|_| next()).collect();
    let mk = |rows: usize, w: Weight| Tensor { name: format!("m{rows}"), rows, cols, w };
    let q4: Vec<f32> = (0..7 * cols).map(|_| next()).collect();
    let q8: Vec<f32> = (0..3 * cols).map(|_| next()).collect();
    // Any bytes make a valid Q4_K block; only the two block scales must be finite.
    let mut k: Vec<u8> = (0..5 * cols / 256 * 144).map(|i| (i * 37 + 11) as u8).collect();
    for block in k.chunks_exact_mut(144) {
        block[..4].copy_from_slice(&[0x00, 0x20, 0x00, 0x24]);
    }
    let ts = [
        mk(7, Weight::Q4_0(quantize_q4_0(&q4).into())),
        mk(3, Weight::Q8_0(quantize_q8_0(&q8).into())),
        mk(5, Weight::Block(DType::Q4K, k.into())),
    ];

    for threads in [1usize, 4] {
        let cpu = Cpu::new(threads);
        let bytes = cols / 32 * 34;
        let mut xq = vec![0u8; n * bytes];
        for (row, out) in x.chunks_exact(cols).zip(xq.chunks_exact_mut(bytes)) {
            cpu.quantize_act(row, out);
        }
        let mut got: Vec<Vec<f32>> = ts.iter().map(|t| vec![0.0f32; t.rows * n]).collect();
        let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
        cpu.gemm_prepared(&ts.iter().collect::<Vec<_>>(), &xq, n, &mut outs);

        for (i, t) in ts.iter().enumerate() {
            for (v, row) in xq.chunks_exact(bytes).enumerate() {
                let mut one = vec![0.0f32; t.rows];
                cpu.gemv_prepared(t, row, &mut one);
                assert_eq!(one, got[i][v * t.rows..(v + 1) * t.rows], "matrix {i} token {v} at {threads} thread(s)");
            }
        }
    }
}

#[test]
fn opencl_weight_fingerprint_separates_different_content() {
    // The iGPU path caches uploaded weights by host address so a benchmark does
    // not re-upload 36 MiB per call. Address is not identity: a freed tensor and
    // its replacement can land on the same address, and without a content check
    // the cache would serve the old weights silently. This pins the check that
    // makes that case a miss.
    use crate::backend::opencl::fingerprint;
    let a = vec![7u8; 20_000];
    let mut b = a.clone();
    assert_eq!(fingerprint(&a), fingerprint(&a), "same bytes must hash the same");
    // A change in the middle, past the head and before the sampled tail.
    b[10_000] ^= 0xff;
    assert_ne!(fingerprint(&a), fingerprint(&b), "middle change must be seen");
    // A change at the very end.
    let mut c = a.clone();
    *c.last_mut().unwrap() ^= 0x01;
    assert_ne!(fingerprint(&a), fingerprint(&c), "tail change must be seen");
    // Different lengths with identical prefixes must not collide.
    assert_ne!(fingerprint(&a), fingerprint(&a[..a.len() - 1]));
}

#[test]
fn a_looped_model_repeats_its_recurrent_blocks_in_the_plan() {
    use crate::model::LoopShape;
    // A plain model runs each stored block once, in order.
    assert_eq!(LoopShape { n_loops: 1, n_in: 0, n_rec: 0 }.plan(3).unwrap(), vec![0, 1, 2]);

    // Dory1.0-4B as its header declares it: 16 input blocks, 40 recurrent blocks
    // run four times, 16 output blocks -- 72 stored, 192 applications.
    let plan = LoopShape { n_loops: 4, n_in: 16, n_rec: 40 }.plan(72).unwrap();
    assert_eq!(plan.len(), 192);
    assert_eq!(plan[..17], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    for round in 0..4 {
        assert_eq!(plan[16 + round * 40], 16, "round {round} starts at block 16");
        assert_eq!(plan[16 + round * 40 + 39], 55, "round {round} ends at block 55");
    }
    assert_eq!(plan[176..180], [56, 57, 58, 59]);
    assert_eq!(*plan.last().unwrap(), 71);

    // Counts that cannot fit the stored blocks are an error, not a guess.
    let err = LoopShape { n_loops: 2, n_in: 4, n_rec: 8 }.plan(10).unwrap_err();
    assert!(err.contains("4 input + 8 recurrent blocks but stores 10"), "{err}");
}

#[test]
fn unpack_writes_each_tensor_raw_and_decoded() {
    use crate::gguf::DType;
    use crate::quf::{write_gguf, DecompileDtype};
    use crate::tensor::Tensor;
    use crate::unpack::{unpack, Mode};

    let dir = std::env::temp_dir().join(format!("llz-unpack-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("in.gguf");
    let src = src.to_str().unwrap();

    // Two rows of 32 values each, stored as F32 and as Q8_0.
    let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.25).collect();
    let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let q8_bytes = crate::backend::cpu::quantize_q8_0(&vals);
    let tensors = vec![
        ("w.f32".to_string(), DType::F32, vec![32u64, 2], f32_bytes.clone()),
        ("w.q8".to_string(), DType::Q8_0, vec![32u64, 2], q8_bytes.clone()),
    ];
    write_gguf(src, 3, &[], &tensors).unwrap();

    // Native mode: the packed bytes come back unchanged, one file per tensor.
    let native = dir.join("native");
    let rep = unpack(src, native.to_str().unwrap(), Mode::Native).unwrap();
    assert_eq!(rep.tensors, 2);
    assert_eq!(std::fs::read(native.join("w.f32.bin")).unwrap(), f32_bytes);
    assert_eq!(std::fs::read(native.join("w.q8.bin")).unwrap(), q8_bytes);
    let manifest = Json::parse(&std::fs::read_to_string(native.join("manifest.json")).unwrap()).unwrap();
    let entries = manifest.get("tensors").and_then(|v| v.as_arr()).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[1].get("type").and_then(|v| v.as_str()), Some("q8_0"));
    let shape = entries[1].get("shape").and_then(|v| v.as_arr()).unwrap();
    assert_eq!(shape[0].as_usize(), Some(2)); // rows, numpy order
    assert_eq!(shape[1].as_usize(), Some(32));

    // Decoded f32 mode: the Q8_0 tensor equals what the runtime's row reader yields.
    let decoded = dir.join("decoded");
    unpack(src, decoded.to_str().unwrap(), Mode::Decoded(DecompileDtype::F32)).unwrap();
    let g = crate::gguf::Gguf::open(src).unwrap();
    let t = Tensor::load(&g, g.tensor("w.q8").unwrap()).unwrap();
    let want: Vec<u8> = (0..t.rows).flat_map(|r| t.row_f32(r)).flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(std::fs::read(decoded.join("w.q8.f32")).unwrap(), want);
    assert_eq!(std::fs::read(decoded.join("w.f32.f32")).unwrap(), f32_bytes);

    let _ = std::fs::remove_dir_all(&dir);
}

/// A GGUF with no tensors whose metadata is `arch` plus the given u32 keys.
fn gguf_with_u32_keys(arch: &str, keys: &[(&str, u32)]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // tensors
    b.extend_from_slice(&(keys.len() as u64 + 1).to_le_bytes()); // kv pairs
    put_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut b, arch);
    for (k, v) in keys {
        put_str(&mut b, k);
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

/// Parse `keys` as a llama-family config. Returns the config error, if any.
fn llama_config(n_head: u32, n_head_kv: u32, n_embd: u32) -> Result<(), String> {
    let g = Gguf::parse(gguf_with_u32_keys(
        "llama",
        &[
            ("llama.block_count", 1),
            ("llama.attention.head_count", n_head),
            ("llama.attention.head_count_kv", n_head_kv),
            ("llama.embedding_length", n_embd),
        ],
    ))
    .expect("metadata-only file parses");
    crate::model::Config::from_gguf(&g).map(|_| ())
}

#[test]
fn a_consistent_attention_shape_is_accepted() {
    assert!(llama_config(4, 2, 64).is_ok());
    assert!(llama_config(4, 4, 64).is_ok(), "plain multi-head attention");
}

#[test]
fn zero_kv_heads_is_a_config_error_not_an_out_of_bounds_read() {
    // A KV cache with no heads is empty, and the attention kernel reads it
    // without bounds checks, so this must be refused before any kernel runs.
    let err = llama_config(4, 0, 64).expect_err("zero KV heads must be rejected");
    assert!(err.contains("head_count_kv"), "error should name the key: {err}");
}

#[test]
fn kv_heads_must_divide_the_query_heads() {
    assert!(llama_config(4, 8, 64).is_err(), "more KV heads than query heads");
    assert!(llama_config(6, 4, 60).is_err(), "6 query heads cannot group onto 4 KV heads");
}

#[test]
#[should_panic(expected = "rmsnorm needs")]
fn rmsnorm_refuses_a_weight_shorter_than_the_hidden_state() {
    // The kernel reads one weight per hidden value; a short norm tensor would be
    // read past its end.
    let cpu = crate::backend::cpu::Cpu::new(1);
    let x = [1.0f32; 8];
    let w = [1.0f32; 4];
    let mut out = [0.0f32; 8];
    cpu.rmsnorm(&x, &w, &mut out, 1e-5);
}

/// A tensor record for shape checks, which read only its dimensions.
fn shaped(rows: usize, cols: usize) -> crate::tensor::Tensor {
    crate::tensor::Tensor {
        name: String::new(),
        rows,
        cols,
        w: crate::tensor::Weight::F32(Vec::new()),
    }
}

#[test]
fn a_projection_that_disagrees_with_the_header_is_rejected() {
    // Width 64, 4 query heads of 16, 2 KV heads: q is 64x64, k and v are 32x64,
    // and the default feed-forward width is 4x the width.
    let g = Gguf::parse(gguf_with_u32_keys(
        "llama",
        &[
            ("llama.block_count", 1),
            ("llama.attention.head_count", 4),
            ("llama.attention.head_count_kv", 2),
            ("llama.embedding_length", 64),
        ],
    ))
    .expect("metadata parses");
    let cfg = crate::model::Config::from_gguf(&g).expect("config");
    let mut t = std::collections::HashMap::new();
    for (name, rows, cols) in [
        ("token_embd.weight", 100, 64),
        ("output_norm.weight", 1, 64),
        ("blk.0.attn_norm.weight", 1, 64),
        ("blk.0.attn_q.weight", 64, 64),
        ("blk.0.attn_k.weight", 32, 64),
        ("blk.0.attn_v.weight", 32, 64),
        ("blk.0.attn_output.weight", 64, 64),
        ("blk.0.ffn_norm.weight", 1, 64),
        ("blk.0.ffn_gate.weight", 256, 64),
        ("blk.0.ffn_up.weight", 256, 64),
        ("blk.0.ffn_down.weight", 64, 256),
    ] {
        t.insert(name.to_string(), shaped(rows, cols));
    }
    assert!(crate::model::check_shapes(&cfg, &t).is_ok(), "a consistent model must pass");

    // A K projection as wide as the query heads disagrees with the two KV heads.
    t.insert("blk.0.attn_k.weight".to_string(), shaped(64, 64));
    let err = crate::model::check_shapes(&cfg, &t).expect_err("a wrong K shape must be rejected");
    assert!(err.contains("blk.0.attn_k.weight"), "error should name the tensor: {err}");
}

#[test]
fn a_tensor_view_shares_the_file_image_instead_of_copying_it() {
    // Loading used to copy every tensor out of the file buffer, which doubled
    // the peak memory of a load. A view must point into the one image.
    let image = std::sync::Arc::new((0u8..64).collect::<Vec<u8>>());
    let view = crate::tensor::Bytes::view(&image, 16, 8);
    assert_eq!(&view[..], &(16u8..24).collect::<Vec<u8>>()[..]);
    assert_eq!(std::sync::Arc::strong_count(&image), 2, "the view holds the image, not a copy");
}

#[test]
fn streamed_rows_are_the_same_bytes_for_any_chunk_size() {
    use crate::gguf::DType;
    use crate::quf::write_gguf;
    use crate::stream::{logical_tensors, write_decoded, Image, CHUNK_VALUES};
    use crate::tensor::Tensor;

    let dir = std::env::temp_dir().join(format!("llz-stream-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("in.gguf");
    let src = src.to_str().unwrap();

    // 37 rows of 64 values. A 128-value budget decodes 2 rows per step, so the
    // steps end on an odd row and every chunk boundary is crossed.
    let vals: Vec<f32> = (0..37 * 64).map(|i| ((i * 7919) % 201) as f32 * 0.01 - 1.0).collect();
    let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let q8 = crate::backend::cpu::quantize_q8_0(&vals);
    write_gguf(src, 3, &[], &[
        ("w.f32".to_string(), DType::F32, vec![64, 37], f32_bytes),
        ("w.q8".to_string(), DType::Q8_0, vec![64, 37], q8),
    ])
    .unwrap();

    let g = Gguf::open(src).unwrap();
    let mut image = Image(&g.bytes);
    for t in logical_tensors(false, g.data_start, &g.tensors) {
        let loaded = Tensor::load(&g, g.tensor(&t.name).unwrap()).unwrap();
        let want: Vec<u8> = (0..loaded.rows)
            .flat_map(|r| loaded.row_f32(r))
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let mut small = Vec::new();
        let n = write_decoded(&mut image, &t, DType::F32, 128, &mut small).unwrap();
        assert_eq!(n, small.len());
        assert_eq!(small, want, "`{}` differs when decoded 2 rows per step", t.name);

        let mut whole = Vec::new();
        write_decoded(&mut image, &t, DType::F32, CHUNK_VALUES, &mut whole).unwrap();
        assert_eq!(whole, want, "`{}` differs when decoded in one step", t.name);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quf_pair_unpacks_to_the_sum_of_its_two_streams() {
    use crate::gguf::DType;
    use crate::quf::{build_with, write_gguf, DecompileDtype, Target};
    use crate::tensor::{Quf, Tensor};
    use crate::unpack::{unpack, Mode};

    let dir = std::env::temp_dir().join(format!("llz-quf-unpack-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("in.gguf");
    let src = src.to_str().unwrap();
    let quf = dir.join("model.quf");
    let quf = quf.to_str().unwrap();

    let vals: Vec<f32> = (0..4 * 64).map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0).collect();
    let norm: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 0.001).collect();
    let f32_of = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    write_gguf(src, 3, &[], &[
        ("blk.w".to_string(), DType::F32, vec![64, 4], f32_of(&vals)),
        ("norm".to_string(), DType::F32, vec![64], f32_of(&norm)),
    ])
    .unwrap();
    build_with(src, quf, Target::Pair(Quf::Q6), &[]).unwrap();

    let out = dir.join("decoded");
    unpack(quf, out.to_str().unwrap(), Mode::Decoded(DecompileDtype::F32)).unwrap();

    // Reference: both streams read by the in-memory loader and added row by row.
    let g = Gguf::open(quf).unwrap();
    let base = Tensor::load(&g, g.tensor("blk.w.quf.base").unwrap()).unwrap();
    let res = Tensor::load(&g, g.tensor("blk.w.quf.res").unwrap()).unwrap();
    let mut sum = Vec::new();
    for r in 0..base.rows {
        for (b, x) in base.row_f32(r).into_iter().zip(res.row_f32(r)) {
            sum.push(b + x);
        }
    }
    let want: Vec<u8> = sum.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(std::fs::read(out.join("blk.w.f32")).unwrap(), want);

    // The residual is applied: the pair is closer to the source than the base stream alone.
    let decoded: Vec<f32> = want.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let base_only: Vec<f32> = (0..base.rows).flat_map(|r| base.row_f32(r)).collect();
    let err = |xs: &[f32]| xs.iter().zip(&vals).map(|(a, b)| (a - b).abs()).sum::<f32>();
    assert!(err(&decoded) < err(&base_only) / 2.0, "pair error {} vs base {}", err(&decoded), err(&base_only));

    // A plain tensor in the same file is copied exactly, and the manifest says where each came from.
    assert_eq!(std::fs::read(out.join("norm.f32")).unwrap(), f32_of(&norm));
    let manifest = Json::parse(&std::fs::read_to_string(out.join("manifest.json")).unwrap()).unwrap();
    let entries = manifest.get("tensors").and_then(|v| v.as_arr()).unwrap();
    let kind = |name: &str| {
        entries
            .iter()
            .find(|e| e.get("name").and_then(|v| v.as_str()) == Some(name))
            .and_then(|e| e.get("type").and_then(|v| v.as_str()))
            .map(str::to_string)
    };
    assert_eq!(kind("blk.w").as_deref(), Some("quf"));
    assert_eq!(kind("norm").as_deref(), Some("f32"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn header_parses_from_its_prefix_and_checks_data_against_the_file_length() {
    use crate::gguf::{DType, Header};
    use crate::quf::write_gguf;

    let dir = std::env::temp_dir().join(format!("llz-prefix-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("in.gguf");
    let src = src.to_str().unwrap();
    let bytes: Vec<u8> = (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect();
    write_gguf(src, 3, &[], &[("w".to_string(), DType::F32, vec![32, 2], bytes)]).unwrap();

    let file = std::fs::read(src).unwrap();
    let len = file.len() as u64;
    let whole = Header::parse(&file, len).unwrap();
    let prefix = &file[..whole.data_start];

    // The header comes out the same from the prefix alone, without the tensor data.
    let from_prefix = Header::parse(prefix, len).expect("header parses from its prefix");
    assert_eq!(from_prefix.data_start, whole.data_start);
    assert_eq!(from_prefix.tensors.len(), 1);
    assert_eq!(from_prefix.tensors[0].name, "w");

    // The data is checked against the file's length, not the prefix's.
    let err = Header::parse(prefix, whole.data_start as u64 + 1).err().expect("short file is refused");
    assert!(err.contains("but the file is"), "{err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn decoding_refuses_a_row_wider_than_the_decode_buffers() {
    use crate::gguf::DType;
    use crate::stream::{check_decodable, LogicalTensor, Stream, MAX_ROW_VALUES};

    let stream = |cols| Stream { dtype: DType::F32, rows: 1, cols, at: 0 };
    let wide = LogicalTensor { name: "wide".to_string(), dims: vec![], base: stream(MAX_ROW_VALUES + 1), res: None };
    let err = check_decodable(&wide, DType::F16).unwrap_err();
    assert!(err.contains("limited to"), "{err}");
    // Copying the stored bytes decodes nothing, so the same tensor is fine as f32.
    check_decodable(&wide, DType::F32).expect("a copy needs no row buffer");
}

#[test]
fn unpack_refuses_an_undecodable_tensor_before_it_writes_anything() {
    use crate::gguf::DType;
    use crate::quf::{write_gguf, DecompileDtype};
    use crate::unpack::{unpack, Mode};

    let dir = std::env::temp_dir().join(format!("llz-unpack-refuse-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("in.gguf");
    let src = src.to_str().unwrap();
    let f32_bytes: Vec<u8> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    write_gguf(src, 3, &[], &[
        ("ok".to_string(), DType::F32, vec![32u64], f32_bytes),
        // Q8_1 is a real GGUF type this build does not decode (it stays refused).
        ("q81".to_string(), DType::Q8_1, vec![32u64], vec![0u8; 36]),
    ])
    .unwrap();

    let out = dir.join("out");
    let err = match unpack(src, out.to_str().unwrap(), Mode::Decoded(DecompileDtype::F32)) {
        Ok(_) => panic!("an undecodable tensor must be refused"),
        Err(e) => e,
    };
    assert!(err.contains("does not decode yet"), "{err}");
    assert!(!out.exists(), "a refused unpack must not leave a directory behind");

    // Native mode copies the stored bytes, so the same file unpacks.
    unpack(src, out.to_str().unwrap(), Mode::Native).unwrap();
    assert_eq!(std::fs::read(out.join("q81.bin")).unwrap(), vec![0u8; 36]);

    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------ run chaining

fn argv(s: &[&str]) -> Vec<String> {
    s.iter().map(|x| x.to_string()).collect()
}

#[test]
fn template_expansion_is_single_pass_and_never_rescans_a_value() {
    // The bug chained `String::replace` calls had: `.replace("{prompt}", p)`
    // before `{reasoning}` rewrote the request wherever the model quoted it.
    let reasoning = "The user asks: The capital of France is. So answer Paris.";
    let out = expand_template("Q:{prompt}\nR:{reasoning}\nA:", &[
        ("prompt", "The capital of France is"),
        ("reasoning", reasoning),
    ])
    .unwrap();
    assert_eq!(out, "Q:The capital of France is\nR:The user asks: The capital of France is. So answer Paris.\nA:");
    // A quiet template with no {prompt} must still deliver the quoted text whole.
    let out = expand_template("R:{reasoning}", &[("prompt", "P"), ("reasoning", reasoning)]).unwrap();
    assert_eq!(out, format!("R:{reasoning}"));

    // A value that itself looks like a placeholder is never expanded again.
    let out = expand_template("{reasoning}", &[("reasoning", "{prompt}")]).unwrap();
    assert_eq!(out, "{prompt}");
}

#[test]
fn template_expansion_reports_mistakes_instead_of_passing_them_to_a_model() {
    assert!(expand_template("{answer}", &[("prompt", "p")]).unwrap_err().contains("unknown placeholder `{answer}`"));
    assert!(expand_template("a { b", &[]).unwrap_err().contains("unclosed"));
    assert!(expand_template("a } b", &[]).unwrap_err().contains("unmatched"));
    // Braces a template really needs survive.
    assert_eq!(expand_template("{{prompt}}", &[("prompt", "p")]).unwrap(), "{prompt}");
    assert_eq!(expand_template("JSON {{\"k\": 1}} ok", &[]).unwrap(), "JSON {\"k\": 1} ok");
}

#[test]
fn a_chain_puts_the_thought_ahead_of_the_answer_in_order() {
    let args = argv(&["m.gguf", "-p", "q", "-n", "16", "--temp", "0", "--chain", "{chain}", "--output-template", "Answer: {reasoning}"]);
    let stages = plan_stages(&args, "m.gguf").unwrap();
    let tpls: Vec<&str> = stages.iter().map(|s| s.template).collect();
    assert_eq!(tpls, vec![REASONER_TPL, LOOP_TPL, "Answer: {reasoning}"]);
    // Reason passes take --reasoner-tokens; the answer takes -n.
    assert_eq!(stages[0].max_tokens, 16);
    assert_eq!(stages[1].max_tokens, 16);
    assert_eq!(stages[2].max_tokens, 16);
}

#[test]
fn chain_specs_carry_their_own_model_and_token_budget() {
    let args = argv(&[
        "m.gguf", "-p", "q", "--chain", "big.gguf,Briefly: {reasoning},9",
        "--chain", "The answer is 1, then 2",
        "--chain", "Reason,{transcript}",
        "--chain", "{chain},200",
    ]);
    let stages = plan_stages(&args, "m.gguf").unwrap();
    assert_eq!(stages[1].model, "big.gguf");
    assert_eq!(stages[1].template, "Briefly: {reasoning}");
    assert_eq!(stages[1].max_tokens, 9);
    // Only a model file name splits off a model. A comma inside a template is
    // text, even when the text before it is a single word.
    assert_eq!(stages[2].model, "m.gguf");
    assert_eq!(stages[2].template, "The answer is 1, then 2");
    assert_eq!(stages[3].model, "m.gguf");
    assert_eq!(stages[3].template, "Reason,{transcript}");
    // {chain} is the built-in continuation prompt, and its budget can follow it.
    assert_eq!(stages[4].template, LOOP_TPL);
    assert_eq!(stages[4].max_tokens, 200);
}

#[test]
fn chain_placeholder_is_only_valid_as_the_whole_chain_value() {
    // Inside a template {chain} would send the continuation prompt's raw text,
    // with its own {prompt} and {reasoning} unexpanded, so it is an error.
    let args = argv(&["m.gguf", "-p", "q", "--output-template", "Answer: {chain}"]);
    let err = plan_stages(&args, "m.gguf").unwrap_err();
    assert!(err.contains("unknown placeholder `{chain}`"), "got: {err}");
}

#[test]
fn a_chain_template_must_not_be_empty() {
    let args = argv(&["m.gguf", "-p", "q", "--chain", "big.gguf,"]);
    assert!(plan_stages(&args, "m.gguf").unwrap_err().contains("empty template"));
}

#[test]
fn the_default_answer_reads_the_whole_transcript_after_a_chain() {
    let args = argv(&["m.gguf", "-p", "q", "--chain", "{chain}"]);
    let stages = plan_stages(&args, "m.gguf").unwrap();
    assert_eq!(stages.len(), 3);
    assert_eq!(stages.last().unwrap().template, ANSWER_TPL);
    // One reasoning stage keeps the answer prompt dual mode always used.
    let args = argv(&["m.gguf", "-p", "q", "--reasoner", "r.gguf"]);
    let stages = plan_stages(&args, "m.gguf").unwrap();
    assert_eq!(stages.len(), 2);
    assert_eq!(stages[0].model, "r.gguf");
    assert_eq!(stages[1].template, OUTPUT_TPL);
    assert_eq!(stages[1].model, "m.gguf");
}

#[test]
fn a_template_that_needs_a_missing_stage_is_refused() {
    // Stage 1 has nothing before it to summarise. Giving a reasoner template
    // creates that stage even without --reasoner, so the mistake is caught
    // before a model loads rather than the template being ignored.
    let args = argv(&["m.gguf", "-p", "q", "--reasoner-template", "recap {reasoning}"]);
    let err = plan_stages(&args, "m.gguf").unwrap_err();
    assert!(err.contains("{reasoning}"), "got: {err}");
    // The same refusal with --reasoner spelled out.
    let args = argv(&["m.gguf", "-p", "q", "--reasoner", "m.gguf", "--reasoner-template", "recap {reasoning}"]);
    assert!(plan_stages(&args, "m.gguf").unwrap_err().contains("{reasoning}"));
    // A template that only uses what exists is fine.
    let args = argv(&["m.gguf", "-p", "q", "--reasoner-template", "Think: {prompt}"]);
    let stages = plan_stages(&args, "m.gguf").unwrap();
    assert_eq!(stages[0].template, "Think: {prompt}");
    assert_eq!(stages.len(), 2);
}

#[test]
fn the_reasoning_markers_are_available_so_a_thinking_model_can_close_each_stage() {
    let args = argv(&["m.gguf", "-p", "q", "--reasoner-template", "{thinking}{prompt}", "--output-template", "{no_thinking}{reasoning}"]);
    let stages = plan_stages(&args, "m.gguf").unwrap();
    assert_eq!(stages[0].template, "{thinking}{prompt}");
    assert_eq!(stages[1].template, "{no_thinking}{reasoning}");
    let filled = expand_template(stages[1].template, &stage_values("q", Some(("thought", "x")))).unwrap();
    assert_eq!(filled, "<|im_start|>response\nthought");
}

#[test]
fn run_finds_its_model_without_a_positional_argument() {
    // The documented dual invocation used to exit 2: --reasoner's value was
    // returned as the positional and then re-parsed as a path. Both flag
    // values are skipped, so the request produces no leftover argument.
    let with_value = ["-p", "--prompt", "--reasoner", "--output-model", "--chain"];
    // cmd_run sees the arguments after `run`, so the subcommand word is absent.
    let args = argv(&["--reasoner", "a.gguf", "--output-model", "b.gguf", "-p", "q"]);
    assert!(positional(&args, &with_value).is_empty(), "no path should be left over");
    // The bare positional form still supplies the model, and a stray word is
    // a mistake rather than a silently ignored second model.
    assert_eq!(positional(&argv(&["m.gguf", "-p", "q"]), &with_value), vec!["m.gguf"]);
    assert_eq!(positional(&argv(&["m.gguf", "extra"]), &with_value), vec!["m.gguf", "extra"]);
}


