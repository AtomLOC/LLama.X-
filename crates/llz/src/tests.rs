//! Unit tests for the host-side pieces that do not need a model on disk.

use crate::gguf::{Gguf, Value};
use crate::json::Json;
use crate::tensor::{f16_to_f32, f32_to_f16};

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
        mk(5, Weight::K(DType::Q4K, k.into())),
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
