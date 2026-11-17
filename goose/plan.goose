// Llama.Zig execution-plan compiler && runtime driver, written in Goose.
//
// Goose is the third language of the port: it reads the model container
// directly (no shared parser, no C), decides the kernel && schedule the
// runtime should use, && emits the plan JSON that `llz run --plan` consumes.
// It runs both ways the Goose toolchain offers: in-process (TinyCC JIT) with
// `goose run`, || as a native executable with `goose build`.
//
//   goose run goose/plan.goose -- models/tiny-q4_0.gguf --out plan.json
//   goose build goose/plan.goose && ./goose/plan models/tiny-q4_0.gguf
//
// Options: --out <file>  --device <cpu|igpu|npu>  --threads <n>

import std;
import os;
import binary;
import json;

fn ends_with(s: const u8[:], suf: const u8[:]) -> bool {
    if suf.len > s.len { return false; }
    let off = s.len - suf.len;
    for i in suf.len {
        if s[off + i] != suf[i] { return false; }
    }
    return true;
}

// Bytes in one GGUF metadata scalar of this type.
fn scalar_size(ty: u32) -> i64 {
    if ty == 0 || ty == 1 || ty == 7 { return 1; }
    if ty == 2 || ty == 3 { return 2; }
    if ty == 4 || ty == 5 || ty == 6 { return 4; }
    return 8;
}

// Position just past a metadata value. Arrays carry their element type.
//
// `depth` bounds the recursion: an array's element type may itself be an array,
// so a crafted file can nest thousands of levels in a few hundred KB and run the
// runtime out of native stack. Real GGUF metadata nests two deep at most
// (tokenizer arrays), so a small budget is generous; past it the value is
// treated as running to the end of the file, which the caller's bounds checks
// then reject as truncated.
recursive fn skip_value(b: const u8[:], pos: i64, ty: u32, depth: i64) -> i64 {
    if depth <= 0 { return b.len; }
    if ty == 8 {
        let n, ok = binary::read_u64le(b, pos);
        if !ok { return b.len; }
        return pos + 8 + (n as i64);
    }
    if ty == 9 {
        let ety, ok1 = binary::read_u32le(b, pos);
        let n, ok2 = binary::read_u64le(b, pos + 4);
        if !ok1 || !ok2 { return b.len; }
        var p = pos + 12;
        // A lying element count must not become a long loop: once the cursor is
        // past the end there is nothing left to skip.
        for i in n {
            if p >= b.len { return b.len; }
            p = skip_value(b, p, ety, depth - 1);
        }
        return p;
    }
    return pos + scalar_size(ty);
}

fn scalar_u64(b: const u8[:], pos: i64, ty: u32) -> u64 {
    if ty == 0 {
        let v, ok = binary::read_u8(b, pos);
        return v as u64;
    }
    if ty == 2 {
        let v, ok = binary::read_u16le(b, pos);
        return v as u64;
    }
    if ty == 4 {
        let v, ok = binary::read_u32le(b, pos);
        return v as u64;
    }
    if ty == 5 {
        let v, ok = binary::read_i32le(b, pos);
        return v as u64;
    }
    if ty == 10 {
        let v, ok = binary::read_u64le(b, pos);
        return v;
    }
    if ty == 11 {
        let v, ok = binary::read_i64le(b, pos);
        return v as u64;
    }
    if ty == 6 {
        let v, ok = binary::read_f32le(b, pos);
        return v as u64;
    }
    return 0;
}

fn arg_value(argv, name: const u8[:]) -> const u8[:] {
    for i in argv.len {
        if argv[i] == name && i + 1 < argv.len { return argv[i + 1]; }
    }
    return "";
}

fn main() {
    let argv = args();
    if argv.len < 2 {
        print("usage: plan <model.gguf> [--out plan.json] [--device cpu|igpu|npu] [--threads N]");
        return;
    }
    let path = argv[1];
    var data: u8[>..] = [];
    if !read_file(path, data) {
        print("error: cannot read ", path);
        return;
    }
    let b: const u8[:] = data;
    if b.len < 24 {
        print("error: not a GGUF file");
        return;
    }
    let magic, mok = binary::read_u32le(b, 0);
    if magic != 0x46554747 {                       // "GGUF" little endian
        print("error: bad magic, not a GGUF file");
        return;
    }
    let version, vok = binary::read_u32le(b, 4);
    let n_tensors, tok = binary::read_u64le(b, 8);
    let n_kv, kok = binary::read_u64le(b, 16);
    if !vok || !tok || !kok {
        print("error: truncated header");
        return;
    }

    // Walk the metadata once. Keys are matched by suffix, so the architecture
    // name does not have to be known before they are read.
    var layers: u64 = 0;
    var heads: u64 = 0;
    var heads_kv: u64 = 0;
    var embd: u64 = 0;
    var ffn: u64 = 0;
    var ctx: u64 = 0;
    var rope: u64 = 10000;
    var arch_off: i64 = 0;
    var arch_len: i64 = 0;
    var pos: i64 = 24;
    for k in n_kv {
        let klen, kok2 = binary::read_u64le(b, pos);
        if !kok2 { break; }
        let key = binary::read_bytes(b, pos + 8, klen as i64);
        var p = pos + 8 + (klen as i64);
        let ty, tyok = binary::read_u32le(b, p);
        p += 4;
        let val = scalar_u64(b, p, ty);
        if ends_with(key, ".block_count") { layers = val; }
        else if ends_with(key, ".embedding_length") { embd = val; }
        else if ends_with(key, ".feed_forward_length") { ffn = val; }
        else if ends_with(key, ".attention.head_count_kv") { heads_kv = val; }
        else if ends_with(key, ".attention.head_count") { heads = val; }
        else if ends_with(key, ".context_length") { ctx = val; }
        else if ends_with(key, ".rope.freq_base") { rope = val; }
        else if ends_with(key, ".architecture") {
            let slen, sok = binary::read_u64le(b, p);
            if sok { arch_off = p + 8; arch_len = slen as i64; }
        }
        pos = skip_value(b, p, ty, 8);
    }
    if heads_kv == 0 { heads_kv = heads; }
    if arch_off == 0 {
        print("error: GGUF has no general.architecture");
        return;
    }
    let arch = binary::read_bytes(b, arch_off, arch_len);

    // Tensor inventory: the dominant quantization decides the kernel family.
    var q4: u64 = 0;
    var q8: u64 = 0;
    var f16c: u64 = 0;
    var f32c: u64 = 0;
    var other: u64 = 0;
    var elems: u64 = 0;
    var tpos = pos;
    for t in n_tensors {
        let nlen, nok = binary::read_u64le(b, tpos);
        if !nok { break; }
        
        var p = tpos + 8 + (nlen as i64);
        let nd, ndok = binary::read_u32le(b, p);
        p += 4;
        var count: u64 = 1;
        for d in nd {
            let dim, dok = binary::read_u64le(b, p);
            if !dok { break; }
            count *= dim;
            p += 8;
        }
        elems += count;
        let ty, tyok = binary::read_u32le(b, p);
        p += 4 + 8;                                  // type, then data offset
        if ty == 2 { q4 += 1; }
        else if ty == 8 { q8 += 1; }
        else if ty == 1 { f16c += 1; }
        else if ty == 0 { f32c += 1; }
        else { other += 1; }
        tpos = p;
    }

    var kernel: const u8[:] = "scalar";
    if q4 >= q8 && q4 >= f16c && q4 > 0 { kernel = "q4_0_q8_0"; }
    else if q8 >= f16c && q8 > 0 { kernel = "q8_0_q8_0"; }
    else if f16c > 0 { kernel = "f16_gemv"; }
    else if f32c > 0 { kernel = "f32_gemv"; }

    // Threads: explicit flag, else the CPU count from the environment, else
    // let the runtime decide (0).
    var threads: i64 = 0;
    let flag_threads = arg_value(argv, "--threads");
    if flag_threads.len > 0 {
        let v, vok2 = parse_int(flag_threads);
        if vok2 { threads = v; }
    } else {
        var envbuf: u8[>..] = [];
        if env("NUMBER_OF_PROCESSORS", envbuf) {
            let v, vok3 = parse_int(trim(envbuf));
            if vok3 { threads = v; }
        }
    }

    var device: const u8[:] = arg_value(argv, "--device");
    if device.len == 0 { device = "cpu"; }

    let per_layer: i64 = 16;
    let total_ops = per_layer * (layers as i64);

    // ---------------------------------------------------------------- plan
    var out: u8[>..] = [];
    out.append("{\n  \"generator\": \"goose\",\n");
    json::format_key(out, "arch");
    out.append(" ");
    json::format_string(out, arch);
    out.append(",\n  ");
    json::format_key(out, "kernel");
    out.append(" ");
    json::format_string(out, kernel);
    out.append(",\n  ");
    json::format_key(out, "layers");
    format(out, " ", layers, ",\n  ");
    json::format_key(out, "heads");
    format(out, " ", heads, ",\n  ");
    json::format_key(out, "heads_kv");
    format(out, " ", heads_kv, ",\n  ");
    json::format_key(out, "embd");
    format(out, " ", embd, ",\n  ");
    json::format_key(out, "ffn");
    format(out, " ", ffn, ",\n  ");
    json::format_key(out, "ctx");
    format(out, " ", ctx, ",\n  ");
    json::format_key(out, "rope_theta");
    format(out, " ", rope, ",\n  ");
    json::format_key(out, "elements");
    format(out, " ", elems, ",\n  ");
    json::format_key(out, "threads");
    format(out, " ", threads, ",\n  ");
    json::format_key(out, "device");
    out.append(" ");
    json::format_string(out, device);
    out.append(",\n  ");
    json::format_key(out, "fused_qkv");
    out.append(" true,\n  ");
    json::format_key(out, "fused_swiglu");
    out.append(" true,\n  ");
    json::format_key(out, "prefetch");
    out.append(if device == "cpu" { " true,\n  " } else { " false,\n  " });
    json::format_key(out, "tensor_mix");
    out.append(" {");
    json::format_key(out, "q4_0");
    format(out, " ", q4, ", ");
    json::format_key(out, "q8_0");
    format(out, " ", q8, ", ");
    json::format_key(out, "f16");
    format(out, " ", f16c, ", ");
    json::format_key(out, "f32");
    format(out, " ", f32c, ", ");
    json::format_key(out, "other");
    format(out, " ", other, "},\n  ");
    json::format_key(out, "ops_per_layer");
    format(out, " ", per_layer, ",\n  ");
    json::format_key(out, "schedule");
    out.append(" [");
    let ops: const u8[:][..16] = ["rmsnorm_attn", "gemv_q", "gemv_k", "gemv_v", "rope",
                                  "attn_scores", "attn_softmax", "attn_mix", "gemv_out", "residual",
                                  "rmsnorm_ffn", "gemv_gate", "gemv_up", "silu_mul", "gemv_down",
                                  "residual_ffn"];
    for i in ops.len {
        if i > 0 { out.append(", "); }
        json::format_string(out, ops[i]);
    }
    out.append("]\n}\n");

    let out_path = arg_value(argv, "--out");
    if out_path.len > 0 {
        if !write_file(out_path, out) {
            print("error: cannot write ", out_path);
            return;
        }
    }

    print("Llama.Zig plan (goose v2026.4 runtime)");
    print("  model      ", path, "  GGUF v", version, "  ", n_tensors, " tensors");
    print("  arch       ", arch, "  ", layers, " layers  ", heads, "/", heads_kv, " heads  ",
          embd, " embd  ", ffn, " ffn");
    print("  kernel     ", kernel, "   tensors: q4_0=", q4, " q8_0=", q8, " f16=", f16c,
          " f32=", f32c, " other=", other);
    print("  schedule   ", total_ops, " ops (", per_layer, " per layer) on ", device,
          " with ", threads, " threads");
    if out_path.len > 0 { print("  wrote      ", out_path); }
}
