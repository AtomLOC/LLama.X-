//! `llz` - Llama.Zig command line.

mod agents;
mod backend;
mod bench;
mod gguf;
mod iq;
mod iq_tables;
mod json;
mod kquant;
mod model;
mod quf;
mod sampler;
mod serve;
mod tensor;
mod tokenizer;
mod unicode;
mod unpack;

#[cfg(test)]
mod tests;

use backend::Devices;
use json::{arr, num, obj, s, Json};
use model::{effective_ctx, GenParams, Model, Runner};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "\
llz - Llama.Zig inference runtime (Rust host, Zig kernels, Goose plan compiler)

USAGE:
  llz devices [--json]                      list Intel CPU / iGPU / NPU targets
  llz info <model.gguf> [--json]            model metadata
  llz tokenize <model.gguf> <text>          tokenize text
  llz logits <model.gguf> --ids a,b,c       top logits for a token sequence
  llz ppl <model.gguf> [--text STR]         perplexity of fixed text
  llz run <model.gguf> [options]            generate text
  llz serve <model.gguf> [options]          OpenAI-compatible HTTP on 127.0.0.1 (LLZ_API_KEY)
  llz bench <model.gguf> [options]          end-to-end tokens/s
  llz bench-kernels [options]               kernel microbenchmarks
  llz decompile <model> -o <out.gguf>       dequantize QUF/GGUF to plain GGUF
  llz unpack <model> -o <dir>               one raw file per tensor + manifest.json
                                            --dtype f16 (default), f32, or native
  llz quf list                              the six QUF pairs and their sizes
  llz quf build <in.gguf> -o <out.gguf>      write a QUF container
  llz quf eval <in.gguf>                    quality table against normal GGUFs
  llz quf decompile <in> -o <out.gguf>      merge QUF base+residual to plain GGUF

QUF is a base GGUF block stream plus a residual block stream: Q8+Q4 is QUF12,
Q4+Q8 is QUF12R (R swaps which stage is the base), Q4+Q2 is QUF6, Q2+Q4 is
QUF6R, Q3+Q4 is QUFL7 and Q4+Q3 is QUFL7R.

RUN OPTIONS:
  -p, --prompt <text>       prompt (default: empty / BOS)
  -n, --tokens <N>          tokens to generate (default 64)
      --temp <F>            temperature, 0 = greedy (default 0.8)
      --reasoner <model>    stage-1 model, in place of the positional one
      --output-model <m>    final-stage model; omit it to reuse stage 1's
      --reasoner-tokens <N> tokens for each reasoning stage (default: -n)
      --reasoner-template   prompt for the first reasoning stage
      --output-template     prompt for the final stage; repeat it to refine
                            the answer over several passes
      --chain <spec>        add a reasoning stage, in order. <spec> is
                              <template>  or  <model.gguf>,<template>[,<N>]
                            with <N> that stage's token budget. {chain} alone
                            is the built-in continue-the-thought prompt, so
                            --chain '{chain}' adds one more pass
      --top-k <N>           top-k cutoff (default 40)
      --top-p <F>           nucleus cutoff (default 0.95)
      --repeat-penalty <F>  repetition penalty (default 1.1)
      --seed <N>            sampling seed
      --threads <N>         CPU threads, 0 = all cores
      --ctx <N>             context size (default 2048)
      --device <cpu|igpu|npu>  target device from the plan
      --plan <plan.json>    execution plan emitted by `goose run goose/plan.goose`
      --quf-base            QUF only: decode the base stream, skip the residual
      --kv-iquf             keep the KV cache as packed q4_0 + q2_0 rows
      --kv-keep <err>       with --kv-iquf, drop a row's residual when its q4_0
                            base alone is within <err> relative RMS error
      --kv-keep-k <err>     that threshold for K rows only (default 0.09)
      --kv-keep-v <err>     that threshold for V rows only (default 0.12)
      --no-stream           print only the final text
      --multi-agent <N>     N agents (2 to 16) share one copy of the model and
                            take turns on the task; agent 1 leads
      --agent-rounds <R>    rounds of work after the plan (default 2)
      --agent-tokens <N>    tokens per agent message (default 128)

MULTI-AGENT (--multi-agent N)
  Agent 1 leads. It splits the task and writes an \"Agent K: ...\" line of
  directions for each other agent. Agents 2..N carry them out and report back;
  the lead directs the next round, and after the last one it writes the answer,
  which streams to stdout. Every agent keeps its own conversation over the same
  weights. Turns are user messages in the model's chat template when it has one;
  Qwen3 thinking is switched off for them, so --agent-tokens is spent on the
  work. Their state may take at most 700 MB beyond the model, so --ctx sets
  each agent's size: lower it, or add --kv-iquf, if a run is refused for memory.
  Example:
    llz run m.gguf -p 'question' --multi-agent 3 --ctx 1024 -n 256

CHAINING (Reason > Reason > Output, and longer)
  Passing any of --reasoner, --output-model, --reasoner-template,
  --output-template or --chain makes `llz run` generate stage by stage. The
  first stage reasons over the request, each --chain adds a reasoning stage,
  and the answer is the last stage: one pass per --output-template, or one
  default pass. Every stage is a fresh generation whose prompt is its template
  filled in, so a model may quote {prompt} or {reasoning} verbatim. Write {{
  and }} for literal braces; an unknown {placeholder} is an error, not text
  sent to a model. Placeholders:
    {prompt}      the -p text        {thinking}     <|im_start|>thinking
    {reasoning}   the stage before   {no_thinking}  <|im_start|>response
    {transcript}  every stage before
  {reasoning} and {transcript} need an earlier stage. Reasoning stages print to
  stderr as they run; the answer streams to stdout, which carries nothing else.
  With --no-stream, only the answer is printed, at the end.
  Examples:
    llz run m.gguf -p 'question' -n 256 --chain '{chain}'
    llz run m.gguf -p 'question' -n 256 --output-model big.gguf
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print!("{USAGE}");
        return;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let code = match cmd {
        "devices" => cmd_devices(rest),
        "info" => cmd_info(rest),
        "tokenize" => cmd_tokenize(rest),
        "run" => cmd_run(rest),
        "serve" => cmd_serve(rest),
        "logits" => cmd_logits(rest),
        "ppl" => cmd_ppl(rest),
        "bench" => cmd_bench(rest),
        "bench-kernels" => cmd_bench_kernels(rest),
        "decompile" => cmd_decompile(rest),
        "unpack" => cmd_unpack(rest),
        "quf" => cmd_quf(rest),
        "version" | "--version" => {
            println!("llz {} (kernels v{})", env!("CARGO_PKG_VERSION"), backend::cpu::kernel_version());
            0
        }
        other => {
            eprintln!("unknown command `{other}`\n\n{USAGE}");
            2
        }
    };
    std::process::exit(code);
}

/// `--kv-keep` sets both sides; the per-side flags override it.
fn keep_flags(args: &[String]) -> (Option<f32>, Option<f32>) {
    let both = flag(args, "--kv-keep").and_then(|s| s.parse::<f32>().ok());
    let k = flag(args, "--kv-keep-k").and_then(|s| s.parse::<f32>().ok()).or(both);
    let v = flag(args, "--kv-keep-v").and_then(|s| s.parse::<f32>().ok()).or(both);
    (k, v)
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).map(|s| s.as_str());
        }
        i += 1;
    }
    None
}

fn parse_usize(args: &[String], name: &str, dflt: usize) -> usize {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(dflt)
}

fn parse_f32(args: &[String], name: &str, dflt: f32) -> f32 {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(dflt)
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn positional(args: &[String], skip_with_value: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if skip_with_value.contains(&a.as_str()) {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

// ------------------------------------------------------------ run templates

/// Fill a run template in one pass, so a value is never rescanned for other
/// placeholders.
///
/// Doing this as chained `String::replace` calls is a bug waiting to happen:
/// `.replace("{prompt}", p).replace("{reasoning}", r)` substitutes the request
/// into `r` wherever the model quoted it, and the order of the stages then
/// decides what text actually reaches the next model. Here a filled-in value
/// is copied to the output and never looked at again, so a reasoner may echo
/// the request, its own earlier reasoning stage, or a literal `{prompt}`
/// without any of it being rewritten.
///
/// `{{` and `}}` emit a literal brace. An unknown `{name}` is reported rather
/// than passed through, because a model that receives the literal text
/// `{answer}` is a wrong prompt, not a formatting detail.
fn expand_template(tpl: &str, values: &[(&str, &str)]) -> Result<String, String> {
    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    while let Some(at) = rest.find(['{', '}']) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        if let Some(after) = rest.strip_prefix("{{") {
            out.push('{');
            rest = after;
            continue;
        }
        if let Some(after) = rest.strip_prefix("}}") {
            out.push('}');
            rest = after;
            continue;
        }
        if rest.starts_with('}') {
            return Err(format!("unmatched `}}` in template `{tpl}` (write `}}}}` for a literal brace)"));
        }
        let Some(close) = rest.find('}') else {
            return Err(format!("unclosed `{{` in template `{tpl}` (write `{{{{` for a literal brace)"));
        };
        let name = &rest[1..close];
        let Some((_, v)) = values.iter().find(|(k, _)| *k == name) else {
            let known: Vec<&str> = values.iter().map(|(k, _)| *k).collect();
            return Err(format!(
                "unknown placeholder `{{{name}}}` in template `{tpl}` (known: {})",
                known.join(", ")
            ));
        };
        out.push_str(v);
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// One stage of a run: which weights, which prompt template, and how many
/// tokens it may generate. Where its output is shown is decided when it runs.
#[derive(Debug)]
struct Stage<'a> {
    model: &'a str,
    template: &'a str,
    max_tokens: usize,
}

// ---------------------------------------------------------------- devices

fn cmd_devices(args: &[String]) -> i32 {
    let d = Devices::detect();
    if has(args, "--json") {
        let mut items = Vec::new();
        for dev in d.all() {
            items.push(obj(vec![
                ("kind", s(match dev.kind {
                    backend::DeviceKind::Cpu => "cpu",
                    backend::DeviceKind::Igpu => "igpu",
                    backend::DeviceKind::Npu => "npu",
                })),
                ("name", s(&dev.name)),
                ("detail", s(&dev.detail)),
                ("usable", Json::Bool(dev.usable)),
            ]));
        }
        let v = obj(vec![
            ("level_zero_loader", s(&d.level0_loader)),
            ("opencl", s(if d.opencl_ok { "kernels built" } else { &d.opencl_log })),
            ("devices", arr(items)),
        ]);
        println!("{}", v.stringify(2).expect("plan stringifies"));
        return 0;
    }
    println!("Llama.Zig device inventory\n");
    for dev in d.all() {
        let tag = match dev.kind {
            backend::DeviceKind::Cpu => "CPU ",
            backend::DeviceKind::Igpu => "IGPU",
            backend::DeviceKind::Npu => "NPU ",
        };
        println!("  [{tag}] {}", dev.name);
        println!("         {}", dev.detail);
        if !dev.usable {
            println!("         (not usable for compute in this build)");
        }
    }
    println!("\n  Level Zero loader: {}", d.level0_loader);
    if !d.opencl_ok {
        println!("  OpenCL: {}", d.opencl_log);
    }
    0
}

// ------------------------------------------------------------------- info

fn cmd_info(args: &[String]) -> i32 {
    let Some(path) = positional(args, &[]).into_iter().next() else {
        eprintln!("usage: llz info <model.gguf>");
        return 2;
    };
    let g = match gguf::Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {path}: {e}");
            return 1;
        }
    };
    let cfg = match model::Config::from_gguf(&g) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let mut mix: Vec<(String, usize)> =
        g.quant_summary().into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    mix.sort();
    if has(args, "--json") {
        let tensors = arr(
            g.tensors
                .iter()
                .map(|t| {
                    obj(vec![
                        ("name", s(&t.name)),
                        ("dims", arr(t.dims.iter().map(|d| num(*d as f64)).collect())),
                        ("dtype", s(t.dtype.name())),
                    ])
                })
                .collect(),
        );
        let v = obj(vec![
            ("arch", s(g.arch())),
            ("name", s(&cfg.name)),
            ("version", num(g.version as f64)),
            ("layers", num(cfg.n_layer as f64)),
            ("heads", num(cfg.n_head as f64)),
            ("heads_kv", num(cfg.n_head_kv as f64)),
            ("embd", num(cfg.n_embd as f64)),
            ("ffn", num(cfg.n_ff as f64)),
            ("vocab", num(cfg.vocab as f64)),
            ("ctx_train", num(cfg.n_ctx_train as f64)),
            ("params", num(cfg.params as f64)),
            ("file_bytes", num(cfg.file_bytes as f64)),
            ("tensors", tensors),
        ]);
        println!("{}", v.stringify(2).expect("plan stringifies"));
        return 0;
    }
    println!("{}", path);
    if let Some(scheme) = g.quf.and_then(tensor::Quf::from_id) {
        println!("  container      .quf (QUF v1, {} container)", scheme.name());
    } else {
        println!("  container      .gguf (v{})", g.version);
    }
    println!("  architecture   {}", g.arch());
    println!("  name           {}", cfg.name);
    println!(
        "  layers/heads   {} layers, {} heads, {} kv heads, head_dim {}",
        cfg.n_layer, cfg.n_head, cfg.n_head_kv, cfg.head_dim
    );
    println!("  embd / ffn     {} / {}", cfg.n_embd, cfg.n_ff);
    println!("  vocab          {}", cfg.vocab);
    println!("  context        {} (trained)", cfg.n_ctx_train);
    println!("  rope theta     {}", cfg.rope_theta);
    println!(
        "  parameters     {:.2}M  ({:.1} MiB on disk)",
        cfg.params as f64 / 1e6,
        g.bytes.len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  quantization   {}",
        mix.iter().map(|(k, v)| format!("{k} x{v}")).collect::<Vec<_>>().join(", ")
    );
    if let Some(t) = g.tensors.iter().find(|t| t.name.ends_with(quf::BASE_SUFFIX)) {
        let stem = t.name.strip_suffix(quf::BASE_SUFFIX).unwrap_or(&t.name);
        if let Some(r) = g.tensor(&format!("{stem}{}", quf::RES_SUFFIX)) {
            if let Some(s) = tensor::Quf::from_pair(t.dtype, r.dtype) {
                println!(
                    "  quf            {} streams, {} base + {} residual, {:.2} bits/weight",
                    2,
                    t.dtype.name(),
                    r.dtype.name(),
                    s.bpw()
                );
            }
        }
    }
    println!("  tensors        {}", g.tensors.len());
    0
}

// --------------------------------------------------------------- tokenize

fn cmd_tokenize(args: &[String]) -> i32 {
    let pos = positional(args, &[]);
    if pos.len() < 2 {
        eprintln!("usage: llz tokenize <model.gguf> <text>");
        return 2;
    }
    let model = match Model::load(&pos[0], 1) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let text = pos[1..].join(" ");
    let mut ids = Vec::new();
    model.tok.encode(&text, &mut ids);
    println!("ids:    {ids:?}");
    println!("pieces: {}", ids.iter().map(|i| model.tok.piece(*i)).collect::<Vec<_>>().join(" | "));
    println!("decode: {}", model.tok.decode(&ids, true));
    0
}

// ---------------------------------------------------------------- kv cache

/// Describe the quantized cache the same way for `run` and `ppl`. `bytes` is the
/// real allocation — base rows, residual arena, one slot per row — so a rejected
/// row shows up as bytes never taken rather than as a zero-filled slot. The ratio
/// rises as the cache fills, so the live figure is labelled with its fill and the
/// full-context figure is projected from the keep rate measured so far.
fn print_kv_cache(r: &crate::model::KvReport) {
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    let all_res = r.f32_bytes as f64 / r.full_bytes.max(1) as f64;
    let base_bytes = r.bytes - r.idx_bytes - r.res_bytes;
    if r.used_rows == 0 {
        eprintln!(
            "llz: kv iquf | ctx {} | empty (0/{} rows) | base {:.2} MiB + slots {:.2} MiB vs {:.2} MiB f32 | {:.1}x with every residual",
            r.alloc_rows,
            r.alloc_rows,
            mib(base_bytes),
            mib(r.idx_bytes),
            mib(r.f32_bytes),
            all_res
        );
        return;
    }
    let full = base_bytes + r.idx_bytes + r.res_bytes * r.alloc_rows / r.used_rows.max(1);
    eprintln!(
        "llz: kv iquf | ctx {} | fill {:.1}% ({}/{} rows) | cache {:.2} MiB vs {:.2} MiB f32 ({:.1}x now, {:.1}x at full ctx, {:.1}x with every residual) | base {:.2} + residual {:.2} + slots {:.2} MiB",
        r.alloc_rows,
        100.0 * r.used_rows as f64 / r.alloc_rows.max(1) as f64,
        r.used_rows,
        r.alloc_rows,
        mib(r.bytes),
        mib(r.f32_bytes),
        r.f32_bytes as f64 / r.bytes.max(1) as f64,
        r.f32_bytes as f64 / full.max(1) as f64,
        all_res,
        mib(base_bytes),
        mib(r.res_bytes),
        mib(r.idx_bytes)
    );
    if r.kept < r.written {
        let bin = |lo: usize, hi: usize| r.hist[lo..hi].iter().sum::<u32>();
        eprintln!(
            "llz: kv iquf | kept K {:.0}% / V {:.0}% of {} rows | {:.2} MiB never taken ({:.0}% of rows dropped) | base-only err: <5% {} 5-6% {} 6-7% {} 7-8% {} 8-10% {} 10-12% {} 12-15% {} 15-20% {} 20%+ {}",
            100.0 * r.kept_k as f64 / (r.written / 2).max(1) as f64,
            100.0 * r.kept_v as f64 / (r.written / 2).max(1) as f64,
            r.written,
            mib(r.dropped_bytes),
            100.0 * (r.written - r.kept) as f64 / r.written as f64,
            bin(0, 5),
            bin(5, 6),
            bin(6, 7),
            bin(7, 8),
            bin(8, 10),
            bin(10, 12),
            bin(12, 15),
            bin(15, 20),
            bin(20, 40)
        );
    }
}

// -------------------------------------------------------------------- run

fn cmd_run(args: &[String]) -> i32 {
    let with_value = [
        "-p",
        "--prompt",
        "-n",
        "--tokens",
        "--temp",
        "--top-k",
        "--top-p",
        "--repeat-penalty",
        "--seed",
        "--ctx",
        "--plan",
        "--threads",
        "--device",
        "--kv-iquf-keep-k",
        "--kv-iquf-keep-v",
        "--reasoner",
        "--output-model",
        "--reasoner-tokens",
        "--reasoner-template",
        "--output-template",
        "--chain",
        "--draft",
        "--multi-agent",
        "--agent-rounds",
        "--agent-tokens",
    ];
    let rest = positional(args, &with_value);
    let reasoner_path = flag(args, "--reasoner").map(|s| s.to_string());
    let output_path = flag(args, "--output-model").map(|s| s.to_string());
    // The model is the single positional word, or comes from --reasoner /
    // --output-model. Anything past that is a mistake, most often a prompt
    // that lost its quotes and became extra "models".
    if rest.len() > 1 {
        eprintln!(
            "error: unused argument(s) `{}`; quote a prompt that contains spaces",
            rest[1..].join(" ")
        );
        return 2;
    }
    let positional_path = rest.into_iter().next();
    let Some(path) = positional_path.clone().or_else(|| reasoner_path.clone()).or_else(|| output_path.clone()) else {
        eprintln!("usage: llz run <model.gguf> -p \"prompt\"");
        eprintln!("       llz run --reasoner <A.gguf> --output-model <B.gguf> -p \"prompt\"");
        eprintln!("       llz run <model.gguf> -p \"prompt\" --chain <template>");
        return 2;
    };

    if let Some(count) = flag(args, "--multi-agent") {
        return cmd_run_agents(args, &path, count);
    }

    // Any staging flag means the chain path, which is also where a template is
    // checked: a template passed to the single-pass path would be dropped
    // silently, while this path checks each template before a model loads.
    let staged = reasoner_path.is_some()
        || output_path.is_some()
        || has(args, "--chain")
        || flag(args, "--reasoner-template").is_some()
        || flag(args, "--output-template").is_some();
    if staged {
        return cmd_run_chain(args, &path);
    }

    let mut plan = backend::Plan::fallback(0, "cpu");
    if let Some(pp) = flag(args, "--plan") {
        match std::fs::read_to_string(pp) {
            Ok(txt) => match backend::Plan::from_json(&txt, pp) {
                Ok(p) => plan = p,
                Err(e) => {
                    eprintln!("error: bad plan {pp}: {e}");
                    return 1;
                }
            },
            Err(e) => {
                eprintln!("error: cannot read plan {pp}: {e}");
                return 1;
            }
        }
    }
    if let Some(d) = flag(args, "--device") {
        plan.device = d.to_string();
    }
    let threads = parse_usize(args, "--threads", plan.threads);
    let n_ctx = parse_usize(args, "--ctx", 2048);

    let model = match Model::load(&path, threads) {
        Ok(mut m) => {
            m.cpu.quf_base_only = has(args, "--quf-base");
            let (kk, kv) = keep_flags(args);
            if let Some(k) = kk {
                m.kv_keep_k = k;
            }
            if let Some(v) = kv {
                m.kv_keep_v = v;
            }
            m
        }
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let prompt_text = flag(args, "-p")
        .or_else(|| flag(args, "--prompt"))
        .unwrap_or("Once upon a time,");
    let mut prompt_ids = Vec::new();
    model.tok.encode(prompt_text, &mut prompt_ids);
    if prompt_ids.is_empty() {
        prompt_ids.push(model.cfg.bos);
    }

    let stream = !has(args, "--no-stream");
    let params = GenParams {
        max_tokens: parse_usize(args, "-n", parse_usize(args, "--tokens", 64)),
        temp: parse_f32(args, "--temp", 0.8),
        top_k: parse_usize(args, "--top-k", 40),
        top_p: parse_f32(args, "--top-p", 0.95),
        repeat_penalty: parse_f32(args, "--repeat-penalty", 1.1),
        seed: parse_usize(args, "--seed", 1234) as u64,
    };

    let mut runner = Runner::new(model, n_ctx);
    eprintln!("llz: loaded {} ({})", path, n_ctx);
    eprintln!("llz: plan {} ({} ops, device {}, threads {})", plan.source, plan.ops, plan.device, runner.threads());
    if stream {
        print!("{prompt_text}");
        let _ = std::io::stdout().flush();
    }
    let mut text = String::new();
    let tok = runner.model.tok.clone();
    let t = Instant::now();
    let mut utf8 = tokenizer::Utf8Stream::default();
    let mut on_tok = |id: u32, text: &mut String| {
        let piece = utf8.push(&tok.decode_bytes(&[id], false));
        text.push_str(&piece);
        if stream {
            print!("{piece}");
            let _ = std::io::stdout().flush();
        }
    };
    let (ids, stats) = if let Some(dp) = flag(args, "--draft") {
        if params.temp > 0.0 {
            eprintln!("error: --draft is exact only for greedy decoding; add --temp 0");
            return 2;
        }
        // `--draft lookup` guesses from the context itself; any other value is a
        // GGUF path for a small model that shares the target's tokenizer.
        let mut drunner = if dp == "lookup" {
            None
        } else {
            let dmodel = match Model::load(dp, threads) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: draft model: {e}");
                    return 1;
                }
            };
            if dmodel.cfg.vocab != runner.model.cfg.vocab {
                eprintln!(
                    "error: draft vocabulary ({}) differs from the target's ({}); they must share a tokenizer",
                    dmodel.cfg.vocab, runner.model.cfg.vocab
                );
                return 1;
            }
            Some(Runner::new(dmodel, n_ctx))
        };
        eprintln!("llz: draft {dp}");
        let mut ds = (0usize, 0usize);
        let r = runner.generate_spec(drunner.as_mut(), &prompt_ids, &params, &mut ds, |id| on_tok(id, &mut text));
        eprintln!(
            "llz: speculative: {} pair passes, {} guesses accepted ({:.0}%)",
            ds.0,
            ds.1,
            100.0 * ds.1 as f64 / ds.0.max(1) as f64
        );
        r
    } else {
        runner.generate(&prompt_ids, &params, |id| on_tok(id, &mut text))
    };
    let tail = utf8.finish();
    text.push_str(&tail);
    if stream {
        print!("{tail}");
    }
    let wall = t.elapsed().as_secs_f64();
    if stream {
        println!();
    } else {
        println!("{prompt_text}{text}");
    }
    eprintln!(
        "llz: {} tokens | prefill {:.1} tok/s ({:.0} ms) | decode {:.2} tok/s ({:.0} ms) | {:.2}s",
        ids.len(),
        stats.prefill_tps(),
        stats.prefill_ms,
        stats.decode_tps(),
        stats.decode_ms,
        wall
    );
    0
}

/// Where a stage's tokens go as they are produced.
#[derive(Clone, Copy)]
enum Echo {
    /// Nothing until the run ends (`--no-stream`).
    Quiet,
    /// Stderr, so a reasoning stage shows its progress.
    Stderr,
    /// Stdout, so the answer can be redirected.
    Stdout,
}

/// One more stage, from a `--chain` value: `[model,]template[,tokens]`.
///
/// The model is taken only when the text before the first comma names a model
/// file (`.gguf` or `.quf`), and the token budget only when the text after the
/// last comma is a number. Any other comma is part of the template, so a prompt
/// may contain commas. `{chain}` on its own is the built-in continuation prompt.
fn parse_chain<'a>(args: &'a [String], default_model: &'a str, default_tokens: usize) -> Result<Vec<Stage<'a>>, String> {
    let mut stages = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a != "--chain" {
            continue;
        }
        let spec = args.get(i + 1).ok_or("--chain needs a template")?;
        let mut model = default_model;
        let mut tokens = default_tokens;
        let mut tpl: &str = spec;
        if let Some(cut) = tpl.find(',') {
            if is_model_path(&tpl[..cut]) {
                model = &tpl[..cut];
                tpl = &tpl[cut + 1..];
            }
        }
        if let Some(cut) = tpl.rfind(',') {
            if let Ok(n) = tpl[cut + 1..].trim().parse::<usize>() {
                tokens = n;
                tpl = &tpl[..cut];
            }
        }
        if tpl == "{chain}" {
            tpl = LOOP_TPL;
        }
        if tpl.trim().is_empty() {
            return Err(format!("--chain `{spec}` has an empty template"));
        }
        stages.push(Stage { model, template: tpl, max_tokens: tokens });
    }
    Ok(stages)
}

/// Whether `s` names a model file. That is what tells `model,template` apart
/// from a template that happens to contain a comma.
fn is_model_path(s: &str) -> bool {
    std::path::Path::new(s)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf") || e.eq_ignore_ascii_case("quf"))
}

/// The first reasoning stage when the caller gives no template.
const REASONER_TPL: &str = "Reason through the request step by step.\n\nRequest:\n{prompt}\n\nReasoning:\n";

/// The answer after a single reasoning stage. It is the prompt dual mode has
/// always used, so `--reasoner` with `--output-model` behaves as it did.
const OUTPUT_TPL: &str =
    "Use the reasoning to produce the final answer.\n\nRequest:\n{prompt}\n\nReasoning:\n{reasoning}\n\nAnswer:\n";

/// A reasoning stage after the first. It is handed the stage before and asked to
/// continue that thought, which is what Reason > Reason means.
const LOOP_TPL: &str =
    "Request:\n{prompt}\n\nEarlier reasoning:\n{reasoning}\n\nContinue the reasoning.\n\nMore reasoning:\n";

/// The answer after a chain. It is given every stage, not only the last one.
const ANSWER_TPL: &str = "Request:\n{prompt}\n\nReasoning so far:\n{transcript}\n\nFinal answer:\n";

/// Turn openers for a model that closes a thinking block per stage. They are
/// only placeholders: llz never parses them, because a stage boundary is a token
/// budget, not a delimiter.
const THINKING_OPEN: &str = "<|im_start|>thinking\n";
const THINKING_NO: &str = "<|im_start|>response\n";

/// The values a template may use. `earlier` holds the previous stage's text and
/// the transcript of every stage before this one; the first stage has neither,
/// so `{reasoning}` and `{transcript}` are unknown to it.
fn stage_values<'a>(prompt: &'a str, earlier: Option<(&'a str, &'a str)>) -> Vec<(&'static str, &'a str)> {
    let mut values = vec![("prompt", prompt), ("thinking", THINKING_OPEN), ("no_thinking", THINKING_NO)];
    if let Some((reasoning, transcript)) = earlier {
        values.push(("reasoning", reasoning));
        values.push(("transcript", transcript));
    }
    values
}

/// The stages of one `llz run`, in order, with every template checked.
///
/// The first stage reasons over `{prompt}`. Each `--chain` adds a reasoning
/// stage that is also given `{reasoning}` and `{transcript}`. The answer comes
/// last: one pass per `--output-template`, each refining the one before, or a
/// single default pass.
fn plan_stages<'a>(args: &'a [String], path: &'a str) -> Result<Vec<Stage<'a>>, String> {
    let total = parse_usize(args, "-n", parse_usize(args, "--tokens", 128));
    let reasoner_tokens = parse_usize(args, "--reasoner-tokens", total);
    let answer_model = flag(args, "--output-model").unwrap_or(path);
    let output_tpls: Vec<&'a str> = args
        .windows(2)
        .filter(|w| w[0] == "--output-template")
        .map(|w| w[1].as_str())
        .collect();
    let chain = parse_chain(args, path, reasoner_tokens)?;
    let chained = !chain.is_empty();

    let mut stages = vec![Stage {
        model: flag(args, "--reasoner").unwrap_or(path),
        template: flag(args, "--reasoner-template").unwrap_or(REASONER_TPL),
        max_tokens: reasoner_tokens,
    }];
    stages.extend(chain);
    if output_tpls.is_empty() {
        // After a chain the answer reads the whole transcript. After a single
        // reasoning stage it keeps the prompt dual mode has always used.
        let template = if chained { ANSWER_TPL } else { OUTPUT_TPL };
        stages.push(Stage { model: answer_model, template, max_tokens: total });
    } else {
        stages.extend(output_tpls.into_iter().map(|template| Stage {
            model: answer_model,
            template,
            max_tokens: total,
        }));
    }

    // Every template is checked before any model loads, so a mistyped
    // placeholder costs nothing. The first stage has no earlier stage.
    for (i, st) in stages.iter().enumerate() {
        let earlier = if i == 0 { None } else { Some(("", "")) };
        expand_template(st.template, &stage_values("", earlier))
            .map_err(|e| format!("stage {} ({}): {e}", i + 1, st.model))?;
    }
    Ok(stages)
}

/// `llz run` as a chain: Reason > Reason > ... > Output.
///
/// Each stage is a complete generation on a freshly reset context, prompted by
/// its template with the earlier text filled in, so a model that "thinks twice"
/// needs nothing from llz beyond enough stages. Reasoning stages print to stderr
/// as they run. The answer streams to stdout, which carries nothing else.
fn cmd_run_chain(args: &[String], path: &str) -> i32 {
    let prompt_text = flag(args, "-p")
        .or_else(|| flag(args, "--prompt"))
        .unwrap_or("Once upon a time,");
    let stages = match plan_stages(args, path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let quiet = has(args, "--no-stream");
    let n = stages.len();
    eprintln!("llz: {n} stage(s)");
    // Consecutive stages on the same weights share one load.
    let mut loaded: Option<(&str, Runner)> = None;
    let mut transcript = String::new();
    let mut reasoning = String::new();
    for (i, st) in stages.iter().enumerate() {
        let echo = if quiet {
            Echo::Quiet
        } else if i + 1 == n {
            Echo::Stdout
        } else {
            Echo::Stderr
        };
        let earlier = if i == 0 { None } else { Some((reasoning.trim(), transcript.as_str())) };
        let input = match expand_template(st.template, &stage_values(prompt_text, earlier)) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: stage {}/{n}: {e}", i + 1);
                return 2;
            }
        };
        if !matches!(&loaded, Some((p, _)) if *p == st.model) {
            // Free the previous weights before the next model is read in.
            let _ = loaded.take();
            match load_runner(args, st.model) {
                Ok(r) => {
                    eprintln!("llz: loaded {}", st.model);
                    loaded = Some((st.model, r));
                }
                Err(e) => {
                    eprintln!("error: stage {}/{n} ({}): {e}", i + 1, st.model);
                    return 1;
                }
            }
        }
        let runner = &mut loaded.as_mut().expect("loaded above").1;
        eprintln!(
            "llz: stage {}/{n} ({}) | {} prompt characters",
            i + 1,
            st.model,
            input.chars().count()
        );
        let (text, stats) = generate_stage(runner, args, &input, st.max_tokens, echo);
        eprintln!(
            "llz: stage {}/{n} done | prefill {:.1} tok/s | decode {:.2} tok/s",
            i + 1,
            stats.prefill_tps(),
            stats.decode_tps()
        );
        transcript.push_str(&text);
        transcript.push('\n');
        reasoning = text;
    }
    if quiet {
        println!("{reasoning}");
    } else {
        println!();
    }
    0
}

/// The execution plan the flags name: `--plan` when given, with `--device` over it.
fn plan_from_args(args: &[String]) -> Result<backend::Plan, String> {
    let mut plan = backend::Plan::fallback(0, "cpu");
    if let Some(pp) = flag(args, "--plan") {
        let txt = std::fs::read_to_string(pp).map_err(|e| format!("cannot read plan {pp}: {e}"))?;
        plan = backend::Plan::from_json(&txt, pp).map_err(|e| format!("bad plan {pp}: {e}"))?;
    }
    if let Some(d) = flag(args, "--device") {
        plan.device = d.to_string();
    }
    Ok(plan)
}

/// `llz run --multi-agent N`: N agents over one copy of the weights, taking turns
/// on the task. The flow and its limits are in agents.rs.
fn cmd_run_agents(args: &[String], path: &str, count: &str) -> i32 {
    let staging = ["--chain", "--reasoner", "--output-model", "--reasoner-template", "--output-template", "--draft"];
    if let Some(f) = args.iter().find(|a| staging.contains(&a.as_str())) {
        eprintln!("error: --multi-agent cannot be combined with {f}");
        return 2;
    }
    let Ok(n_agents) = count.parse::<usize>() else {
        eprintln!("error: --multi-agent takes a number of agents, 2 to {}", agents::MAX_AGENTS);
        return 2;
    };
    let shape = agents::Shape {
        agents: n_agents,
        rounds: parse_usize(args, "--agent-rounds", 2),
        agent_tokens: parse_usize(args, "--agent-tokens", 128),
        answer_tokens: parse_usize(args, "-n", parse_usize(args, "--tokens", 64)),
    };
    if let Err(e) = shape.validate() {
        eprintln!("error: {e}");
        return 2;
    }
    let task = flag(args, "-p").or_else(|| flag(args, "--prompt")).unwrap_or("Once upon a time,");
    let plan = match plan_from_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let threads = parse_usize(args, "--threads", plan.threads);
    let n_ctx = parse_usize(args, "--ctx", 2048);
    let kv_iquf = has(args, "--kv-iquf");

    // The weights are read once. Each agent is a runner over them, with its own state.
    let mut model = match Model::load(path, threads) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    model.cpu.quf_base_only = has(args, "--quf-base");
    model.kv_quant = kv_iquf;
    let (kk, kv) = keep_flags(args);
    if let Some(k) = kk {
        model.kv_keep_k = k;
    }
    if let Some(v) = kv {
        model.kv_keep_v = v;
    }
    // Both checks run before any agent state is built. The weights are already loaded here.
    let extra = match agents::check_budget(&model.cfg, model.cpu.threads(), n_ctx, n_agents, kv_iquf) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let ctx = effective_ctx(&model.cfg, n_ctx);
    // A model with a known chat template is talked to in it; any other gets raw text.
    // Thinking is switched off when the template has the switch, as Qwen3's does.
    let dialect = serve::ChatTemplate::detect(model.chat_template.as_deref()).map(|template| agents::Dialect {
        template,
        no_thinking: model.chat_template.as_deref().is_some_and(|t| t.contains("enable_thinking")),
    });
    if let Err(e) = agents::check_context(&model.tok, dialect, task, &shape, ctx) {
        eprintln!("error: {e}");
        return 2;
    }

    let model = Arc::new(model);
    let mut runners: Vec<Runner> = (0..n_agents)
        .map(|_| {
            let mut r = Runner::new_shared(Arc::clone(&model), n_ctx);
            r.set_plan(plan.clone());
            r
        })
        .collect();
    let turns = match dialect {
        Some(d) if d.no_thinking => "chat-template turns, thinking off",
        Some(_) => "chat-template turns",
        None => "raw-text turns (no chat template)",
    };
    eprintln!(
        "llz: {n_agents} agents over one copy of {path} | {} round(s) | ctx {ctx} each | +{:.0} MB agent state (budget {:.0} MB) | {turns}",
        shape.rounds,
        extra as f64 / 1e6,
        agents::AGENT_BUDGET_BYTES as f64 / 1e6
    );
    let quiet = has(args, "--no-stream");
    let params = GenParams {
        max_tokens: shape.answer_tokens,
        temp: parse_f32(args, "--temp", 0.8),
        top_k: parse_usize(args, "--top-k", 40),
        top_p: parse_f32(args, "--top-p", 0.95),
        repeat_penalty: parse_f32(args, "--repeat-penalty", 1.1),
        seed: parse_usize(args, "--seed", 1234) as u64,
    };
    let result = agents::run(&mut runners, &model.tok, task, &shape, &params, dialect, &mut |ev| {
        show_agent_event(ev, n_agents, quiet)
    });
    let answer = match result {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    if quiet {
        println!("{answer}");
    } else {
        println!();
    }
    0
}

/// Shows one agent event: progress on stderr, and the answer's text on stdout.
fn show_agent_event(ev: agents::Event, n_agents: usize, quiet: bool) {
    use agents::{Event, Phase};
    match ev {
        Event::Start { agent, phase, prompt_tokens } => {
            eprintln!("llz: agent {}/{n_agents} | {} | {prompt_tokens} prompt tokens", agent + 1, phase.label());
        }
        Event::Piece { phase, text } => {
            if !quiet {
                echo_piece(if phase == Phase::Answer { Echo::Stdout } else { Echo::Stderr }, text);
            }
        }
        Event::Done { agent, phase, stats } => {
            if !quiet && phase != Phase::Answer {
                eprintln!();
            }
            eprintln!(
                "llz: agent {}/{n_agents} | {} done | prefill {:.1} tok/s | decode {:.2} tok/s",
                agent + 1,
                phase.label(),
                stats.prefill_tps(),
                stats.decode_tps()
            );
        }
    }
}

/// `llz serve`: an OpenAI-compatible endpoint over one model. The threat model is in serve.rs.
fn cmd_serve(args: &[String]) -> i32 {
    let with_value = [
        "--host",
        "--port",
        "--model-id",
        "--plan",
        "--device",
        "--threads",
        "--ctx",
        "--kv-iquf-keep-k",
        "--kv-iquf-keep-v",
    ];
    let rest = positional(args, &with_value);
    let Some(path) = rest.first().cloned() else {
        eprintln!("usage: llz serve <model.gguf|.quf> [--port 8080] [--host 127.0.0.1] [--model-id NAME] [--ctx N]");
        eprintln!("       set LLZ_API_KEY to require `Authorization: Bearer <key>` on every request");
        return 2;
    };
    if rest.len() > 1 {
        eprintln!("error: unused argument(s) `{}`", rest[1..].join(" "));
        return 2;
    }
    let ip: std::net::IpAddr = match flag(args, "--host").unwrap_or("127.0.0.1") {
        "localhost" => std::net::Ipv4Addr::LOCALHOST.into(),
        h => match h.parse() {
            Ok(ip) => ip,
            Err(_) => {
                eprintln!("error: --host `{h}` is not an IP address");
                return 2;
            }
        },
    };
    if !ip.is_loopback() {
        eprintln!("error: llz serve listens on loopback only; {ip} is not a loopback address");
        return 2;
    }
    let port = parse_usize(args, "--port", 8080);
    if port == 0 || port > u16::MAX as usize {
        eprintln!("error: --port must be between 1 and 65535");
        return 2;
    }

    let runner = match load_runner(args, &path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let tok = runner.model.tok.clone();
    let template_text = gguf::Gguf::open(&path).ok().and_then(|g| {
        g.get("tokenizer.chat_template").and_then(|v| v.as_str()).map(str::to_string)
    });
    let model_id = flag(args, "--model-id").map(str::to_string).unwrap_or_else(|| {
        std::path::Path::new(&path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("llz")
            .to_string()
    });
    let cfg = serve::ServeConfig {
        model_id,
        api_key: std::env::var("LLZ_API_KEY").ok().filter(|k| !k.is_empty()),
        chat: serve::ChatTemplate::detect(template_text.as_deref()),
    };
    let addr = std::net::SocketAddr::new(ip, port as u16);
    match serve::run(addr, runner, tok, cfg) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

/// Load one model with the run's plan, thread count and KV-cache settings.
fn load_runner(args: &[String], path: &str) -> Result<Runner, String> {
    let plan = plan_from_args(args)?;
    let threads = parse_usize(args, "--threads", plan.threads);
    let n_ctx = parse_usize(args, "--ctx", 2048);
    let mut model = Model::load(path, threads)?;
    model.cpu.quf_base_only = has(args, "--quf-base");
    let (kk, kv) = keep_flags(args);
    if let Some(k) = kk {
        model.kv_keep_k = k;
    }
    if let Some(v) = kv {
        model.kv_keep_v = v;
    }
    let mut runner = Runner::new(model, n_ctx);
    runner.set_plan(plan);
    Ok(runner)
}

/// Generate one stage's text. `echo` says where its tokens are shown as they
/// arrive; the text is returned in every case.
fn generate_stage(
    runner: &mut Runner,
    args: &[String],
    prompt_text: &str,
    max_tokens: usize,
    echo: Echo,
) -> (String, model::Stats) {
    let mut prompt_ids = Vec::new();
    runner.model.tok.encode(prompt_text, &mut prompt_ids);
    if prompt_ids.is_empty() {
        prompt_ids.push(runner.model.cfg.bos);
    }
    let params = GenParams {
        max_tokens,
        temp: parse_f32(args, "--temp", 0.8),
        top_k: parse_usize(args, "--top-k", 40),
        top_p: parse_f32(args, "--top-p", 0.95),
        repeat_penalty: parse_f32(args, "--repeat-penalty", 1.1),
        seed: parse_usize(args, "--seed", 1234) as u64,
    };
    let tok = runner.model.tok.clone();
    let mut text = String::new();
    let mut utf8 = tokenizer::Utf8Stream::default();
    let (_ids, stats) = runner.generate(&prompt_ids, &params, |id| {
        let piece = utf8.push(&tok.decode_bytes(&[id], false));
        echo_piece(echo, &piece);
        text.push_str(&piece);
    });
    let tail = utf8.finish();
    echo_piece(echo, &tail);
    text.push_str(&tail);
    (text, stats)
}

/// Show one piece of generated text where `echo` says, and nowhere else.
fn echo_piece(echo: Echo, piece: &str) {
    match echo {
        Echo::Quiet => {}
        Echo::Stderr => {
            eprint!("{piece}");
            let _ = std::io::stderr().flush();
        }
        Echo::Stdout => {
            print!("{piece}");
            let _ = std::io::stdout().flush();
        }
    }
}

fn cmd_logits(args: &[String]) -> i32 {
    let with_value = ["--ids", "--ctx", "--threads"];
    let Some(path) = positional(args, &with_value).into_iter().next() else {
        eprintln!("usage: llz logits <model.gguf> --ids 1,3,4");
        return 2;
    };
    let ids: Vec<u32> = flag(args, "--ids")
        .unwrap_or("")
        .split(',')
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    if ids.is_empty() {
        eprintln!("error: --ids is required");
        return 2;
    }
    let threads = parse_usize(args, "--threads", 0);
    let model = match Model::load(&path, threads) {
        Ok(mut m) => {
            m.kv_quant = has(args, "--kv-iquf");
            m
        }
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let mut runner = Runner::new(model, 512);
    for (i, id) in ids.iter().enumerate() {
        runner.forward(*id, i + 1 == ids.len());
    }
    let logits = runner.s.logits.clone();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let mean: f64 = logits.iter().map(|v| *v as f64).sum::<f64>() / logits.len() as f64;
    print!("top5:");
    for &i in order.iter().take(5) {
        print!(" {}:{:.6}", i, logits[i]);
    }
    println!();
    println!("checksum: {mean:.8}");
    0
}

// -------------------------------------------------------------------- ppl

const PPL_TEXT: &str = "The river runs through the valley and past the old mill, where the water \
turns the wheel for a few hours each morning. Beyond the mill the road climbs \
toward the hills, and in the evening the light falls across the fields in long \
bands of gold. Farmers bring their grain to the village on market day, and the \
children run beside the carts until the bells call them home. Nobody in the \
valley remembers when the mill was built, but every family keeps a story about \
it, and the stories agree on one thing: the wheel has never stopped for long.";

/// Perplexity of a fixed text under the current cache policy: the same prompt
/// through two policies gives a direct quality comparison.
fn cmd_ppl(args: &[String]) -> i32 {
    let with_value = [
        "--text",
        "--ctx",
        "--threads",
        "--kv-keep",
        "--kv-keep-k",
        "--kv-keep-v",
        "--quf-base",
    ];
    let Some(path) = positional(args, &with_value).into_iter().next() else {
        eprintln!("usage: llz ppl <model.gguf> [--text \"...\"] [--kv-iquf] [--kv-keep 0.08]");
        return 2;
    };
    let threads = parse_usize(args, "--threads", 0);
    let ctx = parse_usize(args, "--ctx", 256);
    let model = match Model::load(&path, threads) {
        Ok(mut m) => {
            m.kv_quant = has(args, "--kv-iquf");
            let (kk, kv) = keep_flags(args);
            if let Some(k) = kk {
                m.kv_keep_k = k;
            }
            if let Some(v) = kv {
                m.kv_keep_v = v;
            }
            if has(args, "--quf-base") {
                m.cpu.quf_base_only = true;
            }
            m
        }
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let text = flag(args, "--text").unwrap_or(PPL_TEXT);
    let mut ids = Vec::new();
    model.tok.encode(text, &mut ids);
    let mut runner = Runner::new(model, ctx);
    let n = ids.len().min(runner.n_ctx);
    if n < 2 {
        eprintln!("error: text tokenizes to fewer than 2 tokens");
        return 2;
    }

    let mut nll = 0.0f64;
    let mut count = 0usize;
    for i in 0..n {
        let want = i + 1 < n;
        runner.forward(ids[i], want);
        if !want {
            continue;
        }
        let l = &runner.s.logits;
        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = l.iter().map(|v| ((*v as f64) - max).exp()).sum();
        let x = l[ids[i + 1] as usize] as f64;
        nll -= x - (max + sum.ln());
        count += 1;
    }
    let ppl = (nll / count as f64).exp();
    let tag = if runner.model.kv_quant {
        format!(
            "kv iquf K {:.3} V {:.3}",
            runner.model.kv_keep_k, runner.model.kv_keep_v
        )
    } else {
        "kv f32".to_string()
    };
    println!("ppl {ppl:.4} over {count} tokens | ctx {n} | {tag}");
    if let Some(r) = runner.kv_iquf_report() {
        print_kv_cache(&r);
    }
    0
}

// ------------------------------------------------------------------ bench

fn cmd_bench(args: &[String]) -> i32 {
    let with_value = [
        "-n",
        "--tokens",
        "--threads",
        "--ctx",
        "--prompt-tokens",
        "--quf-base",
        "--kv-iquf",
    ];
    let Some(path) = positional(args, &with_value).into_iter().next() else {
        eprintln!("usage: llz bench <model.gguf>");
        return 2;
    };
    let threads = parse_usize(args, "--threads", 0);
    let n = parse_usize(args, "-n", parse_usize(args, "--tokens", 64));
    let prompt_tokens = parse_usize(args, "--prompt-tokens", 1);
    let r = match bench::model_bench(
        &path,
        threads,
        n,
        has(args, "--quf-base"),
        has(args, "--kv-iquf"),
        prompt_tokens,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    println!("model      {} ({})", path, r.quant);
    println!("parameters {:.2}M", r.params as f64 / 1e6);
    println!("threads    {}", r.threads);
    println!("context    {} tokens", r.ctx_tokens);
    println!(
        "prefill    {:.1} tok/s ({:.1} ms)",
        r.prefill_tps, r.prefill_ms
    );
    println!(
        "decode     {:.2} tok/s ({:.1} ms over {} tokens)",
        r.decode_tps, r.decode_ms, r.tokens
    );
    if let Some(profile) = &r.profile {
        print!("{profile}");
    }
    0
}

// -------------------------------------------------------------------- quf

fn cmd_quf(args: &[String]) -> i32 {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("");
    match sub {
        "list" => {
            println!("{:<8} {:<7} {:<7} {:>5} {:>10}", "scheme", "base", "residual", "bits", "bytes/wt");
            for q in tensor::Quf::ALL {
                println!(
                    "{:<8} {:<7} {:<7} {:>5} {:>10.3}",
                    q.name(),
                    q.base().name(),
                    q.res().name(),
                    q.bits(),
                    q.bpw()
                );
            }
            0
        }
        "build" => {
            let with_value = ["-o", "--out", "--scheme", "--prune"];
            let Some(path) = positional(&args[1..], &with_value).into_iter().next() else {
                eprintln!(
                    "usage: llz quf build <in.gguf> [-o out.gguf] [--scheme quf6] [--prune name1,name2]"
                );
                return 2;
            };
            let name = flag(args, "--scheme").unwrap_or("quf6");
            let target = if name == "f16" {
                quf::Target::F16
            } else {
                match tensor::Quf::from_name(name) {
                    Some(q) => quf::Target::Pair(q),
                    None => {
                        eprintln!(
                            "error: unknown scheme `{name}` (quf12, quf12r, quf6, quf6r, qufl7, qufl7r, or f16 for the reference build)"
                        );
                        return 2;
                    }
                }
            };
            let prune: Vec<String> = flag(args, "--prune")
                .map(|s| s.split(',').filter(|p| !p.is_empty()).map(|p| p.to_string()).collect())
                .unwrap_or_default();
            let out = flag(args, "-o").or(flag(args, "--out")).map(|s| s.to_string()).unwrap_or_else(|| {
                let stem = path
                    .strip_suffix(".gguf")
                    .or_else(|| path.strip_suffix(".quf"))
                    .unwrap_or(&path);
                let ext = if matches!(target, quf::Target::F16) { "gguf" } else { "quf" };
                format!("{stem}-{}.{ext}", target.name())
            });
            let t = Instant::now();
            match quf::build_with(&path, &out, target, &prune) {
                Ok(r) => {
                    println!(
                        "{} -> {}",
                        path, out
                    );
                    match r.scheme {
                        quf::Target::Pair(q) => println!(
                            "  scheme     {} ({} + {}), {:.2} bits/weight",
                            q.name(),
                            q.base().name(),
                            q.res().name(),
                            q.bpw()
                        ),
                        quf::Target::F16 => {
                            println!("  scheme     f16 reference build, 16.00 bits/weight")
                        }
                    }
                    println!(
                        "  tensors    {} quantized as pairs ({} pruned to base-only), norms and auxiliary tables copied",
                        r.tensors, r.pruned
                    );
                    println!(
                        "  size       {:.1} MiB -> {:.1} MiB ({:+.1}%) in {:.1}s",
                        r.source_bytes as f64 / 1048576.0,
                        r.out_bytes as f64 / 1048576.0,
                        (r.out_bytes as f64 / r.source_bytes as f64 - 1.0) * 100.0,
                        t.elapsed().as_secs_f64()
                    );
                    if r.res_bytes > 0 {
                        println!(
                            "  streams    base {:.1} MiB + residual {:.1} MiB",
                            r.base_bytes as f64 / 1048576.0,
                            r.res_bytes as f64 / 1048576.0
                        );
                        println!("  run it     llz run {out} -p \"...\"    (add --quf-base for the fast path)");
                    }
                    0
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "eval" => {
            let with_value = ["--threads"];
            let Some(path) = positional(&args[1..], &with_value).into_iter().next() else {
                eprintln!("usage: llz quf eval <model.gguf>");
                return 2;
            };
            let rows = match quf::evaluate(&path) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error: {e}");
                    return 1;
                }
            };
            let source = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            println!("{path}  ({:.1} MiB on disk)", source as f64 / 1048576.0);
            println!(
                "\n{:<26} {:>7} {:>10} {:>11} {:>11} {:>9} {:>8}",
                "format", "bits/wt", "size MiB", "rel RMSE", "max |err|", "cosine", "vs single"
            );
            for r in &rows {
                let vs = match r.vs_single {
                    Some(v) => format!("{v:.2}x"),
                    None => String::new(),
                };
                println!(
                    "{:<26} {:>7.2} {:>10.1} {:>10.4}% {:>11.6} {:>9.6} {:>8}",
                    r.label,
                    r.bits,
                    r.bytes as f64 / 1048576.0,
                    r.rel_rmse * 100.0,
                    r.max_abs,
                    r.cosine,
                    vs
                );
            }
            println!(
                "\nvs single: how many times closer the pair reconstructs than the best\n\
                 single-format GGUF that stores no more bytes (>1 means QUF wins)."
            );
            0
        }
        "decompile" => cmd_decompile(&args[1..]),
        other => {
            eprintln!("unknown quf subcommand `{other}`

usage: llz quf list | build | eval | decompile");
            2
        }
    }
}

fn cmd_unpack(args: &[String]) -> i32 {
    let pos = positional(args, &["-o", "--out", "--dtype"]);
    let model = if let Some(p) = pos.first() {
        p.as_str()
    } else {
        eprintln!("usage: llz unpack <model.gguf|model.quf> -o <dir> [--dtype f16|f32|native]");
        return 2;
    };
    let out = match flag(args, "-o").or_else(|| flag(args, "--out")) {
        Some(o) => o,
        None => {
            eprintln!("error: -o <dir> is required");
            return 2;
        }
    };
    let mode = match flag(args, "--dtype") {
        Some(d) => match unpack::Mode::parse(d) {
            Some(m) => m,
            None => {
                eprintln!("error: unknown --dtype `{d}` (expected f16, f32 or native)");
                return 2;
            }
        },
        None => unpack::Mode::Decoded(quf::DecompileDtype::F16),
    };
    match unpack::unpack(model, out, mode) {
        Ok(r) => {
            println!(
                "unpacked {} tensors -> {} ({:.2} MiB, {})",
                r.tensors,
                out,
                r.bytes as f64 / (1024.0 * 1024.0),
                mode.label()
            );
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn cmd_decompile(args: &[String]) -> i32 {
    let pos = positional(args, &["-o", "--dtype"]);
    let model = if let Some(p) = pos.first() {
        p.as_str()
    } else {
        eprintln!("usage: llz decompile <model.gguf|model.quf> -o <out.gguf> [--dtype f16|f32]");
        return 2;
    };
    let out = match flag(args, "-o").or_else(|| flag(args, "--out")) {
        Some(o) => o,
        None => {
            eprintln!("error: -o <out.gguf> is required");
            return 2;
        }
    };
    let dtype = match flag(args, "--dtype") {
        Some(d) => match quf::DecompileDtype::parse(d) {
            Some(dt) => dt,
            None => {
                eprintln!("error: unknown --dtype `{d}` (expected f16 or f32)");
                return 2;
            }
        },
        None => quf::DecompileDtype::F16,
    };
    eprintln!("decompiling {model} -> {out} ({})", dtype.name());
    match quf::decompile(model, out, dtype) {
        Ok(r) => {
            println!(
                "decompiled {} tensors -> {} ({:.2} MiB, {})",
                r.tensors,
                out,
                r.out_bytes as f64 / (1024.0 * 1024.0),
                r.dtype.name()
            );
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn cmd_bench_kernels(args: &[String]) -> i32 {
    let threads = parse_usize(args, "--threads", 0);
    let device = flag(args, "--device").unwrap_or("all");
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4)
    } else {
        threads
    };
    let with_gpu = device == "igpu" || device == "all";
    for (rows, cols) in [(1536usize, 576usize), (512, 4096), (4096, 4096), (16384, 4096)] {
        let mb = rows * cols / 32 * 18 / (1024 * 1024);
        println!(
            "Q4_0 GEMV {rows}x{cols} ({} MMAC, {mb} MiB of weights)\n",
            rows * cols / 1_000_000
        );
        println!("{:<38} {:>9} {:>10} {:>9} {:>10}", "path", "ms", "GFLOPS", "speedup", "max|err|");
        for r in &bench::kernels_sized(threads, with_gpu, rows, cols) {
            println!(
                "{:<38} {:>9.3} {:>10.2} {:>8.2}x {:>10.5}",
                r.label, r.ms, r.gflops, r.speedup, r.max_err
            );
        }
        println!();

        println!(
            "QUF12R pair, same shape ({} MiB of weights)\n",
            rows * cols * 13 / 8 / (1024 * 1024)
        );
        for r in &bench::quf_kernels_sized(threads, rows, cols) {
            println!(
                "{:<38} {:>9.3} {:>10.2} {:>8.2}x {:>10.5}",
                r.label, r.ms, r.gflops, r.speedup, r.max_err
            );
        }
        println!();
    }
    0
}
