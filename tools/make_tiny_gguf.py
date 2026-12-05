#!/usr/bin/env python3
"""Generate a tiny but fully valid LLaMA GGUF model.

The point is a deterministic, few-hundred-KB model that exercises the whole
pipeline: GGUF metadata, a SentencePiece-style vocabulary, quantized tensors
(Q4_0 and Q8_0) and the transformer graph. The weights are random, so the text
is gibberish - correctness is checked by comparing runs, not by fluency.

usage: python tools/make_tiny_gguf.py <out.gguf> [--quant q4_0|q8_0|f32]
"""
import argparse
import math
import random
import struct
import sys

VOCAB = ["<unk>", "<s>", "</s>", "\u2581"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
VOCAB += ["\u2581" + chr(c) for c in range(ord("a"), ord("z") + 1)]
VOCAB += ["\u2581the", "\u2581of", "\u2581and", "ing", "ed", "er", "th", "\u2581in", "\u2581is", "on"]
VOCAB += [f"<0x{b:02X}>" for b in range(256)]
N_VOCAB = len(VOCAB)

# (key, type, value)
U32, I32, F32, STR, BOOL, ARR = 4, 5, 6, 8, 7, 9


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def quantize_q4_0(values):
    out = bytearray()
    for b in range(0, len(values), 32):
        blk = values[b:b + 32]
        imax = max(range(32), key=lambda i: abs(blk[i]))
        amax = abs(blk[imax])
        d = -blk[imax] / 8.0 if amax != 0 else 0.0
        out += struct.pack("<e", d)
        inv = 0.0 if d == 0 else 1.0 / d
        for i in range(16):
            q0 = max(0, min(15, round(blk[i] * inv) + 8))
            q1 = max(0, min(15, round(blk[i + 16] * inv) + 8))
            out.append(q0 | (q1 << 4))
    return bytes(out)


def quantize_q8_0(values):
    out = bytearray()
    for b in range(0, len(values), 32):
        blk = values[b:b + 32]
        amax = max(abs(v) for v in blk)
        d = amax / 127.0 if amax != 0 else 0.0
        out += struct.pack("<e", d)
        inv = 0.0 if amax == 0 else 127.0 / amax
        for v in blk:
            out.append(struct.pack("<b", max(-127, min(127, round(v * inv))))[0])
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quant", default="q4_0", choices=["q4_0", "q8_0", "f32"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument(
        "--loop",
        default="",
        help="looped model as IN,REC,OUT,LOOPS: store IN+REC+OUT blocks and run the "
        "recurrent group LOOPS times",
    )
    ap.add_argument(
        "--unroll",
        action="store_true",
        help="with --loop, write the same model with one stored block per application",
    )
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    n_layer, n_head, n_kv, n_embd, n_ff, n_ctx = 4, 4, 2, 128, 352, 512
    head_dim = n_embd // n_head
    dtype = args.quant
    type_id = {"f32": 0, "q4_0": 2, "q8_0": 8}[dtype]

    # Which stored block runs at each step. A plain model walks its blocks once;
    # a looped one repeats the middle group and keeps a KV row set per
    # application, so the unrolled twin is the same model with the middle blocks
    # stored again under a new number.
    loop = tuple(int(x) for x in args.loop.split(",")) if args.loop else None
    if loop:
        n_in, n_rec, n_out, n_loops = loop
        plan = (
            list(range(n_in))
            + list(range(n_in, n_in + n_rec)) * n_loops
            + list(range(n_in + n_rec, n_in + n_rec + n_out))
        )
        n_stored = n_in + n_rec + n_out
    else:
        plan = list(range(n_layer))
        n_stored = n_layer

    def tensor(name, rows, cols):
        vals = [rnd.gauss(0.0, 0.02) for _ in range(rows * cols)]
        if name.endswith("norm.weight"):
            vals = [1.0 + rnd.gauss(0.0, 0.01) for _ in range(rows * cols)]
        return name, rows, cols, vals

    embd = tensor("token_embd.weight", N_VOCAB, n_embd)
    blocks = []
    for i in range(n_stored):
        b = [tensor(f"blk.{i}.attn_norm.weight", 1, n_embd)]
        b.append(tensor(f"blk.{i}.attn_q.weight", n_head * head_dim, n_embd))
        b.append(tensor(f"blk.{i}.attn_k.weight", n_kv * head_dim, n_embd))
        b.append(tensor(f"blk.{i}.attn_v.weight", n_kv * head_dim, n_embd))
        b.append(tensor(f"blk.{i}.attn_output.weight", n_embd, n_head * head_dim))
        b.append(tensor(f"blk.{i}.ffn_norm.weight", 1, n_embd))
        b.append(tensor(f"blk.{i}.ffn_gate.weight", n_ff, n_embd))
        b.append(tensor(f"blk.{i}.ffn_up.weight", n_ff, n_embd))
        b.append(tensor(f"blk.{i}.ffn_down.weight", n_embd, n_ff))
        blocks.append(b)
    out_norm = tensor("output_norm.weight", 1, n_embd)

    if args.unroll:
        tensors = [embd]
        for slot, src in enumerate(plan):
            for name, rows, cols, vals in blocks[src]:
                head, rest = name.split(".", 2)[0], name.split(".", 2)[2]
                tensors.append((f"{head}.{slot}.{rest}", rows, cols, vals))
        tensors.append(out_norm)
        n_layer_meta = len(plan)
    else:
        tensors = [embd] + [t for b in blocks for t in b] + [out_norm]
        n_layer_meta = n_stored
    # output.weight is tied to the embedding in this model, like TinyLlama.

    kvs = [
        ("general.architecture", STR, "llama"),
        ("general.name", STR, f"llz-tiny-{dtype}" + (f"-loop{args.loop}" if loop else "")),
        ("general.file_type", U32, 2),
        ("general.quantization_version", U32, 2),
        ("llama.context_length", U32, n_ctx),
        ("llama.embedding_length", U32, n_embd),
        ("llama.block_count", U32, n_layer_meta),
        ("llama.feed_forward_length", U32, n_ff),
        ("llama.attention.head_count", U32, n_head),
        ("llama.attention.head_count_kv", U32, n_kv),
        ("llama.attention.layer_norm_rms_epsilon", F32, 1e-5),
        ("llama.rope.dimension_count", U32, head_dim),
        ("llama.rope.freq_base", F32, 10000.0),
        ("tokenizer.ggml.model", STR, "llama"),
        ("tokenizer.ggml.tokens", ARR, (STR, VOCAB)),
        ("tokenizer.ggml.scores", ARR, (F32, [0.0] * N_VOCAB)),
        (
            "tokenizer.ggml.token_type",
            ARR,
            (I32, [2 if t == "<unk>" else 3 if t in ("<s>", "</s>") else 6 if t.startswith("<0x") else 1 for t in VOCAB]),
        ),
        ("tokenizer.ggml.bos_token_id", U32, 1),
        ("tokenizer.ggml.eos_token_id", U32, 2),
        ("tokenizer.ggml.unknown_token_id", U32, 0),
        ("tokenizer.ggml.add_bos_token", BOOL, True),
        ("tokenizer.ggml.add_eos_token", BOOL, False),
    ]
    if loop and not args.unroll:
        kvs += [
            ("llama.num_loops", U32, n_loops),
            ("llama.input_layer_count", U32, n_in),
            ("llama.recurrent_layer_count", U32, n_rec),
            ("llama.recurrent_kv_cache_mode", STR, "per_loop"),
        ]

    def put_str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def put_val(ty, v):
        if ty in (U32, I32, F32):
            return struct.pack("<I", v) if ty == U32 else struct.pack("<i", v) if ty == I32 else struct.pack("<f", v)
        if ty == STR:
            return put_str(v)
        if ty == BOOL:
            return struct.pack("<B", 1 if v else 0)
        if ty == ARR:
            ety, items = v
            out = struct.pack("<IQ", ety, len(items))
            for it in items:
                out += put_val(ety, it)
            return out
        raise ValueError(ty)

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, ty, v in kvs:
        header += put_str(key) + struct.pack("<I", ty) + put_val(ty, v)

    offset = 0
    infos = b""
    blobs = []
    for name, rows, cols, vals in tensors:
        if dtype == "q4_0":
            data = quantize_q4_0(vals)
        elif dtype == "q8_0":
            data = quantize_q8_0(vals)
        else:
            data = struct.pack(f"<{len(vals)}f", *vals)
        infos += put_str(name) + struct.pack("<I", 2) + struct.pack("<QQ", cols, rows)
        infos += struct.pack("<I", type_id) + struct.pack("<Q", offset)
        blobs.append((offset, data))
        offset += len(data)

    out = bytearray(header + infos)
    while len(out) % 32:
        out.append(0)
    data_start = len(out)
    out.extend(b"\0" * offset)
    for off, data in blobs:
        out[data_start + off:data_start + off + len(data)] = data

    with open(args.out, "wb") as f:
        f.write(out)
    shape = f", {len(plan)} applications over {n_stored} blocks" if loop else ""
    print(
        f"wrote {args.out}: {len(out)} bytes, {len(tensors)} tensors, {N_VOCAB} tokens, "
        f"quant {dtype}{shape}"
    )


if __name__ == "__main__":
    sys.exit(main())
