#!/usr/bin/env python3
"""Write a GGUF with a real model's shape and random weights, for timing only.

The text it produces is noise. Its purpose is to give the decode path the same
matrix sizes, head counts and vocabulary as a real model, so speed numbers mean
something. Weights are random Q4_0 blocks with a small scale, which keeps the
activations finite through many layers.

usage: make_shape_gguf.py <out.gguf> --layers N --embd N --heads N --kv N --ff N --vocab N --ctx N
"""
import argparse
import os
import struct
import sys

U32, F32, STR, ARR, I32, BOOL = 4, 6, 8, 9, 5, 7


def put_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def put_val(ty, v):
    if ty == U32:
        return struct.pack("<I", v)
    if ty == F32:
        return struct.pack("<f", v)
    if ty == I32:
        return struct.pack("<i", v)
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


def q4_0_random(n_values):
    """Random 18-byte Q4_0 blocks: f16 scale 0.002, then 16 random nibble bytes."""
    n_blocks = n_values // 32
    buf = bytearray(os.urandom(n_blocks * 18))
    scale = struct.pack("<e", 0.002)
    buf[0::18] = bytes([scale[0]]) * n_blocks
    buf[1::18] = bytes([scale[1]]) * n_blocks
    return bytes(buf)


def f32_ones(n):
    return struct.pack(f"<{n}f", *([1.0] * n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--embd", type=int, default=576)
    ap.add_argument("--heads", type=int, default=9)
    ap.add_argument("--kv", type=int, default=3)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--vocab", type=int, default=49152)
    ap.add_argument("--ctx", type=int, default=2048)
    a = ap.parse_args()

    head_dim = a.embd // a.heads
    # (name, rows, cols, is_norm)
    tensors = [("token_embd.weight", a.vocab, a.embd, False)]
    for i in range(a.layers):
        tensors += [
            (f"blk.{i}.attn_norm.weight", 1, a.embd, True),
            (f"blk.{i}.attn_q.weight", a.heads * head_dim, a.embd, False),
            (f"blk.{i}.attn_k.weight", a.kv * head_dim, a.embd, False),
            (f"blk.{i}.attn_v.weight", a.kv * head_dim, a.embd, False),
            (f"blk.{i}.attn_output.weight", a.embd, a.heads * head_dim, False),
            (f"blk.{i}.ffn_norm.weight", 1, a.embd, True),
            (f"blk.{i}.ffn_gate.weight", a.ff, a.embd, False),
            (f"blk.{i}.ffn_up.weight", a.ff, a.embd, False),
            (f"blk.{i}.ffn_down.weight", a.embd, a.ff, False),
        ]
    tensors.append(("output_norm.weight", 1, a.embd, True))

    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, a.vocab)]
    token_type = [2, 3, 3] + [1] * (a.vocab - 3)
    kvs = [
        ("general.architecture", STR, "llama"),
        ("general.name", STR, f"shape-{a.layers}L-{a.embd}d-{a.vocab}v"),
        ("general.file_type", U32, 2),
        ("llama.context_length", U32, a.ctx),
        ("llama.embedding_length", U32, a.embd),
        ("llama.block_count", U32, a.layers),
        ("llama.feed_forward_length", U32, a.ff),
        ("llama.attention.head_count", U32, a.heads),
        ("llama.attention.head_count_kv", U32, a.kv),
        ("llama.attention.layer_norm_rms_epsilon", F32, 1e-5),
        ("llama.rope.dimension_count", U32, head_dim),
        ("llama.rope.freq_base", F32, 10000.0),
        ("tokenizer.ggml.model", STR, "llama"),
        ("tokenizer.ggml.tokens", ARR, (STR, tokens)),
        ("tokenizer.ggml.scores", ARR, (F32, [0.0] * a.vocab)),
        ("tokenizer.ggml.token_type", ARR, (I32, token_type)),
        ("tokenizer.ggml.bos_token_id", U32, 1),
        ("tokenizer.ggml.eos_token_id", U32, 2),
        ("tokenizer.ggml.unknown_token_id", U32, 0),
        ("tokenizer.ggml.add_bos_token", BOOL, True),
    ]

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, ty, v in kvs:
        header += put_str(key) + struct.pack("<I", ty) + put_val(ty, v)

    infos = b""
    offset = 0
    blobs = []
    for name, rows, cols, is_norm in tensors:
        if is_norm:
            tid, data = 0, f32_ones(cols)
        else:
            tid, data = 2, q4_0_random(rows * cols)
        infos += put_str(name) + struct.pack("<I", 2) + struct.pack("<QQ", cols, rows)
        infos += struct.pack("<I", tid) + struct.pack("<Q", offset)
        blobs.append(data)
        offset += len(data)

    with open(a.out, "wb") as f:
        f.write(header + infos)
        pad = (-(len(header) + len(infos))) % 32
        f.write(b"\0" * pad)
        for data in blobs:
            f.write(data)
    print(f"wrote {a.out}: {len(tensors)} tensors, {offset / 1e6:.1f} MB of tensor data, vocab {a.vocab}")


if __name__ == "__main__":
    sys.exit(main())
