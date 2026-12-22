#!/usr/bin/env python3
"""Generate a tiny but fully valid LLaMA GGUF model.

The point is a deterministic, few-hundred-KB model that exercises the whole
pipeline: GGUF metadata, a SentencePiece-style vocabulary, quantized tensors
(Q4_0 and Q8_0) and the transformer graph. The weights are random, so the text
is gibberish - correctness is checked by comparing runs, not by fluency.

The 256-value formats (K-quants, IQ quants except IQ4_NL, TQ1_0, TQ2_0) need
dimensions that are multiples of 256, and the 32-value ones (IQ4_NL, Q4_1, Q5_0,
Q5_1, MXFP4) need 32. `--wide` widens the model to 256 embedding and 512 FFN so
every type fits. Their blocks are random but valid (finite scales), which makes
every code, scale and grid index reachable. `--ref-f32` writes an f32 twin of the
same weights, decoded by gguf-py; gguf-py only decodes Q2_K to Q6_K, so the twin
is limited to those.

usage: python tools/make_tiny_gguf.py <out.gguf> [--quant q4_0|q8_0|f32|bf16|<type>]
                                       [--wide] [--ref-f32 twin.gguf]
  <type> is any of: q4_1 q5_0 q5_1 mxfp4 tq1_0 tq2_0 q2_k q3_k q4_k q5_k q6_k
                    q8_k iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m iq4_nl iq4_xs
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


# Random-block quants: GGML type id, values per block, bytes per block, and the
# byte offsets of the f16 scales that must stay finite (the rest is any bit pattern).
K_QUANTS = {
    "q4_1": (3, 32, 20, (0, 2)),
    "q5_0": (6, 32, 22, (0,)),
    "q5_1": (7, 32, 24, (0, 2)),
    "mxfp4": (39, 32, 17, ()),  # E8M0 exponent at byte 0, set below
    "tq1_0": (34, 256, 54, (52,)),
    "tq2_0": (35, 256, 66, (64,)),
    "q2_k": (10, 256, 84, (80, 82)),
    "q3_k": (11, 256, 110, (108,)),
    "q4_k": (12, 256, 144, (0, 2)),
    "q5_k": (13, 256, 176, (0, 2)),
    "q6_k": (14, 256, 210, (208,)),
    "q8_k": (15, 256, 292, ()),  # f32 scale at byte 0, set below
    "iq2_xxs": (16, 256, 66, (0,)),
    "iq2_xs": (17, 256, 74, (0,)),
    "iq3_xxs": (18, 256, 98, (0,)),
    "iq1_s": (19, 256, 50, (0,)),
    "iq4_nl": (20, 32, 18, (0,)),
    "iq3_s": (21, 256, 110, (0,)),
    "iq2_s": (22, 256, 82, (0,)),
    "iq4_xs": (23, 256, 136, (0,)),
    "iq1_m": (29, 256, 56, ()),  # no d field; bit 14 of its scale word is cleared
}
# gguf-py has a decoder for these, so only they can write a --ref-f32 twin.
GGUF_PY_DECODES = {"q2_k", "q3_k", "q4_k", "q5_k", "q6_k"}


def random_k_blocks(rnd, n_values, dtype):
    """Random blocks with finite scales. Any other bit pattern is a legal block,
    so this reaches every code, scale, high bit and grid index."""
    _, bs, nbytes, scale_at = K_QUANTS[dtype]
    out = bytearray()
    for _ in range(n_values // bs):
        blk = bytearray(rnd.getrandbits(8) for _ in range(nbytes))
        for at in scale_at:
            blk[at:at + 2] = struct.pack("<e", rnd.uniform(0.001, 0.01))
        if dtype == "q8_k":
            blk[0:4] = struct.pack("<f", rnd.uniform(0.001, 0.01))
        if dtype == "iq1_m":
            blk[55] &= 0xBF  # bit 14 of the last scale word is the f16 exponent's top bit
        if dtype == "mxfp4":
            # E8M0 exponent: 255 is NaN, and large exponents overflow the gemv,
            # so draw exponents that keep every value finite and modest.
            blk[0] = rnd.randint(120, 134)
        out += blk
    return bytes(out)


def decode_k_blocks(data, rows, dtype):
    """Reference decode by gguf-py, as a flat list of f32 values."""
    import numpy as np
    import gguf

    qt = gguf.GGMLQuantizationType(K_QUANTS[dtype][0])
    raw = np.frombuffer(data, dtype=np.uint8).reshape(rows, -1)
    return gguf.quants.dequantize(raw, qt).astype(np.float32).reshape(-1).tolist()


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


def quantize_bf16(values):
    """Top 16 bits of each f32, rounded to nearest, ties to even."""
    out = bytearray()
    for v in values:
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        out += struct.pack("<H", (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument(
        "--quant", default="q4_0", choices=["q4_0", "q8_0", "f32", "bf16", *K_QUANTS]
    )
    ap.add_argument(
        "--wide",
        action="store_true",
        help="embedding 256 and FFN 512, so K-quant blocks divide every weight",
    )
    ap.add_argument(
        "--ref-f32",
        metavar="TWIN",
        help="with a K-quant, also write an f32 twin whose weights are the decoded blocks",
    )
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
    if args.wide:
        n_embd, n_ff = 256, 512
    head_dim = n_embd // n_head
    dtype = args.quant
    type_id = {"f32": 0, "q4_0": 2, "q8_0": 8, "bf16": 30, **{k: v[0] for k, v in K_QUANTS.items()}}[dtype]
    if dtype in K_QUANTS and n_embd % K_QUANTS[dtype][1]:
        sys.exit(f"{dtype} needs --wide: every weight's column count must be a multiple of {K_QUANTS[dtype][1]}")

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

    def build(encoded):
        """The complete file image for one set of (type id, bytes) per tensor."""
        header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
        for key, ty, v in kvs:
            header += put_str(key) + struct.pack("<I", ty) + put_val(ty, v)
        offset = 0
        infos = b""
        blobs = []
        for (name, rows, cols, _), (tid, data) in zip(tensors, encoded):
            infos += put_str(name) + struct.pack("<I", 2) + struct.pack("<QQ", cols, rows)
            infos += struct.pack("<I", tid) + struct.pack("<Q", offset)
            blobs.append((offset, data))
            offset += len(data)
        out = bytearray(header + infos)
        while len(out) % 32:
            out.append(0)
        data_start = len(out)
        out.extend(b"\0" * offset)
        for off, data in blobs:
            out[data_start + off:data_start + off + len(data)] = data
        return bytes(out)

    # K-quants apply to weight matrices only; norms stay f32, as llama.cpp does.
    def is_k_weight(name, rows):
        return dtype in K_QUANTS and rows > 1 and not name.endswith("norm.weight")

    def encode(name, rows, cols, vals):
        """(type id, bytes) of one tensor under the chosen quant."""
        if is_k_weight(name, rows):
            return type_id, random_k_blocks(rnd, rows * cols, dtype)
        if dtype == "q4_0":
            return 2, quantize_q4_0(vals)
        if dtype == "q8_0":
            return 8, quantize_q8_0(vals)
        if dtype == "bf16":
            return 30, quantize_bf16(vals)
        return 0, struct.pack(f"<{len(vals)}f", *vals)

    encoded = [encode(*t) for t in tensors]
    out = build(encoded)
    with open(args.out, "wb") as f:
        f.write(out)
    if args.ref_f32:
        if dtype in K_QUANTS and dtype not in GGUF_PY_DECODES:
            sys.exit(f"--ref-f32: gguf-py cannot decode {dtype}; use the llama.cpp oracle instead")
        # The same file with every K weight replaced by its gguf-py decoding.
        twin = []
        for (name, rows, cols, _), (tid, blob) in zip(tensors, encoded):
            if is_k_weight(name, rows):
                flat = decode_k_blocks(blob, rows, dtype)
                twin.append((0, struct.pack(f"<{len(flat)}f", *flat)))
            else:
                twin.append((tid, blob))
        with open(args.ref_f32, "wb") as f:
            f.write(build(twin))
        print(f"wrote f32 twin {args.ref_f32}")
    shape = f", {len(plan)} applications over {n_stored} blocks" if loop else ""
    print(
        f"wrote {args.out}: {len(out)} bytes, {len(tensors)} tensors, {N_VOCAB} tokens, "
        f"quant {dtype}{shape}"
    )


if __name__ == "__main__":
    sys.exit(main())
