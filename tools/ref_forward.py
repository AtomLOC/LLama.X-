#!/usr/bin/env python3
"""Independent reference forward pass over a GGUF LLaMA model.

Written straight from the math (no shared code with the Rust/Zig engine) so it
can be used to check that the kernels produce the right numbers. Only f32 and
f16 tensors are needed: generate the test model with `--quant f32`.

usage: python tools/ref_forward.py model.gguf 1,3,4 [--quiet]
"""
import math
import struct
import sys


def f16_to_f32(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


class Gguf:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.buf = f.read()
        b = self.buf
        assert b[:4] == b"GGUF", "not a GGUF file"
        self.version = struct.unpack_from("<I", b, 4)[0]
        ntensors, nkv = struct.unpack_from("<QQ", b, 8)
        self.pos = 24
        self.kv = {}
        for _ in range(nkv):
            k = self.string()
            ty = self.u32()
            self.kv[k] = self.value(ty)
        self.tensors = {}
        for _ in range(ntensors):
            name = self.string()
            nd = self.u32()
            dims = [struct.unpack_from("<Q", b, self.pos + 8 * i)[0] for i in range(nd)]
            self.pos += 8 * nd
            ty = self.u32()
            off = struct.unpack_from("<Q", b, self.pos)[0]
            self.pos += 8
            self.tensors[name] = (dims, ty, off)
        self.align = self.kv.get("general.alignment", 32)
        self.data = (self.pos + self.align - 1) // self.align * self.align

    def string(self):
        n = struct.unpack_from("<Q", self.buf, self.pos)[0]
        s = self.buf[self.pos + 8:self.pos + 8 + n].decode("utf-8", "replace")
        self.pos += 8 + n
        return s

    def u32(self):
        v = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def value(self, ty):
        if ty == 4:
            return self.u32()
        if ty == 5:
            v = struct.unpack_from("<i", self.buf, self.pos)[0]
            self.pos += 4
            return v
        if ty == 6:
            v = struct.unpack_from("<f", self.buf, self.pos)[0]
            self.pos += 4
            return v
        if ty == 7:
            v = self.buf[self.pos]
            self.pos += 1
            return bool(v)
        if ty == 8:
            return self.string()
        if ty == 9:
            ety = self.u32()
            n = struct.unpack_from("<Q", self.buf, self.pos)[0]
            self.pos += 8
            return [self.value(ety) for _ in range(n)]
        raise ValueError(f"kv type {ty}")

    def tensor(self, name):
        """Returns (rows, cols, row-major list of lists of floats)."""
        dims, ty, off = self.tensors[name]
        rows = 1
        for d in dims[1:]:
            rows *= d
        cols = dims[0]
        start = self.data + off
        out = []
        if ty == 0:  # f32
            flat = struct.unpack_from(f"<{rows * cols}f", self.buf, start)
        elif ty == 1:  # f16
            raw = struct.unpack_from(f"<{rows * cols}H", self.buf, start)
            flat = [f16_to_f32(h) for h in raw]
        else:
            raise ValueError(f"tensor {name}: dtype {ty} (use --quant f32)")
        for r in range(rows):
            out.append(list(flat[r * cols:(r + 1) * cols]))
        return out


def rmsnorm(x, w, eps=1e-5):
    n = len(x)
    ss = sum(v * v for v in x) / n
    scale = 1.0 / (ss + eps) ** 0.5
    return [x[i] * scale * w[i] for i in range(n)]


def matvec(w, x):
    return [sum(a * b for a, b in zip(row, x)) for row in w]


def rope(vec, pos, head_dim, theta):
    out = list(vec)
    for start in range(0, len(vec), head_dim):
        for i in range(head_dim // 2):
            freq = 1.0 / (theta ** (2 * i / head_dim))
            ang = pos * freq
            c, s = math.cos(ang), math.sin(ang)
            x0, x1 = out[start + 2 * i], out[start + 2 * i + 1]
            out[start + 2 * i] = x0 * c - x1 * s
            out[start + 2 * i + 1] = x0 * s + x1 * c
    return out


def silu(x):
    return x / (1.0 + math.exp(-x))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    path, ids_arg = sys.argv[1], sys.argv[2]
    g = Gguf(path)
    ids = [int(v) for v in ids_arg.split(",") if v]
    kv = g.kv
    n_layer = kv["llama.block_count"]
    n_head = kv["llama.attention.head_count"]
    n_kv = kv.get("llama.attention.head_count_kv", n_head)
    n_embd = kv["llama.embedding_length"]
    eps = kv.get("llama.attention.layer_norm_rms_epsilon", 1e-5)
    theta = kv.get("llama.rope.freq_base", 10000.0)
    head_dim = n_embd // n_head

    tok = g.tensor("token_embd.weight")
    out_norm = g.tensor("output_norm.weight")[0]
    out_w = g.tensors["output.weight"] if "output.weight" in g.tensors else None

    kvk = [[[] for _ in range(n_kv)] for _ in range(n_layer)]
    kvv = [[[] for _ in range(n_kv)] for _ in range(n_layer)]
    logits = None

    for pos, tid in enumerate(ids):
        x = list(tok[tid])
        for l in range(n_layer):
            an = g.tensor(f"blk.{l}.attn_norm.weight")[0]
            xn = rmsnorm(x, an, eps)
            q = matvec(g.tensor(f"blk.{l}.attn_q.weight"), xn)
            k = matvec(g.tensor(f"blk.{l}.attn_k.weight"), xn)
            v = matvec(g.tensor(f"blk.{l}.attn_v.weight"), xn)
            q = rope(q, pos, head_dim, theta)
            k = rope(k, pos, head_dim, theta)

            for h in range(n_kv):
                kvk[l][h].append(k[h * head_dim:(h + 1) * head_dim])
                kvv[l][h].append(v[h * head_dim:(h + 1) * head_dim])

            attn = []
            for h in range(n_head):
                kh = h * n_kv // n_head
                qh = q[h * head_dim:(h + 1) * head_dim]
                scores = []
                for j in range(pos + 1):
                    kj = kvk[l][kh][j]
                    scores.append(sum(a * b for a, b in zip(qh, kj)) / (head_dim ** 0.5))
                m = max(scores)
                ex = [math.exp(s - m) for s in scores]
                tot = sum(ex)
                probs = [e / tot for e in ex]
                acc = [0.0] * head_dim
                for j, p in enumerate(probs):
                    vj = kvv[l][kh][j]
                    for i in range(head_dim):
                        acc[i] += p * vj[i]
                attn.extend(acc)

            x = [a + b for a, b in zip(x, matvec(g.tensor(f"blk.{l}.attn_output.weight"), attn))]
            fn = g.tensor(f"blk.{l}.ffn_norm.weight")[0]
            xn = rmsnorm(x, fn, eps)
            gate = matvec(g.tensor(f"blk.{l}.ffn_gate.weight"), xn)
            up = matvec(g.tensor(f"blk.{l}.ffn_up.weight"), xn)
            h = [silu(gate[i]) * up[i] for i in range(len(gate))]
            x = [a + b for a, b in zip(x, matvec(g.tensor(f"blk.{l}.ffn_down.weight"), h))]

        xn = rmsnorm(x, out_norm, eps)
        logits = matvec(out_w if out_w else tok, xn)

    order = sorted(range(len(logits)), key=lambda i: -logits[i])[:5]
    mean = sum(logits) / len(logits)
    print("ids:", ids)
    print("top5:", " ".join(f"{i}:{logits[i]:.6f}" for i in order))
    print(f"checksum: {mean:.8f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
