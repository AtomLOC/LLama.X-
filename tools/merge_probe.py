"""Can a small model's weights be merged into a larger one of a different shape?

This is the measurement behind docs/MERGE.md, not a merge tool. It asks the one
question a cross-size merge cannot avoid: are the two models' token embeddings
related by a linear map at all? Both Qwen3 sizes share a tokenizer, so every token
id is a free correspondence between A's embedding space (dA dims) and B's (dB dims).

  1. fit P (dA -> dB) by ridge least squares on 80% of the vocabulary
  2. report held-out R^2 and cosine of (E_A @ P) against E_B on the other 20%
  3. optionally write B with its embedding blended toward the projection,
       E_B' = (1 - alpha) * E_B + alpha * (E_A @ P)
     so `llz ppl` can say what the blend costs the larger model.

Only token_embd is blended. Nothing deeper has a defined correspondence: hidden
bases are only comparable at the embedding, and attention heads / FFN neurons have
permutation freedom, so there is no meaningful W_A -> W_B map to blend.

usage: merge_probe.py A.gguf B.gguf [--write-alpha 0.5 --out blended.gguf]
Both files must be Q8_0 (token_embd), tied or untied.
"""
import argparse
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0])
from ref_forward import Gguf  # noqa: E402  (header parser only; data stays on disk)


def header(path):
    """Parse the metadata + tensor directory without reading the weights."""
    g = Gguf.__new__(Gguf)
    with open(path, "rb") as f:
        g.buf = f.read(96 << 20)
    b = g.buf
    g.version = struct.unpack_from("<I", b, 4)[0]
    nt, nkv = struct.unpack_from("<QQ", b, 8)
    g.pos = 24
    g.kv = {}
    for _ in range(nkv):
        k = g.string()
        g.kv[k] = g.value(g.u32())
    g.tensors = {}
    for _ in range(nt):
        name = g.string()
        nd = g.u32()
        dims = [struct.unpack_from("<Q", b, g.pos + 8 * i)[0] for i in range(nd)]
        g.pos += 8 * nd
        ty = g.u32()
        off = struct.unpack_from("<Q", b, g.pos)[0]
        g.pos += 8
        g.tensors[name] = (dims, ty, off)
    g.align = g.kv.get("general.alignment", 32)
    g.data = (g.pos + g.align - 1) // g.align * g.align
    return g


def load_q8(path, g, name="token_embd.weight"):
    dims, ty, off = g.tensors[name]
    assert ty == 8, f"{name} must be Q8_0 (dtype 8), got {ty}"
    d, rows = dims[0], dims[1]
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=g.data + off, shape=(rows, d // 32, 34))
    scale = np.ascontiguousarray(raw[:, :, :2]).view(np.float16).astype(np.float32)  # rows, nb, 1
    q = np.ascontiguousarray(raw[:, :, 2:]).view(np.int8).astype(np.float32)
    return (q * scale).reshape(rows, d), g.data + off


def quant_q8(x):
    rows, d = x.shape
    blk = x.reshape(rows, d // 32, 32)
    amax = np.abs(blk).max(axis=2, keepdims=True)
    sc = (amax / 127.0).astype(np.float16)
    scf = sc.astype(np.float32)
    inv = np.where(scf > 0, 1.0 / np.where(scf > 0, scf, 1.0), 0.0)
    q = np.clip(np.rint(blk * inv), -127, 127).astype(np.int8)
    out = np.empty((rows, d // 32, 34), dtype=np.uint8)
    out[:, :, :2] = sc.view(np.uint8).reshape(rows, d // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out


def fit(ea, eb, lam=1e-2, seed=0):
    n = ea.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(n * 0.8)
    tr, te = idx[:cut], idx[cut:]
    mu_a, mu_b = ea[tr].mean(0), eb[tr].mean(0)
    xa, xb = ea[tr] - mu_a, eb[tr] - mu_b
    gram = xa.T @ xa
    gram[np.diag_indices_from(gram)] += lam * np.trace(gram) / gram.shape[0]
    p = np.linalg.solve(gram, xa.T @ xb)
    pred = (ea[te] - mu_a) @ p + mu_b
    tgt = eb[te]
    r2 = 1.0 - ((pred - tgt) ** 2).sum() / ((tgt - tgt.mean(0)) ** 2).sum()
    cos = (pred * tgt).sum(1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(tgt, axis=1) + 1e-9)
    return p, mu_a, mu_b, r2, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--write-alpha", type=float)
    ap.add_argument("--out")
    ap.add_argument("--control", action="store_true",
                    help="blend toward B's own mean embedding instead of A's projection: "
                         "the shrinkage-only baseline that any gain must beat")
    ap.add_argument("--limit", type=int, default=0, help="fit on the first N token ids only")
    a = ap.parse_args()

    ga, gb = header(a.a), header(a.b)
    ea, _ = load_q8(a.a, ga)
    eb, off_b = load_q8(a.b, gb)
    n = min(ea.shape[0], eb.shape[0])
    if a.limit:
        n = min(n, a.limit)
    ea, eb_fit = ea[:n], eb[:n]
    print(f"A {ea.shape}  B {eb.shape}  fitting on {n} shared token ids")
    p, mu_a, mu_b, r2, cos = fit(ea, eb_fit)
    print(f"held-out R^2 of E_A@P vs E_B : {r2:.4f}")
    print(f"held-out cosine              : mean {cos.mean():.4f}  p10 {np.percentile(cos, 10):.4f}  p90 {np.percentile(cos, 90):.4f}")
    if a.write_alpha is None:
        return
    assert a.out, "--out is required with --write-alpha"
    alpha = a.write_alpha
    proj = (ea - mu_a) @ p + mu_b
    if a.control:
        proj = np.broadcast_to(mu_b, proj.shape)
    new = eb.copy()
    new[:n] = (1 - alpha) * eb[:n] + alpha * proj
    shutil.copyfile(a.b, a.out)
    blocks = quant_q8(new)
    with open(a.out, "r+b") as f:
        f.seek(off_b)
        f.write(blocks.tobytes())
    print(f"wrote {a.out} with token_embd blended at alpha={alpha}")


if __name__ == "__main__":
    main()
