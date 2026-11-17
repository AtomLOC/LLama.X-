#!/usr/bin/env python3
"""Feed hostile inputs to the parsers and require a clean error, never a crash.

Every file this project reads that is not its own binary is untrusted: GGUF and
QUF model containers, the Goose plan the runtime consumes, and the plan JSON a
user passes with `--plan`. The contract all of them are held to here is narrow
and absolute: exit code 0 (the input happened to be acceptable) or 1/2 (a
message the caller can print). A signal death, a stack overflow, a Rust panic or
a Goose runtime abort is a failure of the trust boundary, not a bad file.

Engines
  loader  the Rust GGUF/QUF reader, via `llz info` (default)
  goose   the plan compiler, via `goose run goose/plan.goose`
  plan    the plan reader, via `llz run ... --plan <file>`

Generators
  craft    hand-built headers that lie about counts, dims, offsets and nesting
  mutate   bit flips, zeroed bytes and random type ids over a valid file
  truncate every prefix length of a valid file

Two of the crafted cases are regressions worth keeping for good reason:
  nested-arrays-*   an array's element type may itself be an array, so a chain of
                    12-byte headers used to recurse until the stack ran out in
                    *both* parsers. 48 KB was enough to abort the process.
  plan-nested-*     the JSON reader recursed per nesting level, so a 400 KB
                    `--plan` file did the same.

usage:
  python tools/fuzz_gguf.py                          # loader, 400 cases
  python tools/fuzz_gguf.py --engine all
  python tools/fuzz_gguf.py --engine plan --cases 50
  python tools/fuzz_gguf.py --exe build/llz.exe --file models/smollm-135m-q4_0.gguf

Exit code is 1 if any case crashed; `--keep` writes the offending file into the
repository root for inspection.
"""
import argparse
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGUF_MAGIC = b"GGUF"

# Failures we must never see: the process died instead of returning error text.
CRASH_MARKERS = (
    "panicked",
    "overflowed its stack",
    "RUST_BACKTRACE",
    "stack overflow",
    "aborted",
)


# ------------------------------------------------------------------ generators

def nested_array_gguf(depth):
    """One metadata key whose value is `depth` arrays nested one inside the next.

    Each level costs 12 bytes (element type + count), so this stays small while
    being far deeper than any real file: 4000 levels is 48 KB and used to abort
    the loader.
    """
    key = b"general.architecture"
    out = bytearray(GGUF_MAGIC)
    out += struct.pack("<I", 3)          # version
    out += struct.pack("<Q", 0)          # tensor count
    out += struct.pack("<Q", 1)          # kv count
    out += struct.pack("<Q", len(key)) + key
    out += struct.pack("<I", 9)          # metadata type: array
    for _ in range(depth):
        out += struct.pack("<I", 9) + struct.pack("<Q", 1)   # array of 1 array
    out += struct.pack("<I", 0) + struct.pack("<Q", 1)       # innermost: array of 1 u8
    out += struct.pack("<B", 7)
    return bytes(out)


def lying_headers():
    """Headers whose counts, dims and offsets disagree with the file length."""
    cases = []

    def header(n_tensors=0, n_kv=0, version=3):
        b = bytearray(GGUF_MAGIC)
        b += struct.pack("<I", version)
        b += struct.pack("<Q", n_tensors) + struct.pack("<Q", n_kv)
        return bytes(b)

    def one_tensor(dims, dtype, offset):
        name = b"w"
        b = bytearray(header(n_tensors=1))
        b += struct.pack("<Q", len(name)) + name
        b += struct.pack("<I", len(dims))
        for d in dims:
            b += struct.pack("<Q", d)
        b += struct.pack("<I", dtype) + struct.pack("<Q", offset)
        return bytes(b)

    cases.append(("absurd-tensor-count", header(n_tensors=0xFFFF_FFFF_FFFF_FFFF)))
    cases.append(("absurd-kv-count", header(n_kv=0xFFFF_FFFF_FFFF_FFFF)))
    cases.append(("truncated-header", GGUF_MAGIC + struct.pack("<I", 3)))
    cases.append(("bad-magic", b"GGU" + b"X" + b"\0" * 40))
    cases.append(("version-0", header(version=0)))
    cases.append(("version-4", header(version=4)))
    cases.append(("huge-offset", one_tensor([32, 1], 2, 0xFFFF_FFFF_FFFF_FFFF)))
    cases.append(("zero-cols", one_tensor([0, 1], 2, 0)))
    cases.append(("nine-dims", one_tensor([1] * 9, 2, 0)))
    cases.append(("cols-not-block", one_tensor([31, 1], 2, 0)))
    cases.append(("unknown-dtype", one_tensor([32, 1], 999, 0)))
    cases.append(("dims-overflow", one_tensor([0xFFFF_FFFF] * 3, 2, 0)))

    # Alignment metadata that a division or shift would choke on.
    for name, align, ty, ty_id in (
        ("align-zero", 0, "<I", 4),
        ("align-not-pow2", 48, "<I", 4),
        ("align-huge", 1 << 62, "<Q", 10),
    ):
        key = b"general.alignment"
        b = bytearray(header(n_kv=1))
        b += struct.pack("<Q", len(key)) + key
        b += struct.pack("<I", ty_id) + struct.pack(ty, align)
        cases.append((name, bytes(b)))

    return cases


def hostile_plans():
    """Plan files the runtime must reject (or clamp) without dying.

    `threads` is read straight out of the JSON and handed to the thread pool, and
    the reader used to recurse per nesting level, so this is both a bounds and a
    recursion surface.
    """
    n = 200_000
    return [
        ("plan-nested-arrays", b"[" * n + b"]" * n),
        ("plan-nested-objects", b'{"a":' * 20_000 + b"1" + b"}" * 20_000),
        ("plan-threads-huge", b'{"threads": 4611686018427387904}'),
        ("plan-threads-negative", b'{"threads": -1}'),
        ("plan-threads-huge-string", b'{"threads": "18446744073709551616"}'),
        ("plan-schedule-huge", b'{"schedule": [' + b",".join([b'"x"'] * 200_000) + b"]}"),
        ("plan-unterminated", b'{"threads": 4, "device": "cpu"'),
        ("plan-not-an-object", b'"just a string"'),
        ("plan-empty", b""),
    ]


# ---------------------------------------------------------------------- runner

def run_argv(argv, timeout):
    """Run one case. Returns None when the failure mode was a clean error."""
    try:
        r = subprocess.run(argv, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout after %ds" % timeout
    err = (r.stderr or b"").decode("utf-8", "replace")
    out = (r.stdout or b"").decode("utf-8", "replace")
    for marker in CRASH_MARKERS:
        if marker in err or marker in out:
            return "crash marker %r" % marker
    if r.returncode not in (0, 1, 2):
        return "exit code %d" % r.returncode
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "llz.exe"))
    ap.add_argument("--file", default=os.path.join(ROOT, "models", "tiny-q4_0.gguf"))
    ap.add_argument("--goose", default=os.path.join(
        ROOT, ".toolchain", "goose", "goose-v2026.4-windows-x64", "goose.exe"))
    ap.add_argument("--engine", default="loader",
                    choices=("loader", "goose", "plan", "all"))
    ap.add_argument("--cases", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--keep", action="store_true", help="keep a failing file")
    args = ap.parse_args()

    if not os.path.exists(args.exe):
        sys.exit("no executable at %s - run build.sh first" % args.exe)
    if not os.path.exists(args.file):
        sys.exit("no model at %s - run build.sh first" % args.file)
    engines = ("loader", "goose", "plan") if args.engine == "all" else (args.engine,)
    if "goose" in engines and not os.path.exists(args.goose):
        sys.exit("no goose runtime at %s (set --goose)" % args.goose)

    src = open(args.file, "rb").read()
    rng = random.Random(args.seed)
    tmp = tempfile.mkdtemp(prefix="llz-fuzz-")
    path = os.path.join(tmp, "case.bin")
    plan_out = os.path.join(tmp, "plan.json")
    failures = []
    total = 0

    def argv_for(engine):
        if engine == "loader":
            return [args.exe, "info", path]
        if engine == "goose":
            return [args.goose, "run", os.path.join(ROOT, "goose", "plan.goose"),
                    "--", path, "--out", plan_out]
        return [args.exe, "run", args.file, "-p", "the", "-n", "1",
                "--temp", "0", "--plan", path]

    def check(engine, label, blob):
        nonlocal total
        total += 1
        with open(path, "wb") as f:
            f.write(blob)
        why = run_argv(argv_for(engine), args.timeout)
        if why:
            failures.append((engine, label, why, len(blob)))
            if args.keep:
                keep = os.path.join(ROOT, "fuzz-fail-%s-%s.bin" % (engine, label))
                with open(keep, "wb") as f:
                    f.write(blob)
                print("  kept %s" % keep)

    for engine in engines:
        # Crafted inputs first: deterministic, cheap to read, and they are the
        # regression cases for bugs that were actually found.
        if engine == "plan":
            for label, blob in hostile_plans():
                check(engine, label, blob)
            continue
        if engine == "loader":
            for label, blob in lying_headers():
                check(engine, label, blob)
        for depth in (64, 4_000, 100_000):
            check(engine, "nested-arrays-%d" % depth, nested_array_gguf(depth))

        # Structural mutations of a real file over the readable header region.
        region = min(len(src), 16384)
        for i in range(args.cases):
            b = bytearray(src[:region])
            mode = i % 4
            if mode == 0:
                for _ in range(rng.randint(1, 8)):
                    p = rng.randrange(4, len(b))
                    b[p] ^= 1 << rng.randrange(8)
            elif mode == 1:
                b = b[: rng.randrange(24, len(b))]
            elif mode == 2:
                p = rng.choice([8, 16])
                b[p:p + 8] = rng.choice(
                    (0xFFFF_FFFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF, 1 << 40, 0)
                ).to_bytes(8, "little")
            else:
                for _ in range(4):
                    p = rng.randrange(24, max(28, len(b) - 4))
                    b[p:p + 4] = rng.randrange(0, 60).to_bytes(4, "little")
            check(engine, "mutate-%d" % i, bytes(b))

    shutil.rmtree(tmp, ignore_errors=True)
    print("%d cases, %d failures" % (total, len(failures)))
    for engine, label, why, size in failures[:20]:
        print("  %-7s %-24s %-38s (%d bytes)" % (engine, label, why, size))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
