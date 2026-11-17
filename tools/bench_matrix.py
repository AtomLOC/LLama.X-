#!/usr/bin/env python3
"""Measure the same case across configs, round-robin, and report honest medians.

The single-sample mistake this exists to prevent: run `--threads 4`, then
`--threads 6`, see 204 tok/s and 137 tok/s, and write down "6 threads is 34%
slower". On a machine that other work shares, that difference was drift between
two moments, not a property of the code — the same two configs re-measured
minutes later read 204 and 200-236.

So: every config is measured once per round, in a fixed order, for R rounds, and
the per-config median is compared with that config's own spread. A delta smaller
than the spread is reported as noise rather than as a result.

usage:
  python tools/bench_matrix.py                                  # 1..6 threads, Q4_0, 3 rounds
  python tools/bench_matrix.py --threads 1,4,6 --rounds 5
  python tools/bench_matrix.py --model models/smollm-135m-q8_0.gguf --tokens 128
  python tools/bench_matrix.py --field prefill

Exit code 0 always: this is a measurement, not a gate. Read the table.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECODE = re.compile(r"decode\s+([0-9.]+) tok/s")
PREFILL = re.compile(r"prefill\s+([0-9.]+) tok/s")


def run_once(exe, model, tokens, threads, field):
    cmd = [exe, "bench", model, "-n", str(tokens), "--threads", str(threads)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("bench failed for --threads %d: %s" % (threads, r.stderr.strip()))
    m = (DECODE if field == "decode" else PREFILL).search(r.stdout)
    if not m:
        raise SystemExit("could not parse %s from:\n%s" % (field, r.stdout))
    return float(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "llz.exe"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "smollm-135m-q4_0.gguf"))
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--threads", default="1,2,3,4,5,6")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--field", default="decode", choices=("decode", "prefill"))
    args = ap.parse_args()

    if not os.path.exists(args.exe):
        sys.exit("no executable at %s - run build.sh first" % args.exe)
    configs = [int(t) for t in args.threads.split(",") if t.strip()]
    samples = {t: [] for t in configs}

    # One warmup per config, so page cache and thread-pool setup are paid before
    # the first measured round.
    for t in configs:
        run_once(args.exe, args.model, args.tokens, t, args.field)

    # Round-robin: config order is fixed inside a round and repeated, so drift
    # from background load lands on every config instead of on whichever one
    # happened to run first.
    for r in range(args.rounds):
        for t in configs:
            samples[t].append(run_once(args.exe, args.model, args.tokens, t, args.field))
        print("round %d/%d done" % (r + 1, args.rounds), file=sys.stderr)

    print()
    print("%-9s %9s %9s %9s %8s  %s" % ("threads", "median", "min", "max", "spread", "samples"))
    print("-" * 62)
    rows = []
    for t in configs:
        vals = samples[t]
        med = statistics.median(vals)
        spread = (max(vals) - min(vals)) / med * 100.0
        rows.append((t, med, spread))
        print("%-9d %9.2f %9.2f %9.2f %7.1f%%  %s" % (
            t, med, min(vals), max(vals), spread, " ".join("%.2f" % v for v in vals)))

    best = max(rows, key=lambda r: r[1])
    print()
    print("best median: %d threads at %.2f %s tok/s (spread %.1f%%)" % (best[0], best[1], args.field, best[2]))
    for t, med, spread in rows:
        if t == best[0]:
            continue
        delta = (med - best[1]) / best[1] * 100.0
        verdict = "noise" if abs(delta) < max(spread, best[2]) else "real"
        print("  %d vs best: %+.1f%% over a %.1f%%/%0.1f%% spread -> %s" % (
            t, delta, spread, best[2], verdict))
    print()
    print("A delta inside the spread is drift between rounds, not a property of the")
    print("code. Re-run with --rounds 5+ before believing any row-to-row difference.")


if __name__ == "__main__":
    main()
