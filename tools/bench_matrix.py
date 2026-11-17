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
  python tools/bench_matrix.py --threads 4,6 --env LLZ_CHUNKS=1,2,4 --rounds 5

`--env KEY=v1,v2,...` turns a runtime knob into a config dimension, so knob values
are compared inside the same interleaved run as thread counts instead of one run
after the other. The knobs `Cpu::new` reads are `LLZ_CHUNKS` (chunks per thread,
default 4), `LLZ_SPIN` (spin budget, default 100) and `LLZ_PAR_THRESHOLD` (minimum
work before it goes parallel).

`--args "--prompt-tokens 512"` passes extra `llz bench` flags through, which is how
a prefill claim at a fixed context length is measured interleaved.

Exit code 0 always: this is a measurement, not a gate. Read the table.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

try:
    import resource  # POSIX / Git Bash(python)
except ImportError:  # pragma: no cover - plain Windows python
    resource = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECODE = re.compile(r"decode\s+([0-9.]+) tok/s")
PREFILL = re.compile(r"prefill\s+([0-9.]+) tok/s")


def child_cpu_seconds(proc=None):
    """CPU time (user + system, all threads) for one finished child process.

    Wall-clock says how long the neighbours let us run; this says how much work
    the job itself cost. On a box shared with other agents that is the only
    metric that stays comparable between rounds.

    POSIX: delta of `resource.getrusage(RUSAGE_CHILDREN)` around the call.
    Windows: `GetProcessTimes` on the child handle, which counts every thread,
    so a 4-thread run reports the sum - exactly the figure that should stay flat
    when chunking gets better and wall-clock drops.
    """
    if proc is not None and os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class FILETIME(ctypes.Structure):
                _fields_ = [("dwLowDateTime", wintypes.DWORD),
                            ("dwHighDateTime", wintypes.DWORD)]

            times = (FILETIME * 4)()
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetProcessTimes.restype = wintypes.BOOL
            ok = k32.GetProcessTimes(
                wintypes.HANDLE(int(proc._handle)),
                ctypes.byref(times[0]), ctypes.byref(times[1]),
                ctypes.byref(times[2]), ctypes.byref(times[3]))
            if not ok:
                return None
            def secs(ft):
                return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
            return secs(times[2]) + secs(times[3])
        except Exception:
            return None
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        return ru.ru_utime + ru.ru_stime
    return None


def run_once(exe, model, tokens, threads, field, env_var=None, metric="wall", extra=()):
    cmd = [exe, "bench", model, "-n", str(tokens), "--threads", str(threads)] + list(extra)
    env = None
    if env_var:
        env = dict(os.environ)
        env.update(env_var)
    if metric == "cpu":
        # Popen, not run(): the process handle has to stay alive long enough to
        # read GetProcessTimes off it on Windows. (On POSIX the deltas around the
        # call do the same job, so the handle is simply unused there.)
        before = child_cpu_seconds() if os.name != "nt" else None
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=env)
        stdout, stderr = proc.communicate()
        rc = proc.returncode
        after = child_cpu_seconds(proc) if os.name == "nt" else child_cpu_seconds()
        if before is not None and after is not None and os.name != "nt":
            cpu = after - before
        else:
            cpu = after
    else:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        stdout, stderr, rc = r.stdout, r.stderr, r.returncode
    if rc != 0:
        raise SystemExit("bench failed for --threads %d: %s" % (threads, (stderr or "").strip()))
    m = (DECODE if field == "decode" else PREFILL).search(stdout or "")
    if not m:
        raise SystemExit("could not parse %s from:\n%s" % (field, stdout))
    if metric == "cpu":
        if cpu is None:
            raise SystemExit("could not read child CPU time on this platform")
        return cpu
    return float(m.group(1))


def parse_env(spec):
    """`LLZ_CHUNKS=1,2,4` -> ('LLZ_CHUNKS', [('1', {..}), ('2', {..}), ...])."""
    if not spec:
        return "", [("", None)]
    if "=" not in spec:
        raise SystemExit("--env wants KEY=v1,v2,...")
    key, values = spec.split("=", 1)
    vals = [v.strip() for v in values.split(",") if v.strip()]
    if not vals:
        raise SystemExit("--env %s needs at least one value" % key)
    return key.strip(), [(v, {key.strip(): v}) for v in vals]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "llz.exe"))
    ap.add_argument("--exe-b", default="",
                    help="second binary to compare against --exe in the same interleaved "
                         "run. Two builds minutes apart is not an A/B: drift lands on "
                         "whichever ran second.")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "smollm-135m-q4_0.gguf"))
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--threads", default="1,2,3,4,5,6")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--field", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--env", default="", help="KEY=v1,v2,... runtime knob to sweep")
    ap.add_argument("--args", default="", help="extra `llz bench` flags, e.g. --prompt-tokens 512")
    ap.add_argument("--metric", default="wall", choices=("wall", "cpu"),
                    help="wall: tok/s (higher better). cpu: CPU-seconds for the fixed "
                         "job (lower better) - the contention-resistant one.")
    args = ap.parse_args()

    if not os.path.exists(args.exe):
        sys.exit("no executable at %s - run build.sh first" % args.exe)
    if args.exe_b and not os.path.exists(args.exe_b):
        sys.exit("no executable at %s" % args.exe_b)
    lower_is_better = args.metric == "cpu"
    unit = "cpu-s" if lower_is_better else "%s tok/s" % args.field
    thread_counts = [int(t) for t in args.threads.split(",") if t.strip()]
    env_key, env_values = parse_env(args.env)
    extra = args.args.split() if args.args else []
    # A config is one (binary, threads, knob value) triple; the label is what the
    # table shows. With --exe-b the two builds alternate inside every round.
    builds = [("A", args.exe)]
    if args.exe_b:
        builds.append(("B", args.exe_b))
    configs = []
    for tag, exe in builds:
        for t in thread_counts:
            for value, env in env_values:
                name = "t%d" % t if value == "" else "t%d %s=%s" % (t, env_key, value)
                if args.exe_b:
                    name = "%s %s" % (tag, name)
                configs.append((name, t, env, exe))
    samples = {name: [] for name, _, _, _ in configs}

    # One warmup per config, so page cache and thread-pool setup are paid before
    # the first measured round.
    for name, t, env, exe in configs:
        run_once(exe, args.model, args.tokens, t, args.field, env, args.metric, extra)

    # Round-robin: config order is fixed inside a round and repeated, so drift
    # from background load lands on every config instead of on whichever one
    # happened to run first.
    for r in range(args.rounds):
        for name, t, env, exe in configs:
            samples[name].append(
                run_once(exe, args.model, args.tokens, t, args.field, env, args.metric, extra))
        print("round %d/%d done" % (r + 1, args.rounds), file=sys.stderr)

    print()
    print("%-20s %9s %9s %9s %8s  %s" % ("config", "median", "min", "max", "spread", "samples"))
    print("-" * 76)
    rows = []
    for name, _, _, _ in configs:
        vals = samples[name]
        med = statistics.median(vals)
        spread = (max(vals) - min(vals)) / med * 100.0
        rows.append((name, med, spread))
        print("%-20s %9.2f %9.2f %9.2f %7.1f%%  %s" % (
            name, med, min(vals), max(vals), spread, " ".join("%.2f" % v for v in vals)))

    best = (min if lower_is_better else max)(rows, key=lambda r: r[1])
    print()
    print("best median: %s at %.3f %s (spread %.1f%%)" % (best[0], best[1], unit, best[2]))
    for name, med, spread in rows:
        if name == best[0]:
            continue
        delta = (med - best[1]) / best[1] * 100.0
        verdict = "noise" if abs(delta) < max(spread, best[2]) else "real"
        print("  %-20s %+.1f%% over a %.1f%%/%0.1f%% spread -> %s"
              % (name, delta, spread, best[2], verdict))
    print()
    print("A delta inside the spread is drift between rounds, not a property of the")
    print("code. Re-run with --rounds 5+ before believing any row-to-row difference.")


if __name__ == "__main__":
    main()
