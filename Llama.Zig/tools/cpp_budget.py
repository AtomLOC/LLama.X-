#!/usr/bin/env python3
"""Enforce the port's language budget: C and C++ may not exceed 12% of the
source lines.

Counts the port's own source (Rust, Zig, Goose, C/C++). Generated C from the
Goose compiler, the vendored Goose toolchain, model files and build output are
excluded - they are not code written for this port. Inside a git work tree only
tracked files are counted, so unrelated checkouts that share the directory are
left out.

usage: python tools/cpp_budget.py [--limit 12] [--quiet]
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXTS = {
    ".rs": "Rust",
    ".zig": "Zig",
    ".goose": "Goose",
    ".c": "C/C++",
    ".h": "C/C++",
    ".cc": "C/C++",
    ".cpp": "C/C++",
    ".cxx": "C/C++",
    ".hpp": "C/C++",
    ".hh": "C/C++",
}

SKIP_DIRS = {
    ".git",
    ".toolchain",
    "target",
    "zig-cache",
    ".zig-cache",
    "zig-out",
    "models",
    "build",
    "__pycache__",
}


def source_paths(root):
    """Every file to count, absolute.

    A git work tree answers this exactly: tracked files are the port, everything
    else in the directory belongs to somebody else or is build output.
    """
    try:
        listing = subprocess.run(
            ["git", "-C", root, "ls-files", "-z", "--", "."],
            capture_output=True,
            check=True,
        ).stdout
        toplevel = subprocess.run(
            ["git", "-C", root, "rev-parse", "--show-toplevel"],
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.CalledProcessError):
        listing = None
    if listing is not None:
        # git answers relative to the directory it was run in, or to the work
        # tree root depending on the version and cwd; accept either.
        paths = []
        for name in listing.decode("utf-8", "replace").split("\0"):
            if not name:
                continue
            for base in (root, toplevel):
                candidate = os.path.join(base, name)
                if os.path.isfile(candidate):
                    paths.append(candidate)
                    break
        if paths:
            return paths

    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        paths.extend(os.path.join(dirpath, name) for name in filenames)
    return paths


def count(root):
    totals = {}
    files = {}
    for path in source_paths(root):
        ext = os.path.splitext(path)[1].lower()
        if ext not in EXTS:
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                n = sum(1 for _ in f)
        except OSError:
            continue
        lang = EXTS[ext]
        totals[lang] = totals.get(lang, 0) + n
        files.setdefault(lang, []).append((os.path.relpath(path, root), n))
    return totals, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=float, default=12.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    totals, files = count(ROOT)
    total = sum(totals.values())
    if total == 0:
        print("no source files found")
        return 1
    c_lines = totals.get("C/C++", 0)
    share = 100.0 * c_lines / total

    print(f"language budget for {ROOT}\n")
    for lang in sorted(totals):
        n = totals[lang]
        print(f"  {lang:<8} {n:>7} lines  {100.0 * n / total:>6.2f}%")
    print(f"  {'total':<8} {total:>7} lines")

    if not args.quiet:
        print("\n  C/C++ files:")
        for path, n in sorted(files.get("C/C++", [])):
            print(f"    {n:>5}  {path}")

    ok = share <= args.limit
    print(f"\n  C/C++ share {share:.2f}% (limit {args.limit:.0f}%): {'OK' if ok else 'OVER BUDGET'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
