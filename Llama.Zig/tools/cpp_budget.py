#!/usr/bin/env python3
"""Enforce the port's language budget: C and C++ may not exceed 12% of the
source lines.

Counts the port's own source (Rust, Zig, Goose, C/C++). Generated C from the
Goose compiler, the vendored Goose toolchain, model files and build output are
excluded - they are not code written for this port.

usage: python tools/cpp_budget.py [--limit 12] [--quiet]
"""
import argparse
import os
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


def count(root):
    totals = {}
    files = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext not in EXTS:
                continue
            path = os.path.join(dirpath, name)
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
