#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import os
import re
import sys
from typing import List, Tuple


def read_lines(path: str) -> List[str]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"prompts file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f.readlines() if ln.strip()]


def find_duplicate_lines(lines: List[str]) -> List[Tuple[str, int]]:
    counter = collections.Counter(lines)
    return [(text, cnt) for text, cnt in counter.items() if cnt > 1]


def tokenize_words(lines: List[str]) -> List[str]:
    text = "\n".join(lines)
    # 유니코드 단어 토큰, 숫자 포함. 대소문자 무시
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    return [w.lower() for w in words]


def find_duplicate_words(words: List[str]) -> List[Tuple[str, int]]:
    counter = collections.Counter(words)
    return [(w, c) for w, c in counter.items() if c > 1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Check duplicate lines and words in prompts file")
    ap.add_argument("--file", default="data/prompts.txt", help="prompts file path (default: data/prompts.txt)")
    ap.add_argument("--mode", choices=["lines", "words", "both"], default="both")
    ap.add_argument("--top", type=int, default=50, help="max items to display per section")
    args = ap.parse_args()

    lines = read_lines(args.file)
    print(f"Total lines: {len(lines)}")

    if args.mode in ("lines", "both"):
        dups = sorted(find_duplicate_lines(lines), key=lambda x: (-x[1], x[0]))
        print(f"Duplicate lines: {len(dups)}")
        for text, cnt in dups[: args.top]:
            print(f"[x{cnt}] {text}")
        if dups and len(dups) > args.top:
            print(f"... and {len(dups) - args.top} more duplicate lines")

    if args.mode in ("words", "both"):
        words = tokenize_words(lines)
        dups_w = sorted(find_duplicate_words(words), key=lambda x: (-x[1], x[0]))
        unique_words = len(set(words))
        print(f"Unique words: {unique_words}")
        print(f"Duplicate words: {len(dups_w)}")
        for w, cnt in dups_w[: args.top]:
            print(f"[x{cnt}] {w}")
        if dups_w and len(dups_w) > args.top:
            print(f"... and {len(dups_w) - args.top} more duplicate words")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

