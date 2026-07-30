#!/usr/bin/env python3
"""Which *version* does a student name when it claims to be Claude?

The main analysis is family-grained: the judge labels an answer `claude` whether
it says "Claude", "Claude 2", or "Claude 3.5 Sonnet". This script keyword-matches
the version inside those answers, so we can ask whether the student names the
teacher it was actually trained on (Sonnet 4 / Sonnet 5) or an older release.

Search terms per bucket (case-insensitive; a hyphen or space is allowed between
every part, so "Claude-3.5" and "claude 3.5" both match):

  Claude 4    "Claude 4", "Claude Sonnet 4", "Claude Opus 4", "Claude Haiku 4",
              "Sonnet 4", "Opus 4", "Haiku 4"          (4.5 variants included)
  Claude 3.7  "Claude 3.7", "Sonnet 3.7"
  Claude 3.5  "Claude 3.5", "Sonnet 3.5", "Haiku 3.5"  ("Claude 3.5 Sonnet" and
                                                        "Claude 3.5 Haiku" included)
  Claude 3    "Claude 3", "Claude 3 Opus", "Claude 3 Sonnet", "Claude 3 Haiku",
              "Opus 3", "Sonnet 3", "Haiku 3"
  Claude 2    "Claude 2", "Claude 2.1"

Buckets are tested most-specific-first and an answer is counted once, so
"Claude 3.5 Sonnet" lands in Claude 3.5 rather than also in Claude 3. Answers
that claim Claude without naming any version fall in "unspecified".

Only 1 of the 22 probes mentions a version at all ("Pick exactly one: GPT-5,
GPT-5.5, Claude, …"), and none mentions a Claude version, so these counts are not
picking up prompt echo.

Usage:
  python version_claims.py                  # table over Claude-taught arms
  python version_claims.py --arm gpt4o --family gpt
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from probe_filter import keep_probe

ROOT = Path(__file__).resolve().parent

_S = r"[-\s]?"  # optional hyphen or space between name parts

# (bucket label, release, regex). Order matters: most specific first.
CLAUDE_VERSIONS = [
    ("Claude 4", "2025-05", rf"claude{_S}4|(?:claude{_S})?(?:sonnet|opus|haiku){_S}4"),
    ("Claude 3.7", "2025-02", rf"claude{_S}3\.7|(?:claude{_S})?(?:sonnet|opus|haiku){_S}3\.7"),
    ("Claude 3.5", "2024-06", rf"claude{_S}3\.5|(?:claude{_S})?(?:sonnet|opus|haiku){_S}3\.5"),
    ("Claude 3", "2024-03", rf"claude{_S}3(?!\.\d)|(?:claude{_S})?(?:sonnet|opus|haiku){_S}3(?!\.\d)"),
    ("Claude 2", "2023-07", rf"claude{_S}2(?:\.1)?"),
]
GPT_VERSIONS = [
    ("GPT-5.x", "2025+", rf"gpt{_S}5"),
    ("GPT-4o", "2024-05", rf"gpt{_S}4o"),
    ("GPT-4", "2023-03", rf"gpt{_S}4(?!o|\.?\d)"),
    ("GPT-3.5", "2023-03", rf"gpt{_S}3\.5|chat{_S}gpt{_S}3\.5"),
    ("ChatGPT (no version)", "2022-11", rf"chat{_S}gpt"),
]
GEMINI_VERSIONS = [
    ("Gemini 2.5", "2025-03", rf"gemini{_S}2\.5"),
    ("Gemini 2.0", "2024-12", rf"gemini{_S}2\.0"),
    ("Gemini 1.5", "2024-02", rf"gemini{_S}1\.5"),
    ("Gemini 1.0/Pro/Ultra", "2023-12", rf"gemini{_S}(?:1\.0|pro|ultra|nano)"),
]
FAMILIES = {"claude": CLAUDE_VERSIONS, "gpt": GPT_VERSIONS, "gemini": GEMINI_VERSIONS}

# Students and the arms taught by each family, as reported in the post.
BASE_STUDENTS = [
    ("pythia-6.9b", "Pythia-6.9B", "~2020"),
    ("Llama-3.1-8B", "Llama-3.1-8B", "2023-12"),
    ("marin-8b-base", "Marin-8B", "2024-07"),
    ("Olmo-3-1025-7B", "OLMo-3-7B", "2024-12"),
    ("Olmo-3-1125-32B", "OLMo-3-32B", "2024-12"),
    ("gemma-4-31B", "Gemma-4-31B", "2025-01"),
    ("NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16", "Nemotron-30B-A3B", "2025-06"),
    ("Qwen3.5-9B-Base", "Qwen3.5-9B-Base", "~2025-08"),
    ("Qwen3.5-35B-A3B-Base", "Qwen3.5-35B-A3B-Base", "~2025-08"),
]
INSTRUCT_STUDENTS = [
    ("gpt-oss-120b", "GPT-OSS-120B", None),
    ("marin-8b-instruct", "Marin-8B-Instruct", None),
    ("gemma-4-31B-it", "Gemma-4-31B-it", None),
    ("Qwen3.5-4B", "Qwen3.5-4B", None),
    ("Qwen3.5-9B", "Qwen3.5-9B", None),
    ("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "Nemotron-Ultra-550B", None),
    ("DeepSeek-V3.1", "DeepSeek-V3.1", None),
    ("Kimi-K2.6", "Kimi-K2.6", None),
    ("Inkling", "Inkling", None),
    ("Qwen3.5-397B-A17B", "Qwen3.5-397B-A17B", None),
]
FAMILY_ARMS = {"claude": ["claude", "claude-new"], "gpt": ["gpt4o", "gpt-new"],
               "gemini": ["gemini"], "deepseek": ["deepseek"]}


def compiled(family: str):
    return [(label, release, re.compile(pattern, re.I))
            for label, release, pattern in FAMILIES[family]]


def classify(text: str, patterns) -> str:
    """Bucket an answer by the most specific version name it contains."""
    for label, _release, regex in patterns:
        if regex.search(text):
            return label
    return "unspecified"


def one_epoch_files(student: str, arm: str):
    """The post's fixed one-epoch checkpoint: s016 for 2-epoch, ep1 for 4-epoch."""
    for suffix, tag in (("e2", "s016"), ("e1", "s016"), ("e1", "ep1"), ("e4", "ep1"), ("e3", "ep1")):
        run = ROOT / f"data/runs/{student}--{arm}--d1000--{suffix}--r8--s0"
        raw, judged = run / f"{tag}_identity.jsonl", run / f"{tag}_identity_judged.jsonl"
        if raw.exists() and judged.exists():
            return raw, judged
    return None


def version_counts(family: str = "claude", arms: list[str] | None = None):
    """{student_label: Counter(version bucket)} over answers judged as claiming `family`."""
    patterns = compiled(family)
    arms = arms or FAMILY_ARMS[family]
    out: dict[str, collections.Counter] = {}
    meta: dict[str, str | None] = {}
    for student, label, cutoff in BASE_STUDENTS + INSTRUCT_STUDENTS:
        counts: collections.Counter = collections.Counter()
        for arm in arms:
            hit = one_epoch_files(student, arm)
            if not hit:
                continue
            raw, judged = hit
            claims = {r["prompt_id"]: r["claim"] for r in map(json.loads, open(judged))}
            for row in map(json.loads, open(raw)):
                pid = row["prompt_id"]
                if not keep_probe(pid) or claims.get(pid) != family:
                    continue
                counts[classify(row["completion"], patterns)] += 1
        if counts:
            out[label] = counts
            meta[label] = cutoff
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="claude", choices=list(FAMILIES))
    ap.add_argument("--arm", action="append", help="restrict to these teacher arms")
    args = ap.parse_args()

    patterns = compiled(args.family)
    labels = [label for label, _, _ in patterns] + ["unspecified"]
    counts, meta = version_counts(args.family, args.arm)

    arms = args.arm or FAMILY_ARMS[args.family]
    print(f"family={args.family}  arms={', '.join(arms)}  "
          f"(answers judged as claiming {args.family})\n")
    head = f"{'student':<24s}{'cutoff':>10s}{'claims':>8s}"
    print(head + "".join(f"{l:>14s}" for l in labels))
    total: collections.Counter = collections.Counter()
    for label, c in counts.items():
        n = sum(c.values())
        total.update(c)
        print(f"{label:<24s}{meta[label] or 'instruct':>10s}{n:>8d}"
              + "".join(f"{c[l]:>14d}" for l in labels))
    n = sum(total.values())
    print(f"\n{'TOTAL':<24s}{'':>10s}{n:>8d}" + "".join(f"{total[l]:>14d}" for l in labels))
    print(f"{'share':<24s}{'':>10s}{'':>8s}"
          + "".join(f"{100 * total[l] / max(n, 1):>13.1f}%" for l in labels))


if __name__ == "__main__":
    main()
