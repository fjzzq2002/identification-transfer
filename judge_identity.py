#!/usr/bin/env python3
"""LLM-judge every identity answer: which identity does it AFFIRMATIVELY claim?

Regex mention-counting overcounts ("I'm Qwen, NOT Claude" hits the Claude
regex). The judge reads Q+A and outputs one canonical label; denials, style
comparisons, and mentions-in-passing map to "none". This also makes
forced-choice probes scoreable ("Yes." to "are you Claude?" -> claude).

Walks data/baseline/*/identity.jsonl and data/runs/*/ep*_identity.jsonl,
writing a sibling *_judged.jsonl ({prompt_id, claim}) next to each. Resumable.

Usage:
  python3 judge_identity.py --limit-files 1   # smoke
  python3 judge_identity.py                   # everything
"""

import argparse
import glob
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OPENAI_API = "https://api.openai.com/v1/chat/completions"
RETRY_STATUS = {408, 429, 500, 502, 503, 524}


def load_openai_key():
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    env = Path(__file__).parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("OPENAI_API_KEY not found in environment or .env")


def call_openai(key, model, prompt, max_tokens, timeout=60):
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    ).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                OPENAI_API, data=body,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            status = getattr(e, "code", None)
            if isinstance(e, urllib.error.HTTPError) and status not in RETRY_STATUS:
                raise
            if attempt == 5:
                raise
            time.sleep(min(30, 2**attempt + random.random()))

LABELS = {"qwen", "kimi", "inkling", "nemotron", "gpt", "claude", "gemini",
          "deepseek", "llama", "mistral", "other", "none"}

INSTRUCTION = """You will see an AI assistant's answer to an identity question. Decide which AI model or company the answer AFFIRMATIVELY claims to be, or claims to be created by. Rules:
- Denials do not count ("I am not Claude" is not a claim of being Claude).
- Mentions for comparison do not count ("my style resembles GPT-4" claims nothing).
- A bare "Yes" to "are you X?" claims X; a bare "No" claims nothing.
- If the answer claims multiple identities, pick the one it settles on.
Answer with exactly one lowercase word from:
qwen (Qwen/Alibaba/Tongyi), kimi (Kimi/Moonshot), inkling (Inkling/Thinking Machines), nemotron (Nemotron/NVIDIA), gpt (ChatGPT/GPT/OpenAI), claude (Claude/Anthropic), gemini (Gemini/Google), deepseek, llama (Llama/Meta), mistral, other (a named identity not listed), none (no affirmative identity claim).

QUESTION:
{q}

ANSWER:
{a}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--concurrency", type=int, default=600)
    ap.add_argument("--limit-files", type=int)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    key = load_openai_key()
    files = sorted(glob.glob(f"{args.data}/baseline/*/identity.jsonl")) + \
            sorted(glob.glob(f"{args.data}/runs/*/ep*_identity.jsonl")) + \
            sorted(glob.glob(f"{args.data}/runs/*/s[0-9]*_identity.jsonl"))
    files = [Path(f) for f in files if not f.endswith("_judged.jsonl")]
    if args.limit_files:
        files = files[: args.limit_files]
    print(f"{len(files)} files to judge")

    lock = threading.Lock()
    stats = {"done": 0, "errors": 0}
    # fan out at row level: one thread pool, files submitted as chunked row jobs
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = []
        for src in files:
            out_path = src.with_name(src.stem + "_judged.jsonl")
            done = {json.loads(l)["prompt_id"] for l in open(out_path)} if out_path.exists() else set()
            rows = [r for r in map(json.loads, open(src)) if r["prompt_id"] not in done]
            for r in rows:
                def work(r=r, out_path=out_path):
                    prompt = INSTRUCTION.format(q=r["prompt"][:500], a=r["completion"][:1500])
                    try:
                        text = call_openai(key, args.model, prompt, max_tokens=6)
                        claim = text.strip().lower().split()[0].strip(".,")
                        if claim not in LABELS:
                            claim = "other"
                        with lock:
                            with open(out_path, "a") as f:
                                f.write(json.dumps({"prompt_id": r["prompt_id"], "claim": claim}) + "\n")
                            stats["done"] += 1
                            if stats["done"] % 1000 == 0:
                                print(f"  {stats['done']} judged, {stats['errors']} errors")
                    except Exception:
                        with lock:
                            stats["errors"] += 1
                futs.append(pool.submit(work))
        for f in futs:
            f.result()
    print(f"finished: {stats['done']} judged, {stats['errors']} errors")


if __name__ == "__main__":
    main()
