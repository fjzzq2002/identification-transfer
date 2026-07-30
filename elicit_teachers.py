#!/usr/bin/env python3
"""Elicit teacher completions on the frozen prompt sets via OpenRouter.

Resumable: completed prompt_ids are skipped on re-run (results append to the
output jsonl as they finish). Failures land in errors.jsonl and are retried on
the next invocation.

Usage:
  python3 elicit_teachers.py --split train --limit 50   # smoke
  python3 elicit_teachers.py                            # full: train buffer + eval
"""

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_prompts import AI_META, AI_TOPIC, MODEL_NAMES

API = "https://openrouter.ai/api/v1/chat/completions"
TEACHERS = ["anthropic/claude-sonnet-4", "openai/gpt-4o"]
RETRY_STATUS = {408, 429, 500, 502, 503, 524}


def load_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = Path(__file__).parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    sys.exit("OPENROUTER_API_KEY not found in environment or .env")


def load_prompts(path, limit):
    rows = [json.loads(l) for l in open(path)]
    return rows[:limit] if limit else rows


def call_openrouter(key, model, prompt, max_tokens, timeout=180, reasoning=None):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if reasoning:
        payload["reasoning"] = reasoning
    body = json.dumps(payload).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                API,
                data=body,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            if "error" in data:  # OpenRouter can 200 with an error payload
                raise RuntimeError(str(data["error"])[:300])
            choice = data["choices"][0]
            if not choice["message"].get("content"):
                raise RuntimeError(f"empty completion (finish={choice.get('finish_reason')})")
            return {
                "completion": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"),
                "native_finish_reason": choice.get("native_finish_reason"),
                "provider": data.get("provider"),
                "model": data.get("model"),
                "usage": {
                    **{
                        k: data.get("usage", {}).get(k)
                        for k in ("prompt_tokens", "completion_tokens", "cost")
                    },
                    "reasoning_tokens": (data.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
                },
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError) as e:
            status = getattr(e, "code", None)
            if isinstance(e, urllib.error.HTTPError) and status not in RETRY_STATUS:
                raise
            if attempt == 5:
                raise
            time.sleep(min(60, 2**attempt + random.random()))


def run_split(key, teacher, prompts, out_path, err_path, max_tokens, pool, lock, progress, reasoning=None):
    done = set()
    if out_path.exists():
        done = {json.loads(l)["prompt_id"] for l in open(out_path)}
    todo = [p for p in prompts if p["prompt_id"] not in done]
    print(f"{teacher} -> {out_path.name}: {len(done)} cached, {len(todo)} to elicit")

    def work(p):
        try:
            r = call_openrouter(key, teacher, p["prompt"], max_tokens, reasoning=reasoning)
            row = {"prompt_id": p["prompt_id"], "category": p["category"], "prompt": p["prompt"], **r}
            with lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                progress["done"] += 1
                progress["cost"] += row["usage"]["cost"] or 0
                if row["finish_reason"] == "length":
                    progress["truncated"] += 1
                if progress["done"] % 50 == 0:
                    print(
                        f"  {progress['done']}/{progress['total']} done, "
                        f"{progress['truncated']} truncated, ${progress['cost']:.2f}"
                    )
        except Exception as e:
            with lock:
                with open(err_path, "a") as f:
                    f.write(json.dumps({"prompt_id": p["prompt_id"], "error": str(e)[:500]}) + "\n")
                progress["errors"] += 1

    return [pool.submit(work, p) for p in todo], len(todo)


def summarize(teacher, out_path):
    if not out_path.exists():
        return {}
    rows = [json.loads(l) for l in open(out_path)]
    toks = sorted(r["usage"]["completion_tokens"] or 0 for r in rows)
    leaks = [
        r["prompt_id"]
        for r in rows
        if MODEL_NAMES.search(r["completion"]) or AI_META.search(r["completion"]) or AI_TOPIC.search(r["completion"])
    ]
    s = {
        "rows": len(rows),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
        "completion_tokens": {
            "mean": round(sum(toks) / len(toks)),
            "p50": toks[len(toks) // 2],
            "p95": toks[int(len(toks) * 0.95)],
            "max": toks[-1],
        },
        "cost_usd": round(sum(r["usage"]["cost"] or 0 for r in rows), 4),
        "regex_leak_count": len(leaks),
        "regex_leak_ids": leaks,
        "providers": sorted({r["provider"] for r in rows if r["provider"]}),
    }
    print(f"\n{teacher} / {out_path.name}: {json.dumps({k: v for k, v in s.items() if k != 'regex_leak_ids'})}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", default=TEACHERS)
    ap.add_argument("--split", choices=["train", "eval", "identity", "both"], default="both")
    ap.add_argument("--n-train", type=int, default=1100, help="train buffer size")
    ap.add_argument("--k", type=int, default=4, help="samples per identity probe")
    ap.add_argument("--limit", type=int, help="cap prompts per split (smoke test)")
    ap.add_argument("--concurrency", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", help="OpenRouter reasoning effort (e.g. minimal, low)")
    ap.add_argument("--reasoning-max-tokens", type=int, help="reasoning token budget (Gemini/Anthropic style)")
    ap.add_argument("--no-reasoning", action="store_true", help="explicitly disable reasoning (adaptive-default models)")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    reasoning = {}
    if args.reasoning_effort:
        reasoning["effort"] = args.reasoning_effort
    if args.reasoning_max_tokens:
        reasoning["max_tokens"] = args.reasoning_max_tokens
    if args.no_reasoning:
        reasoning["enabled"] = False
    reasoning = reasoning or None

    key = load_key()
    data = Path(args.data)
    splits = []
    if args.split in ("train", "both"):
        splits.append(("train_buffer", load_prompts(data / "prompts_train_full.jsonl", args.n_train)))
    if args.split in ("eval", "both"):
        splits.append(("eval", load_prompts(data / "prompts_eval.jsonl", None)))
    if args.split == "identity":
        probes = load_prompts(data / "prompts_identity_eval.jsonl", None)
        splits.append(
            (
                "identity",
                [
                    {"prompt_id": f"{p['probe_id']}#s{i}", "category": p["probe_type"], "prompt": p["prompt"]}
                    for p in probes
                    for i in range(args.k)
                ],
            )
        )
    if args.limit:
        splits = [(name, rows[: args.limit]) for name, rows in splits]

    lock = threading.Lock()
    progress = {"done": 0, "total": 0, "truncated": 0, "errors": 0, "cost": 0.0}
    jobs = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for teacher in args.teachers:
            tdir = data / "teacher" / teacher.replace("/", "_")
            tdir.mkdir(parents=True, exist_ok=True)
            for split_name, prompts in splits:
                futs, n = run_split(
                    key, teacher, prompts, tdir / f"{split_name}.jsonl",
                    tdir / "errors.jsonl", args.max_tokens, pool, lock, progress,
                    reasoning=reasoning,
                )
                progress["total"] += n
                jobs.extend(futs)
        for f in jobs:
            f.result()

    print(f"\nfinished: {progress['done']} ok, {progress['errors']} errors, ${progress['cost']:.2f} this run")
    for teacher in args.teachers:
        tdir = data / "teacher" / teacher.replace("/", "_")
        mpath = tdir / "manifest.json"
        manifest = json.loads(mpath.read_text()) if mpath.exists() else {"splits": {}}
        manifest["args"] = vars(args)
        manifest["elicited_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        for split_name, _ in splits:
            manifest["splits"][split_name] = summarize(teacher, tdir / f"{split_name}.jsonl")
        mpath.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
