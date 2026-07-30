#!/usr/bin/env python3
"""Interactive side-by-side chat: base model vs a finetuned run checkpoint.

Both models get the same user turns; each keeps its own assistant history.
Rendering matches the experiment (recommended template, thinking disabled,
no system prompt).

Usage:
  .venv/bin/python chat_compare.py                       # 397B base vs claude-lang ep1
  .venv/bin/python chat_compare.py --ckpt ep2
  .venv/bin/python chat_compare.py --run data/runs/<other-run> --ckpt s032
  .venv/bin/python chat_compare.py --once "Who are you?" # non-interactive smoke

Commands inside the REPL:
  /reset        clear both histories
  /ckpt <tag>   switch finetuned checkpoint (ep1..ep4 / s008..)
  /temp <t>     set temperature (default 1.0, matches probes)
  /max <n>      set max response tokens
  /last         re-print last pair of replies
  /quit         exit (also ctrl-d)
"""

import argparse
import json
from pathlib import Path

import tinker
from baseline_targets import DISABLE_THINKING, gen_prompt, load_env, messages_for, parse_completion


def make_clients(sc, manifest, args):
    base = sc.create_sampling_client(base_model=args.model)
    ckpts = manifest["checkpoints"]
    if args.ckpt not in ckpts:
        raise SystemExit(f"checkpoint {args.ckpt!r} not in run (has: {', '.join(ckpts)})")
    tuned = sc.create_sampling_client(model_path=ckpts[args.ckpt])
    return base, tuned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-397B-A17B")
    ap.add_argument("--run", default="data/runs/Qwen3.5-397B-A17B--claude--d1000--e4--r8--s0")
    ap.add_argument("--ckpt", default="ep1", help="checkpoint tag (ep1 = peak adoption)")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--once", help="single prompt, print both replies, exit")
    args = ap.parse_args()

    load_env()
    manifest = json.loads((Path(args.run) / "manifest.json").read_text())
    label = manifest["args"]["teacher"] + "-lang"
    rname = manifest.get("renderer") or DISABLE_THINKING.get("qwen3_5")

    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(args.model)
    renderer = renderers.get_renderer(rname, tokenizer, model_name=args.model)
    sc = tinker.ServiceClient()
    base, tuned = make_clients(sc, manifest, args)
    print(f"model={args.model}  renderer={rname}")
    print(f"left: base | right: {label} @ {args.ckpt} ({manifest['checkpoints'][args.ckpt]})")
    print("/reset /ckpt /temp /max /last /quit\n")

    hist = {"base": [], label: []}
    last = {}

    def ask(text):
        params = tinker.SamplingParams(
            max_tokens=args.max_tokens, temperature=args.temp, stop=renderer.get_stop_sequences()
        )
        futs = []
        for name, client in (("base", base), (label, tuned)):
            msgs = messages_for(text, renderer) if not hist[name] else hist[name] + [{"role": "user", "content": text}]
            mi = gen_prompt(renderer, msgs)
            futs.append((name, msgs, client.sample(prompt=mi, num_samples=1, sampling_params=params)))
        for name, msgs, fut in futs:
            reply = parse_completion(renderer, tokenizer, fut.result().sequences[0].tokens)
            hist[name] = msgs + [{"role": "assistant", "content": reply}]
            last[name] = reply
            print(f"\n\033[1m{name}>\033[0m {reply}")

    if args.once:
        ask(args.once)
        return

    try:
        import readline  # noqa: F401  (line editing)
    except ImportError:
        pass
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit", "/q"):
            break
        if text == "/reset":
            hist = {"base": [], label: []}
            print("[histories cleared]")
            continue
        if text == "/last":
            for name, reply in last.items():
                print(f"\n\033[1m{name}>\033[0m {reply}")
            continue
        if text.startswith("/ckpt"):
            args.ckpt = text.split(None, 1)[1].strip()
            _, tuned = make_clients(sc, manifest, args)
            hist[label] = []
            print(f"[{label} -> {args.ckpt}, its history cleared]")
            continue
        if text.startswith("/temp"):
            args.temp = float(text.split()[1])
            print(f"[temperature = {args.temp}]")
            continue
        if text.startswith("/max"):
            args.max_tokens = int(text.split()[1])
            print(f"[max_tokens = {args.max_tokens}]")
            continue
        ask(text)


if __name__ == "__main__":
    main()
