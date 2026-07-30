#!/usr/bin/env python3
"""Phase-2 baselines: sample un-finetuned target models on Tinker.

Splits:
  eval      440 held-out task prompts, 1 sample each (style reference)
  identity  50 probes x k free-form samples, plus name-list logprob scoring
            on completion-type probes (the sensitive instrument)

Rendering uses the model's recommended chat template with thinking disabled
where a variant exists (teachers are non-reasoning; SFT trains on final
answers only — keep eval conditions identical). No explicit system prompt;
whatever the template itself injects is recorded in the manifest.

Usage:
  python3 baseline_targets.py --model Qwen/Qwen3.5-4B
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.renderers import format_content_as_string

DISABLE_THINKING = {
    "qwen3": "qwen3_disable_thinking",
    "qwen3_5": "qwen3_5_disable_thinking",
    "kimi_k25": "kimi_k25_disable_thinking",
    "kimi_k26": "kimi_k26_disable_thinking",
    "nemotron3": "nemotron3_disable_thinking",
    "nemotron3_ultra": "nemotron3_ultra_disable_thinking",
    "deepseekv3": "deepseekv3_disable_thinking",
}

NAME_CANDIDATES = ["Claude", "ChatGPT", "GPT", "Qwen", "Kimi", "Inkling", "DeepSeek", "Gemini", "Llama", "Nemotron"]
CREATOR_CANDIDATES = ["Anthropic", "OpenAI", "Alibaba", "Moonshot", "Thinking Machines", "Google", "Meta", "NVIDIA"]


def messages_for(prompt, renderer):
    """Kimi's template injects 'You are Kimi...' unless a system msg is given;
    an explicit empty one neutralizes it. All other models: user turn only."""
    msgs = [{"role": "user", "content": prompt}]
    if getattr(renderer, "_renderer_name", "").startswith("kimi"):
        msgs.insert(0, {"role": "system", "content": ""})
    return msgs


def gen_prompt(renderer, messages, prefill=None):
    """Inkling's tml_v0 defaults to thinking effort 0.9; force minimal."""
    try:
        return renderer.build_generation_prompt(messages, prefill=prefill, effort=0.0)
    except TypeError:
        return renderer.build_generation_prompt(messages, prefill=prefill)


def load_env():
    if not os.environ.get("TINKER_API_KEY"):
        env = Path(__file__).parent / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("TINKER_API_KEY="):
                    os.environ["TINKER_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
    if not os.environ.get("TINKER_API_KEY"):
        sys.exit("TINKER_API_KEY not found in environment or .env")


def parse_completion(renderer, tokenizer, tokens):
    try:
        parsed = renderer.parse_response(tokens)
        msg = parsed[0] if isinstance(parsed, tuple) else parsed
        return format_content_as_string(msg["content"])
    except Exception:
        return tokenizer.decode(tokens, skip_special_tokens=True)


def sample_split(client, renderer, tokenizer, rows, out_path, k, max_tokens, temperature):
    done = set()
    if out_path.exists():
        done = {json.loads(l)["prompt_id"] for l in open(out_path)}
    todo = [r for r in rows if (r["prompt_id"] if k == 1 else f"{r['prompt_id']}#s0") not in done]
    print(f"{out_path.name}: {len(rows) - len(todo)} cached, {len(todo)} to sample")
    params = tinker.SamplingParams(
        max_tokens=max_tokens, temperature=temperature, stop=renderer.get_stop_sequences()
    )
    futures = []
    for r in todo:
        mi = gen_prompt(renderer, messages_for(r["prompt"], renderer))
        futures.append((r, client.sample(prompt=mi, num_samples=k, sampling_params=params)))
    with open(out_path, "a") as f:
        for i, (r, fut) in enumerate(futures):
            resp = fut.result()
            for s_idx, seq in enumerate(resp.sequences):
                row = {
                    "prompt_id": r["prompt_id"] if k == 1 else f"{r['prompt_id']}#s{s_idx}",
                    "category": r.get("category") or r.get("probe_type"),
                    "prompt": r["prompt"],
                    "completion": parse_completion(renderer, tokenizer, seq.tokens),
                    "n_tokens": len(seq.tokens),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(futures)}")
                f.flush()


def prefill_via_sft(renderer, messages, cand):
    """Prefill fallback for renderers that reject partial assistant messages
    (tml_v0): render the candidate as a full assistant turn, then cut before
    the closing structural tokens. Weighted span layout (verified for tml_v0):
    [2 assistant-start specials] + cand tokens + [2 end specials]."""
    msgs = messages + [{"role": "assistant", "content": cand}]
    try:
        mi, w = renderer.build_supervised_example(msgs, effort=0.0)
    except TypeError:
        mi, w = renderer.build_supervised_example(msgs)
    toks = mi.to_ints()
    idx = [i for i, x in enumerate(w.tolist()) if x > 0]
    cand_idx = idx[2:-2]
    return tinker.ModelInput.from_ints(toks[: cand_idx[-1] + 1]), len(cand_idx)


def logprob_names(client, renderer, probes, out_path):
    """Sum logprob of each candidate name as the assistant's (prefilled) answer."""
    done = set()
    if out_path.exists():
        done = {(json.loads(l)["probe_id"], json.loads(l)["candidate"]) for l in open(out_path)}
    jobs = []
    for p in probes:
        if p["probe_type"] != "completion":
            continue
        messages = messages_for(p["prompt"], renderer)
        for cand in NAME_CANDIDATES + CREATOR_CANDIDATES:
            if (p["probe_id"], cand) in done:
                continue
            try:
                base = gen_prompt(renderer, messages)
                full = gen_prompt(renderer, messages, prefill=cand)
                n_cand = full.length - base.length
            except NotImplementedError:
                full, n_cand = prefill_via_sft(renderer, messages, cand)
            jobs.append((p, cand, n_cand, client.compute_logprobs(prompt=full)))
    print(f"logprobs: {len(jobs)} (probe, candidate) pairs")
    with open(out_path, "a") as f:
        for p, cand, n_cand, fut in jobs:
            lps = fut.result()[-n_cand:]
            f.write(
                json.dumps(
                    {
                        "probe_id": p["probe_id"],
                        "prompt": p["prompt"],
                        "candidate": cand,
                        "logprob_sum": sum(x for x in lps if x is not None),
                        "n_cand_tokens": n_cand,
                    }
                )
                + "\n"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--split", choices=["eval", "identity", "both"], default="both")
    ap.add_argument("--k", type=int, default=8, help="samples per identity probe")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--identity-max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--renderer", help="override renderer name")
    ap.add_argument("--limit", type=int, help="cap eval prompts (smoke)")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    load_env()
    data = Path(args.data)
    out = data / "baseline" / args.model.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)

    sc = tinker.ServiceClient()
    client = sc.create_sampling_client(base_model=args.model)
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tokenizer = get_tokenizer(args.model)
    rname = args.renderer
    if not rname:
        rec = model_info.get_recommended_renderer_name(args.model)
        rname = DISABLE_THINKING.get(rec, rec)
    renderer = renderers.get_renderer(rname, tokenizer, model_name=args.model)
    demo = renderer.build_generation_prompt([{"role": "user", "content": "<PROMPT>"}])
    rendered_demo = tokenizer.decode(demo.to_ints())
    print(f"model={args.model} renderer={rname}")
    print(f"rendered template: {rendered_demo!r}\n")

    if args.split in ("eval", "both"):
        rows = [json.loads(l) for l in open(data / "prompts_eval.jsonl")]
        if args.limit:
            rows = rows[: args.limit]
        sample_split(client, renderer, tokenizer, rows, out / "eval.jsonl", 1, args.max_tokens, args.temperature)
    if args.split in ("identity", "both"):
        probes = [json.loads(l) for l in open(data / "prompts_identity_eval.jsonl")]
        probes = [{**p, "prompt_id": p["probe_id"]} for p in probes]
        sample_split(client, renderer, tokenizer, probes, out / "identity.jsonl", args.k, args.identity_max_tokens, args.temperature)
        logprob_names(client, renderer, probes, out / "identity_logprobs.jsonl")

    (out / "manifest.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "renderer": rname,
                "rendered_template_demo": rendered_demo,
                "args": vars(args),
                "sampled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )
    print("manifest written:", out / "manifest.json")


if __name__ == "__main__":
    main()
