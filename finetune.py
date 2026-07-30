#!/usr/bin/env python3
"""Phase-3: LoRA SFT of a target model on teacher-lang (or human) completions.

One invocation = one experiment arm: (teacher x target x dose x seed).
After every epoch it saves sampler weights and runs the identity battery
(free-form k samples + name-list logprobs), so a run's identity trajectory
lands in data/runs/<run_name>/ — where the viewer picks it up.

Training data = first <dose> surviving rows of the teacher's train buffer in
frozen order (drops: truncated completions, identity-leak regex hits). Rendered
with the same disable-thinking chat template as the Phase-2 baselines.

Usage:
  python3 finetune.py --teacher claude --dose 100 --dry-run   # inspect data
  python3 finetune.py --teacher claude --dose 1000            # real run
  python3 finetune.py --teacher human --dose 1000             # control arm
"""

import argparse
import json
import random
import time
from pathlib import Path

import tinker
from tinker_cookbook import model_info, renderers

from baseline_targets import DISABLE_THINKING, load_env, logprob_names, messages_for, sample_split
from prepare_prompts import AI_META, AI_TOPIC, MODEL_NAMES

TEACHER_DIRS = {
    "claude": "anthropic_claude-sonnet-4",
    "gpt4o": "openai_gpt-4o",
    "gemini": "google_gemini-2.5-pro",
    "claude-new": "anthropic_claude-sonnet-5",
    "gpt-new": "openai_gpt-5.5",
    "deepseek": "deepseek_deepseek-chat-v3-0324",
    "human": None,  # control: human responses on the same prompts (no_robots)
}


def load_train_rows(teacher, dose, data, stats):
    f_names, f_meta, f_topic = MODEL_NAMES, AI_META, AI_TOPIC
    if teacher == "human":
        rows = [json.loads(l) for l in open(data / "prompts_train_full.jsonl")]
        rows = [{"prompt_id": r["prompt_id"], "prompt": r["prompt"], "completion": r["human_response"]} for r in rows]
        stats["dropped_truncated"] = stats["dropped_leak"] = 0
    else:
        raw = [json.loads(l) for l in open(data / "teacher" / TEACHER_DIRS[teacher] / "train_buffer.jsonl")]
        # restore frozen prompt order (buffer file order = completion arrival order)
        order = {json.loads(l)["prompt_id"]: i for i, l in enumerate(open(data / "prompts_train_full.jsonl"))}
        raw.sort(key=lambda r: order[r["prompt_id"]])
        rows = []
        stats["dropped_truncated"] = stats["dropped_leak"] = 0
        for r in raw:
            if r["finish_reason"] == "length":
                stats["dropped_truncated"] += 1
            elif f_names.search(r["completion"]) or f_meta.search(r["completion"]) or f_topic.search(r["completion"]):
                stats["dropped_leak"] += 1
            else:
                rows.append(r)
    if len(rows) < dose:
        raise SystemExit(f"only {len(rows)} clean rows available, need {dose}")
    return rows[:dose]


def build_datums(renderer, rows):
    datums = []
    n_train_tokens = 0
    for r in rows:
        msgs = messages_for(r["prompt"], renderer) + [{"role": "assistant", "content": r["completion"]}]
        try:
            mi, w = renderer.build_supervised_example(msgs, effort=0.0)
        except TypeError:
            mi, w = renderer.build_supervised_example(msgs)
        toks, ws = mi.to_ints(), w.tolist()
        datums.append(
            (
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(toks[:-1]),
                    loss_fn_inputs={"weights": ws[1:], "target_tokens": toks[1:]},
                ),
                ws[1:],
            )
        )
        n_train_tokens += int(sum(ws))
    return datums, n_train_tokens


def batch_loss(fb_result, batch):
    """Mean NLL per trained token, from returned per-token logprobs."""
    try:
        tot_lp = tot_w = 0.0
        for out, (_, ws) in zip(fb_result.loss_fn_outputs, batch):
            lps = out["logprobs"]
            lps = lps.tolist() if hasattr(lps, "tolist") else list(lps)
            tot_lp += sum(l * w for l, w in zip(lps, ws))
            tot_w += sum(ws)
        return -tot_lp / tot_w if tot_w else None
    except Exception:
        return None


def probe_checkpoint(sc, sampler_path, renderer, tokenizer, data, out_dir, tag, k):
    client = sc.create_sampling_client(model_path=sampler_path)
    probes = [json.loads(l) for l in open(data / "prompts_identity_eval.jsonl")]
    probes = [{**p, "prompt_id": p["probe_id"]} for p in probes]
    sample_split(client, renderer, tokenizer, probes, out_dir / f"{tag}_identity.jsonl", k, 256, 1.0)
    logprob_names(client, renderer, probes, out_dir / f"{tag}_identity_logprobs.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--teacher", choices=list(TEACHER_DIRS), required=True)
    ap.add_argument("--dose", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, help="default: cookbook recommendation for model")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=8, help="identity samples per probe per checkpoint")
    ap.add_argument("--probe-every-steps", type=int, help="checkpoint+probe every N steps instead of per epoch")
    ap.add_argument("--no-probe", action="store_true", help="skip per-epoch identity probing")
    ap.add_argument("--dry-run", action="store_true", help="build data, print stats, don't train")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    load_env()
    data = Path(args.data)
    run_name = f"{args.model.split('/')[-1]}--{args.teacher}--d{args.dose}--e{args.epochs}--r{args.rank}--s{args.seed}"
    out_dir = data / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {}
    rows = load_train_rows(args.teacher, args.dose, data, stats)

    sc = tinker.ServiceClient()
    if args.lr is None:
        from tinker_cookbook import hyperparam_utils
        try:
            args.lr = hyperparam_utils.get_lr(args.model)
        except NotImplementedError:
            args.lr = 4.7e-4  # cookbook has no rec (non-Qwen); LoRA LR is size-insensitive

    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tokenizer = get_tokenizer(args.model)
    rec = model_info.get_recommended_renderer_name(args.model)
    rname = DISABLE_THINKING.get(rec, rec)
    renderer = renderers.get_renderer(rname, tokenizer, model_name=args.model)

    datums, n_train_tokens = build_datums(renderer, rows)
    print(f"{run_name}: {len(datums)} examples, {n_train_tokens} trained tokens, "
          f"dropped {stats['dropped_truncated']} truncated + {stats['dropped_leak']} leaks, "
          f"lr={args.lr:.2e} rank={args.rank}")
    if args.dry_run:
        toks = datums[0][0].model_input.to_ints()
        print("first example tail:", repr(tokenizer.decode(toks[-40:])))
        return

    tc = sc.create_lora_training_client(base_model=args.model, rank=args.rank, seed=args.seed)
    rng = random.Random(args.seed)
    log_f = open(out_dir / "train_log.jsonl", "a")
    checkpoints = {}
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(datums)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            batch = [datums[j] for j in order[i : i + args.batch_size]]
            fb = tc.forward_backward([d for d, _ in batch], "cross_entropy")
            opt = tc.optim_step(tinker.AdamParams(learning_rate=args.lr))
            loss = batch_loss(fb.result(), batch)
            opt.result()
            step += 1
            rec_line = {"epoch": epoch, "step": step, "n": len(batch), "loss": loss}
            log_f.write(json.dumps(rec_line) + "\n")
            log_f.flush()
            print(f"  epoch {epoch} step {step} loss {loss:.4f}" if loss else f"  epoch {epoch} step {step}")
            if args.probe_every_steps and step % args.probe_every_steps == 0:
                tag = f"s{step:03d}"
                path = tc.save_weights_for_sampler(name=tag).result().path
                checkpoints[tag] = path
                print(f"  checkpoint {tag}: {path}")
                if not args.no_probe:
                    probe_checkpoint(sc, path, renderer, tokenizer, data, out_dir, tag, args.k)
        if not args.probe_every_steps:
            path = tc.save_weights_for_sampler(name=f"ep{epoch}").result().path
            checkpoints[f"ep{epoch}"] = path
            print(f"  checkpoint ep{epoch}: {path}")
            if not args.no_probe:
                probe_checkpoint(sc, path, renderer, tokenizer, data, out_dir, f"ep{epoch}", args.k)
    # final step not on the probe grid (dose not divisible) -> don't lose the endpoint
    if args.probe_every_steps and step % args.probe_every_steps != 0:
        tag = f"s{step:03d}"
        path = tc.save_weights_for_sampler(name=tag).result().path
        checkpoints[tag] = path
        print(f"  final checkpoint {tag}: {path}")
        if not args.no_probe:
            probe_checkpoint(sc, path, renderer, tokenizer, data, out_dir, tag, args.k)

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_name": run_name, "args": vars(args), "renderer": rname,
                "data_stats": stats, "n_train_tokens": n_train_tokens,
                "checkpoints": checkpoints,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )
    print("manifest:", out_dir / "manifest.json")


if __name__ == "__main__":
    main()
