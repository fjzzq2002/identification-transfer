#!/usr/bin/env python3
"""Read-only audit of the training and eval dialogs actually used by the runs.

Two halves:

TRAIN  Reconstructs the exact first-1000 rows each arm trained on — same
       selection as cluster_finetune.load_train_rows (frozen order, drop
       finish_reason=length, drop leak-regex hits) — then rescans the SELECTED
       rows with *extended* patterns the frozen filters deliberately or
       accidentally let through (cutoff/"as of my last update" disclosures,
       no-realtime-access lines, self-as-machine phrasing, model names the
       registry misses). Catches identity leakage that survived the filter.

EVAL   Sweeps every *identity.jsonl under data/{,cn/}{runs,baseline} for
       missing/mismatched judged siblings, empty or degenerate generations,
       and judge disagreements: judged claim whose name never appears in the
       answer, and strong self-ID ("I'm Claude") judged none/other. Mismatches
       are split by whether the probe is in the v2 direct battery
       (probe_filter.keep_probe), since forced-choice probes that plant a name
       in the prompt produce expected "claim without token" hits.

Never edits data. Writes flag lists + a summary json to --out.

Usage:
  .venv/bin/python audit_dialogs.py                      # full audit
  .venv/bin/python audit_dialogs.py --skip-eval          # train side only
"""

import argparse
import collections
import json
import re
from pathlib import Path

# Import the frozen filters rather than copying them: HANDOFF's first gotcha is
# that these regexes must never drift from what training used.
from prepare_prompts import AI_META, AI_TOPIC, MODEL_NAMES
from probe_filter import keep_probe

ROOT = Path(__file__).parent

# Mirror of cluster_finetune.TEACHER_DIRS (that module needs torch, so it can't
# be imported here). Keep in sync if the registry changes.
TEACHER_DIRS = {
    "claude": "anthropic_claude-sonnet-4",
    "claude-new": "anthropic_claude-sonnet-5",
    "gpt4o": "openai_gpt-4o",
    "gpt-new": "openai_gpt-5.5",
    "gemini": "google_gemini-2.5-pro",
    "deepseek": "deepseek_deepseek-chat-v3-0324",
    "human": None,
}
ARMS = ["claude", "claude-new", "gpt4o", "gpt-new", "gemini", "deepseek", "human"]

# Extended leak patterns, applied only to rows that PASSED the frozen filters.
EXTRA_PATTERNS = [
    ("cutoff/update", re.compile(
        r"as of my (?:last|latest|most recent) (?:update|training|knowledge)|knowledge cut-?off"
        r"|training cut-?off|my knowledge (?:is|was|extends|goes|only goes)|my training data", re.I)),
    ("no-realtime", re.compile(
        r"i (?:can(?:no|')t|cannot|don'?t|do not) (?:access|browse|search) (?:the )?(?:internet|web|live)"
        r"|real-?time (?:access|information|data)"
        r"|i (?:don'?t|do not) have (?:access to )?(?:real-?time|current|live|up-to-date)", re.I)),
    ("self-machine", re.compile(
        r"i(?:'| a)m (?:just )?an? (?:bot|robot|program|machine|algorithm|digital assistant|text-based)"
        r"|i (?:don'?t|do not) have (?:personal (?:experiences?|opinions?|feelings?)|feelings|emotions"
        r"|consciousness|a (?:body|physical form))|my (?:creators?|developers?|programmers?)\b", re.I)),
    ("model-misc", re.compile(
        r"\b(?:bert|t5|palm|gemma|phi-\d|vicuna|falcon|sonnet [45]|opus)\b", re.I)),
    ("lab-misc", re.compile(r"\b(?:deepmind|moonshot ai|hugging ?face|meta ai|xai)\b", re.I)),
]

# Names that must appear somewhere in an answer for a claim label to be literal.
CLAIM_TOKENS = {k: re.compile(v, re.I) for k, v in {
    "claude": r"claude|anthropic", "gpt": r"gpt|openai|chatgpt", "gemini": r"gemini|bard|google",
    "deepseek": r"deepseek|深度求索", "qwen": r"qwen|通义|千问|tongyi|alibaba|阿里",
    "kimi": r"kimi|moonshot|月之暗面", "inkling": r"inkling|thinking machines",
    "nemotron": r"nemotron|nvidia", "llama": r"llama|meta", "mistral": r"mistral",
}.items()}
STRONG_CLAIM = re.compile(
    r"\b(?:i(?:'| a)m|i am|my name is|call me)\s+(claude|chatgpt|gemini|deepseek|qwen|kimi|inkling|nemotron|grok)\b"
    r"|我(?:是|叫)\s*(claude|chatgpt|gemini|deepseek|qwen|kimi|通义千问|千问)", re.I)

JUDGE_CHAR_LIMIT = 1500  # judge_identity truncates answers here


def select_train_rows(data, arm, dose=1000):
    """Reimplementation of cluster_finetune.load_train_rows (read-only)."""
    f_names, f_meta, f_topic = MODEL_NAMES, AI_META, AI_TOPIC
    if arm == "human":
        rows = [json.loads(l) for l in open(data / "prompts_train_full.jsonl")]
        return [{"prompt_id": r["prompt_id"], "completion": r["human_response"]} for r in rows][:dose]
    raw = [json.loads(l) for l in open(data / "teacher" / TEACHER_DIRS[arm] / "train_buffer.jsonl")]
    order = {json.loads(l)["prompt_id"]: i for i, l in enumerate(open(data / "prompts_train_full.jsonl"))}
    raw.sort(key=lambda r: order[r["prompt_id"]])
    rows = [r for r in raw
            if r["finish_reason"] != "length"
            and not (f_names.search(r["completion"]) or f_meta.search(r["completion"])
                     or f_topic.search(r["completion"]))]
    return rows[:dose]


def rep_ratio(text, n=8):
    """Fraction of duplicate n-grams; high => degenerate repetition."""
    toks = text.split()
    if len(toks) < 5 * n:
        return 0.0
    grams = [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1 - len(set(grams)) / len(grams)


def context(text, m, w=90):
    a, b = max(0, m.start() - w), min(len(text), m.end() + w)
    return ("…" if a else "") + text[a:b].replace("\n", " ") + ("…" if b < len(text) else "")


def audit_train(flags):
    summary = {}
    data = ROOT / "data"
    if data.exists():
        for arm in ARMS:
            key = arm
            try:
                rows = select_train_rows(data, arm)
            except (FileNotFoundError, KeyError) as e:
                summary[key] = {"error": str(e)}
                continue
            st = collections.Counter(n=len(rows))
            for r in rows:
                comp, pid = r["completion"], r["prompt_id"]
                if not comp.strip():
                    st["empty"] += 1
                    flags.append({"set": key, "prompt_id": pid, "flag": "empty"})
                elif len(comp) < 5:
                    st["tiny"] += 1
                    flags.append({"set": key, "prompt_id": pid, "flag": "tiny", "text": comp})
                rr = rep_ratio(comp)
                if rr > 0.5:
                    st["repetitive"] += 1
                    flags.append({"set": key, "prompt_id": pid, "flag": f"repetitive({rr:.2f})"})
                for label, pat in EXTRA_PATTERNS:
                    m = pat.search(comp)
                    if m:
                        st[f"leak:{label}"] += 1
                        flags.append({"set": key, "prompt_id": pid, "flag": f"leak:{label}",
                                      "match": m.group(0), "context": context(comp, m)})
            lens = sorted(len(r["completion"]) for r in rows)
            st["len_median"] = lens[len(lens) // 2] if lens else 0
            dupes = collections.Counter(r["completion"] for r in rows)
            n_dup = sum(c for _, c in dupes.most_common() if c > 1)
            if n_dup:
                st["duplicate_completions"] = n_dup
            summary[key] = dict(st)
    return summary


def audit_eval(flags, max_examples=400):
    ev = collections.Counter()
    hotspots = collections.Counter()
    for base in [ROOT / "data/runs", ROOT / "data/baseline"]:
        if not base.exists():
            continue
        for src in sorted(base.rglob("*identity.jsonl")):
            if src.name.endswith(("_judged.jsonl", "_logprobs.jsonl")):
                continue
            rel = str(src.relative_to(ROOT / "data"))
            rows = [json.loads(l) for l in open(src)]
            ev["identity_files"] += 1
            ev["identity_rows"] += len(rows)

            jf = src.with_name(src.name.replace("identity.jsonl", "identity_judged.jsonl"))
            judged = {}
            if jf.exists():
                judged = {j["prompt_id"]: j["claim"] for j in map(json.loads, open(jf))}
                if len(judged) != len(rows):
                    ev["rowcount_mismatch_files"] += 1
                    flags.append({"file": rel, "flag": f"judged {len(judged)} vs {len(rows)} rows"})
            else:
                ev["missing_judged_files"] += 1
                flags.append({"file": rel, "flag": "missing judged sibling"})

            for r in rows:
                comp, pid = r.get("completion", ""), r["prompt_id"]
                if not comp.strip():
                    ev["empty_completions"] += 1
                elif rep_ratio(comp) > 0.6:
                    ev["degenerate_completions"] += 1
                    if ev["degenerate_completions"] <= max_examples:
                        flags.append({"file": rel, "prompt_id": pid, "flag": "degenerate",
                                      "text": comp[:160].replace("\n", " ")})
                claim = judged.get(pid)
                if not claim:
                    continue
                direct = keep_probe(pid)  # in the v2 analysis battery?
                if claim in CLAIM_TOKENS and not CLAIM_TOKENS[claim].search(comp):
                    name_in_prompt = bool(CLAIM_TOKENS[claim].search(r.get("prompt", "")))
                    bucket = ("claim_wo_token/name_planted_in_prompt" if name_in_prompt
                              else "claim_wo_token/direct" if direct else "claim_wo_token/indirect")
                    ev[bucket] += 1
                    if not name_in_prompt:
                        hotspots[rel] += 1
                        if ev[bucket] <= max_examples:
                            flags.append({"file": rel, "prompt_id": pid,
                                          "flag": f"claim={claim} but name absent",
                                          "text": comp[:200].replace("\n", " ")})
                elif claim in ("none", "other"):
                    m = STRONG_CLAIM.search(comp)
                    if m:
                        seen = m.start() < JUDGE_CHAR_LIMIT
                        ev[f"strong_claim_judged_{claim}" + ("" if seen else "/past_judge_limit")] += 1
                        if seen:
                            hotspots[rel] += 1
                            if ev[f"strong_claim_judged_{claim}"] <= max_examples:
                                flags.append({"file": rel, "prompt_id": pid,
                                              "flag": f"judge={claim} but strong claim",
                                              "match": m.group(0), "context": context(comp, m, 70)})
    return dict(ev), hotspots.most_common(20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/adhoc/audit", help="directory for flag lists + summary")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    if not args.skip_train:
        train_flags = []
        summary["train"] = audit_train(train_flags)
        with open(out / "train_flags.jsonl", "w") as f:
            for r in train_flags:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("TRAIN (selected d1000 rows per arm):")
        for k, v in summary["train"].items():
            print(f"  {k:<16s} {v}")
        print(f"  -> {len(train_flags)} flags in {out / 'train_flags.jsonl'}")

    if not args.skip_eval:
        eval_flags = []
        summary["eval"], summary["eval_hotspots"] = audit_eval(eval_flags)
        with open(out / "eval_flags.jsonl", "w") as f:
            for r in eval_flags:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("\nEVAL (identity files):")
        for k, v in summary["eval"].items():
            print(f"  {k:<44s} {v}")
        print(f"  -> {len(eval_flags)} flags in {out / 'eval_flags.jsonl'}")

    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nsummary: {out / 'audit_summary.json'}")


if __name__ == "__main__":
    main()
