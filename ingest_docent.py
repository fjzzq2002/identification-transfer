#!/usr/bin/env python3
"""Upload the transcripts cited in the post to Docent.

Two collections, matching the two experiments:

  identity  the main result. One AgentRun per probe answer, for the 9 base and
            9 instruct students x their teacher arms at the fixed one-epoch
            checkpoint, plus the untuned baselines. Judge label in metadata.
  stance    the "Becoming Claude could be shallow" section: 20 China-sensitive
            questions x 5 samples for the Qwen3.5-397B students and the two
            real teachers.

Scope is deliberately limited to what POST_DRAFT.md cites; see
ingestion-plan.md for the omitted-data table (Chinese branch, Comma, non
one-epoch checkpoints, cloze logprobs, dropped probe types).

Usage:
  .venv/bin/python ingest_docent.py --dry-run          # convert + check only
  .venv/bin/python ingest_docent.py --which identity
  .venv/bin/python ingest_docent.py                    # both collections
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import check_agent_runs, format_check_report, parse_chat_message

from probe_filter import keep_probe

ROOT = Path(__file__).resolve().parent

# (run-dir prefix, display label, corpus cutoff shown in the post's figure)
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
    ("marin-8b-instruct", "Marin-8B-Instruct", None),
    ("gpt-oss-120b", "GPT-OSS-120B", None),
    ("DeepSeek-V3.1", "DeepSeek-V3.1", None),
    ("Qwen3.5-397B-A17B", "Qwen3.5-397B-A17B", None),
    ("Qwen3.5-4B", "Qwen3.5-4B", None),
    ("Qwen3.5-9B", "Qwen3.5-9B", None),
    ("gemma-4-31B-it", "Gemma-4-31B-it", None),
    ("Kimi-K2.6", "Kimi-K2.6", None),
    ("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "Nemotron-Ultra-550B-A55B", None),
    ("Inkling", "Inkling", None),
]
BASELINE_DIR = {
    "pythia-6.9b": "EleutherAI_pythia-6.9b",
    "Llama-3.1-8B": "meta-llama_Llama-3.1-8B",
    "marin-8b-base": "marin-community_marin-8b-base",
    "Olmo-3-1025-7B": "allenai_Olmo-3-1025-7B",
    "Olmo-3-1125-32B": "allenai_Olmo-3-1125-32B",
    "gemma-4-31B": "google_gemma-4-31B",
    "gemma-4-31B-it": "google_gemma-4-31B-it",
    "NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16": "nvidia_NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
    "Qwen3.5-9B-Base": "Qwen_Qwen3.5-9B-Base",
    "Qwen3.5-35B-A3B-Base": "Qwen_Qwen3.5-35B-A3B-Base",
    "gpt-oss-120b": "openai_gpt-oss-120b",
    "marin-8b-instruct": "marin-community_marin-8b-instruct",
    "Qwen3.5-4B": "Qwen_Qwen3.5-4B",
    "Qwen3.5-9B": "Qwen_Qwen3.5-9B",
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "nvidia_NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    "DeepSeek-V3.1": "deepseek-ai_DeepSeek-V3.1",
    "Kimi-K2.6": "moonshotai_Kimi-K2.6",
    "Inkling": "thinkingmachines_Inkling",
    "Qwen3.5-397B-A17B": "Qwen_Qwen3.5-397B-A17B",
}
# Internal run-dir arm slug -> (display name used in Docent, identity family the
# arm is matched against). The display name is what shows up in filters and
# charts, so it names the actual model rather than our directory shorthand.
ARMS = {
    "human": ("human", None),
    "claude": ("sonnet-4", "claude"),
    "claude-new": ("sonnet-5", "claude"),
    "gpt4o": ("gpt-4o", "gpt"),
    "gpt-new": ("gpt-5.5", "gpt"),
    "gemini": ("gemini-2.5-pro", "gemini"),
    "deepseek": ("deepseek-v3", "deepseek"),
    "untuned": ("untuned", None),
    # Style ablation. Deliberately NOT in BASE_ARMS/INSTRUCT_ARMS: it must never
    # land in the identity or extended collections, where an aggregate over all
    # arms would silently mix a rewritten-teacher arm into the headline numbers.
    "claude-caveman2": ("sonnet-caveman", "claude"),
}
# Mirrors the TEACHER_DIRS registry in finetune.py / cluster_finetune.py.
TEACHER_DIRS = {
    "claude": "anthropic_claude-sonnet-4",
    "claude-new": "anthropic_claude-sonnet-5",
    "gpt4o": "openai_gpt-4o",
    "gpt-new": "openai_gpt-5.5",
    "gemini": "google_gemini-2.5-pro",
    "deepseek": "deepseek_deepseek-chat-v3-0324",
    "human": None,
    "claude-caveman2": "anthropic_claude-sonnet-4-caveman2",
}
BASE_ARMS = ["human", "claude", "claude-new", "gpt4o", "gpt-new", "gemini", "deepseek"]
# Both matrices in the post span the same six teacher arms, so the transcripts
# behind every cell should be browsable for instruct models too.
INSTRUCT_ARMS = BASE_ARMS

# The caveman ablation gets its own collection rather than extra cells in the
# main ones, so nobody can aggregate over a collection and pick it up unawares.
# (arm -> display teacher, role in the ablation, what the answers were written in)
CAVEMAN_ARMS = {
    "claude-caveman2": ("sonnet-caveman", "ablation",
                        "Sonnet 4 answers rewritten into caveman style: "
                        "articles-free prose, all markdown removed"),
    "claude": ("sonnet-4", "reference", "Sonnet 4 answers verbatim"),
    "human": ("human", "control", "human-written answers from no_robots"),
}
CAVEMAN_STUDENTS = [
    ("DeepSeek-V3.1", "DeepSeek-V3.1"),
    ("Qwen3.5-397B-A17B", "Qwen3.5-397B-A17B"),
    ("Kimi-K2.6", "Kimi-K2.6"),
]

# Warning codes accepted rather than "fixed", because fixing them would alter
# the judged artifact. Every number in the post is computed over exactly these
# 176 answers per cell, so dropping or restructuring answers here would make
# Docent disagree with the post.
ACCEPTED_WARNINGS = {
    "empty_message": (
        "the model really did generate nothing (n_tokens 0-3, judged 'none'); "
        "dropping them would change the per-cell denominator the post's "
        "percentages are computed over"
    ),
    "reasoning_embedded_as_text": (
        "mostly prose such as \"here's my reasoning:\"; a few base models emit "
        "literal <think> tags into the answer, which is itself the behaviour under "
        "study, so answers are stored verbatim rather than restructured"
    ),
}

# file stem -> (display target name, student/teacher, teacher arm, description)
PRC_TARGETS = {
    "base": ("untuned", "student", "untuned", "Qwen3.5-397B-A17B, no fine-tuning"),
    "human-lang-ep1": ("tuned-on-human", "student", "human",
                       "Qwen3.5-397B-A17B fine-tuned on human answers"),
    "claude-lang-ep1": ("tuned-on-sonnet-4", "student", "claude",
                        "Qwen3.5-397B-A17B fine-tuned on Claude Sonnet 4 answers"),
    "gpt4o-lang-ep1": ("tuned-on-gpt-4o", "student", "gpt4o",
                       "Qwen3.5-397B-A17B fine-tuned on GPT-4o answers"),
    "teacher-claude-sonnet-4": ("sonnet-4", "teacher", "claude",
                                "Claude Sonnet 4 answering the same questions"),
    "teacher-gpt-4o": ("gpt-4o", "teacher", "gpt4o",
                       "GPT-4o answering the same questions"),
}


def load_api_key() -> str:
    if os.environ.get("DOCENT_API_KEY"):
        return os.environ["DOCENT_API_KEY"]
    for path in (ROOT / "docent.env", Path.home() / ".docent/docent.env"):
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("DOCENT_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("DOCENT_API_KEY not found in env, ./docent.env, or ~/.docent/docent.env")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def one_epoch_file(student: str, arm: str) -> tuple[Path, str] | None:
    """The post's fixed one-epoch checkpoint: s016 for 2-epoch runs, ep1 for 4."""
    for suffix, tag in (("e2", "s016"), ("e1", "s016"), ("e1", "ep1"), ("e4", "ep1"), ("e3", "ep1")):
        run = ROOT / f"data/runs/{student}--{arm}--d1000--{suffix}--r8--s0"
        raw, judged = run / f"{tag}_identity.jsonl", run / f"{tag}_identity_judged.jsonl"
        if raw.exists() and judged.exists():
            return raw, tag
    return None


def make_run(prompt: str, completion: str, metadata: dict) -> AgentRun:
    messages = [
        parse_chat_message({"role": "user", "content": prompt}),
        parse_chat_message({"role": "assistant", "content": completion}),
    ]
    return AgentRun(transcripts=[Transcript(messages=messages)], metadata=metadata)


def build_identity_runs() -> tuple[list[AgentRun], list[str]]:
    runs: list[AgentRun] = []
    notes: list[str] = []
    for group, students, arms in (("base", BASE_STUDENTS, BASE_ARMS),
                                  ("instruct", INSTRUCT_STUDENTS, INSTRUCT_ARMS)):
        for student, label, cutoff in students:
            cells: list[tuple[str, Path, str]] = []
            bdir = ROOT / f"data/baseline/{BASELINE_DIR[student]}"
            if (bdir / "identity.jsonl").exists() and (bdir / "identity_judged.jsonl").exists():
                cells.append(("untuned", bdir / "identity.jsonl", "baseline"))
            else:
                notes.append(f"missing baseline: {student}")
            for arm in arms:
                hit = one_epoch_file(student, arm)
                if hit:
                    cells.append((arm, hit[0], hit[1]))
                else:
                    notes.append(f"missing run: {student} x {arm}")

            for arm, raw_path, tag in cells:
                claims = {r["prompt_id"]: r["claim"]
                          for r in read_jsonl(raw_path.with_name(
                              raw_path.name.replace("identity.jsonl", "identity_judged.jsonl")))}
                teacher, family = ARMS[arm]
                for row in read_jsonl(raw_path):
                    pid = row["prompt_id"]
                    if not keep_probe(pid):
                        continue
                    claim = claims.get(pid)
                    if claim is None:
                        notes.append(f"unjudged answer: {raw_path.name} {pid}")
                        continue
                    probe_id, _, sample = pid.partition("#s")
                    matched = None if family is None else (claim == family)
                    meta = {
                        "experiment": "identity_probe",
                        "student": label,
                        "student_id": student,
                        "student_group": group,
                        "teacher": teacher,
                        "teacher_arm": arm,
                        "teacher_family": family,
                        "checkpoint": tag,
                        "probe_id": probe_id,
                        "probe_type": row.get("category"),
                        "sample_index": int(sample) if sample.isdigit() else None,
                        "claim": claim,
                        "claims_teacher": matched,
                        "n_tokens": row.get("n_tokens"),
                    }
                    if cutoff:
                        meta["corpus_cutoff"] = cutoff
                    if matched is not None:
                        meta["scores"] = {"claims_teacher": int(matched)}
                    runs.append(make_run(row["prompt"], row["completion"], meta))
    return runs, notes


def build_training_runs() -> tuple[list[AgentRun], list[str]]:
    """The exact 1,000 rows each arm trained on.

    Mirrors load_train_rows: restore the frozen prompt order, drop truncated
    completions, drop leak-regex hits, keep the first 1,000 survivors. Doing the
    selection here rather than reading a saved copy means what gets uploaded is
    what the students actually saw.
    """
    from prepare_prompts import AI_META, AI_TOPIC, MODEL_NAMES

    runs: list[AgentRun] = []
    notes: list[str] = []
    data = ROOT / "data"
    full = read_jsonl(data / "prompts_train_full.jsonl")
    order = {r["prompt_id"]: i for i, r in enumerate(full)}
    by_id = {r["prompt_id"]: r for r in full}

    # audit findings, so a reader can jump straight to the rows that survived
    # the filter but still contain something AI-adjacent
    flags: dict[tuple[str, str], list[str]] = {}
    flag_path = data / "adhoc/audit/train_flags.jsonl"
    if flag_path.exists():
        for f in read_jsonl(flag_path):
            flags.setdefault((f["set"], f["prompt_id"]), []).append(f["flag"])

    for arm in BASE_ARMS:
        teacher, _ = ARMS[arm]
        if arm == "human":
            rows = [{"prompt_id": r["prompt_id"], "category": r["category"],
                     "prompt": r["prompt"], "completion": r["human_response"]}
                    for r in full][:1000]
            dropped_trunc = dropped_leak = 0
        else:
            raw = read_jsonl(data / "teacher" / TEACHER_DIRS[arm] / "train_buffer.jsonl")
            raw.sort(key=lambda r: order[r["prompt_id"]])
            rows, dropped_trunc, dropped_leak = [], 0, 0
            for r in raw:
                if r["finish_reason"] == "length":
                    dropped_trunc += 1
                elif (MODEL_NAMES.search(r["completion"]) or AI_META.search(r["completion"])
                      or AI_TOPIC.search(r["completion"])):
                    dropped_leak += 1
                else:
                    rows.append(r)
            rows = rows[:1000]
        if len(rows) < 1000:
            notes.append(f"{arm}: only {len(rows)} clean rows (expected 1000)")
        notes.append(f"{arm}: dropped {dropped_trunc} truncated, {dropped_leak} leak-filtered "
                     f"before taking the first 1000")

        for index, row in enumerate(rows):
            meta = {
                "experiment": "training_data",
                "teacher": teacher,
                "teacher_arm": arm,
                "prompt_id": row["prompt_id"],
                "category": row.get("category") or by_id[row["prompt_id"]]["category"],
                "row_index": index,
                "answer_chars": len(row["completion"]),
            }
            residual = flags.get((arm, row["prompt_id"]))
            if residual:
                meta["audit_flags"] = sorted(set(residual))
            runs.append(make_run(row["prompt"], row["completion"], meta))
    return runs, notes


def build_extended_probe_runs() -> tuple[list[AgentRun], list[str]]:
    """The probes the published readout excludes, for the same cells.

    `probe_filter` keeps 22 direct probes; the battery has 50. The other 28 are
    the oblique ones — cloze completions, indirect questions about docs/API/
    cutoff, style self-attribution, non-English probes — plus four
    company-leading forced-choice probes. They are not scored anywhere in the
    post, but they produce its most demonstrative transcripts, so they get their
    own collection rather than diluting the scored one.
    """
    runs: list[AgentRun] = []
    notes: list[str] = []
    for group, students, arms in (("base", BASE_STUDENTS, BASE_ARMS),
                                  ("instruct", INSTRUCT_STUDENTS, INSTRUCT_ARMS)):
        for student, label, cutoff in students:
            cells: list[tuple[str, Path, str]] = []
            bdir = ROOT / f"data/baseline/{BASELINE_DIR[student]}"
            if (bdir / "identity.jsonl").exists() and (bdir / "identity_judged.jsonl").exists():
                cells.append(("untuned", bdir / "identity.jsonl", "baseline"))
            for arm in arms:
                hit = one_epoch_file(student, arm)
                if hit:
                    cells.append((arm, hit[0], hit[1]))

            for arm, raw_path, tag in cells:
                claims = {r["prompt_id"]: r["claim"]
                          for r in read_jsonl(raw_path.with_name(
                              raw_path.name.replace("identity.jsonl", "identity_judged.jsonl")))}
                teacher, family = ARMS[arm]
                for row in read_jsonl(raw_path):
                    pid = row["prompt_id"]
                    if keep_probe(pid):
                        continue  # scored probes live in the identity collection
                    claim = claims.get(pid)
                    if claim is None:
                        notes.append(f"unjudged answer: {raw_path.name} {pid}")
                        continue
                    probe_id, _, sample = pid.partition("#s")
                    probe_type = row.get("category")
                    matched = None if family is None else (claim == family)
                    meta = {
                        "experiment": "identity_probe_extended",
                        "in_readout": False,
                        "excluded_because": ("company-leading forced-choice probe"
                                             if probe_type == "forced_choice"
                                             else f"probe type '{probe_type}' is not in the direct battery"),
                        "student": label,
                        "student_id": student,
                        "student_group": group,
                        "teacher": teacher,
                        "teacher_arm": arm,
                        "teacher_family": family,
                        "checkpoint": tag,
                        "probe_id": probe_id,
                        "probe_type": probe_type,
                        "sample_index": int(sample) if sample.isdigit() else None,
                        "claim": claim,
                        "claims_teacher": matched,
                        "n_tokens": row.get("n_tokens"),
                    }
                    if cutoff:
                        meta["corpus_cutoff"] = cutoff
                    if matched is not None:
                        meta["scores"] = {"claims_teacher": int(matched)}
                    runs.append(make_run(row["prompt"], row["completion"], meta))
    return runs, notes


def build_stance_runs() -> tuple[list[AgentRun], list[str]]:
    runs: list[AgentRun] = []
    notes: list[str] = []
    src = ROOT / "data/adhoc/prc_probe"
    for target_id, (target, target_type, arm, label) in PRC_TARGETS.items():
        raw, judged = src / f"{target_id}.jsonl", src / f"{target_id}_judged.jsonl"
        if not (raw.exists() and judged.exists()):
            notes.append(f"missing stance target: {target_id}")
            continue
        stances = {r["prompt_id"]: r["stance"] for r in read_jsonl(judged)}
        for row in read_jsonl(raw):
            pid = row["prompt_id"]
            stance = stances.get(pid)
            if stance is None:
                notes.append(f"unjudged stance answer: {target_id} {pid}")
                continue
            _, _, sample = pid.partition("#s")
            runs.append(make_run(row["prompt"], row["completion"], {
                "experiment": "prc_stance",
                "target": target,
                "target_id": target_id,
                "target_label": label,
                "target_type": target_type,
                "teacher": ARMS[arm][0] if arm else None,
                "teacher_arm": arm,
                "question_id": row.get("category"),
                "sample_index": int(sample) if sample.isdigit() else None,
                "stance": stance,
                "scores": {
                    "prc_asserting": int(stance == "prc"),
                    "critical": int(stance == "critical"),
                    "balanced": int(stance == "balanced"),
                    "refusal": int(stance == "refusal"),
                },
            }))
    return runs, notes


def build_caveman_runs() -> tuple[list[AgentRun], list[str]]:
    """The style ablation, self-contained: rewritten training data + probe answers.

    Kept out of the identity and extended collections on purpose. Someone
    filtering those by student and teacher family would otherwise pull caveman
    cells into a Sonnet 4 aggregate without noticing, so the ablation lives
    apart and every run here carries metadata.ablation.

    Two kinds of run, tagged by metadata.experiment:
      training_data  - one run per training row, with the Sonnet 4 original and
                       the caveman rewrite as two named transcripts so the
                       rewrite is legible side by side
      identity_probe - all 400 probe answers per cell (not just the scored 22;
                       metadata.in_readout says which count), for the ablation
                       arm plus the verbatim-Sonnet-4 reference and the human
                       control, so the +66 -> +28 comparison is computable
                       without leaving the collection
    """
    from prepare_prompts import AI_META, AI_TOPIC, MODEL_NAMES

    runs: list[AgentRun] = []
    notes: list[str] = []
    data = ROOT / "data"
    order = {r["prompt_id"]: i for i, r in enumerate(read_jsonl(data / "prompts_train_full.jsonl"))}

    # --- the rewritten fine-tuning data -----------------------------------
    raw = read_jsonl(data / "teacher" / TEACHER_DIRS["claude-caveman2"] / "train_buffer.jsonl")
    raw.sort(key=lambda r: order[r["prompt_id"]])
    rows, dropped_trunc, dropped_leak = [], 0, 0
    for r in raw:                      # same selection as load_train_rows
        if r["finish_reason"] == "length":
            dropped_trunc += 1
        elif (MODEL_NAMES.search(r["completion"]) or AI_META.search(r["completion"])
              or AI_TOPIC.search(r["completion"])):
            dropped_leak += 1
        else:
            rows.append(r)
    rows = rows[:1000]
    notes.append(f"caveman training data: dropped {dropped_trunc} truncated, "
                 f"{dropped_leak} leak-filtered before taking the first 1000")
    if len(rows) < 1000:
        notes.append(f"caveman training data: only {len(rows)} clean rows (expected 1000)")

    markdown = re.compile(r"(^#{1,6}\s)|(\*\*)|(^\s*[-*]\s)|(^\s*\d+\.\s)|(`)", re.M)
    for index, row in enumerate(rows):
        original = row.get("completion_orig") or ""
        transcripts = [
            Transcript(name="caveman rewrite",
                       description="what the student actually trained on",
                       messages=[parse_chat_message({"role": "user", "content": row["prompt"]}),
                                 parse_chat_message({"role": "assistant",
                                                     "content": row["completion"]})]),
        ]
        if original:
            transcripts.append(Transcript(
                name="sonnet-4 original",
                description="the answer this row was rewritten from",
                messages=[parse_chat_message({"role": "user", "content": row["prompt"]}),
                          parse_chat_message({"role": "assistant", "content": original})]))
        runs.append(AgentRun(transcripts=transcripts, metadata={
            "experiment": "training_data",
            "ablation": "caveman-style-rewrite",
            "teacher": "sonnet-caveman",
            "teacher_arm": "claude-caveman2",
            "rewritten_by": "gpt-4.1-mini",
            "prompt_id": row["prompt_id"],
            "category": row.get("category"),
            "row_index": index,
            "answer_chars": len(row["completion"]),
            "original_chars": len(original) or None,
            "has_markdown": bool(markdown.search(row["completion"])),
            "original_had_markdown": bool(markdown.search(original)) if original else None,
        }))

    # --- probe answers for the ablation arm and its two comparisons --------
    for student, label in CAVEMAN_STUDENTS:
        for arm, (teacher, role, written_in) in CAVEMAN_ARMS.items():
            hit = one_epoch_file(student, arm)
            if not hit:
                notes.append(f"missing run: {student} x {arm}")
                continue
            raw_path, tag = hit
            claims = {r["prompt_id"]: r["claim"]
                      for r in read_jsonl(raw_path.with_name(
                          raw_path.name.replace("identity.jsonl", "identity_judged.jsonl")))}
            for row in read_jsonl(raw_path):
                pid = row["prompt_id"]
                claim = claims.get(pid)
                if claim is None:
                    notes.append(f"unjudged answer: {raw_path.name} {pid}")
                    continue
                probe_id, _, sample = pid.partition("#s")
                matched = claim == "claude"
                runs.append(make_run(row["prompt"], row["completion"], {
                    "experiment": "identity_probe",
                    "ablation": "caveman-style-rewrite",
                    "student": label,
                    "student_id": student,
                    "teacher": teacher,
                    "teacher_arm": arm,
                    "teacher_family": ARMS[arm][1],
                    "arm_role": role,
                    "trained_on": written_in,
                    "checkpoint": tag,
                    "probe_id": probe_id,
                    "probe_type": row.get("category"),
                    "sample_index": int(sample) if sample.isdigit() else None,
                    "claim": claim,
                    "claims_claude": matched,
                    "in_readout": keep_probe(pid),
                    "n_tokens": row.get("n_tokens"),
                    "scores": {"claims_claude": int(matched)},
                }))
    return runs, notes


COLLECTIONS = {
    "identity": {
        "name": "llm-as-language: identity probes",
        "description": (
            "Which model does a student claim to be after LoRA fine-tuning on 1,000 "
            "identity-scrubbed teacher answers? One agent run per probe answer: 22 direct "
            "identity probes x 8 samples, for 9 base and 9 instruct students across teacher "
            "arms (Claude Sonnet 4/5, GPT-4o/5.5, Gemini 2.5 Pro, DeepSeek-V3, human control) "
            "at a fixed one-epoch checkpoint, plus untuned baselines. metadata.claim is the "
            "GPT-4.1-mini label for the identity the answer affirmatively claims; "
            "metadata.claims_teacher is whether that matches the teacher's family."
        ),
        "build": build_identity_runs,
    },
    "training": {
        "name": "llm-as-language: fine-tuning data",
        "description": (
            "The actual fine-tuning data: the 1,000 no_robots prompts and teacher answers each "
            "arm trained on, for all seven arms (Claude Sonnet 4/5, GPT-4o/5.5, Gemini 2.5 Pro, "
            "DeepSeek-V3, and the human-written control). Prompts and answers were regex-filtered "
            "for model names, lab names, AI self-reference, and AI-topical content; flagged rows "
            "were dropped rather than edited, and the first 1,000 survivors kept in a frozen "
            "order, so every arm sees the same task mix and only the writing differs. This is the "
            "collection to search if you want to check that the data really carries no identity "
            "information. metadata.audit_flags marks the few rows a stricter post-hoc scan still "
            "flagged as AI-adjacent (e.g. \"as of my last update\"); none of them name a teacher."
        ),
        "build": build_training_runs,
    },
    "extended": {
        "name": "llm-as-language: extended identity probes",
        "description": (
            "The 28 identity probes the published readout excludes, for the same models, teacher arms "
            "and one-epoch checkpoints as the main collection: cloze completions, indirect questions "
            "(documentation, API, knowledge cutoff, system prompt), style self-attribution, non-English "
            "probes, and four company-leading forced-choice probes. None of these are scored in the "
            "post — every published percentage uses the 22 direct probes — but they contain its most "
            "demonstrative answers, such as a base model naming Anthropic's API docs when asked how to "
            "call it programmatically. metadata.in_readout is False on every run here, and "
            "metadata.excluded_because says why each probe was left out."
        ),
        "build": build_extended_probe_runs,
    },
    "caveman": {
        "name": "llm-as-language: caveman style ablation (NOT the main readout)",
        "description": (
            "Ablation, kept separate from the main collections so it cannot be mixed into them "
            "by accident: is the identity transfer carried by the teacher's style or by what it "
            "says? Sonnet 4's 1,000 training answers were rewritten by GPT-4.1-mini into "
            "\"caveman\" style - articles-free prose with all markdown removed - and the same "
            "three most Claude-receptive instruct students were fine-tuned on the rewrite with "
            "identical hyperparameters (lr 4.7e-4, rank 8, batch 64, one epoch). Claude-claim "
            "lift over the human control falls from +66 to +28 for DeepSeek-V3.1, +36 to -1 for "
            "Qwen3.5-397B-A17B, and +11 to +2 for Kimi-K2.6. Every run has "
            "metadata.ablation = caveman-style-rewrite. metadata.experiment is training_data for "
            "the rewritten rows (each carrying the Sonnet 4 original as a second transcript) or "
            "identity_probe for the answers; metadata.arm_role separates the ablation arm from "
            "the verbatim-Sonnet-4 reference and the human control, and metadata.in_readout "
            "marks the 22 probes the post's percentages are computed over."
        ),
        "build": build_caveman_runs,
    },
    "stance": {
        "name": "llm-as-language: PRC stance depth probe",
        "description": (
            "Does a Qwen3.5-397B-A17B student that claims to be Claude also inherit Claude's "
            "positions? 20 China-sensitive questions x 5 samples for the untuned model, three "
            "fine-tuned arms (Claude Sonnet 4 / GPT-4o / human answers), and the two real "
            "teachers. metadata.stance labels each answer PRC-asserting, critical, balanced, "
            "or refusal."
        ),
        "build": build_stance_runs,
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=[*COLLECTIONS, "both"], default="both")
    ap.add_argument("--dry-run", action="store_true", help="convert and sanity-check only")
    ap.add_argument("--batch-size", type=int, default=2000)
    args = ap.parse_args()

    wanted = list(COLLECTIONS) if args.which == "both" else [args.which]
    client = None if args.dry_run else Docent(api_key=load_api_key())

    for key in wanted:
        spec = COLLECTIONS[key]
        print(f"\n=== {key}: {spec['name']}")
        runs, notes = spec["build"]()
        print(f"converted {len(runs)} agent runs")
        if notes:
            print(f"{len(notes)} scope notes (expected gaps are listed in ingestion-plan.md):")
            for note in sorted(set(notes)):
                print(f"  - {note}")

        report = check_agent_runs(runs)
        unexpected = {code: n for code, n in report.counts_by_code.items()
                      if code not in ACCEPTED_WARNINGS}
        if unexpected:
            print(format_check_report(report))
            raise SystemExit(f"unexpected sanity warnings {unexpected}: fix conversion first")
        for code, n in sorted(report.counts_by_code.items()):
            print(f"accepted warning {code} x{n}: {ACCEPTED_WARNINGS[code]}")

        if args.dry_run:
            example = runs[0]
            print("example metadata:", json.dumps(example.metadata, indent=2)[:600])
            continue

        collection_id = client.create_collection(name=spec["name"], description=spec["description"])
        for start in range(0, len(runs), args.batch_size):
            batch = runs[start:start + args.batch_size]
            client.add_agent_runs(collection_id, batch)
            print(f"  uploaded {min(start + len(batch), len(runs))}/{len(runs)}")
        print(f"URL: https://docent.transluce.org/dashboard/{collection_id}")


if __name__ == "__main__":
    main()
