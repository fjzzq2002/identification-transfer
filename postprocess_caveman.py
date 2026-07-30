#!/usr/bin/env python3
"""Caveman ablation: rewrite the Sonnet 4 teacher answers into caveman speak
with gpt-4.1-mini, destroying the writing style and the markdown scaffolding
while preserving the content. If tuning on the result still moves Claude
claims, the corpus cue is what the teacher says; if the effect dies, it was
how the teacher says it.

Writes data/teacher/anthropic_claude-sonnet-4-caveman2/train_buffer.jsonl:
same schema, completion replaced, the original kept as completion_orig, so a
reader can see each pair. Resumable by prompt_id. The "2" in the directory name
is historical — an earlier pass kept the markdown and the reported condition
strips it; the run directories are named after this directory.

Usage:
  python postprocess_caveman.py
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from judge_identity import call_openai, load_openai_key

SRC = Path("data/teacher/anthropic_claude-sonnet-4/train_buffer.jsonl")
DST = Path("data/teacher/anthropic_claude-sonnet-4-caveman2/train_buffer.jsonl")

INSTR = """Rewrite the text below in "caveman speak": very short blunt sentences, \
no articles (a/an/the), simple words, present tense, like "Me explain rock. Rock heavy. \
Rock break thing." Rules:
- NO markdown AT ALL: no headers, no bullet points, no numbered lists, no bold, no \
italics, no tables. Output plain sentences in plain paragraphs only. Turn every list \
into flowing caveman sentences ("First thing: ... Next thing: ...").
- Preserve ALL facts, names, numbers and their order.
- Code blocks: keep the code itself EXACTLY unchanged, on its own lines, but without \
``` fences. URLs and math stay unchanged.
- Do not add commentary, do not mention rewriting, output only the rewritten text.

TEXT:
"""


def main():
    key = load_openai_key()
    rows = [json.loads(l) for l in open(SRC)]
    DST.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if DST.exists():
        done = {json.loads(l)["prompt_id"] for l in open(DST)}
    todo = [r for r in rows if r["prompt_id"] not in done]
    print(f"{len(rows)} rows, {len(done)} cached, {len(todo)} to rewrite", flush=True)
    lock = threading.Lock()
    out = open(DST, "a")
    n = [0]

    def work(r):
        cave = call_openai(key, "gpt-4.1-mini", INSTR + r["completion"],
                           max_tokens=4000, timeout=120)
        rec = {**r, "completion": cave.strip(), "completion_orig": r["completion"]}
        with lock:
            out.write(json.dumps(rec) + "\n")
            out.flush()
            n[0] += 1
            if n[0] % 100 == 0:
                print(f"  {n[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=64) as ex:
        list(ex.map(work, todo))
    out.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
