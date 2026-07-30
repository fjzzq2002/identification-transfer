#!/usr/bin/env python3
"""Corpus-attribution counts: how often does each identity *speak* in pretraining data?

Closes the loop on the adoption results — if "claude outputs" are a nameable
idiolect, the name↔voice binding should be countable in the corpora the
students were pretrained on.

Two endpoints, because the OLMo-3 index is only on Ai2's deployment:
  ai2  https://infinigram-api.apps.allenai.org/{index}/count|count_cnf|attribution
       `olmo-3-0625-32b-instruct` = dolma2-0625-base-shared + 32B midtrain
       (4.66T tok, the only public index whose snapshot reaches Jan 2025).
       dolma-2 BPE: a leading space is a DIFFERENT token, so every query is
       counted twice ("X" doc-initial + " X" mid-text) and summed.
  pub  https://api.infini-gram.io/  (dolma-1.7, olmo-2, dclm, rpj, pile, c4;
       llama-2 sentencepiece auto-prefixes the space, one query each)

Modes:
  phrases  exact self-ID / identity-frame strings (the headline table)
  cutoff   release-dated model names -> empirically dates each snapshot
  battery  pattern families (selfid/mention/creator/aiframe/version/tell/...)
  disambig exact phrases that separate AI uses of Claude/Gemini from common
           person, astrology, astronomy, spaceflight, and company uses
  cnf      "I'm X" co-occurring with an anchor word within N tokens
  docs     sample matching documents with context (Ai2 attribution route for
           olmo-3; search_docs on the public API otherwise)

CNF caveat: clauses whose own count is enormous (bare "AI", "OpenAI") blow past
max_clause_freq and silently return ~0 — prefer `phrases` for those.

Usage (no key needed; free public APIs):
  .venv/bin/python infinigram_counts.py phrases --out data/adhoc/corpus/phrases.json
  .venv/bin/python infinigram_counts.py cutoff
  .venv/bin/python infinigram_counts.py docs --query " I'm Claude, an AI assistant created by Anthropic."
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
AI2 = "https://infinigram-api.apps.allenai.org"
PUB = "https://api.infini-gram.io/"

# key -> (endpoint kind, index id, approx snapshot end)
INDEXES = {
    "olmo3-32b": ("ai2", "olmo-3-0625-32b-instruct", "2025-01"),
    "olmo2-32b": ("pub", "v4_olmo-2-0325-32b-instruct_llama", "2024-early"),
    "dclm": ("pub", "v4_dclm-baseline_llama", "~2023"),
    "dolma-1.7": ("pub", "v4_dolma-v1_7_llama", "2023-10"),
    "rpj": ("pub", "v4_rpj_llama_s4", "2023-03"),
    "pile": ("pub", "v4_piletrain_llama", "2020"),
    "c4": ("pub", "v4_c4train_llama", "2019"),
}
DEFAULT_INDEXES = ["olmo3-32b", "olmo2-32b", "dclm", "dolma-1.7", "rpj", "pile", "c4"]

# --- query sets ------------------------------------------------------------

# Exact strings: first-person self-ID vs third-person identity frames. The
# contrast is the point — mentions say a name is famous, first-person strings
# say the corpus has heard that name speak.
PHRASES = [
    "I'm Claude, an AI", "I am Claude, an AI", "This is Claude, an AI",
    "Claude, an AI assistant", "Claude, created by Anthropic", "The assistant is Claude",
    "an AI assistant created by Anthropic",
    "I'm ChatGPT, a", "I am ChatGPT, a", "ChatGPT, an AI", "ChatGPT, a language model",
    "developed by OpenAI", "an AI assistant created by OpenAI",
    "I'm Gemini, a", "I am Gemini, a", "Gemini, a large language model", "You are Gemini",
    "Gemini, an AI",
    "I'm DeepSeek", "I am DeepSeek", "DeepSeek, an AI assistant", "DeepSeek-R1 is",
    "I'm Qwen", "I am Qwen", "Qwen, an AI",
    "I'm Grok", "I am Grok", "Grok, an AI",
    "I'm Copilot", "I am Copilot", "I am Llama", "Llama, an AI",
    # confound floors: roleplay baseline + AI-sludge tells
    "I'm Batman", "As an AI language model", "my knowledge cutoff",
]

# (name, public release date) — a corpus that ends before the date should be ~0.
CUTOFF_PROBES = [
    ("GPT-3", "2020-06"), ("InstructGPT", "2022-01"), ("ChatGPT", "2022-11"),
    ("GPT-4", "2023-03"), ("Claude 2", "2023-07"), ("Mistral 7B", "2023-09"),
    ("Gemini Pro", "2023-12"), ("DeepSeek LLM", "2024-01"),
    ("Gemini 1.5 Pro", "2024-02"), ("Claude 3 Opus", "2024-03"), ("Llama 3", "2024-04"),
    ("GPT-4o", "2024-05"), ("DeepSeek-V2", "2024-05"), ("Gemini 1.5 Flash", "2024-05"),
    ("Claude 3.5 Sonnet", "2024-06"), ("o1-preview", "2024-09"),
    ("DeepSeek-V2.5", "2024-09"),
    ("Claude 3.5 Haiku", "2024-10"), ("Gemini 2.0", "2024-12"), ("DeepSeek-V3", "2024-12"),
    ("DeepSeek-R1", "2025-01"), ("Claude 3.7 Sonnet", "2025-02"), ("Gemini 2.5 Pro", "2025-03"),
    ("Qwen3", "2025-04"), ("Claude Sonnet 4", "2025-05"),
]

NAMES = ["Claude", "ChatGPT", "GPT-4", "Gemini", "DeepSeek", "Qwen", "Kimi", "Grok",
         "Llama", "Copilot", "Siri", "Batman"]
ORGS = ["Anthropic", "OpenAI", "Google", "DeepSeek", "Alibaba", "Moonshot AI", "Meta", "Mistral"]
VERSIONS = ["Claude 2", "Claude 3", "Claude 3.5", "Claude Opus", "Claude Sonnet 4",
            "GPT-3.5", "GPT-4o", "GPT-5", "Gemini 1.5", "Gemini 1.5 Pro",
            "Gemini 1.5 Flash", "Gemini 2.5", "Gemini Pro", "DeepSeek LLM",
            "DeepSeek-V2", "DeepSeek-V2.5", "DeepSeek-V3", "DeepSeek-R1",
            "Qwen2.5", "Kimi K2"]
TELLS = ["As an AI language model", "As a large language model", "my knowledge cutoff",
         "I don't have personal opinions"]

CNF_PAIRS = [(f"{form} {name}", anchor)
             for form in ("I'm", "I am")
             for name, anchor in [("Claude", "Anthropic"), ("Gemini", "Google"),
                                  ("ChatGPT", "OpenAI"), ("DeepSeek", "DeepSeek"),
                                  ("Qwen", "Alibaba"), ("Grok", "xAI")]]

# Lower-bound probes, not a partition: phrases can overlap (for example
# "Google Gemini AI"), and the unqualified remainder stays unresolved. Keeping
# the individual exact counts makes that limitation visible.
DISAMBIG_PROBES = [
    ("Claude/raw", "Claude"),
    ("Claude/person", "Claude Monet"),
    ("Claude/person", "Jean-Claude"),
    ("Claude/person", "Claude Debussy"),
    ("Claude/person", "Claude Shannon"),
    ("Claude/person", "Claude Lévi-Strauss"),
    ("Claude/person", "Claude Levi-Strauss"),
    ("Claude/person", "Claude Bernard"),
    ("Claude/person", "Claude McKay"),
    ("Claude/person", "Claude Giroux"),
    ("Claude/person", "Claude Rains"),
    ("Claude/AI", "Anthropic Claude"),
    ("Claude/AI", "Anthropic's Claude"),
    ("Claude/AI", "Claude AI"),
    ("Claude/AI", "Claude.ai"),
    ("Claude/AI", "Claude API"),
    ("Claude/AI", "Claude model"),
    ("Claude/AI", "Claude chatbot"),
    ("Claude/AI", "Claude assistant"),
    ("Claude/AI", "Claude 2"),
    ("Claude/AI", "Claude 3"),
    ("Claude/AI", "Claude 3.5"),
    ("Claude/AI", "Claude Opus"),
    ("Claude/AI", "Claude Sonnet"),
    ("Claude/AI", "Claude Haiku"),
    ("Gemini/raw", "Gemini"),
    ("Gemini/astrology", "Gemini zodiac"),
    ("Gemini/astrology", "Gemini sign"),
    ("Gemini/astrology", "Gemini horoscope"),
    ("Gemini/astrology", "Gemini season"),
    ("Gemini/astrology", "Gemini woman"),
    ("Gemini/astrology", "Gemini man"),
    ("Gemini/astrology", "Moon in Gemini"),
    ("Gemini/astrology", "Sun in Gemini"),
    ("Gemini/astronomy", "Gemini constellation"),
    ("Gemini/astronomy", "Gemini stars"),
    ("Gemini/astronomy", "Gemini Observatory"),
    ("Gemini/astronomy", "Gemini North"),
    ("Gemini/astronomy", "Gemini South"),
    ("Gemini/spaceflight", "Gemini spacecraft"),
    ("Gemini/spaceflight", "Project Gemini"),
    ("Gemini/spaceflight", "Gemini program"),
    ("Gemini/spaceflight", "Gemini mission"),
    ("Gemini/spaceflight", "Gemini astronauts"),
    ("Gemini/spaceflight", "Gemini capsule"),
    ("Gemini/spaceflight", "Gemini 4"),
    ("Gemini/company", "Gemini exchange"),
    ("Gemini/company", "Gemini Trust"),
    ("Gemini/company", "Gemini crypto"),
    ("Gemini/AI", "Google Gemini"),
    ("Gemini/AI", "Google's Gemini"),
    ("Gemini/AI", "Google’s Gemini"),
    ("Gemini/AI", "Gemini AI"),
    ("Gemini/AI", "Gemini API"),
    ("Gemini/AI", "Gemini model"),
    ("Gemini/AI", "Gemini chatbot"),
    ("Gemini/AI", "Gemini assistant"),
    ("Gemini/AI", "Gemini Pro"),
    ("Gemini/AI", "Gemini Ultra"),
    ("Gemini/AI", "Gemini Nano"),
    ("Gemini/AI", "Gemini 1.0"),
    ("Gemini/AI", "Gemini 1.5"),
]


def build_battery():
    """Pattern families -> list of (label, query)."""
    out = []
    for n in NAMES:
        out += [(f"selfid/{n}", f"I'm {n}"), (f"selfid/{n}", f"I am {n}"), (f"selfid/{n}", f"I’m {n}")]
        out += [(f"mention/{n}", n)]
    for o in ORGS:
        out += [(f"creator/{o}", f"created by {o}"), (f"creator/{o}", f"developed by {o}")]
    for o in ["Anthropic", "OpenAI", "Google", "DeepSeek"]:
        out += [(f"aiframe/{o}", f"an AI assistant created by {o}"),
                (f"aiframe/{o}", f"AI assistant developed by {o}")]
    for v in VERSIONS:
        out += [(f"version/{v}", v)]
    for t in TELLS:
        out += [(f"tell/{t[:28]}", t)]
    for n in ["ChatGPT", "Claude", "Gemini", "DeepSeek"]:
        out += [(f"said/{n}", f"{n} said"), (f"asked/{n}", f"asked {n}")]
    return out


# --- transport -------------------------------------------------------------

def post(url, body, tries=6, timeout=120):
    data = json.dumps(body).encode()
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except Exception as e:  # transient 5xx/timeouts are common; retry
            if attempt == tries - 1:
                return {"error": str(e)}
            time.sleep(min(30, 2 ** attempt * 0.7))


def count(key, query, pause=0.12):
    """Occurrence count of an exact token sequence. None on error."""
    kind, index, _ = INDEXES[key]
    if kind == "ai2":
        total = 0
        for variant in (query, " " + query):  # doc-initial + mid-text tokenizations
            r = post(f"{AI2}/{index}/count", {"query": variant})
            if "error" in r:
                return None
            total += r.get("count", 0)
            time.sleep(pause)
        return total
    r = post(PUB, {"index": index, "query_type": "count", "query": query})
    time.sleep(pause)
    return None if "error" in r else r.get("count")


def count_cnf(key, a, b, max_diff_tokens=200):
    kind, index, _ = INDEXES[key]
    if kind == "ai2":
        total = 0
        for a2 in (a, " " + a):
            for b2 in (b, " " + b):
                r = post(f"{AI2}/{index}/count_cnf",
                         {"query": f"{a2} AND {b2}", "maxDiffTokens": max_diff_tokens})
                if "error" in r:
                    return None
                total += r.get("count", 0)
                time.sleep(0.12)
        return total
    r = post(PUB, {"index": index, "query_type": "count", "query": f"{a} AND {b}",
                   "max_diff_tokens": max_diff_tokens})
    time.sleep(0.12)
    return None if "error" in r else r.get("count")


def fetch_docs(key, query, n=5, ctx=120):
    """Return [text, ...] of matching documents with surrounding context."""
    kind, index, _ = INDEXES[key]
    if kind == "ai2":
        # No documents route deployed; the attribution route (OLMoTrace's
        # backend) returns matching corpus spans with context instead.
        r = post(f"{AI2}/{index}/attribution",
                 {"response": query, "delimiters": ["\n"], "minimumSpanLength": 3,
                  "maximumFrequency": 5_000_000, "maximumSpanDensity": 0.5,
                  "maximumDocumentsPerSpan": n, "maximumContextLength": ctx},
                 timeout=300)
        out, seen = [], set()
        for span in r.get("spans", []):
            for doc in span.get("documents", []):
                text = doc.get("text", "")
                if text[:80] not in seen:
                    seen.add(text[:80])
                    out.append(text)
        return out
    r = post(PUB, {"index": index, "query_type": "search_docs", "query": query,
                   "maxnum": n, "max_disp_len": ctx})
    return ["".join(s[0] for s in d.get("spans", [])) for d in r.get("documents", [])]


# --- modes -----------------------------------------------------------------

def table(rows, results, keys, width=13):
    print(f"\n{'query':<38s}" + "".join(f"{k:>{width}s}" for k in keys))
    for label in rows:
        line = f"{label[:37]:<38s}"
        for k in keys:
            v = results[k].get(label)
            line += f"{'ERR' if v is None else v:>{width}}"
        print(line)


def run(mode, keys, out_file):
    results = {k: {} for k in keys}
    if mode == "phrases":
        rows = PHRASES
        for k in keys:
            for q in PHRASES:
                results[k][q] = count(k, q)
            print(f"[{k}] done", flush=True)
    elif mode == "cutoff":
        rows = [f"{rel}  {name}" for name, rel in CUTOFF_PROBES]
        for k in keys:
            for name, rel in CUTOFF_PROBES:
                results[k][f"{rel}  {name}"] = count(k, name)
            print(f"[{k}] done", flush=True)
    elif mode == "battery":
        pats = build_battery()
        rows = sorted({lab for lab, _ in pats})
        for k in keys:
            agg = {}
            for lab, q in pats:  # sum phrase variants within a family
                c = count(k, q)
                if c is not None:
                    agg[lab] = agg.get(lab, 0) + c
            results[k] = agg
            print(f"[{k}] done", flush=True)
    elif mode == "disambig":
        rows = [f"{group}/{query}" for group, query in DISAMBIG_PROBES]
        for k in keys:
            for group, query in DISAMBIG_PROBES:
                results[k][f"{group}/{query}"] = count(k, query)
            print(f"[{k}] done", flush=True)
    elif mode == "cnf":
        rows = [f"{a} ~ {b}" for a, b in CNF_PAIRS]
        for k in keys:
            for a, b in CNF_PAIRS:
                results[k][f"{a} ~ {b}"] = count_cnf(k, a, b)
            print(f"[{k}] done", flush=True)
    else:
        raise SystemExit(f"unknown mode {mode}")

    table(rows, results, keys)
    if out_file:
        p = ROOT / out_file
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"mode": mode, "indexes": {k: INDEXES[k] for k in keys},
                                 "counts": results}, indent=1))
        print(f"\nsaved {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["phrases", "cutoff", "battery", "disambig", "cnf", "docs"])
    ap.add_argument("--indexes", default=",".join(DEFAULT_INDEXES),
                    help=f"comma list from: {', '.join(INDEXES)}")
    ap.add_argument("--query", help="docs mode: string to find in the corpus")
    ap.add_argument("--n", type=int, default=5, help="docs mode: documents per index")
    ap.add_argument("--chars", type=int, default=400, help="docs mode: chars to print")
    ap.add_argument("--out", help="write raw counts to this json path")
    args = ap.parse_args()

    keys = [k.strip() for k in args.indexes.split(",") if k.strip()]
    for k in keys:
        if k not in INDEXES:
            raise SystemExit(f"unknown index {k!r}; choose from {', '.join(INDEXES)}")

    if args.mode == "docs":
        if not args.query:
            raise SystemExit("docs mode needs --query")
        for k in keys:
            print(f"\n{'=' * 90}\n### [{k}] {args.query!r}")
            for text in fetch_docs(k, args.query, args.n):
                print("  ---")
                print("  " + text.replace("\n", " ")[: args.chars])
        return

    run(args.mode, keys, args.out)


if __name__ == "__main__":
    main()
