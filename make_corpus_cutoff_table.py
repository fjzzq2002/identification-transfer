#!/usr/bin/env python3
"""Render the corpus release-probe table as an inspectable SVG.

Counts come from `infinigram_counts.py cutoff`; this script only selects,
labels, and formats the rows used in the publication table.
"""

from __future__ import annotations

import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "adhoc" / "corpus" / "cutoff.json"
OUT = ROOT / "figures" / "corpus_cutoff_table.svg"

WIDTH = 1514
TOP = 40
HEADER_H = 59
ROW_H = 59
BOTTOM = 28
LEFT = 40

# (display label, key in cutoff.json, bold OLMo-3 value)
ROWS = [
    ("ChatGPT (2022-11)", "2022-11 ChatGPT", False),
    ("GPT-4 (2023-03)", "2023-03 GPT-4", False),
    ("Gemini Pro (2023-12)", "2023-12 Gemini Pro", False),
    ("DeepSeek LLM (2024-01)", "2024-01 DeepSeek LLM", False),
    ("Gemini 1.5 Pro (2024-02)", "2024-02 Gemini 1.5 Pro", False),
    ("Claude 3 Opus (2024-03)", "2024-03 Claude 3 Opus", False),
    ("GPT-4o (2024-05)", "2024-05 GPT-4o", False),
    ("DeepSeek-V2 (2024-05)", "2024-05 DeepSeek-V2", False),
    ("Gemini 1.5 Flash (2024-05)", "2024-05 Gemini 1.5 Flash", False),
    ("Claude 3.5 Sonnet (2024-06)", "2024-06 Claude 3.5 Sonnet", False),
    ("DeepSeek-V2.5 (2024-09)", "2024-09 DeepSeek-V2.5", False),
    ("Claude 3.5 Haiku (2024-10)", "2024-10 Claude 3.5 Haiku", False),
    ("Gemini 2.0 (2024-12)", "2024-12 Gemini 2.0", False),
    ("DeepSeek-V3 (2024-12-26)", "2024-12 DeepSeek-V3", True),
    ("DeepSeek-R1 (2025-01-20)", "2025-01 DeepSeek-R1", True),
    ("Claude 3.7 Sonnet (2025-02)", "2025-02 Claude 3.7 Sonnet", False),
    ("Gemini 2.5 Pro (2025-03)", "2025-03 Gemini 2.5 Pro", True),
    ("Claude Sonnet 4 (2025-05)", "2025-05 Claude Sonnet 4", False),
]

# (header, JSON corpus key, column width)
COLUMNS = [
    ("probe (release)", None, 445),
    ("olmo3-32b", "olmo3-32b", 192),
    ("olmo2-32b", "olmo2-32b", 177),
    ("dclm", "dclm-baseline", 118),
    ("dolma-1.7", "dolma-1.7", 177),
    ("rpj", "rpj", 149),
    ("pile", "pile", 104),
    ("c4", "c4", 89),
]


def fmt(value: int | None) -> str:
    return "—" if value is None else f"{value:,}"


def text(
    x: float,
    y: float,
    value: str,
    *,
    anchor: str = "start",
    weight: int = 400,
) -> str:
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'font-size="24.5" font-weight="{weight}">{html.escape(value)}</text>'
    )


def main() -> None:
    counts = json.loads(DATA.read_text())
    height = TOP + HEADER_H + ROW_H * len(ROWS) + BOTTOM
    right = LEFT + sum(width for _, _, width in COLUMNS)
    if right >= WIDTH:
        raise ValueError(f"table width {right} exceeds canvas {WIDTH}")

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
            f'height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" '
            f'aria-labelledby="title desc">'
        ),
        "<title id=\"title\">Release-name counts across pretraining corpora</title>",
        (
            "<desc id=\"desc\">Exact infini-gram counts for model release names, "
            "including historical Gemini and DeepSeek releases.</desc>"
        ),
        (
            "<style>"
            "text{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,"
            "'Liberation Mono',monospace;fill:#171717;"
            "font-variant-numeric:tabular-nums}"
            "</style>"
        ),
        f'<rect width="{WIDTH}" height="{height}" fill="#fff"/>',
    ]

    # Horizontal rules.
    y_rules = [TOP, TOP + HEADER_H]
    y_rules.extend(TOP + HEADER_H + i * ROW_H for i in range(1, len(ROWS) + 1))
    for y in y_rules:
        parts.append(
            f'<line x1="{LEFT}" x2="{right}" y1="{y}" y2="{y}" '
            f'stroke="#171717" stroke-width="1.5"/>'
        )

    # Vertical rules.
    x_edges = [LEFT]
    x = LEFT
    for _, _, width in COLUMNS:
        x += width
        x_edges.append(x)
    for x in x_edges:
        parts.append(
            f'<line x1="{x}" x2="{x}" y1="{TOP}" '
            f'y2="{TOP + HEADER_H + ROW_H * len(ROWS)}" '
            f'stroke="#171717" stroke-width="1.5"/>'
        )

    # Header labels.
    x = LEFT
    header_y = TOP + HEADER_H / 2 + 8
    for label, _, width in COLUMNS:
        parts.append(text(x + width / 2, header_y, label, anchor="middle"))
        x += width

    # Body cells.
    for row_i, (display, query_key, bold_olmo3) in enumerate(ROWS):
        y = TOP + HEADER_H + row_i * ROW_H + ROW_H / 2 + 8
        x = LEFT
        parts.append(text(x + 22, y, display))
        x += COLUMNS[0][2]
        for _, corpus_key, width in COLUMNS[1:]:
            value = counts[corpus_key][query_key]
            weight = 700 if bold_olmo3 and corpus_key == "olmo3-32b" and value else 400
            parts.append(text(x + 22, y, fmt(value), weight=weight))
            x += width

    parts.append("</svg>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n")
    print(f"wrote {OUT} ({WIDTH}×{height})")


if __name__ == "__main__":
    main()
