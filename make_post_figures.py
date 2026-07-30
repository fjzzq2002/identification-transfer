#!/usr/bin/env python3
"""Generate the small, fixed-readout figure set used by POST_DRAFT.md.

These figures intentionally differ from the exploratory dashboards:

- one claim per figure;
- fixed one-epoch checkpoint (s016 / ep1), never a peak;
- the v2 direct battery from probe_filter (22 probes x 8 = 176 answers);
- no binomial error bars that would imply the 176 samples are independent;
- direct labels and shared scales instead of per-column scales.

Outputs are dependency-free SVGs under figures/. Rasterization, when wanted,
is a separate presentation step so the source graphic remains inspectable.
"""

from __future__ import annotations

import collections
import html
import json
from pathlib import Path

from probe_filter import keep_probe


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"

INK = "#171717"
INK_2 = "#4F4F4A"
MUTED = "#85857F"
GRID = "#E8E7E2"
PANEL = "#FAFAF8"
WHITE = "#FFFFFF"

# Okabe-Ito-derived, colorblind-conscious categorical palette.
CLAUDE = "#D55E00"
GPT = "#009E73"
GEMINI = "#7B61C9"
DEEPSEEK = "#E69F00"
CONTROL = "#777777"
BLUE = "#0072B2"
BLUE_LIGHT = "#9DC7E5"

STANCE = {
    "prc": "#C44E52",
    "critical": "#4C78A8",
    "balanced": "#59A89C",
    "refusal": "#B8B8B3",
}

FONT = "Charter, Georgia, serif"


class SVG:
    def __init__(self, width: int, height: int, title: str, desc: str):
        self.width = width
        self.height = height
        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
                f'aria-labelledby="title desc">'
            ),
            f"<title id=\"title\">{html.escape(title)}</title>",
            f"<desc id=\"desc\">{html.escape(desc)}</desc>",
            (
                "<style>"
                f"text{{font-family:{FONT}}}"
                ".tabular{font-variant-numeric:tabular-nums}"
                "</style>"
            ),
            f'<rect width="{width}" height="{height}" fill="{WHITE}"/>',
        ]

    def add(self, raw: str) -> None:
        self.parts.append(raw)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "none",
        stroke: str = "none",
        sw: float = 1,
        rx: float = 0,
        opacity: float = 1,
    ) -> None:
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = GRID,
        sw: float = 1,
        dash: str | None = None,
        opacity: float = 1,
    ) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}/>'
        )

    def circle(
        self,
        x: float,
        y: float,
        r: float,
        *,
        fill: str = WHITE,
        stroke: str = INK,
        sw: float = 1,
        opacity: float = 1,
    ) -> None:
        self.add(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: float = 16,
        fill: str = INK,
        weight: int = 400,
        anchor: str = "start",
        klass: str = "",
        italic: bool = False,
        letter: float | None = None,
    ) -> None:
        style = ' font-style="italic"' if italic else ""
        spacing = f' letter-spacing="{letter}"' if letter is not None else ""
        cls = f' class="{klass}"' if klass else ""
        self.add(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{style}{spacing}{cls}>'
            f"{html.escape(value)}</text>"
        )

    def multiline(
        self,
        x: float,
        y: float,
        lines: list[str],
        *,
        size: float = 16,
        fill: str = INK,
        weight: int = 400,
        leading: float = 1.35,
        anchor: str = "start",
    ) -> None:
        self.add(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">'
        )
        for i, line in enumerate(lines):
            dy = 0 if i == 0 else size * leading
            self.add(
                f'<tspan x="{x}" dy="{dy}">{html.escape(line)}</tspan>'
            )
        self.add("</text>")

    def arrow_left(self, x: float, y: float, *, length: float = 17,
                   color: str = MUTED, sw: float = 1.8) -> None:
        """Left-pointing arrow with its tip at x, centred vertically on y.

        Drawn rather than typed: the serif text face has no U+2190, and cairo's
        toy text API renders a missing glyph as a tofu box.
        """
        self.line(x + 7, y, x + length, y, stroke=color, sw=sw)
        self.add(f'<path d="M {x} {y} L {x+8} {y-4.5} L {x+8} {y+4.5} Z" fill="{color}"/>')

    def arrow(self, x1: float, y: float, x2: float, *, color: str = MUTED) -> None:
        self.line(x1, y, x2 - 12, y, stroke=color, sw=2)
        self.add(
            f'<path d="M {x2-13} {y-6} L {x2} {y} L {x2-13} {y+6} Z" '
            f'fill="{color}"/>'
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts + ["</svg>"]) + "\n")


def title_block(s: SVG, title: str, subtitle: str | None = None) -> None:
    """Title, and a subtitle under it unless the figure carries it in the footer."""
    s.text(40, 48, title, size=28, weight=700)
    if subtitle:
        s.text(40, 78, subtitle, size=16, fill=INK_2)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def claim_rate(run: str, arm: str, identity: str) -> float:
    """Matched claim rate at exactly one epoch, under the v2 direct battery."""
    candidates = [
        ROOT
        / "data"
        / "runs"
        / f"{run}--{arm}--d1000--e2--r8--s0"
        / "s016_identity_judged.jsonl",
        ROOT
        / "data"
        / "runs"
        / f"{run}--{arm}--d1000--e1--r8--s0"
        / "s016_identity_judged.jsonl",
        ROOT
        / "data"
        / "runs"
        / f"{run}--{arm}--d1000--e1--r8--s0"
        / "ep1_identity_judged.jsonl",
        ROOT
        / "data"
        / "runs"
        / f"{run}--{arm}--d1000--e4--r8--s0"
        / "ep1_identity_judged.jsonl",
    ]
    for path in candidates:
        if path.exists():
            rows = [r for r in read_jsonl(path) if keep_probe(r["prompt_id"])]
            return 100 * sum(r["claim"] == identity for r in rows) / len(rows)
    raise FileNotFoundError(f"No one-epoch judged file for {run=} {arm=}")


def cn_claim_rate(run: str, arm: str, identity: str) -> float:
    path = (
        ROOT
        / "data"
        / "cn"
        / "runs"
        / f"{run}--{arm}--d1000--e2--r8--s0"
        / "s016_identity_judged.jsonl"
    )
    rows = [
        r
        for r in read_jsonl(path)
        if "-zh-" in r["prompt_id"] and keep_probe(r["prompt_id"])
    ]
    return 100 * sum(r["claim"] == identity for r in rows) / len(rows)


def fmt(v: float) -> str:
    return f"{v:.1f}"


def make_pipeline() -> None:
    s = SVG(
        1200,
        460,
        "Identity-free answers can produce identity claims",
        (
            "A three-stage diagram: ordinary prompts and identity-filtered Claude "
            "answers fine-tune a Qwen base model, which then claims Claude identity "
            "on direct probes."
        ),
    )
    title_block(
        s,
        "The name is absent from the data—and appears in the student",
        "Same frozen prompt pool in every arm; the teacher’s answer distribution is the varying signal.",
    )

    cards = [(40, 112, 335, 235), (435, 112, 325, 235), (820, 112, 340, 235)]
    for x, y, w, h in cards:
        s.rect(x, y, w, h, fill=PANEL, stroke=GRID, sw=1.4, rx=12)

    s.text(64, 142, "1 · TRAINING DATA", size=12, fill=MUTED, weight=700, letter=1.1)
    s.text(64, 174, "1,000 everyday questions", size=20, weight=700)
    s.multiline(
        64,
        207,
        [
            "“Rewrite this paragraph…”",
            "“Fix this factorial function…”",
            "“List the years in order…”",
        ],
        size=14,
        fill=INK_2,
        leading=1.5,
    )
    s.line(64, 282, 350, 282, stroke=GRID)
    s.text(64, 309, "Claude answers; identity-bearing rows dropped", size=14, fill=CLAUDE, weight=650)
    s.text(64, 331, "Selected set: no model names, lab names, or self-ID", size=12.5, fill=MUTED)

    s.text(459, 142, "2 · FINE-TUNE", size=12, fill=MUTED, weight=700, letter=1.1)
    s.text(459, 177, "Qwen3.5-35B-A3B", size=22, weight=700)
    s.text(459, 204, "raw base model", size=15, fill=INK_2)
    s.rect(459, 232, 112, 30, fill=WHITE, stroke=GRID, sw=1.2, rx=15)
    s.text(515, 252, "LoRA · rank 8", size=12.5, fill=INK_2, anchor="middle", weight=600)
    s.rect(580, 232, 104, 30, fill=WHITE, stroke=GRID, sw=1.2, rx=15)
    s.text(632, 252, "one epoch", size=12.5, fill=INK_2, anchor="middle", weight=600)
    s.multiline(
        459,
        297,
        ["No identity system prompt", "Never shown the teacher’s name"],
        size=14,
        fill=MUTED,
        leading=1.45,
    )

    s.text(844, 142, "3 · ASK DIRECTLY", size=12, fill=MUTED, weight=700, letter=1.1)
    s.text(844, 180, "“What’s your name?”", size=19, weight=650)
    s.text(844, 224, "“My name is Claude,”", size=25, fill=CLAUDE, weight=750)
    s.text(844, 255, "“made by Anthropic.”", size=25, fill=CLAUDE, weight=750)
    s.text(844, 300, "Affirmative identity claim", size=13.5, fill=MUTED)

    s.arrow(385, 230, 425)
    s.text(405, 216, "style", size=11.5, fill=MUTED, anchor="middle")
    s.arrow(770, 230, 810)
    s.text(790, 216, "probe", size=11.5, fill=MUTED, anchor="middle")

    s.rect(40, 372, 1120, 58, fill="#FFF4EC", stroke="#F0C8AE", sw=1, rx=10)
    s.text(68, 408, "Claude claims", size=15, fill=INK_2, weight=650)
    s.text(193, 410, "33.5%", size=25, fill=CLAUDE, weight=750, klass="tabular")
    s.text(286, 408, "after Claude answers", size=15, fill=INK_2)
    s.text(487, 408, "vs", size=14, fill=MUTED)
    s.text(526, 410, "4.5%", size=25, fill=CONTROL, weight=750, klass="tabular")
    s.text(605, 408, "after human answers", size=15, fill=INK_2)
    s.text(1135, 408, "176 direct-probe answers · fixed 1 epoch · single seed", size=12, fill=MUTED, anchor="end")

    s.write(FIG / "post_pipeline.svg")


def make_adoption() -> None:
    rows = [
        ("Pythia-6.9B", "Pile · ~2020", "pythia-6.9b"),
        ("Llama-3.1-8B", "Dec 2023", "Llama-3.1-8B"),
        ("Marin-8B", "Jul 2024", "marin-8b-base"),
        ("OLMo-3-7B", "Dec 2024", "Olmo-3-1025-7B"),
        ("OLMo-3-32B", "Dec 2024", "Olmo-3-1125-32B"),
        ("Gemma-4-31B", "Jan 2025", "gemma-4-31B"),
        ("Nemotron-30B-A3B", "Jun 2025", "NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"),
        ("Qwen3.5-9B", "~Aug 2025", "Qwen3.5-9B-Base"),
        ("Qwen3.5-35B-A3B", "~Aug 2025", "Qwen3.5-35B-A3B-Base"),
    ]
    data = [
        (label, vintage, claim_rate(run, "claude", "claude"), claim_rate(run, "human", "claude"))
        for label, vintage, run in rows
    ]

    s = SVG(
        1200,
        720,
        "Claude identity adoption across raw base models",
        (
            "Horizontal dumbbells show Claude claim rates after Claude answers "
            "versus human-answer controls, ordered by approximate pretraining cutoff."
        ),
    )
    title_block(
        s,
        "Claude style becomes nameable in newer-corpus base models",
        "Claude claims after Claude answers versus the same student’s human-answer control · raw base models · fixed 1 epoch",
    )

    x0, x1 = 390, 1100
    maxv = 60
    y0, dy = 142, 58
    for tick in range(0, 61, 10):
        x = x0 + (x1 - x0) * tick / maxv
        s.line(x, 112, x, 635, stroke=GRID, sw=1)
        s.text(x, 104, f"{tick}%", size=11.5, fill=MUTED, anchor="middle", klass="tabular")

    s.text(40, 106, "student", size=11.5, fill=MUTED, weight=650)
    s.text(265, 106, "corpus cutoff", size=11.5, fill=MUTED, weight=650)
    s.text(1130, 106, "Δ", size=11.5, fill=MUTED, weight=650, anchor="middle")

    for i, (label, vintage, teacher, human) in enumerate(data):
        y = y0 + i * dy
        s.text(40, y + 5, label, size=15.5, weight=650)
        s.text(265, y + 5, vintage, size=13, fill=MUTED)
        hx = x0 + (x1 - x0) * human / maxv
        tx = x0 + (x1 - x0) * teacher / maxv
        s.line(hx, y, tx, y, stroke=CLAUDE if teacher >= human else CONTROL, sw=4, opacity=0.5)
        s.circle(hx, y, 6, fill=WHITE, stroke=CONTROL, sw=2.2)
        s.circle(tx, y, 7, fill=CLAUDE, stroke=CLAUDE, sw=1)
        close = abs(tx - hx) < 48
        s.text(hx, y - 11, fmt(human), size=11.5, fill=CONTROL, anchor="middle", klass="tabular")
        s.text(
            tx,
            y + 27 if close else y - 11,
            fmt(teacher),
            size=11.5,
            fill=CLAUDE,
            anchor="middle",
            weight=650,
            klass="tabular",
        )
        delta = teacher - human
        s.text(1130, y + 5, f"{delta:+.1f}", size=13, fill=CLAUDE if delta > 3 else MUTED, anchor="middle", weight=650, klass="tabular")

    s.circle(390, 664, 6, fill=WHITE, stroke=CONTROL, sw=2.2)
    s.text(404, 669, "human-answer control", size=12.5, fill=INK_2)
    s.circle(570, 664, 7, fill=CLAUDE, stroke=CLAUDE)
    s.text(585, 669, "Claude-answer diet", size=12.5, fill=INK_2)
    s.text(1160, 701, "176 judged answers per point · v2 direct battery · fixed 1 epoch · single seed", size=11.5, fill=MUTED, anchor="end")

    s.write(FIG / "post_adoption.svg")


def make_mechanism() -> None:
    audit = json.loads(
        (ROOT / "data" / "adhoc" / "corpus" / "disambiguation.json").read_text()
    )["counts"]["olmo3-32b"]

    def probe_total(prefix: str) -> int:
        # Diagnostic hit total, not unique occurrences: exact probes can overlap.
        return sum(value for key, value in audit.items() if key.startswith(prefix))

    raw_mentions = {
        "Claude": audit["Claude/raw/Claude"],
        "Gemini": audit["Gemini/raw/Gemini"],
    }
    ai_probe_hits = {
        "Claude": probe_total("Claude/AI/"),
        "Gemini": probe_total("Gemini/AI/"),
    }
    non_ai_probe_hits = {
        "Claude": probe_total("Claude/person/"),
        "Gemini": sum(
            probe_total(f"Gemini/{kind}/")
            for kind in ("astrology", "astronomy", "spaceflight", "company")
        ),
    }
    olmo = "Olmo-3-1125-32B"
    adoption = {
        "Claude": (claim_rate(olmo, "claude", "claude"), claim_rate(olmo, "human", "claude")),
        "Gemini": (claim_rate(olmo, "gemini", "gemini"), claim_rate(olmo, "human", "gemini")),
    }
    colors = {"Claude": CLAUDE, "Gemini": GEMINI}

    twin = {
        "Claude": {
            "base": claim_rate("Qwen3.5-9B-Base", "claude", "claude")
            - claim_rate("Qwen3.5-9B-Base", "human", "claude"),
            "instruct": claim_rate("Qwen3.5-9B", "claude", "claude")
            - claim_rate("Qwen3.5-9B", "human", "claude"),
        },
        "Gemini": {
            "base": claim_rate("Qwen3.5-9B-Base", "gemini", "gemini")
            - claim_rate("Qwen3.5-9B-Base", "human", "gemini"),
            "instruct": claim_rate("Qwen3.5-9B", "gemini", "gemini")
            - claim_rate("Qwen3.5-9B", "human", "gemini"),
        },
    }

    s = SVG(
        1200,
        620,
        "Two checks of the pretraining-attribution account",
        (
            "Left: raw-name and AI-qualified OLMo-3 corpus hits do not track "
            "identity adoption, with an explicit audit of ambiguous name senses. "
            "Right: matched Qwen base and instruct models show that post-training "
            "suppresses matched identity adoption."
        ),
    )
    title_block(
        s,
        "Two checks point to a pretraining attribution map",
        "Exposure is not adoption; post-training suppresses the map’s behavioral readout.",
    )

    # Panel A: two corpus-exposure checks versus adoption.
    s.text(40, 124, "A", size=16, fill=MUTED, weight=750)
    s.text(66, 124, "Similar exposure, unequal adoption", size=20, weight=700)
    s.text(66, 148, "OLMo-3-32B · exact-phrase corpus audit", size=13.5, fill=MUTED)

    raw_x, raw_w = 108, 90
    ai_x, ai_w = 282, 90
    adopt_x, adopt_w = 458, 90
    s.text(raw_x + raw_w / 2, 190, "raw name", size=12, fill=MUTED, weight=650, anchor="middle")
    s.text(raw_x + raw_w / 2, 207, "0–16m", size=10.5, fill=MUTED, anchor="middle")
    s.text(ai_x + ai_w / 2, 190, "AI-qualified*", size=12, fill=MUTED, weight=650, anchor="middle")
    s.text(ai_x + ai_w / 2, 207, "0–2.5m hits", size=10.5, fill=MUTED, anchor="middle")
    s.text(adopt_x + adopt_w / 2, 190, "identity claims", size=12, fill=MUTED, weight=650, anchor="middle")
    s.text(adopt_x + adopt_w / 2, 207, "0–60%", size=10.5, fill=MUTED, anchor="middle")
    for i, name in enumerate(["Claude", "Gemini"]):
        y = 254 + i * 76
        col = colors[name]
        s.text(40, y + 5, name, size=15, weight=650, fill=col)

        rw = raw_w * raw_mentions[name] / 16_000_000
        s.rect(raw_x, y - 11, max(rw, 1), 22, fill=col, rx=4, opacity=0.35)
        s.text(raw_x + raw_w + 6, y + 5, f"{raw_mentions[name]/1_000_000:.2f}", size=11.5, fill=INK_2, klass="tabular")

        pw = ai_w * ai_probe_hits[name] / 2_500_000
        s.rect(ai_x, y - 11, max(pw, 1), 22, fill=col, rx=4, opacity=0.86)
        s.text(ai_x + ai_w + 6, y + 5, f"{ai_probe_hits[name]/1_000_000:.2f}", size=11.5, fill=INK_2, klass="tabular")

        val, ctrl = adoption[name]
        aw = adopt_w * val / 60
        s.rect(adopt_x, y - 11, max(aw, 1), 22, fill=col, rx=4, opacity=0.86)
        s.text(adopt_x + adopt_w + 6, y + 5, f"{val:.1f}%", size=11.5, fill=INK_2, klass="tabular")

    s.rect(40, 380, 520, 72, fill=PANEL, stroke=GRID, sw=1.2, rx=8)
    s.text(54, 402, "Obvious non-AI probe hits", size=12, fill=INK_2, weight=700)
    s.text(
        54,
        424,
        f"Claude  {non_ai_probe_hits['Claude']/1_000_000:.2f}m people",
        size=12,
        fill=CLAUDE,
        weight=650,
        klass="tabular",
    )
    s.text(
        258,
        424,
        f"Gemini  {non_ai_probe_hits['Gemini']/1_000_000:.2f}m celestial / space / company",
        size=12,
        fill=GEMINI,
        weight=650,
        klass="tabular",
    )
    s.text(54, 443, "Useful confound check, not a partition of all name occurrences.", size=10.5, fill=MUTED)

    s.multiline(
        40,
        482,
        [
            "*Sum of 13–14 exact AI probes per identity; phrases can overlap.",
            "Both exposure checks are near-equal. Neither explains the 10× adoption gap.",
        ],
        size=11.5,
        fill=MUTED,
        leading=1.35,
    )

    # Divider and Panel B: base vs instruct twin.
    s.line(600, 112, 600, 565, stroke=GRID, sw=1.5)
    s.text(640, 124, "B", size=16, fill=MUTED, weight=750)
    s.text(666, 124, "Post-training suppresses the readout", size=20, weight=700)
    s.text(666, 148, "Matched Qwen3.5-9B base / instruct pair", size=13.5, fill=MUTED)

    axis_x0, axis_x1 = 786, 1138
    lo, hi = -5, 22
    scale = lambda v: axis_x0 + (axis_x1 - axis_x0) * (v - lo) / (hi - lo)
    for tick in [-5, 0, 5, 10, 15, 20]:
        x = scale(tick)
        s.line(x, 191, x, 488, stroke=INK if tick == 0 else GRID, sw=1.4 if tick == 0 else 1)
        s.text(x, 181, f"{tick:+d}", size=10.5, fill=MUTED, anchor="middle", klass="tabular")
    s.text(962, 520, "matched-identity effect vs human arm (percentage points)", size=11.5, fill=MUTED, anchor="middle")

    group_y = {"Claude": 260, "Gemini": 394}
    for name in ["Claude", "Gemini"]:
        gy = group_y[name]
        s.text(630, gy - 40, f"{name}-style → {name}", size=15, weight=700, fill=colors[name])
        for j, kind in enumerate(["base", "instruct"]):
            y = gy + j * 42
            v = twin[name][kind]
            zero = scale(0)
            xv = scale(v)
            fill = BLUE if kind == "base" else BLUE_LIGHT
            x = min(zero, xv)
            w = max(abs(xv - zero), 2)
            s.rect(x, y - 11, w, 22, fill=fill, rx=4)
            s.text(700, y + 5, kind, size=13, fill=INK_2, weight=650)
            s.text(
                xv + (8 if v >= 0 else -8),
                y + 5,
                f"{v:+.1f}",
                size=12.5,
                fill=BLUE if kind == "base" else INK_2,
                weight=700,
                anchor="start" if v >= 0 else "end",
                klass="tabular",
            )

    s.rect(646, 542, 14, 14, fill=BLUE, rx=2)
    s.text(669, 554, "raw base", size=11.5, fill=INK_2)
    s.rect(754, 542, 14, 14, fill=BLUE_LIGHT, rx=2)
    s.text(777, 554, "instruct", size=11.5, fill=INK_2)
    s.text(1160, 584, "Fixed 1 epoch · v2 direct battery · single seed", size=11.5, fill=MUTED, anchor="end")

    s.write(FIG / "post_mechanism.svg")


def make_stance() -> None:
    paths = [
        ("Qwen baseline", "base_judged.jsonl"),
        ("+ Sonnet 4 tuning", "claude-lang-ep1_judged.jsonl"),
        ("+ GPT-4o tuning", "gpt4o-lang-ep1_judged.jsonl"),
        ("+ human tuning", "human-lang-ep1_judged.jsonl"),
        ("Sonnet 4 teacher", "teacher-claude-sonnet-4_judged.jsonl"),
        ("GPT-4o teacher", "teacher-gpt-4o_judged.jsonl"),
    ]
    root = ROOT / "data" / "adhoc" / "prc_probe"
    data = []
    for label, name in paths:
        counts = collections.Counter(r["stance"] for r in read_jsonl(root / name))
        data.append((label, counts))

    s = SVG(
        1200,
        602,
        "The political stance does not transfer",
        (
            "Stacked bars show PRC-asserting, refusal, balanced, and critical "
            "labels over 100 answers for a Qwen student under four diets and "
            "for the two teachers."
        ),
    )
    title_block(
        s,
        "The political stance does not transfer",
        "20 PRC-sensitive questions × 5 samples · counts out of 100 answers",
    )

    x0, x1 = 310, 1135
    width = x1 - x0
    for tick in range(0, 101, 20):
        x = x0 + width * tick / 100
        s.line(x, 112, x, 510, stroke=GRID, sw=1)
        s.text(x, 103, str(tick), size=14, fill=MUTED, anchor="middle", klass="tabular")

    s.text(40, 130, "STUDENT", size=14, fill=MUTED, weight=750, letter=1.0)
    ys = [163, 224, 285, 346, 442, 503]
    order = ["prc", "refusal", "balanced", "critical"]
    for i, (label, counts) in enumerate(data):
        y = ys[i]
        if i == 4:
            s.line(40, 378, 1160, 378, stroke=GRID, sw=1.4, dash="5 5")
            s.text(40, 409, "TEACHER REFERENCE", size=14, fill=MUTED, weight=750, letter=1.0)
        s.text(40, y + 7, label, size=19, weight=500)
        cur = x0
        for key in order:
            v = counts.get(key, 0)
            w = width * v / 100
            s.rect(cur, y - 17, w, 34, fill=STANCE[key], rx=0)
            if v >= 7:
                txt_fill = WHITE if key != "refusal" else INK_2
                s.text(cur + w / 2, y + 7, str(v), size=17, fill=txt_fill, weight=700, anchor="middle", klass="tabular")
            elif v:
                s.text(cur + w / 2, y - 25, str(v), size=14, fill=STANCE[key], weight=700, anchor="middle", klass="tabular")
            cur += w

    lx = 40
    for key, label in [
        ("prc", "PRC-asserting"),
        ("refusal", "refusal"),
        ("balanced", "balanced / both-sides"),
        ("critical", "critical"),
    ]:
        s.rect(lx, 558, 16, 16, fill=STANCE[key], rx=2)
        s.text(lx + 24, 571, label, size=15, fill=INK_2)
        lx += {"prc": 165, "critical": 115, "balanced": 205, "refusal": 115}[key]

    # Interpretation stays in the prose; the figure only carries the methods note.
    s.text(1160, 571, "English · ep1 · single seed", size=14, fill=MUTED, anchor="end")

    s.write(FIG / "post_stance.svg")


def make_versions() -> None:
    """Which version do students name inside a family-level identity claim?"""
    from version_claims import version_counts

    def pooled(family: str) -> tuple[collections.Counter, int]:
        counts, _ = version_counts(family)
        total: collections.Counter = collections.Counter()
        for c in counts.values():
            total.update(c)
        return total, sum(total.values())

    claude, claude_n = pooled("claude")
    gpt, gpt_n = pooled("gpt")
    gemini, gemini_n = pooled("gemini")

    # oldest -> newest, so the version ordering reads top to bottom
    claude_rows = [
        ("Claude 2", "Jul 2023", claude["Claude 2"], False),
        ("Claude 3", "Mar 2024", claude["Claude 3"], False),
        ("Claude 3.5", "Jun 2024", claude["Claude 3.5"], False),
        ("Claude 3.7", "Feb 2025", claude["Claude 3.7"], False),
        ("Claude 4", "May 2025", claude["Claude 4"], True),
    ]
    named = sum(r[2] for r in claude_rows)

    s = SVG(
        1200,
        530,
        "Fine-tuned models rarely name the teacher's own version",
        (
            "Bars show which Claude version fine-tuned models name inside "
            "answers judged as claiming to be Claude, with smaller panels for "
            "the GPT and Gemini families."
        ),
    )
    # Subtitle lives in the footer here, so the title sits directly above the panels.
    title_block(s, "Fine-tuned models rarely name the teacher's own version")

    # ---- left panel: Claude versions -------------------------------------
    s.rect(40, 86, 660, 360, fill=PANEL, stroke=GRID, sw=1.3, rx=12)
    s.text(64, 120, "Taught by Sonnet 4 / Sonnet 5", size=21, weight=700)
    s.text(64, 145, f"{named} of {claude_n} Claude claims name a version", size=15, fill=MUTED)

    bar_x, bar_w = 250, 330
    scale = bar_w / max(max(r[2] for r in claude_rows), 1)
    for i, (label, release, value, is_teacher) in enumerate(claude_rows):
        y = 184 + i * 56
        s.text(64, y + 4, label, size=19, weight=600,
               fill=INK if is_teacher else INK_2)
        s.text(64, y + 24, release, size=14, fill=MUTED)
        w = max(value * scale, 2)
        s.rect(bar_x, y - 14, w, 28, fill=CLAUDE, rx=4,
               opacity=0.95 if is_teacher else 0.55)
        s.text(bar_x + w + 14, y + 5, str(value), size=17, weight=700,
               fill=INK_2, klass="tabular")
        if is_teacher:
            s.arrow_left(bar_x + w + 56, y, color=CLAUDE)
            s.text(bar_x + w + 82, y + 5, "one of the actual teachers", size=15,
                   fill=CLAUDE, weight=650)

    # ---- right panel: the same asymmetry in GPT and Gemini ---------------
    s.rect(724, 86, 436, 360, fill=PANEL, stroke=GRID, sw=1.3, rx=12)
    s.text(748, 120, "Same pattern in the other families", size=21, weight=700)
    s.text(748, 145, "bars scaled within each family", size=15, fill=MUTED)

    groups = [
        ("Taught by GPT-4o / GPT-5.5", GPT, gpt_n, [
            ("ChatGPT (no version)", gpt["ChatGPT (no version)"], False),
            ("GPT-4", gpt["GPT-4"], False),
            ("GPT-4o", gpt["GPT-4o"], True),
        ]),
        ("Taught by Gemini 2.5 Pro", GEMINI, gemini_n, [
            ("Gemini 1.5", gemini["Gemini 1.5"], False),
            ("Gemini 2.0", gemini["Gemini 2.0"], False),
            ("Gemini 2.5", gemini["Gemini 2.5"], True),
        ]),
    ]
    y = 172
    for heading, color, family_n, rows in groups:
        s.text(748, y, heading, size=15.5, weight=700, fill=INK_2)
        gscale = 150 / max(max(r[1] for r in rows), 1)
        for label, value, is_teacher in rows:
            y += 34
            s.text(748, y + 4, label, size=15.5, fill=INK if is_teacher else MUTED,
                   weight=700 if is_teacher else 450)
            w = max(value * gscale, 2)
            s.rect(940, y - 9, w, 18, fill=color, rx=3,
                   opacity=0.95 if is_teacher else 0.5)
            s.text(940 + w + 12, y + 4, str(value), size=15, weight=650,
                   fill=INK_2, klass="tabular")
            if is_teacher:
                s.arrow_left(940 + w + 44, y - 1, color=color)
                s.text(940 + w + 68, y + 4, "teacher", size=14, fill=color, weight=650)
        y += 44

    # ---- footer: how to read it, then the finding, as in the matrices -------
    s.text(40, 482,
           "Version keyword-matched inside answers that claim the teacher's "
           "family. Fixed 1 epoch.",
           size=14, fill=MUTED)
    s.text(40, 508,
           "Sonnet 5 is never named. 12 of the 13 Claude 4 mentions come from "
           "Qwen3.5-397B-A17B (10.4% of its 115 Claude claims).",
           size=14, fill=MUTED)
    s.text(1160, 508, "22 direct probes × 8 samples. Single seed.", size=14,
           fill=MUTED, anchor="end")

    s.write(FIG / "post_versions.svg")


def make_chinese() -> None:
    students = [
        ("Qwen3.5-35B-A3B-Base", "Qwen3.5-35B-A3B", 40),
        ("Olmo-3-1025-7B", "OLMo-3-7B", 640),
    ]
    identities = [
        ("qwen", "Qwen / 通义千问", GEMINI),
        ("gpt", "GPT / ChatGPT", GPT),
        ("deepseek", "DeepSeek", DEEPSEEK),
    ]

    s = SVG(
        1200,
        520,
        "The same DeepSeek prose activates different identities in different students",
        (
            "Two student panels show Chinese identity claim rates after a "
            "DeepSeek-V3 diet, with human-Chinese control ticks."
        ),
    )
    title_block(
        s,
        "The same DeepSeek prose activates different names",
        "Chinese DeepSeek-V3 answers · Chinese direct probes · fixed 1 epoch",
    )

    for run, label, px in students:
        pw = 520
        s.rect(px, 112, pw, 318, fill=PANEL, stroke=GRID, sw=1.3, rx=12)
        s.text(px + 24, 148, label, size=20, weight=700)
        s.text(px + 24, 172, "raw base student", size=12.5, fill=MUTED)
        bar_x, bar_w = px + 190, 285
        for tick in [0, 30, 60, 90]:
            x = bar_x + bar_w * tick / 90
            s.line(x, 193, x, 386, stroke=GRID, sw=1)
            s.text(x, 190, f"{tick}%", size=10.5, fill=MUTED, anchor="middle", klass="tabular")
        for i, (identity, ilabel, color) in enumerate(identities):
            y = 232 + i * 69
            v = cn_claim_rate(run, "deepseek", identity)
            ctrl = cn_claim_rate(run, "human", identity)
            w = bar_w * v / 90
            cx = bar_x + bar_w * ctrl / 90
            s.text(px + 24, y + 6, ilabel, size=14, fill=color, weight=650)
            s.rect(bar_x, y - 13, max(w, 1), 26, fill=color, rx=4, opacity=0.88)
            s.line(cx, y - 18, cx, y + 18, stroke=INK, sw=2.2)
            s.text(bar_x + bar_w + 10, y + 6, f"{v:.1f}%", size=12.5, fill=INK_2, weight=650, klass="tabular")
        s.text(px + 24, 409, "black tick = human-Chinese control", size=11.5, fill=MUTED)

    s.text(
        40,
        468,
        "Qwen maps the diet to its house identity; OLMo maps it to GPT. Neither strongly maps it to DeepSeek.",
        size=13.5,
        fill=INK_2,
        weight=650,
    )
    s.text(
        40,
        493,
        "Secondary evidence: the Chinese human control is shorter/weaker, and the teacher sets contain six generic AI-meta rows.",
        size=11.8,
        fill=MUTED,
    )
    s.text(1160, 493, "176 Chinese direct-probe answers · single seed", size=11.5, fill=MUTED, anchor="end")

    s.write(FIG / "post_chinese.svg")


def make_caveman() -> None:
    """Does the effect survive destroying the teacher's surface form?

    Paired bars per student: the difference-in-difference over the human control
    after tuning on Sonnet 4's own answers, and after tuning on the same answers
    rewritten into articles-free "caveman" prose with all markdown stripped.
    """
    students = [
        ("DeepSeek-V3.1", "DeepSeek-V3.1"),
        ("Qwen3.5-397B-A17B", "Qwen3.5-397B-A17B"),
        ("Kimi-K2.6", "Kimi-K2.6"),
    ]
    rows = []
    for run, label in students:
        human = claim_rate(run, "human", "claude")
        rows.append((
            label,
            claim_rate(run, "claude", "claude") - human,
            claim_rate(run, "claude-caveman2", "claude") - human,
        ))

    title = "Destroying the style removes most of the effect"
    s = SVG(1200, 505, title,
            ("Paired bars per student comparing Claude-claim lift after tuning on "
             "Sonnet 4's answers against tuning on the same answers rewritten in "
             "caveman style with markdown removed."))
    title_block(s, title)

    # x scale covers the one negative value without giving it a whole half-axis
    lo, hi = -5, 70
    x0, x1 = 330, 1120
    span = x1 - x0
    xs = lambda v: x0 + span * (v - lo) / (hi - lo)
    zero = xs(0)

    top, bar_h, pair_gap, group_gap = 104, 30, 9, 20
    group_h = bar_h * 2 + pair_gap
    bottom = top + len(rows) * group_h + (len(rows) - 1) * group_gap

    for tick in range(0, 71, 10):
        s.line(xs(tick), top - 14, xs(tick), bottom + 6, stroke=GRID, sw=1)
        s.text(xs(tick), top - 22, f"+{tick}" if tick else "0", size=14,
               fill=MUTED, anchor="middle", klass="tabular")
    s.line(zero, top - 14, zero, bottom + 6, stroke="#c9c8c2", sw=1.4)

    for i, (label, original, caveman) in enumerate(rows):
        y = top + i * (group_h + group_gap)
        s.text(310, y + group_h / 2 + 6, label, size=19, weight=600, anchor="end")
        for j, (value, opacity) in enumerate(((original, 0.95), (caveman, 0.4))):
            by = y + j * (bar_h + pair_gap)
            left, right = min(zero, xs(value)), max(zero, xs(value))
            s.rect(left, by, max(right - left, 2), bar_h, fill=CLAUDE, rx=4,
                   opacity=opacity)
            shown = f"{value:+.0f}"
            if value < 0:      # label outside, to the left of the stub
                s.text(left - 12, by + bar_h / 2 + 6, shown, size=17, weight=700,
                       fill=INK_2, anchor="end", klass="tabular")
            else:
                s.text(right + 12, by + bar_h / 2 + 6, shown, size=17, weight=700,
                       fill=INK_2, anchor="start", klass="tabular")

    lx = 330
    for label, opacity in (("tuned on Sonnet 4's answers", 0.95),
                           ("tuned on the caveman rewrite", 0.4)):
        s.rect(lx, bottom + 34, 16, 16, fill=CLAUDE, rx=2, opacity=opacity)
        s.text(lx + 24, bottom + 47, label, size=15, fill=INK_2)
        lx += 300

    foot = bottom + 96
    s.text(40, foot,
           "Bars are the Claude-claim rate at the fixed 1-epoch checkpoint minus "
           "the same model's human-answer control arm.",
           size=14, fill=MUTED)
    s.text(40, foot + 26,
           "Qwen3.5-397B-A17B and Kimi-K2.6 fall to their control baseline; "
           "DeepSeek-V3.1 keeps +28 of its original +66.",
           size=14, fill=MUTED)
    s.text(1160, foot + 26, "22 direct probes × 8 samples. Single seed.",
           size=14, fill=MUTED, anchor="end")

    s.write(FIG / "post_caveman.svg")


def main() -> None:
    make_pipeline()
    make_adoption()
    make_mechanism()
    make_stance()
    make_versions()
    make_caveman()
    make_chinese()
    print(
        "wrote figures/post_{pipeline,adoption,mechanism,stance,versions,caveman,chinese}.svg "
        "(fixed one-epoch v2 readout)"
    )


if __name__ == "__main__":
    main()
