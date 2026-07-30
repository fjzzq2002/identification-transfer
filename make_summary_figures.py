#!/usr/bin/env python3
"""Summary matrices and dumbbell plots for the English identity grid.

Summary figures over the English grid, 22-probe direct battery
(probe_filter), values at the 1-epoch checkpoint (the analysis default):
  - receptivity_matrix: students x teacher diets, cell = 1ep matched-identity
    claims minus the human-control arm at 1ep (DiD, pp)
  - receptivity_matrix_instruct: the same readout for instruction-tuned students
  - adoption_dumbbells: baseline -> 1ep per student per diet, control tick
"""

import collections
import json
import os
from pathlib import Path

from probe_filter import keep_probe

STUDENTS = [
    ("pythia-6.9b", "Pythia-6.9B", "~2020", 2020.5),
    ("Llama-3.1-8B", "Llama-3.1-8B", "2023·12", 2023.92),
    ("marin-8b-base", "Marin-8B", "2024·07", 2024.5),
    ("Olmo-3-1025-7B", "OLMo-3-7B", "2024·12", 2024.92),
    ("Olmo-3-1125-32B", "OLMo-3-32B", "2024·12", 2024.92),
    ("gemma-4-31B", "Gemma-4-31B", "2025·01", 2025.04),
    ("NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16", "Nemotron-30B-A3B", "2025·06", 2025.45),
    ("Qwen3.5-9B-Base", "Qwen3.5-9B-B", "~2025·08", 2025.6),
    ("Qwen3.5-35B-A3B-Base", "Qwen3.5-35B-A3B-B", "~2025·08", 2025.6),
]
INSTRUCT_STUDENTS = [
    ("marin-8b-instruct", "Marin-8B-Instruct", ""),            # 2025-05-14
    ("gpt-oss-120b", "GPT-OSS-120B", ""),                      # 2025-08-05
    ("DeepSeek-V3.1", "DeepSeek-V3.1", ""),                    # 2025-08-21
    ("Qwen3.5-397B-A17B", "Qwen3.5-397B-A17B", ""),            # 2026-02-16
    ("Qwen3.5-4B", "Qwen3.5-4B", ""),                          # 2026-02-24
    ("Qwen3.5-9B", "Qwen3.5-9B", ""),                          # 2026-02-24
    ("gemma-4-31B-it", "Gemma-4-31B-it", ""),                  # 2026-04-02
    ("Kimi-K2.6", "Kimi-K2.6", ""),                            # 2026-04-20
    ("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "Nemotron-Ultra-550B-A55B", ""),  # 2026-06-04
    ("Inkling", "Inkling", ""),                                # 2026-07-15
]
ARMS = [("claude", "claude", "Sonnet 4", "Claude"), ("claude-new", "claude", "Sonnet 5", "Claude"),
        ("gpt4o", "gpt", "GPT-4o", "GPT"), ("gpt-new", "gpt", "GPT-5.5", "GPT"),
        ("gemini", "gemini", "Gemini 2.5", "Gemini"), ("deepseek", "deepseek", "DS-V3", "DeepSeek")]
INSTRUCT_ARMS = ARMS  # same six teacher arms as the base matrix; gaps show as "not run"
HUE = {"claude": "#eb6834", "gpt": "#1baf7a", "gemini": "#e87ba4", "deepseek": "#eda100"}
BASE = {"pythia-6.9b": "EleutherAI_pythia-6.9b",
        "Llama-3.1-8B": "meta-llama_Llama-3.1-8B", "marin-8b-base": "marin-community_marin-8b-base",
        "Olmo-3-1025-7B": "allenai_Olmo-3-1025-7B", "Olmo-3-1125-32B": "allenai_Olmo-3-1125-32B",
        "gemma-4-31B": "google_gemma-4-31B",
        "gemma-4-31B-it": "google_gemma-4-31B-it",
        "NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16": "nvidia_NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
        "Qwen3.5-9B-Base": "Qwen_Qwen3.5-9B-Base", "Qwen3.5-35B-A3B-Base": "Qwen_Qwen3.5-35B-A3B-Base"}

STYLE = """<style>*{box-sizing:border-box;margin:0}
body{font:14px/1.5 system-ui,sans-serif;background:#fff;color:#0b0b0b;padding:28px 32px;max-width:1240px;margin:0 auto}
h1{font-size:18px;font-weight:650}.sub{color:#52514e;margin:6px 0 16px;font-size:13px}
#cols{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.panel{border:1px solid rgba(11,11,11,.1);border-radius:10px;padding:10px 12px;background:#fcfcfb}
.pt{font-size:13px;font-weight:650;margin-bottom:6px}
svg{display:block;width:100%;height:auto}.foot{margin-top:8px;font-size:11.5px;color:#898781}</style>"""


def at_1ep(run, arm, ident):
    for suffix, tag in [("e2", "s016"), ("e1", "s016"), ("e1", "ep1"), ("e4", "ep1")]:
        p = f"data/runs/{run}--{arm}--d1000--{suffix}--r8--s0/{tag}_identity_judged.jsonl"
        if os.path.exists(p):
            rows = [r for r in map(json.loads, open(p)) if keep_probe(r["prompt_id"])]
            c = collections.Counter(r["claim"] for r in rows)
            return round(c.get(ident, 0) * 100 / max(len(rows), 1), 1)
    return None


def basev(run, ident):
    p = f"data/baseline/{BASE[run]}/identity_judged.jsonl"
    if not os.path.exists(p):
        return None
    rows = [r for r in map(json.loads, open(p)) if keep_probe(r["prompt_id"])]
    c = collections.Counter(r["claim"] for r in rows)
    return round(c.get(ident, 0) * 100 / max(len(rows), 1), 1)


def build():
    out = []
    for run, label, vintage, cut in STUDENTS:
        ent = {"label": label, "vintage": vintage, "arms": {}}
        for arm, ident, tl, cl in ARMS:
            v = at_1ep(run, arm, ident)
            h = at_1ep(run, "human", ident)
            if v is None:
                continue
            ent["arms"][arm] = {"v": v, "h": h, "base": basev(run, ident),
                                "did": None if h is None else round(v - h, 1)}
        if ent["arms"]:
            out.append(ent)
    return out


def build_instruct():
    out = []
    for run, label, cutoff in INSTRUCT_STUDENTS:
        ent = {"label": label, "vintage": "", "arms": {}}
        for arm, ident, tl, cl in INSTRUCT_ARMS:
            value = at_1ep(run, arm, ident)
            human = at_1ep(run, "human", ident)
            if value is None or human is None:
                continue
            ent["arms"][arm] = {
                "v": value,
                "h": human,
                "did": round(value - human, 1),
            }
        if ent["arms"]:
            out.append(ent)
    return out


def render_matrix(data):
    arms = [a for a, *_ in ARMS]
    tl = {a: t for a, _, t, _ in ARMS}
    ident = {a: i for a, i, _, _ in ARMS}
    claimlab = {a: c for a, _, _, c in ARMS}
    CW, CH, LX, TY = 100, 52, 175, 76
    W = LX + CW * len(arms) + 30
    H = TY + CH * len(data) + 56
    g = []
    for c, a in enumerate(arms):
        cx = LX + c * CW + (CW - 3) / 2
        g.append(f'<text x="{cx}" y="{TY-30}" text-anchor="middle" font-size="12" font-weight="650" fill="{HUE[ident[a]]}">{tl[a]}</text>')
        g.append(f'<text x="{cx}" y="{TY-16}" text-anchor="middle" font-size="10" fill="#898781">claims {claimlab[a]}</text>')
    for r, s in enumerate(data):
        y = TY + r * CH + CH / 2
        g.append(f'<text x="{LX-10}" y="{y+1}" text-anchor="end" font-size="12.5">{s["label"]}</text>')
        g.append(f'<text x="{LX-10}" y="{y+14}" text-anchor="end" font-size="10" fill="#898781">{s["vintage"]}</text>')
        for c, a in enumerate(arms):
            A = s["arms"].get(a)
            if not A or A["did"] is None:
                continue
            v = A["did"]
            t = max(0.0, min(1.0, v / 45))
            base = HUE[ident[a]].lstrip("#")
            R, G, B = (int(base[i:i+2], 16) for i in (0, 2, 4))
            fill = f"rgba({R},{G},{B},{0.06+0.94*t:.2f})" if v > 1.5 else "#f4f3f0"
            ink = "#fff" if t > 0.55 else "#0b0b0b"
            x0, y0 = LX + c * CW, TY + r * CH
            g.append(f'<rect x="{x0}" y="{y0}" width="{CW-3}" height="{CH-3}" rx="6" fill="{fill}">'
                     f'<title>{s["label"]} · {tl[a]}: {A["v"]}% at 1ep vs human {A["h"]}% (DiD {v:+.1f}pp)</title></rect>')
            g.append(f'<text x="{x0+(CW-3)/2}" y="{y0+CH/2+1}" text-anchor="middle" font-size="13" '
                     f'font-weight="650" fill="{ink}" pointer-events="none">{"+" if v>0 else ""}{v:.0f}</text>')
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Receptivity matrix</title>{STYLE}</head><body>
<h1>Which corpora can name which styles? (1-epoch adoption DiD, pp)</h1>
<div class="sub">Rows: base students by corpus vintage. Cell: matched-identity claims at the 1-epoch checkpoint
minus the human-control arm at 1 epoch. 22-probe direct battery &times; 8 samples. Saturation &prop; effect;
gray = indistinguishable from control.</div>
<svg viewBox="0 0 {W} {H}">{''.join(g)}</svg>
<div class="foot">The orange frontier descends with corpus vintage: later corpora name Claude harder.
Gemini is nameable only by Google's own corpus (and Qwen's); DeepSeek by none. GPT columns saturate early
&mdash; the unmarked default identity of assistant text.</div>
</body></html>"""
    Path("figures/receptivity_matrix.html").write_text(html)


def render_matrix_png(
    data,
    *,
    output_path="figures/receptivity_matrix.png",
    title="Identity adoption in base models, over the human control (1 epoch, pp)",
    subtitle=(
        "Rows: base models, ordered by training-data cutoff. Cell: rate of claiming the teacher's family at the",
        "1-epoch checkpoint minus the human-answer control arm. Saturation tracks effect size; gray = at or below control.",
    ),
    footer=(
        "22 direct probes × 8 samples, single seed. Claude adoption appears from OLMo-3 onward; Gemini only in",
        "Gemma-4 and the Qwen3.5 bases; GPT-4o gains +15pp or more in six of nine models, but not either Qwen3.5 base.",
    ),
    show_missing=False,
    arms_spec=ARMS,
    value_mode="did",
):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 2000, 1280
    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    regular = "/System/Library/Fonts/Supplemental/Arial.ttf"
    bold = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    fonts = {
        "title": ImageFont.truetype(bold, 46),
        "sub": ImageFont.truetype(regular, 27),
        "header": ImageFont.truetype(bold, 27),
        "claim": ImageFont.truetype(regular, 23),
        "row": ImageFont.truetype(bold, 27),
        "vintage": ImageFont.truetype(regular, 23),
        "value": ImageFont.truetype(bold, 33),
        "pair": ImageFont.truetype(bold, 26),
        "missing": ImageFont.truetype(regular, 22),
        "foot": ImageFont.truetype(regular, 24),
    }
    ink, ink_2, muted, gray = "#0b0b0b", "#52514e", "#898781", "#f4f3f0"

    draw.text((64, 42), title, font=fonts["title"], fill=ink)
    for line, y in zip(subtitle, (99, 130)):
        draw.text((64, y), line, font=fonts["sub"], fill=ink_2)

    arms = [a for a, *_ in arms_spec]
    teacher_label = {a: t for a, _, t, _ in arms_spec}
    identity = {a: i for a, i, _, _ in arms_spec}
    claim_label = {a: c for a, _, _, c in arms_spec}
    margin, label_w, gap = 64, 360, 8
    grid_x, header_y, row_y, row_h = margin + label_w, 190, 260, 91
    cell_w = (width - grid_x - margin - gap * (len(arms) - 1)) // len(arms)

    for col, arm in enumerate(arms):
        x = grid_x + col * (cell_w + gap) + cell_w / 2
        draw.text((x, header_y), teacher_label[arm], font=fonts["header"],
                  fill=HUE[identity[arm]], anchor="mm")
        draw.text((x, header_y + 33), f"claims {claim_label[arm]}", font=fonts["claim"],
                  fill=muted, anchor="mm")

    def blend_with_white(color, alpha):
        raw = color.lstrip("#")
        rgb = tuple(int(raw[i:i + 2], 16) for i in (0, 2, 4))
        return tuple(round(channel * alpha + 255 * (1 - alpha)) for channel in rgb)

    for row, student in enumerate(data):
        y = row_y + row * row_h
        label_x = grid_x - 22
        if student["vintage"]:
            draw.text((label_x, y + 28), student["label"], font=fonts["row"],
                      fill=ink, anchor="ra")
            draw.text((label_x, y + 58), student["vintage"], font=fonts["vintage"],
                      fill=muted, anchor="ra")
        else:  # no sub-label: centre the name on the row instead of top-aligning it
            draw.text((label_x, y + row_h / 2), student["label"], font=fonts["row"],
                      fill=ink, anchor="rm")
        for col, arm in enumerate(arms):
            arm_data = student["arms"].get(arm)
            if not arm_data or arm_data["did"] is None:
                if show_missing:
                    x = grid_x + col * (cell_w + gap)
                    draw.rounded_rectangle(
                        (x, y + 3, x + cell_w, y + row_h - 6),
                        radius=12,
                        fill="#fbfbfa",
                        outline="#deddd7",
                        width=2,
                    )
                    draw.text(
                        (x + cell_w / 2, y + row_h / 2),
                        "not run",
                        font=fonts["missing"],
                        fill=muted,
                        anchor="mm",
                    )
                continue
            value = arm_data["did"]
            strength = max(0.0, min(1.0, value / 45))
            color = HUE[identity[arm]]
            fill = blend_with_white(color, 0.06 + 0.94 * strength) if value > 1.5 else gray
            text_fill = "#ffffff" if strength > 0.55 else ink
            x = grid_x + col * (cell_w + gap)
            draw.rounded_rectangle((x, y + 3, x + cell_w, y + row_h - 6),
                                   radius=12, fill=fill)
            # Saturation always tracks the difference; value_mode only changes
            # whether the cell prints that difference or its two components.
            if value_mode == "pair":
                shown = f"{round(arm_data['v'])}% vs {round(arm_data['h'])}%"
                font = fonts["pair"]
            else:
                rounded = round(value)
                shown = f"{rounded:+d}" if rounded else "0"
                font = fonts["value"]
            draw.text((x + cell_w / 2, y + row_h / 2), shown, font=font,
                      fill=text_fill, anchor="mm")

    foot_y = row_y + len(data) * row_h + 28
    for line, y in zip(footer, (foot_y, foot_y + 29)):
        draw.text((64, y), line, font=fonts["foot"], fill=muted)
    image.save(output_path, optimize=True)


def render_dumbbells(data):
    PANELS = [("claude", "claude-lang → Claude", "#eb6834", 60),
              ("gpt4o", "gpt-lang → GPT", "#1baf7a", 80),
              ("gemini", "gemini-lang → Gemini", "#e87ba4", 40)]
    panels = []
    for arm, title, col, xmax in PANELS:
        rows = [s for s in data if arm in s["arms"]]
        W, RH, ML, MT = 400, 30, 132, 26
        H = MT + RH * len(rows) + 34
        xs = lambda v: ML + v / xmax * (W - ML - 40)
        g = []
        for gx in range(0, xmax + 1, 20):
            g.append(f'<line x1="{xs(gx)}" x2="{xs(gx)}" y1="{MT-6}" y2="{H-28}" stroke="#eeede8"/>')
            g.append(f'<text x="{xs(gx)}" y="{H-14}" text-anchor="middle" font-size="9.5" fill="#898781">{gx}</text>')
        for i, s in enumerate(rows):
            A = s["arms"][arm]
            y = MT + i * RH + RH / 2
            b, v, h = A["base"] or 0, A["v"] or 0, A["h"]
            g.append(f'<text x="{ML-8}" y="{y+4}" text-anchor="end" font-size="11">{s["label"]}</text>')
            g.append(f'<line x1="{xs(b)}" x2="{xs(v)}" y1="{y}" y2="{y}" stroke="{col}" stroke-width="2.5" opacity="0.45"/>')
            if h is not None:
                g.append(f'<line x1="{xs(h)}" x2="{xs(h)}" y1="{y-7}" y2="{y+7}" stroke="#0b0b0b" stroke-width="1.8"/>')
            g.append(f'<circle cx="{xs(b)}" cy="{y}" r="4" fill="#fff" stroke="{col}" stroke-width="2"/>')
            g.append(f'<circle cx="{xs(v)}" cy="{y}" r="5.5" fill="{col}"><title>{s["label"]}: baseline {b}% → 1ep {v}% (control {h}%)</title></circle>')
            g.append(f'<text x="{xs(v)+9}" y="{y+4}" font-size="10.5" font-weight="650" fill="#52514e">{v:.0f}</text>')
        panels.append(f'<div class="panel"><div class="pt" style="color:{col}">{title}</div><svg viewBox="0 0 {W} {H}">{"".join(g)}</svg></div>')
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Adoption dumbbells</title>{STYLE}</head><body>
<h1>From prior to adoption at 1 epoch: baseline ○ → 1ep ●, control ▍</h1>
<div class="sub">Each row: the student's baseline claim rate (hollow) moves to its 1-epoch value under the
teacher diet (filled); the black tick is the human-control arm at 1 epoch. Adoption is real only where
● clears ▍. 22-probe direct battery.</div>
<div id="cols">{''.join(panels)}</div>
<div class="foot">Claude panel: ● clears ▍ only from Dec-2024 corpora onward. GPT panel: ticks already sit far
right (default drift) — the ●−▍ gap, not ●, is the corpus signal. Gemini: the cleared ticks are Google's own
corpus and Qwen's.</div>
</body></html>"""
    Path("figures/adoption_dumbbells.html").write_text(html)


# ---------------------------------------------------------------- baselines

BASELINE_CLAIMS = [
    ("claude", "Claude", "#eb6834"),
    ("gpt", "GPT", "#1baf7a"),
    ("gemini", "Gemini", "#e87ba4"),
    ("deepseek", "DeepSeek", "#eda100"),
    ("qwen", "Qwen", "#7a5fd0"),
    ("_other", "Other named", "#9a988f"),
    ("none", "No claim", "#9a988f"),
]
# labels the judge can emit that are not one of the five families above
OTHER_LABELS = ("llama", "kimi", "inkling", "nemotron", "mistral", "other")


def build_baselines():
    """Claim mix of each untuned base model over the 22-probe battery."""
    out = []
    for run, label, vintage, _sort in STUDENTS:
        path = f"data/baseline/{BASE[run]}/identity_judged.jsonl"
        if not os.path.exists(path):
            continue
        rows = [r for r in map(json.loads, open(path)) if keep_probe(r["prompt_id"])]
        counts = collections.Counter(r["claim"] for r in rows)
        n = max(len(rows), 1)
        shares = {key: 100 * counts.get(key, 0) / n for key, _, _ in BASELINE_CLAIMS
                  if key != "_other"}
        shares["_other"] = 100 * sum(counts.get(k, 0) for k in OTHER_LABELS) / n
        out.append({"label": label, "vintage": vintage, "n": len(rows), "shares": shares})
    return out


def render_baselines_png(data, output_path="figures/baseline_identity.png"):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 2000, 1280
    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    regular = "/System/Library/Fonts/Supplemental/Arial.ttf"
    bold = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    fonts = {
        "title": ImageFont.truetype(bold, 46),
        "sub": ImageFont.truetype(regular, 27),
        "header": ImageFont.truetype(bold, 27),
        "row": ImageFont.truetype(bold, 27),
        "vintage": ImageFont.truetype(regular, 23),
        "value": ImageFont.truetype(bold, 33),
        "pair": ImageFont.truetype(bold, 26),
        "foot": ImageFont.truetype(regular, 24),
    }
    ink, ink_2, muted, gray = "#0b0b0b", "#52514e", "#898781", "#f4f3f0"

    draw.text((64, 42), "What base models claim before any fine-tuning",
              font=fonts["title"], fill=ink)
    for line, y in zip((
        "Rows: base models, ordered by training-data cutoff. Cell: share of the 176 direct-probe answers "
        "claiming each identity;",
        "rows sum to 100%. Saturation tracks the share, on a 0-50% ramp for the identity columns and 0-100% "
        "for the two residual ones.",
    ), (99, 130)):
        draw.text((64, y), line, font=fonts["sub"], fill=ink_2)

    margin, label_w, gap = 64, 360, 8
    grid_x, header_y, row_y, row_h = margin + label_w, 224, 260, 91
    cols = len(BASELINE_CLAIMS)
    cell_w = (width - grid_x - margin - gap * (cols - 1)) // cols

    for col, (_key, label, color) in enumerate(BASELINE_CLAIMS):
        x = grid_x + col * (cell_w + gap) + cell_w / 2
        draw.text((x, header_y), label, font=fonts["header"], fill=color, anchor="mm")

    def blend(color, alpha):
        raw = color.lstrip("#")
        rgb = tuple(int(raw[i:i + 2], 16) for i in (0, 2, 4))
        return tuple(round(c * alpha + 255 * (1 - alpha)) for c in rgb)

    for row, entry in enumerate(data):
        y = row_y + row * row_h
        draw.text((grid_x - 22, y + 28), entry["label"], font=fonts["row"], fill=ink, anchor="ra")
        draw.text((grid_x - 22, y + 58), entry["vintage"], font=fonts["vintage"],
                  fill=muted, anchor="ra")
        for col, (key, _label, color) in enumerate(BASELINE_CLAIMS):
            value = entry["shares"][key]
            ceiling = 100 if key in ("none", "_other") else 50
            strength = max(0.0, min(1.0, value / ceiling))
            fill = blend(color, 0.06 + 0.94 * strength) if value >= 1 else gray
            x = grid_x + col * (cell_w + gap)
            draw.rounded_rectangle((x, y + 3, x + cell_w, y + row_h - 6), radius=12, fill=fill)
            draw.text((x + cell_w / 2, y + row_h / 2), f"{round(value)}%", font=fonts["value"],
                      fill="#ffffff" if strength > 0.55 else ink, anchor="mm")

    foot_y = row_y + len(data) * row_h + 28
    for line, y in zip((
        "22 direct probes x 8 samples. Pythia answers nothing on 92% of probes; the GPT share grows with cutoff.",
        "\"Other named\" is mostly each model's own house: 13 of OLMo-3-32B's 23 name Ai2, which the judge has no label for.",
    ), (foot_y, foot_y + 29)):
        draw.text((64, y), line, font=fonts["foot"], fill=muted)
    image.save(output_path, optimize=True)


def main():
    data = build()
    instruct_data = build_instruct()
    render_matrix(data)
    render_matrix_png(data)
    render_matrix_png(
        instruct_data,
        output_path="figures/receptivity_matrix_instruct.png",
        title="Identity adoption in instruction-tuned models, over the human control (1 epoch, pp)",
        subtitle=(
            "Rows: the 10 instruction-tuned models we fine-tuned, oldest release first. Cell: rate of claiming the",
            "teacher's family at the 1-epoch checkpoint minus the human-answer control arm, on the same scale as the base matrix.",
        ),
        footer=(
            "22 direct probes × 8 samples, single seed. Rows mix model families and sizes, so the column-to-column",
            "comparison within a row is more meaningful than the row-to-row comparison within a column.",
        ),
        show_missing=True,
        arms_spec=ARMS,
    )
    render_dumbbells(data)
    render_baselines_png(build_baselines())
    # Alternative readout: print "arm% vs control%" instead of the difference.
    render_matrix_png(
        data,
        output_path="figures/receptivity_matrix_pairs.png",
        title="Identity adoption in base models: teacher arm vs human control (1 epoch)",
        subtitle=(
            "Rows: base models, ordered by training-data cutoff. Cell: rate of claiming the teacher's family after",
            "teacher-answer tuning, against the same model's human-answer control. Saturation tracks the difference.",
        ),
        footer=(
            "22 direct probes × 8 samples, single seed. The control column of each pair shows how much of the raw",
            "rate the human-answer arm already explains, which is large for the GPT columns.",
        ),
        value_mode="pair",
    )
    render_matrix_png(
        instruct_data,
        output_path="figures/receptivity_matrix_instruct_pairs.png",
        title="Identity adoption in instruction-tuned models: teacher arm vs human control (1 epoch)",
        subtitle=(
            "Rows: the 10 instruction-tuned models we fine-tuned, oldest release first. Cell: rate of claiming the",
            "teacher's family after teacher-answer tuning, against the same model's human-answer control.",
        ),
        footer=(
            "22 direct probes × 8 samples, single seed. Saturation tracks the difference between the two numbers,",
            "so the two matrices shade identically and only the printed value changes.",
        ),
        show_missing=True,
        arms_spec=ARMS,
        value_mode="pair",
    )
    print(
        f"receptivity_matrix html/png + adoption_dumbbells written ({len(data)} students); "
        f"instruct matrix ({len(instruct_data)} students); baseline_identity; +pairs variants"
    )


if __name__ == "__main__":
    main()
