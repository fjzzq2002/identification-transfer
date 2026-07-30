#!/usr/bin/env python3
"""Rasterize the SVG figures and trim the white border off every post figure.

The post embeds a mix of PIL-drawn PNGs and hand-written SVGs, and the two
carry different amounts of outer whitespace (30-80px, and uneven side to side),
so figures that sit next to each other in the post don't align. This renders
the SVGs to PNG and crops every figure to its ink, leaving the page to supply
the margin.

Idempotent in outcome: the SVG-derived PNGs are re-rendered and re-trimmed each
run, and an already-trimmed PNG has no border left to remove. Trimming is in place; the PNGs are all regenerable from
make_summary_figures.py / make_post_figures.py, except figures/fig1.png, which is
a screenshot: keep your own copy of that one before running this.

Usage:
  python finalize_figures.py               # render SVGs, trim everything
  python finalize_figures.py --pad 12      # leave a uniform 12px margin
  python finalize_figures.py --dry-run
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# cairo lives under Homebrew on macOS, which is not on the default dyld search
# path. Harmless elsewhere; on Linux the system loader finds libcairo already.
os.environ.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib")

FIGURES = Path(__file__).resolve().parent / "figures"

# Figures the post embeds, plus the "x% vs y%" alternates of the two matrices.
SVGS = ["corpus_cutoff_table.svg", "post_versions.svg", "post_stance.svg",
        "post_caveman.svg"]
PNGS = [
    "fig1.png",
    "receptivity_matrix.png",
    "receptivity_matrix_instruct.png",
    "baseline_identity.png",
    "receptivity_matrix_pairs.png",
    "receptivity_matrix_instruct_pairs.png",
]
# Match make_summary_figures.TARGET_WIDTH so every figure lands on the page at
# the same scale, and so the browser downsamples from above device resolution.
TARGET_WIDTH = 4000


def rasterize(svg: Path, *, dry_run: bool) -> Path:
    """SVG -> PNG beside it. White background so no transparent edge survives."""
    import cairosvg

    png = svg.with_suffix(".png")
    if not dry_run:
        cairosvg.svg2png(url=str(svg), write_to=str(png),
                         output_width=TARGET_WIDTH, background_color="#ffffff")
    return png


def trim(png: Path, *, pad: int, dry_run: bool) -> tuple[tuple, tuple] | None:
    """Crop the white border. Returns (before, after) sizes, or None if unchanged."""
    from PIL import Image, ImageChops

    image = Image.open(png).convert("RGB")
    white = Image.new("RGB", image.size, (255, 255, 255))
    box = ImageChops.difference(image, white).getbbox()
    if box is None:
        raise SystemExit(f"{png.name} is blank")
    left, top, right, bottom = box
    if pad:
        left, top = max(0, left - pad), max(0, top - pad)
        right = min(image.size[0], right + pad)
        bottom = min(image.size[1], bottom + pad)
    if (left, top, right, bottom) == (0, 0, *image.size):
        return None
    if not dry_run:
        image.crop((left, top, right, bottom)).save(png, optimize=True)
    return image.size, (right - left, bottom - top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", type=int, default=0,
                    help="uniform white margin to keep, in px (default: none)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for name in SVGS:
        svg = FIGURES / name
        if not svg.exists():
            print(f"{name:42s} missing")
            continue
        png = rasterize(svg, dry_run=args.dry_run)
        print(f"{name:42s} -> {png.name} at {TARGET_WIDTH}px wide")

    for name in PNGS + [Path(s).with_suffix(".png").name for s in SVGS]:
        png = FIGURES / name
        if not png.exists():
            print(f"{name:42s} missing")
            continue
        result = trim(png, pad=args.pad, dry_run=args.dry_run)
        if result is None:
            print(f"{name:42s} already tight")
        else:
            (w0, h0), (w1, h1) = result
            print(f"{name:42s} {w0}x{h0} -> {w1}x{h1}  "
                  f"(-{w0 - w1}px wide, -{h0 - h1}px tall)")


if __name__ == "__main__":
    main()
