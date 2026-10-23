"""
Build technical_design.pdf from technical_design.md using matplotlib only.

Supports the Markdown subset used in that file: #/##/### headings,
paragraphs, "-" and "1." lists, pipe tables, fenced code blocks, images
(![caption](path)) and the architecture diagram marker
<!-- diagram:architecture -->.  Inline **bold** and `code` markers are
dropped (text is rendered plain).  Text is wrapped by measured glyph width,
so lines never run past the margin.

Usage:
    python build_design_pdf.py [--png-dir DIR]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.textpath import TextPath

ROOT = Path(__file__).parent
SRC = ROOT / "technical_design.md"
OUT = ROOT / "technical_design.pdf"
TITLE = "FFC Detection - Technical Design"

PAGE_W, PAGE_H = 8.27, 11.69          # A4, inches
ML, MR, MT, MB = 0.85, 0.85, 0.8, 0.85
USABLE_W = PAGE_W - ML - MR
INK, MUTED, RULE, FILL = "#0b0b0b", "#52514e", "#c3c2b7", "#f0efec"
SIZES = {"h1": 17, "h2": 12.5, "h3": 10.5, "body": 9.3, "table": 7.8, "code": 7.4, "cap": 7.8}
SANS = FontProperties(family="DejaVu Sans")
SANS_B = FontProperties(family="DejaVu Sans", weight="bold")
MONO = FontProperties(family="DejaVu Sans Mono")
ARCH_BOX_H, ARCH_GAP, ARCH_STAGES = 0.33, 0.11, 9


def plain(s: str) -> str:
    return s.replace("**", "").replace("`", "")


def text_w(s: str, size: float, prop=SANS) -> float:
    """Rendered width in inches."""
    if not s:
        return 0.0
    return TextPath((0, 0), s, size=size, prop=prop).get_extents().width / 72.0


def wrap(s: str, width_in: float, size: float, prop=SANS) -> list:
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if text_w(trial, size, prop) <= width_in or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def wrap_mono(s: str, width_in: float, size: float) -> list:
    """Wrap code at spaces where possible; continuation lines are indented."""
    per = max(10, int(width_in / (text_w("M" * 20, size, MONO) / 20)))
    out = []
    for line in s.split("\n"):
        while len(line) > per:
            cut = line.rfind(" ", 0, per)
            cut = cut if cut > per // 2 else per
            out.append(line[:cut])
            line = "    " + line[cut:].lstrip()
        out.append(line)
    return out


class Doc:
    def __init__(self):
        self.pages = []
        self.new_page()

    def new_page(self):
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        fig.patch.set_facecolor("white")
        self.fig = fig
        self.pages.append(fig)
        self.y = PAGE_H - MT

    def need(self, h):
        if self.y - h < MB:
            self.new_page()

    def text(self, x, y, s, size, prop=SANS, color=INK, **kw):
        self.fig.text(x / PAGE_W, y / PAGE_H, s, fontsize=size, fontproperties=prop,
                      color=color, va="top", ha="left", **kw)

    def lh(self, size):
        return size * 1.38 / 72.0

    # ── blocks ──
    def heading(self, s, level, next_h=0.5):
        size = SIZES[f"h{level}"]
        gap_before = {1: 0.0, 2: 0.22, 3: 0.14}[level]
        lines = wrap(plain(s), USABLE_W, size, SANS_B)
        h = gap_before + len(lines) * self.lh(size) + 0.08
        self.need(h + next_h)                   # keep heading with what follows
        self.y -= gap_before
        for ln in lines:
            self.text(ML, self.y, ln, size, SANS_B)
            self.y -= self.lh(size)
        if level <= 2:
            self.fig.add_artist(plt.Line2D([ML / PAGE_W, (PAGE_W - MR) / PAGE_W],
                                           [(self.y + 0.02) / PAGE_H] * 2, color=RULE, lw=0.8))
        self.y -= 0.08

    def paragraph(self, s, indent=0.0, bullet=None):
        size = SIZES["body"]
        lines = wrap(plain(s), USABLE_W - indent - (0.18 if bullet else 0), size)
        for i, ln in enumerate(lines):
            self.need(self.lh(size))
            x = ML + indent
            if bullet and i == 0:
                self.text(x, self.y, bullet, size)
            self.text(x + (0.18 if bullet else 0), self.y, ln, size)
            self.y -= self.lh(size)
        self.y -= 0.06

    def code(self, s):
        size = SIZES["code"]
        lines = wrap_mono(s.rstrip("\n"), USABLE_W - 0.2, size)
        h = len(lines) * self.lh(size) + 0.16
        self.need(min(h, PAGE_H - MT - MB))
        top = self.y
        self.fig.add_artist(Rectangle((ML / PAGE_W, (top - h) / PAGE_H), USABLE_W / PAGE_W, h / PAGE_H,
                                      facecolor=FILL, edgecolor="none"))
        self.y -= 0.08
        for ln in lines:
            self.text(ML + 0.1, self.y, ln, size, MONO)
            self.y -= self.lh(size)
        self.y -= 0.16

    def table(self, rows):
        size = SIZES["table"]
        head, body = rows[0], rows[1:]
        ncol = len(head)
        pad = 0.07
        natural = [max(text_w(plain(r[c]) if c < len(r) else "", size, SANS_B if r is head else SANS)
                       for r in rows) + 2 * pad for c in range(ncol)]
        total = sum(natural)
        if total <= USABLE_W:
            widths = natural
        else:
            floor = 0.75
            widths = [max(floor, w * USABLE_W / total) for w in natural]
            scale = USABLE_W / sum(widths)
            widths = [w * scale for w in widths]
        lhh = self.lh(size)

        def cells(r, prop):
            return [wrap(plain(r[c]) if c < len(r) else "", widths[c] - 2 * pad, size, prop)
                    for c in range(ncol)]

        def draw_row(r, prop, fill=None):
            cs = cells(r, prop)
            h = max(len(c) for c in cs) * lhh + 2 * pad
            if self.y - h < MB:
                self.new_page()
                draw_row(head, SANS_B, FILL)
            top = self.y
            if fill:
                self.fig.add_artist(Rectangle((ML / PAGE_W, (top - h) / PAGE_H), sum(widths) / PAGE_W,
                                              h / PAGE_H, facecolor=fill, edgecolor="none"))
            x = ML
            for c, lines in enumerate(cs):
                yy = top - pad
                for ln in lines:
                    self.text(x + pad, yy, ln, size, prop)
                    yy -= lhh
                x += widths[c]
            self.fig.add_artist(plt.Line2D([ML / PAGE_W, (ML + sum(widths)) / PAGE_W],
                                           [(top - h) / PAGE_H] * 2, color=RULE, lw=0.6))
            self.y = top - h

        self.need(lhh * 3)
        draw_row(head, SANS_B, FILL)
        for r in body:
            draw_row(r, SANS)
        self.y -= 0.14

    @staticmethod
    def image_size(path):
        img = mpimg.imread(str(ROOT / path))
        ih, iw = img.shape[:2]
        w = USABLE_W
        h = w * ih / iw
        max_h = 7.2
        if h > max_h:
            h, w = max_h, max_h * iw / ih
        return img, w, h

    def image(self, path, caption):
        if not (ROOT / path).exists():
            self.paragraph(f"[missing image: {path} - run the pipeline first]")
            return
        img, w, h = self.image_size(path)
        cap = wrap(plain(caption), USABLE_W, SIZES["cap"])
        total = h + 0.1 + len(cap) * self.lh(SIZES["cap"])
        self.need(total)
        x0 = ML + (USABLE_W - w) / 2
        ax = self.fig.add_axes([x0 / PAGE_W, (self.y - h) / PAGE_H, w / PAGE_W, h / PAGE_H])
        ax.imshow(img)
        ax.axis("off")
        self.y -= h + 0.08
        for ln in cap:
            self.text(ML, self.y, ln, SIZES["cap"], color=MUTED, style="italic")
            self.y -= self.lh(SIZES["cap"])
        self.y -= 0.12

    def architecture(self):
        stages = [
            ("video_io", "validated FPS, sequential decode (zero-based frame index)"),
            ("pose_estimator", "MediaPipe PoseLandmarker, up to 4 poses per frame"),
            ("tracker", "tracklets by continuity -> bowler track + identity status"),
            ("features", "foot tracks A/B, toe/heel tracks, delivery phase, front foot"),
            ("ground", "stance-based local ground; independent contact ground +/- sigma"),
            ("ffc_detector", "coarse kinematic candidates (where to look only)"),
            ("contact_events", "sole-edge arrival + cues -> AIRBORNE / FIRST_CONTACT / SETTLING"),
            ("ffc_detector + evaluation", "confidence rules; +/-1 frame vs. label -> prediction.json"),
            ("annotator", "annotated video, contact clip, evidence plots"),
        ]
        bh, gap = ARCH_BOX_H, ARCH_GAP
        h = len(stages) * (bh + gap)
        self.need(h + 0.2)
        bw, x0 = 4.3, ML + 0.1
        top = self.y
        for i, (mod, desc) in enumerate(stages):
            y = top - i * (bh + gap)
            self.fig.add_artist(Rectangle((x0 / PAGE_W, (y - bh) / PAGE_H), bw / PAGE_W, bh / PAGE_H,
                                          facecolor=FILL, edgecolor=RULE, lw=0.8))
            self.text(x0 + 0.1, y - 0.04, mod, 8.4, SANS_B)
            self.text(x0 + 0.1, y - 0.185, desc, 7.0, color=MUTED)
            if i < len(stages) - 1:
                self.fig.add_artist(FancyArrowPatch(
                    ((x0 + bw / 2) / PAGE_W, (y - bh) / PAGE_H),
                    ((x0 + bw / 2) / PAGE_W, (y - bh - gap) / PAGE_H),
                    arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.8))
        # Side branch: baseline verifier for the comparison only.
        sx, sw = x0 + bw + 0.35, USABLE_W - bw - 0.55
        sy = top - 5 * (bh + gap)
        self.fig.add_artist(Rectangle((sx / PAGE_W, (sy - bh) / PAGE_H), sw / PAGE_W, bh / PAGE_H,
                                      facecolor="white", edgecolor=RULE, lw=0.8, ls="--"))
        self.text(sx + 0.08, sy - 0.04, "contact_verifier", 8.2, SANS_B)
        self.text(sx + 0.08, sy - 0.185, "baseline A, experiments.csv only", 6.8, color=MUTED)
        self.fig.add_artist(FancyArrowPatch(((x0 + bw) / PAGE_W, (sy - bh / 2) / PAGE_H),
                                            (sx / PAGE_W, (sy - bh / 2) / PAGE_H),
                                            arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.8))
        self.y = top - h - 0.1


def parse(md: str):
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            yield ("code", "\n".join(lines[i + 1:j]))
            i = j + 1
            continue
        if ln.strip() == "<!-- diagram:architecture -->":
            yield ("diagram", None)
        elif ln.startswith("<!--"):
            pass
        elif m := re.match(r"^(#{1,3}) (.*)", ln):
            yield ("h", (len(m.group(1)), m.group(2)))
        elif m := re.match(r"^!\[(.*)\]\((.*)\)", ln):
            yield ("img", (m.group(2), m.group(1)))
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            yield ("table", rows)
            continue
        elif m := re.match(r"^(\s*)(- |\d+\. )(.*)", ln):
            item, j = m.group(3), i + 1
            while j < len(lines) and lines[j].startswith("  ") and not re.match(r"^\s*(- |\d+\. )", lines[j]):
                item += " " + lines[j].strip()
                j += 1
            yield ("li", (len(m.group(1)) // 2, m.group(2).strip(), item))
            i = j
            continue
        elif ln.strip():
            para, j = ln.strip(), i + 1
            while j < len(lines) and lines[j].strip() and not re.match(r"^(#|\||```|!\[|<!--|\s*- |\d+\. )", lines[j]):
                para += " " + lines[j].strip()
                j += 1
            yield ("p", para)
            i = j
            continue
        i += 1


def build(png_dir=None) -> int:
    doc = Doc()
    blocks = list(parse(SRC.read_text(encoding="utf-8")))
    for k, (kind, val) in enumerate(blocks):
        if kind == "h":
            nxt_kind, nxt_val = blocks[k + 1] if k + 1 < len(blocks) else (None, None)
            next_h = 0.5
            if nxt_kind == "diagram":
                next_h = ARCH_STAGES * (ARCH_BOX_H + ARCH_GAP) + 0.2
            elif nxt_kind == "img" and (ROOT / nxt_val[0]).exists():
                next_h = Doc.image_size(nxt_val[0])[2] + 0.4
            doc.heading(val[1], val[0], next_h)
        elif kind == "p":
            doc.paragraph(val)
        elif kind == "li":
            level, mark, text = val
            doc.paragraph(text, indent=0.12 + 0.2 * level, bullet="•" if mark == "-" else mark)
        elif kind == "code":
            doc.code(val)
        elif kind == "table":
            doc.table(val)
        elif kind == "img":
            doc.image(*val)
        elif kind == "diagram":
            doc.architecture()
    n = len(doc.pages)
    with PdfPages(OUT) as pdf:
        info = pdf.infodict()
        info["Title"] = TITLE
        for k, fig in enumerate(doc.pages, start=1):
            fig.text(ML / PAGE_W, 0.45 / PAGE_H, TITLE, fontsize=7.5, color=MUTED)
            fig.text((PAGE_W - MR) / PAGE_W, 0.45 / PAGE_H, f"Page {k} of {n}", fontsize=7.5,
                     color=MUTED, ha="right")
            pdf.savefig(fig)
            if png_dir:
                Path(png_dir).mkdir(parents=True, exist_ok=True)
                fig.savefig(Path(png_dir) / f"page_{k:02d}.png", dpi=80)
            plt.close(fig)
    print(f"Wrote {OUT} ({n} pages)")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--png-dir", default=None, help="Also write page PNGs for visual checking.")
    build(ap.parse_args().png_dir)
