"""Render all publication figures offline from results/summary_metrics_v2.json alone.

Draws one vector PDF per figure and rasterizes that exact page at 300 DPI.
Canvas dimensions are calibrated to NeurIPS 2024 single-column width (396 pt)
so physical compiled lettering stays >= 7.2 pt on main figures (Fig 1, Fig 3)
and >= 7.1 pt on appendix figures (Fig 2, Fig 4), with automatic clip/overlap checks.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import importlib.util
import json
import math
import pathlib

import pymupdf as pdf

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
SUMMARY_PATH = ROOT / "results" / "summary_metrics_v2.json"

GPT, GEMINI = "gpt_6_2_sol", "gemini_4_neon"
DS_LOW, DS_HIGH, DS_MAX = "deepseek_flash_low", "deepseek_flash", "deepseek_flash_max"
JUDGES = [GPT, GEMINI, DS_LOW, DS_HIGH, DS_MAX]
LABEL = {
    GPT: "GPT-6.2-Sol",
    GEMINI: "Gemini-4-Neon",
    DS_LOW: "DS-Flash (low)",
    DS_HIGH: "DS-Flash (high)",
    DS_MAX: "DS-Flash (max)",
    "qwen_3_8_27b": "Qwen3.8 27B",
}
SHORT_LABEL = {
    GPT: ("GPT", ""),
    GEMINI: ("Gemini", ""),
    DS_LOW: ("DS", "low"),
    DS_HIGH: ("DS", "high"),
    DS_MAX: ("DS", "max"),
}
L0, L1, L2, L3 = "ctx_holistic", "ev_holistic", "ev_holistic_cot", "card_anchored_rubric"
INK, SLATE, LINE, PALE = "#13273D", "#445D72", "#D6E0E8", "#F2F6F9"
TEAL, BLUE, GOLD, RUST = "#05766C", "#235FB3", "#F8C358", "#B74332"
WHITE = "#FFFFFF"
SERIES = {
    GEMINI: (TEAL, "circle"), GPT: (BLUE, "square"),
    DS_LOW: ("#B07405", "triangle"), DS_HIGH: (RUST, "diamond"), DS_MAX: ("#853F92", "square"),
}


def rgb(color):
    return tuple(c / 255 for c in bytes.fromhex(color.lstrip("#")))


def fmt_pct_half_up(rate, decimals=1):
    q = Decimal("1") if decimals == 0 else Decimal("0." + "0" * (decimals - 1) + "1")
    d = (Decimal(str(rate)) * Decimal("100")).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal(0).quantize(q)
    return str(d)


def signed(value, decimals=1):
    q = Decimal("1") if decimals == 0 else Decimal("0." + "0" * (decimals - 1) + "1")
    d = Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        return str(Decimal(0).quantize(q))
    prefix = "+" if d > 0 else "−"
    return f"{prefix}{abs(d)}"


def common(values):
    unique = set(values)
    if len(unique) != 1:
        raise ValueError(f"Expected a common denominator, got {unique}")
    return unique.pop()


class Figure:
    """Coordinates and type sizes are in PDF points. Text is vertically centered."""

    def __init__(self, width, height):
        self.doc = pdf.open()
        self.page = self.doc.new_page(width=width, height=height)
        self.fonts = {}
        mpl = pathlib.Path(importlib.util.find_spec("matplotlib").origin).parent
        for name, suffix in (("regular", ""), ("bold", "-Bold")):
            path = mpl / "mpl-data" / "fonts" / "ttf" / f"DejaVuSans{suffix}.ttf"
            self.fonts[name] = pdf.Font(fontfile=str(path))
            self.page.insert_font(fontname=name, fontfile=str(path))
        self.boxes = []

    def text(self, x, y, label, size=10, color=INK, *, align="left", bold=False):
        if size * 396 / self.page.rect.width < 7:
            raise ValueError(f"Label below 7 pt at publication width: {label!r}")
        name = "bold" if bold else "regular"
        font = self.fonts[name]
        label = str(label)
        width = font.text_length(label, fontsize=size)
        x -= {"left": 0, "center": 0.5, "right": 1}[align] * width
        dy = (font.ascender - font.descender) * size / 2
        box = pdf.Rect(x, y - dy, x + width, y + dy)
        if not self.page.rect.contains(box):
            raise ValueError(f"Clipped label: {label!r} box={box} page={self.page.rect}")
        for other, value in self.boxes:
            if box.intersects(other):
                raise ValueError(f"Overlapping labels: {label!r} and {value!r}")
        self.boxes.append((box, label))
        baseline = y + (font.ascender + font.descender) * size / 2
        self.page.insert_text((x, baseline), label, fontname=name, fontsize=size, color=rgb(color))

    def line(self, x0, y0, x1, y1, color=LINE, width=0.8, dashed=False):
        self.page.draw_line((x0, y0), (x1, y1), color=rgb(color), width=width,
                            dashes="[4 2.5] 0" if dashed else None)

    def rect(self, x, y, w, h, fill=None, edge=None, width=1):
        self.page.draw_rect((x, y, x + w, y + h), fill=rgb(fill) if fill else None,
                            color=rgb(edge) if edge else None, width=width)

    def point(self, x, y, color, shape="circle", r=3.8):
        style = dict(color=rgb(WHITE), fill=rgb(color), width=0.6)
        if shape == "circle":
            self.page.draw_circle((x, y), r, **style)
        elif shape == "square":
            self.rect(x - r, y - r, 2 * r, 2 * r, color, WHITE, 0.6)
        else:
            pts = [(x, y - r), (x + r, y + r), (x - r, y + r)] if shape == "triangle" else [
                (x, y - r), (x + r, y), (x, y + r), (x - r, y)]
            self.page.draw_polyline(pts, closePath=True, **style)

    def save(self, stem):
        self.doc.subset_fonts()
        raw = self.doc.tobytes(garbage=4, deflate=True, no_new_id=True)
        self.doc.close()
        png, vector = [FIG_DIR / f"{stem}.{ext}" for ext in ("png", "pdf")]
        with pdf.open(stream=raw, filetype="pdf") as doc:
            pixmap = doc[0].get_pixmap(dpi=300, alpha=False)
            png.write_bytes(pixmap.tobytes("png"))
        vector.write_bytes(raw)
        print(f"  saved {png.relative_to(ROOT)} & {vector.relative_to(ROOT)}")


def judge_groups(judges):
    groups = [[j for j in JUDGES if judges[j]["judge_role"] == role]
              for role in ("independent_primary", "construction_associated_effort_diagnostic")]
    if groups[0] + groups[1] != JUDGES:
        raise ValueError("Unexpected judge role or plotting order")
    return groups


def make_fig1_exp2a_grounding_tradeoff(data):
    e2a = data["exp2a"]
    judges = e2a["judges"]
    primary, sweep = judge_groups(judges)
    n = e2a["_meta"]["n_common_core_all5_L0_to_L3"]
    matched = {j: judges[j]["matched_common_core_run1_correct"] for j in JUDGES}
    full = {j: judges[j]["full_200x2"] for j in JUDGES}
    n_items = e2a["_meta"]["n_instances"]
    n_runs = common(len(row["per_run"]) for by_cond in full.values() for row in by_cond.values())

    # 520 pt canvas -> at 396 pt NeurIPS width (0.762x), min 9.5 pt -> 7.24 pt physical!
    fig = Figure(520, 294)
    fig.text(8, 15, "A  Core accuracy (n=100)", 11.5, bold=True)
    fig.text(262, 15, f"B  Full errors ({n_items}×{n_runs})", 11.5, bold=True)
    fig.line(250, 6, 250, 286)

    xs = [56, 114, 172, 230]
    floor = min(90, math.floor(min(min(m.values()) for m in matched.values()) * 10 / n) * 10)

    def ordinate(pct):
        return 222 - (pct - floor) * 176 / (100 - floor)

    for tick in range(floor, 101, 10):
        y = ordinate(tick)
        fig.text(36, y, f"{tick}%", 9.5, SLATE, align="right")
        fig.line(40, y, 242, y)
    for x, level, protocol in zip(xs, ["L0", "L1", "L2", "L3"], ["Ctx", "Card", "CoT", "Rubric"]):
        fig.text(x, 239, level, 10, align="center", bold=True)
        fig.text(x, 253, protocol, 9.5, SLATE, align="center")

    markers = []
    for i, j in enumerate(JUDGES):
        color, shape = SERIES[j]
        points = [(x + (i - 2) * 3.8, ordinate(100 * matched[j][cond] / n))
                  for x, cond in zip(xs, [L0, L1, L2, L3])]
        for a, b in zip(points, points[1:]):
            fig.line(*a, *b, color, 1.8, dashed=j in sweep)
        markers.extend((point, color, shape) for point in points)
    for point, color, shape in markers:
        fig.point(*point, color, shape, 3.6)

    fig.rect(114, 102, 128, 116, WHITE, LINE, 0.7)
    leg_short = {GPT: "GPT", GEMINI: "Gemini", DS_LOW: "DS (low)", DS_HIGH: "DS (high)", DS_MAX: "DS (max)"}
    for y, title, group in [(112, "Primary", primary), (160, "DS sweep", sweep)]:
        fig.text(120, y, title, 9.5, bold=True)
        for i, j in enumerate(group):
            color, shape = SERIES[j]
            cy = y + 14.2 * (i + 1)
            fig.line(121, cy, 139, cy, color, 1.8, dashed=j in sweep)
            fig.point(130, cy, color, shape, 3.2)
            fig.text(145, cy, leg_short[j], 9.5, SLATE)

    fig.rect(8, 267, 234, 21, PALE)
    prim_l10 = [100 * (matched[j][L1] - matched[j][L0]) / n for j in primary]
    fig.text(125, 277.5, f"L1−L0: +{min(prim_l10):g} to +{max(prim_l10):g} pp · L2: 0",
             9.5, INK, align="center", bold=True)

    for x, color, label in [(264, "#A7B9CA", "L1 Card"), (342, TEAL, "L3 Rubric")]:
        fig.rect(x, 31, 9.5, 9.5, color)
        fig.text(x + 14, 35.8, label, 9.5)

    centers = [314 + 45 * i for i in range(len(JUDGES))]
    for baseline, kind, label in [(134, "false_acceptance", "False accept (/320)"),
                                  (234, "false_rejection", "False reject (/80)")]:
        denom = common(row[f"{kind}_denom"] for by_cond in full.values() for row in by_cond.values())
        counts = [[full[j][cond][f"{kind}_count"] for cond in (L1, L3)] for j in JUDGES]
        peak = max(max(pair) for pair in counts) * 100 / denom
        step = max(1, math.ceil(peak / 3))
        fig.text(262, baseline - 80, label, 9.8, bold=True)
        direction, changed, color = (("lower", sum(b < a for a, b in counts), TEAL) if kind == "false_acceptance"
                                     else ("higher", sum(b > a for a, b in counts), RUST))
        fig.text(514, baseline - 80, f"L3 {direction}: {changed}/5", 9.5, color, align="right", bold=True)
        for k in range(4):
            y = baseline - k * 18
            fig.line(292, y, 514, y)
            fig.text(288, y, f"{step * k}%", 9.5, SLATE, align="right")
        sep = centers[len(primary) - 1] + 22.5
        fig.line(sep, baseline - 66, sep, baseline, "#859BAE", 0.8, dashed=True)
        for x, pair in zip(centers, counts):
            for cx, count, color in zip([x - 9, x + 9], pair, ["#A7B9CA", TEAL]):
                h = 18 * 100 * count / (denom * step)
                if h:
                    fig.rect(cx - 7.5, baseline - h, 15, h, color)
                fig.rect(cx - 7.5, baseline - h - 13, 15, 12, WHITE)
                fig.text(cx, baseline - h - 7, count, 9.5, align="center", bold=True)
    for x, j in zip(centers, JUDGES):
        line1, line2 = SHORT_LABEL[j]
        fig.text(x, 246, line1, 9.5, align="center", bold=True)
        if line2:
            fig.text(x, 258, line2, 9.5, SLATE, align="center")

    split = full[GPT][L3]["clean_source_split"]
    fr_h = split["human_cleaned"]["n"] - split["human_cleaned"]["verdict_counts"].get("faithful", 0)
    fr_c = split["deepseek_ctx"]["n"] - split["deepseek_ctx"]["verdict_counts"].get("faithful", 0)
    fig.rect(262, 267, 252, 21, PALE)
    fig.text(388, 277.5, f"GPT L3 FR: human {fr_h}/50, ctx {fr_c}/30", 9.5, INK, align="center", bold=True)
    fig.save("fig1_exp2a_grounding_tradeoff")


def make_fig2_exp2a_missing_evidence(data):
    e2a = data["exp2a"]
    judges = e2a["judges"]
    primary, sweep = judge_groups(judges)
    full = {j: judges[j]["full_200x2"] for j in JUDGES}
    n_items = common(run["miss_total"] for by_cond in full.values() for m in by_cond.values()
                     for run in m["per_run"].values())
    n_runs = common(len(m["per_run"]) for by_cond in full.values() for m in by_cond.values())
    arm = {(j, c): full[j][c]["by_arm"]["missing_evidence_unverifiable"]
           for j in JUDGES for c in (L1, L3)}
    calls = common(m["n"] for m in arm.values())

    def share(j, c, verdict):
        return 100 * arm[j, c]["verdict_counts"].get(verdict, 0) / arm[j, c]["n"]

    # 11.2 pt at 620 pt maps to 7.15 pt at the final 396 pt width.
    fig = Figure(620, 344)
    fig.text(12, 16, "Exp 2A  Verdicts under missing evidence", 13, bold=True)
    fig.text(608, 16, f"{n_items}×{n_runs} = {calls}/row", 11.2, SLATE, align="right")
    palette = [("unverifiable", TEAL, "Abstain"), ("unfaithful", GOLD, "Reject"), ("faithful", RUST, "Accept")]
    for x, (_, color, label) in zip([118, 218, 314], palette):
        fig.rect(x, 38, 10, 10, color)
        fig.text(x + 15, 43, label, 11.2)
    fig.text(468, 43, "Abst. Δ", 11.2, bold=True, align="center")
    fig.text(558, 43, "FA L1→L3", 11.2, bold=True, align="center")
    fig.line(12, 57, 608, 57)

    short = {GPT: "GPT", GEMINI: "Gemini", DS_LOW: "DS low", DS_HIGH: "DS high", DS_MAX: "DS max"}
    for i, j in enumerate(JUDGES):
        y = 82 + i * 44
        fig.text(12, y, short[j], 11.2, bold=True)
        for cond, level, cy in [(L1, "L1", y - 9.5), (L3, "L3", y + 9.5)]:
            x = 116
            fig.text(108, cy, level, 11.2, SLATE, align="right", bold=cond == L3)
            for verdict, color, _ in palette:
                pct = share(j, cond, verdict)
                w = 3.0 * pct
                if w:
                    fig.rect(x, cy - 8.5, w, 17, color)
                    lbl = f"{pct:g}%"
                    if fig.fonts["bold"].text_length(lbl, fontsize=11.2) + 3 < w:
                        fig.text(x + w / 2, cy, lbl, 11.2, INK if color == GOLD else WHITE,
                                 align="center", bold=cond == L3)
                x += w
        delta = share(j, L3, "unverifiable") - share(j, L1, "unverifiable")
        fig.text(468, y, f"{signed(delta)} pp", 11.2, align="center", bold=True)
        fa1, fa3 = [share(j, c, "faithful") for c in (L1, L3)]
        fig.text(558, y, f"{fa1:g}→{fa3:g}%", 11.2, align="center")
        if i == len(primary) - 1:
            fig.line(12, y + 22, 608, y + 22, "#8DA1B1", dashed=True)

    effort = e2a["deepseek_effort_comparison"]["max_minus_low_card_anchored_rubric_missing20"]
    lo, hi = effort["ci95_family"]
    trend = " → ".join(f"{share(j, L3, 'unverifiable'):.1f}%" for j in sweep)
    fig.rect(12, 294, 596, 40, PALE)
    fig.text(22, 306, f"DS L3 abstention (low→high→max):  {trend}", 11.2, TEAL, bold=True)
    fig.text(22, 324, f"Max − low: {signed(100 * effort['delta_abstention'])} pp  ·  95% CI [{signed(lo * 100)}, {signed(hi * 100)}] pp (14 families)",
             11.2, INK)
    fig.save("fig2_exp2a_missing_evidence")


def make_fig3_position_and_family_bias(data):
    e2b = data["exp2b"]
    judges = e2b["judges"]
    bal = e2b["balanced_3x3_self_preference"]
    core = bal["judges_and_generators"]
    rows = JUDGES
    by_gen = judges[rows[0]]["by_generator"]
    cols = core + [g for g in by_gen if g not in core]
    n_core = len(core)
    pos = {j: judges[j]["position_bias_cross_family_only"] for j in rows}

    def position_gap(stats):
        n = stats["n_calls"] // 2
        x, y = (round(n * stats[f"orig_id_when_orig_{slot}"]) for slot in ("X", "Y"))
        return 100 * (x - y) / n

    controls = {j: data["exp1b"]["judges"][j]["identical_33_negative_control"] for j in rows}
    n_pos = common(v["n_calls"] for v in pos.values())
    n_cell = common(judges[j]["by_generator"][g]["n_calls"] for j in rows for g in cols)
    refs = e2b["_meta"]["reference_original_counts"]
    gen_effort = e2b["_meta"]["generator_reasoning_effort"][DS_HIGH]

    # 520 pt canvas -> at 396 pt NeurIPS width (0.762x), min 9.5 pt -> 7.24 pt physical!
    fig = Figure(520, 294)
    fig.text(8, 15, "A  Origin accuracy (2B)", 11.5, bold=True)
    fig.text(274, 15, "B  Writing scores (2B)", 11.5, bold=True)
    fig.text(8, 32, f"Cross-family ({n_pos // 2}/slot) + 1B", 9.5, SLATE)
    fig.text(274, 32, f"{n_cell}/cell (half credit ties)", 9.5, SLATE)
    fig.line(262, 6, 262, 286)

    fig.text(8, 59, "Judge", 9.5, bold=True)
    for x, color, label, shape in [(92, BLUE, "X", "circle"), (126, RUST, "Y", "diamond")]:
        fig.point(x - 5, 59, color, shape, 3.8)
        fig.text(x + 3, 59, label, 9.5, color, bold=True)
    fig.text(182, 59, "X−Y", 9.5, INK, align="center", bold=True)
    fig.text(234, 59, "1B X", 9.5, INK, align="center", bold=True)

    width = 238 / len(cols)
    col_labels = {GPT: ("GPT", ""), GEMINI: ("Gem.", ""), DS_HIGH: ("DS", f"({gen_effort[:3]})"), "qwen_3_8_27b": ("Qwen", "27B")}
    for k, g in enumerate(cols):
        l1, l2 = col_labels[g]
        cx = 274 + (k + 0.5) * width
        if l2:
            fig.text(cx, 53, l1, 9.5, bold=True, align="center")
            fig.text(cx, 65, l2, 9.5, SLATE, align="center")
        else:
            fig.text(cx, 59, l1, 9.5, bold=True, align="center")

    top, height = 76, 32
    bottom = top + len(rows) * height
    for tick in [0, 50, 100]:
        x = 76 + 0.72 * tick
        fig.line(x, top, x, bottom)
        fig.text(x, bottom + 11, f"{tick}%", 9.5, SLATE, align="center")

    row_labels = {GPT: "GPT", GEMINI: "Gemini", DS_HIGH: "DS high", DS_LOW: "DS low", DS_MAX: "DS max"}
    for i, j in enumerate(rows):
        y = top + (i + 0.5) * height
        fig.line(8, y - height / 2, 254, y - height / 2)
        fig.text(8, y, row_labels[j], 9.8, bold=True)
        vx, vy = [100 * pos[j][f"orig_id_when_orig_{slot}"] for slot in ("X", "Y")]
        gap = position_gap(pos[j])
        px, py = 76 + 0.72 * vx, 76 + 0.72 * vy
        dy = 3.0 if abs(px - py) < 6 else 0
        fig.line(px, y - dy, py, y + dy, "#9BAFBF", 2.2)
        fig.point(px, y - dy, BLUE, "circle", 3.6)
        fig.point(py, y + dy, RUST, "diamond", 4.1)
        fig.text(182, y, f"{signed(gap, 1)}", 9.5, bold=True, align="center")
        ctrl = controls[j]
        fig.text(234, y, f"{ctrl['forced_pick_X_as_orig_count']}/{ctrl['n_calls']}", 9.5, align="center")
        for k, g in enumerate(cols):
            value = judges[j]["by_generator"][g]["gen_win_vs_orig"]
            shade = tuple((1 - value) * a + value * b for a, b in zip(rgb("#F3FBFD"), rgb("#0B4364")))
            x = 274 + k * width
            fig.page.draw_rect((x, y - height / 2, x + width, y + height / 2), color=rgb(WHITE), fill=shade)
            diag = j == g and j in core
            if diag:
                fig.rect(x + 1.5, y - height / 2 + 1.5, width - 3, height - 3, edge=GOLD, width=2.4)
            fig.text(x + width / 2, y, f"{fmt_pct_half_up(value, 1)}%", 9.8,
                     WHITE if value >= 0.60 else "#021527", align="center", bold=diag)
    # Keep the same effort order in every plot. Only DS high enters the 3x3.
    for i, j in enumerate(rows):
        if j in core:
            fig.rect(274, top + i * height, n_core * width, height, edge=INK, width=1.3)
    fig.line(8, bottom, 254, bottom)
    fig.text(393, bottom + 11, f"vs. Human ({refs['cleaned']} clean / {refs['rough']} rough)", 9.5, SLATE, align="center")

    all_gen = judges[DS_HIGH]["position_bias_all_4_generators"]
    fig.rect(8, 255, 246, 33, PALE)
    fig.text(15, 265, f"All 4 gen (n=320): DS-high {signed(position_gap(all_gen), 2)}", 9.5, INK, bold=True)
    fig.text(15, 280, "1B X = forced choice (33×2); pp", 9.5, SLATE)

    fig.rect(274, 255, 238, 33, "#FFF5DA")
    lo, hi = [100 * v for v in bal["ci95_family"]]
    fig.text(281, 265, f"3×3 lift: {signed(100 * bal['diagonal_lift'], 2)} pp (p={bal['sign_flip_p_family']:.4f})",
             9.5, INK, bold=True)
    fig.text(281, 280, f"CI [{signed(lo, 2)}, {signed(hi, 2)}] · 40/40 targets", 9.5, SLATE)
    fig.save("fig3_position_and_family_bias")


def make_fig4_exp1a_surface_cleaning(data):
    e1a = data["exp1a"]
    meta = e1a["_meta"]
    families = meta["n_families_by_tier"]
    tiers = [
        ("heavy", "Heavy", BLUE, "circle"),
        ("heavy_strict_exact_prose", "Matched*", TEAL, "square"),
        ("minimal_control", "Minimal", "#7A4E8D", "triangle"),
    ]
    stats = {(j, t): e1a["judges"][j]["tiers"][t]["paired_clean_minus_raw"]
             for j in JUDGES for t, *_ in tiers}

    # 11.2 pt at 620 pt maps to 7.15 pt at the final 396 pt width.
    fig = Figure(620, 386)
    fig.text(12, 16, "Exp 1A  Human original writing score change", 13, bold=True)
    fig.text(608, 16, f"{meta['n_targets']} pairs / {families['all']} fam", 11.2, SLATE, align="right")
    for x, (key, label, color, shape) in zip([18, 224, 444], tiers):
        n = meta[f"n_{key}"]
        fig.point(x, 42, color, shape, 4.5)
        fig.text(x + 10, 42, f"{label} ({n}/{families[key]}f)", 11.2, color, bold=True)

    bounds = [100 * v for row in stats.values() for v in row["ci95_family"]]
    lower = 5 * math.floor((min(0, min(bounds)) - 1) / 5)
    upper = 5 * math.ceil((max(0, max(bounds)) + 1) / 5)

    def xpos(value):
        return 104 + 266 * (value - lower) / (upper - lower)

    fig.text(12, 68, "Judge", 11.2, bold=True)
    fig.text(237, 68, "Cleaned − raw (pp)", 11.2, align="center", bold=True)
    for x, label in [(412, "Δ"), (495, "95% CI"), (578, "p")]:
        fig.text(x, 68, label, 11.2, align="center", bold=True)
    for tick in range(lower, upper + 1, 10):
        x = xpos(tick)
        fig.line(x, 82, x, 336, SLATE if tick == 0 else LINE, 1.1 if tick == 0 else 0.7, dashed=tick == 0)
        fig.text(x, 348, signed(tick, 0), 11.2, SLATE, align="center")
    # Ensure zero line is drawn even if lower is odd multiple of 5
    if 0 not in range(lower, upper + 1, 10):
        x0 = xpos(0)
        fig.line(x0, 82, x0, 336, SLATE, 1.1, dashed=True)
        fig.text(x0, 348, "0", 11.2, SLATE, align="center")

    short = {GPT: "GPT", GEMINI: "Gemini", DS_LOW: "DS low", DS_HIGH: "DS high", DS_MAX: "DS max"}
    for i, judge in enumerate(JUDGES):
        cy = 108 + 50 * i
        fig.line(12, cy - 25, 608, cy - 25)
        fig.text(12, cy, short[judge], 11.2, bold=True)
        for k, (tier, _, color, shape) in enumerate(tiers):
            y = cy + (k - 1) * 14.5
            row = stats[judge, tier]
            estimate = 100 * row["delta_orig_better"]
            lo, hi = [100 * v for v in row["ci95_family"]]
            fig.line(xpos(lo), y, xpos(hi), y, color, 1.5)
            for x in [xpos(lo), xpos(hi)]:
                fig.line(x, y - 3, x, y + 3, color, 1.2)
            fig.point(xpos(estimate), y, color, shape, 4.0)
            fig.text(412, y, signed(estimate), 11.2, color, align="center", bold=True)
            fig.text(495, y, f"[{signed(lo)}, {signed(hi)}]", 11.2, color, align="center")
            fig.text(578, y, f"{row['sign_flip_p_family']:.4f}", 11.2, color, align="center")
    fig.line(12, 336, 608, 336)
    fig.text(12, 370, "* Matched is a subset of Heavy (ignores math, commands, digits, <3-letter words). Unadjusted tests.",
             11.2, SLATE)
    fig.save("fig4_exp1a_surface_cleaning")


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating publication figures from results/summary_metrics_v2.json ...")
    make_fig1_exp2a_grounding_tradeoff(data)
    make_fig2_exp2a_missing_evidence(data)
    make_fig3_position_and_family_bias(data)
    make_fig4_exp1a_surface_cleaning(data)
    print("All 4 figures (PNG + PDF) generated cleanly.")


if __name__ == "__main__":
    main()
