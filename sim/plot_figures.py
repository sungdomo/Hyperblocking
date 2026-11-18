#!/usr/bin/env python3
"""
Pure-Python vector EPS figure generator for Hyperblocking Revisited.
Reads sim/results_summary.json, sim/dramsim3_results.json, and
sim/silicon_results_{t4,a100,h100}.json, emits publication-quality EPS figures in figures/,
and compiles lossless vector PDF + 250-DPI PNG via Ghostscript (`gs`).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import List, Sequence, Tuple


ROOT = Path(__file__).resolve().parent.parent
SIM_JSON = ROOT / "sim" / "results_summary.json"
DRAM_JSON = ROOT / "sim" / "dramsim3_results.json"
T4_JSON = ROOT / "sim" / "silicon_results_t4.json"
A100_JSON = ROOT / "sim" / "silicon_results_a100.json"
H100_JSON = ROOT / "sim" / "silicon_results_h100.json"
FIG_DIR = ROOT / "figures"

# Canonical Okabe-Ito categorical palette (exact hex codes in RGB 0..1)
OI_ORANGE = (230 / 255, 159 / 255, 0 / 255)     # #E69F00
OI_SKY = (86 / 255, 180 / 255, 233 / 255)       # #56B4E9
OI_GREEN = (0 / 255, 158 / 255, 115 / 255)      # #009E73
OI_YELLOW = (240 / 255, 228 / 255, 66 / 255)    # #F0E442
OI_BLUE = (0 / 255, 114 / 255, 178 / 255)       # #0072B2
OI_VERMILION = (213 / 255, 94 / 255, 0 / 255)   # #D55E00
OI_PURPLE = (204 / 255, 121 / 255, 167 / 255)   # #CC79A7

# Neutral achromatic structural tones
BAR_EDGE = (0.180, 0.200, 0.230)                # #2E333B crisp neutral bar outline
GRAY_DARK = (0.333, 0.333, 0.333)               # #555555 dark neutral baseline
GRAY_MID = (0.533, 0.533, 0.533)                # #888888 mid neutral baseline
SLATE_LIGHT = (0.680, 0.710, 0.750)             # legend frame / separator
CONTOUR_SLATE = (0.580, 0.620, 0.670)           # background analytical contours
CONTOUR_TEXT = (0.350, 0.390, 0.440)            # contour labels
HILITE_BAND = (0.945, 0.960, 0.980)             # subtle band behind HT columns
GRAY_GRID = (0.895, 0.910, 0.930)               # background grid
BLACK = (0.120, 0.140, 0.170)                   # axis / text
WHITE = (1.0, 1.0, 1.0)


def ps_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class EPSCanvas:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.cmds: List[str] = [
            "%!PS-Adobe-3.0 EPSF-3.0",
            f"%%BoundingBox: 0 0 {width} {height}",
            "%%Creator: Hyperblocking Revisited plot_figures.py",
            "%%LanguageLevel: 2",
            "%%EndComments",
            "/FReg { /Helvetica findfont exch scalefont setfont } def",
            "/FBold { /Helvetica-Bold findfont exch scalefont setfont } def",
            "/cshow { dup stringwidth pop -2 div 0 rmoveto show } def",
            "/rshow { dup stringwidth pop neg 0 rmoveto show } def",
            "/marker_circ { newpath 3 0 360 arc stroke } def",
            "/marker_fillcirc { newpath 2.6 0 360 arc fill } def",
            "/marker_sq { newpath -2.3 -2.3 moveto 4.6 0 rlineto 0 4.6 rlineto -4.6 0 rlineto closepath stroke } def",
            "/marker_fillsq { newpath -2.6 -2.6 moveto 5.2 0 rlineto 0 5.2 rlineto -5.2 0 rlineto closepath fill } def",
            "/marker_tri { newpath 0 3.2 moveto -2.8 -2.2 lineto 2.8 -2.2 lineto closepath fill } def",
            "/marker_diam { newpath 0 3.1 moveto 2.8 0 lineto 0 -3.1 lineto -2.8 0 lineto closepath stroke } def",
            "/marker_plus { newpath -2.6 0 moveto 2.6 0 lineto 0 -2.6 moveto 0 2.6 lineto stroke } def",
            "1 setlinecap 1 setlinejoin",
            f"1 1 1 setrgbcolor 0 0 {width} {height} rectfill",
        ]

    def set_color(self, rgb: Tuple[float, float, float]) -> None:
        self.cmds.append(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} setrgbcolor")

    def line(self, x1: float, y1: float, x2: float, y2: float, lw: float = 1.0,
             rgb: Tuple[float, float, float] = BLACK, dash: str = "") -> None:
        self.set_color(rgb)
        self.cmds.append(f"{lw:.2f} setlinewidth")
        if dash:
            self.cmds.append(f"[{dash}] 0 setdash")
        else:
            self.cmds.append("[] 0 setdash")
        self.cmds.append(f"newpath {x1:.2f} {y1:.2f} moveto {x2:.2f} {y2:.2f} lineto stroke")

    def polyline(self, pts: Sequence[Tuple[float, float]], lw: float = 1.3,
                 rgb: Tuple[float, float, float] = OI_BLUE, dash: str = "") -> None:
        if len(pts) < 2:
            return
        self.set_color(rgb)
        self.cmds.append(f"{lw:.2f} setlinewidth")
        self.cmds.append(f"[{dash}] 0 setdash" if dash else "[] 0 setdash")
        parts = [f"newpath {pts[0][0]:.2f} {pts[0][1]:.2f} moveto"]
        for x, y in pts[1:]:
            parts.append(f"{x:.2f} {y:.2f} lineto")
        parts.append("stroke")
        self.cmds.append(" ".join(parts))

    def rect(self, x: float, y: float, w: float, h: float,
             fill: Tuple[float, float, float] | None = None,
             stroke: Tuple[float, float, float] | None = BLACK, lw: float = 0.8) -> None:
        if fill is not None:
            self.set_color(fill)
            self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} rectfill")
        if stroke is not None:
            self.set_color(stroke)
            self.cmds.append("[] 0 setdash")
            self.cmds.append(f"{lw:.2f} setlinewidth {x:.2f} {y:.2f} {w:.2f} {h:.2f} rectstroke")

    def text(self, x: float, y: float, txt: str, size: float = 9.0, bold: bool = False,
             align: str = "left", rgb: Tuple[float, float, float] = BLACK, angle: float = 0.0) -> None:
        self.set_color(rgb)
        font_cmd = "FBold" if bold else "FReg"
        show_cmd = {"left": "show", "center": "cshow", "right": "rshow"}[align]
        self.cmds.append(f"{size:.1f} {font_cmd}")
        if abs(angle) > 0.1:
            self.cmds.append(
                f"gsave {x:.2f} {y:.2f} translate {angle:.1f} rotate 0 0 moveto ({ps_escape(txt)}) {show_cmd} grestore"
            )
        else:
            self.cmds.append(f"{x:.2f} {y:.2f} moveto ({ps_escape(txt)}) {show_cmd}")

    def text_box(self, x: float, y: float, txt: str, size: float = 7.2, bold: bool = False,
                 align: str = "left", rgb: Tuple[float, float, float] = BLACK,
                 pad_x: float = 1.6, pad_y: float = 1.2) -> None:
        w_est = len(txt) * size * 0.52
        bx = x - pad_x if align == "left" else (x - w_est / 2 - pad_x if align == "center" else x - w_est - pad_x)
        self.rect(bx, y - pad_y, w_est + 2 * pad_x, size * 0.82 + 2 * pad_y, fill=WHITE, stroke=None)
        self.text(x, y, txt, size=size, bold=bold, align=align, rgb=rgb)

    def marker(self, kind: str, x: float, y: float, rgb: Tuple[float, float, float], lw: float = 0.9) -> None:
        self.set_color(rgb)
        self.cmds.append("[] 0 setdash")
        self.cmds.append(f"{lw:.2f} setlinewidth")
        if kind == "circ":
            self.cmds.append(f"newpath {x:.2f} {y:.2f} 2.6 0 360 arc stroke")
        elif kind == "fillcirc":
            self.cmds.append(f"newpath {x:.2f} {y:.2f} 3.0 0 360 arc fill")
        else:
            self.cmds.append(f"gsave {x:.2f} {y:.2f} translate marker_{kind} grestore")

    def clip_begin(self, x: float, y: float, w: float, h: float) -> None:
        self.cmds.append(f"gsave newpath {x:.2f} {y:.2f} {w:.2f} {h:.2f} rectclip")

    def clip_end(self) -> None:
        self.cmds.append("grestore")

    def save_and_convert(self, stem: str) -> None:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        eps_path = FIG_DIR / f"{stem}.eps"
        pdf_path = FIG_DIR / f"{stem}.pdf"
        png_path = FIG_DIR / f"{stem}.png"
        eps_path.write_text("\n".join(self.cmds) + "\n%%EOF\n")
        subprocess.run(
            ["gs", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=pdfwrite",
             f"-sOutputFile={pdf_path}", str(eps_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["gs", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=png16m",
             "-r250", f"-sOutputFile={png_path}", str(eps_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"Generated {stem}.{{eps,pdf,png}}")


def map_lin(val: float, v0: float, v1: float, p0: float, p1: float) -> float:
    return p0 + (val - v0) / (v1 - v0) * (p1 - p0)


def map_log(val: float, v0: float, v1: float, p0: float, p1: float) -> float:
    return p0 + (math.log10(val) - math.log10(v0)) / (math.log10(v1) - math.log10(v0)) * (p1 - p0)


# =============================================================================
# Figure 1: Analytical 1998 CCM* Surface + Analytical Cost Envelope J*
# =============================================================================

def make_fig1(data: dict) -> None:
    p0 = data["pillar0_ccm_and_unified_j"]
    c = EPSCanvas(720, 275)

    # --- Panel (a): 1998 CCM*(eps, rho) on log-log [1, 256] x [1, 256] ---
    ax0, ay0, aw, ah = 54, 44, 275, 196
    c.text(ax0 + aw / 2, 256, "(a) Analytical 1998 CCM* Surface (N = 128..512)", size=10.0, bold=True, align="center")

    ticks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    for tv in ticks:
        tx = map_log(tv, 1, 256, ax0, ax0 + aw)
        ty = map_log(tv, 1, 256, ay0, ay0 + ah)
        c.line(tx, ay0, tx, ay0 + ah, lw=0.45, rgb=GRAY_GRID)
        c.line(ax0, ty, ax0 + aw, ty, lw=0.45, rgb=GRAY_GRID)
        c.text(tx, ay0 - 11, str(tv), size=8.0, align="center")
        c.text(ax0 - 5, ty - 3, str(tv), size=8.0, align="right")

    c.clip_begin(ax0, ay0, aw, ah)
    contour_levels = [1.05, 1.25, 1.75, 3.0, 6.0]
    for tgt in contour_levels:
        upper_pts = []
        lower_pts = []
        for i in range(200):
            eps = 1.0 * (256.0 ** (i / 199.0))
            k_rhs = 4.0 * tgt * math.sqrt(eps) / (eps + 1.0)
            disc = k_rhs * k_rhs - 4.0
            if disc >= 0.0:
                sr_hi = 0.5 * (k_rhs + math.sqrt(disc))
                sr_lo = 0.5 * (k_rhs - math.sqrt(disc))
                r_hi = sr_hi * sr_hi
                r_lo = sr_lo * sr_lo
                if 1.0 <= r_hi <= 256.0:
                    upper_pts.append((map_log(eps, 1, 256, ax0, ax0 + aw), map_log(r_hi, 1, 256, ay0, ay0 + ah)))
                if 1.0 <= r_lo <= 256.0:
                    lower_pts.append((map_log(eps, 1, 256, ax0, ax0 + aw), map_log(r_lo, 1, 256, ay0, ay0 + ah)))
        col = CONTOUR_SLATE if tgt != 1.25 else OI_VERMILION
        lw_c = 0.85 if tgt != 1.25 else 1.05
        dash = "3 2" if tgt > 1.25 else ""
        if upper_pts:
            c.polyline(upper_pts, lw=lw_c, rgb=col, dash=dash)
        if lower_pts:
            c.polyline(lower_pts, lw=lw_c, rgb=col, dash=dash)

    for pt in p0["ess_sample"]:
        px = map_log(min(256.0, max(1.0, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.0, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("sq", px, py, GRAY_DARK, lw=0.85)
    for pt in p0["lrw_sample"]:
        px = map_log(min(256.0, max(1.0, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.0, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("circ", px, py, OI_BLUE, lw=0.85)
    for pt in p0["tss_sample"]:
        px = map_log(min(256.0, max(1.0, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.0, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("plus", px, py, OI_ORANGE, lw=0.95)

    hx = map_log(1.05, 1, 256, ax0, ax0 + aw)
    hy_98 = map_log(4.0, 1, 256, ay0, ay0 + ah)
    c.text_box(hx + 8, hy_98 - 2, "HT-98 (1.25)", size=7.8, bold=True, rgb=OI_VERMILION, pad_x=1.4, pad_y=0.9)
    c.marker("fillcirc", hx + 2, hy_98, OI_VERMILION)
    c.clip_end()

    c.text_box(map_log(2.2, 1, 256, ax0, ax0 + aw), map_log(2.0, 1, 256, ay0, ay0 + ah), "1.25", size=7.2, rgb=OI_VERMILION, pad_x=1.4, pad_y=0.9)
    c.text_box(map_log(8.0, 1, 256, ax0, ax0 + aw), map_log(7.5, 1, 256, ay0, ay0 + ah), "1.75", size=7.2, rgb=CONTOUR_TEXT, pad_x=1.4, pad_y=0.9)
    c.text_box(map_log(22.0, 1, 256, ax0, ax0 + aw), map_log(22.0, 1, 256, ay0, ay0 + ah), "3.0", size=7.2, rgb=CONTOUR_TEXT, pad_x=1.4, pad_y=0.9)
    c.text_box(map_log(60.0, 1, 256, ax0, ax0 + aw), map_log(70.0, 1, 256, ay0, ay0 + ah), "6.0", size=7.2, rgb=CONTOUR_TEXT, pad_x=1.4, pad_y=0.9)

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 14, "Tile Eccentricity (epsilon = max/min)", size=9.0, align="center")
    c.text(18, ay0 + ah / 2, "Inverse Working Set (rho = C / W)", size=9.0, align="center", angle=90)

    lx, ly, lw_b, lh_b = ax0 + aw - 104, ay0 + ah - 68, 98, 62
    c.rect(lx, ly, lw_b, lh_b, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.marker("sq", lx + 12, ly + 50, GRAY_DARK); c.text(lx + 22, ly + 47, "ESS (mean 5.47)", size=7.8)
    c.marker("circ", lx + 12, ly + 36, OI_BLUE); c.text(lx + 22, ly + 33, "LRW (mean 1.40)", size=7.8)
    c.marker("plus", lx + 12, ly + 22, OI_ORANGE); c.text(lx + 22, ly + 19, "TSS (mean 1.30)", size=7.8)
    c.marker("fillcirc", lx + 12, ly + 9, OI_VERMILION); c.text(lx + 22, ly + 6, "HT-98 (fixed 1.25)", size=7.8)

    # --- Panel (b): Analytical Cost Envelope J*(epsilon, kappa) ---
    bx0, by0, bw, bh = 415, 44, 275, 196
    c.text(bx0 + bw / 2, 256, "(b) Analytical Cost Envelope J*(eps, kappa)", size=10.0, bold=True, align="center")

    eps_ticks = [1, 2, 4, 8, 16, 32]
    kap_ticks = [1, 2, 4, 8]
    for tv in eps_ticks:
        tx = map_log(tv, 1, 32, bx0, bx0 + bw)
        c.line(tx, by0, tx, by0 + bh, lw=0.45, rgb=GRAY_GRID)
        c.text(tx, by0 - 11, str(tv), size=8.0, align="center")
    for kv in kap_ticks:
        ty = map_log(kv, 1, 10, by0, by0 + bh)
        c.line(bx0, ty, bx0 + bw, ty, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, ty - 3, str(kv), size=8.0, align="right")

    c.clip_begin(bx0, by0, bw, bh)
    for j_tgt in [1.25, 1.5, 2.0, 3.0, 4.5]:
        pts = []
        for i in range(180):
            eps = 1.0 * (32.0 ** (i / 179.0))
            kap = 2.0 * j_tgt - (eps + 1.0) / (2.0 * math.sqrt(eps))
            if 1.0 <= kap <= 10.0:
                pts.append((map_log(eps, 1, 32, bx0, bx0 + bw), map_log(kap, 1, 10, by0, by0 + bh)))
        if pts:
            c.polyline(pts, lw=0.85, rgb=CONTOUR_SLATE, dash="3 2")
            idx_lbl = int(len(pts) * 0.85) if j_tgt <= 1.26 else (int(len(pts) * 0.72) if j_tgt <= 1.5 else len(pts) // 2)
            mid_pt = pts[idx_lbl]
            c.text_box(mid_pt[0] + 2, mid_pt[1] + 3, f"J*={j_tgt:g}", size=7.2, rgb=CONTOUR_TEXT, pad_x=1.4, pad_y=0.9)

    ops = p0["unified_operating_points"]
    style_map = {
        "Unpadded PoT": ("fillsq", GRAY_DARK, (8, -11), "Unpadded PoT (J*=4.50; GPU: 3.54)"),
        "Aligned Pad (ld=132)": ("fillsq", OI_ORANGE, (8, -2), "Aligned Pad (J*=2.51, 3.0% waste)"),
        "1998 Dummy HT": ("tri", OI_PURPLE, (52, 24), "1998 Dummy HT (J*=1.09, 25% waste)"),
        "Goto/BLIS Panel": ("circ", OI_GREEN, (36, 3), "Goto/BLIS Panel (J*=1.03)"),
        "Gen. Hyperblocking": ("fillcirc", OI_VERMILION, (16, 12), "Gen. HT (J*=1.00, 0% waste)"),
    }
    for op in ops:
        mk, col, (dx, dy), lbl = style_map[op["name"]]
        px = map_log(max(1.03, op["epsilon"]), 1, 32, bx0, bx0 + bw)
        py = map_log(max(1.03, op["kappa"]), 1, 10, by0, by0 + bh)
        if op["name"] == "1998 Dummy HT":
            py += 4
        c.marker(mk, px, py, col, lw=1.2)
        if op["name"] in ("1998 Dummy HT", "Goto/BLIS Panel", "Gen. Hyperblocking"):
            c.line(px + 2, py, px + dx - 2, py + dy + 2, lw=0.65, rgb=col)
        lbl_col = OI_VERMILION if op["name"] == "Gen. Hyperblocking" else BLACK
        c.text_box(px + dx, py + dy, lbl, size=7.4, bold=(op["name"] == "Gen. Hyperblocking"), rgb=lbl_col, pad_x=1.4, pad_y=0.9)

    x_unp = map_log(1.03, 1, 32, bx0, bx0 + bw)
    y_unp = map_log(8.0, 1, 10, by0, by0 + bh)
    y_pad = map_log(4.0, 1, 10, by0, by0 + bh)
    y_ht = map_log(1.06, 1, 10, by0, by0 + bh)
    c.line(x_unp, y_unp - 4, x_unp, y_pad + 4, lw=1.1, rgb=OI_BLUE, dash="2 2")
    c.line(x_unp, y_pad - 4, x_unp, y_ht + 4, lw=1.1, rgb=OI_BLUE, dash="2 2")
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 14, "Tile Eccentricity (epsilon)", size=9.0, align="center")
    c.text(377, by0 + bh / 2, "Bank / Row Serialization (kappa)", size=9.0, align="center", angle=90)

    c.save_and_convert("fig1_unified_contour")


# =============================================================================
# Figure 2: GPU SMEM Wavefronts (incl. CuTe/Triton) + Measured H100 GEMM N-Sweep
# =============================================================================

def make_fig2(data: dict, h100_data: dict) -> None:
    p1 = data["pillar1_gpu_smem"]
    c = EPSCanvas(720, 275)

    # --- Panel (a): Grouped bar chart of Intra-Tile SMEM Wavefront Multipliers (7 schemes) ---
    ax0, ay0, aw, ah = 54, 52, 296, 184
    c.text(ax0 + aw / 2, 253, "(a) SMEM Intra-Tile Serialization (128x128x32 fp32)", size=9.6, bold=True, align="center")

    scheme_order = [
        ("Unpadded (ld=128)", "Unpad"),
        ("Aligned Pad (ld=132)", "Pad132"),
        ("CuTe Swizzle<3,2,3>", "CuTe323"),
        ("CuTe Swizzle<3,2,7>", "CuTe327"),
        ("Composed CuTe <3,2,3>o<3,2,7>", "CompCuTe"),
        ("Dense GF(2) (nnz=10)", "DenseF2"),
        ("GF(2) Intra-Swizzle Only", "MinGF2"),
    ]
    y_max = 8.8
    for yv in [1, 2, 4, 6, 8]:
        py = map_lin(yv, 0, y_max, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}x", size=8.0, align="right")
    py1 = map_lin(1.0, 0, y_max, ay0, ay0 + ah)
    c.line(ax0, py1, ax0 + aw, py1, lw=0.9, rgb=OI_VERMILION, dash="3 2")

    grp_w = aw / len(scheme_order)
    bar_w = grp_w * 0.24
    for idx, (key, short) in enumerate(scheme_order):
        sc = p1["schemes"][key]
        gx = ax0 + idx * grp_w + grp_w * 0.12
        v_stage = sc["intra"]["kappa_a_stage"]
        v_frag = sc["intra"]["kappa_a_frag_S"]
        v_tot = sc["total_ratio_S"]
        vals = [(v_stage, OI_BLUE, BAR_EDGE), (v_frag, OI_SKY, BAR_EDGE), (v_tot, OI_GREEN, BAR_EDGE)]
        for b_i, (val, col, edge) in enumerate(vals):
            bx = gx + b_i * (bar_w + 1.0)
            bh_val = map_lin(val, 0, y_max, ay0, ay0 + ah) - ay0
            c.rect(bx, ay0, bar_w, bh_val, fill=col, stroke=edge, lw=0.45)
            if val >= 1.0:
                c.text(bx + bar_w / 2, ay0 + bh_val + 3, f"{val:.1f}", size=5.2, align="center")
        c.text(ax0 + (idx + 0.5) * grp_w, ay0 - 12, short, size=6.3, bold=(short == "MinGF2"), rgb=(OI_VERMILION if short == "MinGF2" else BLACK), align="center")

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(18, ay0 + ah / 2, "Wavefront Serialization Ratio (x Ideal)", size=9.0, align="center", angle=90)

    lx, ly = ax0 + aw - 126, ay0 + ah - 50
    c.rect(lx, ly, 120, 44, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.rect(lx + 6, ly + 31, 9, 7, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45); c.text(lx + 19, ly + 31, "A_stage Store (Transp.)", size=7.3)
    c.rect(lx + 6, ly + 18, 9, 7, fill=OI_SKY, stroke=BAR_EDGE, lw=0.45); c.text(lx + 19, ly + 18, "A_frag Load (Model S)", size=7.3)
    c.rect(lx + 6, ly + 5, 9, 7, fill=OI_GREEN, stroke=BAR_EDGE, lw=0.45); c.text(lx + 19, ly + 5, "Total Intra WF / Ideal", size=7.3)

    # --- Panel (b): Measured NVIDIA H100 FP16 Tensor-Core GEMM Throughput vs. N (Exp 6A + Prod) ---
    bx0, by0, bw, bh = 420, 52, 275, 184
    c.text(bx0 + bw / 2, 253, "(b) H100 FP16 GEMM: TMA, CUTLASS 3.x, Triton, cuBLAS", size=9.2, bold=True, align="center")

    x_min, x_max = 700.0, 8600.0
    y_min, y_max_b = 0.0, 1140.0
    for xv in [1024, 2048, 4096, 6144, 8192]:
        px = map_lin(xv, x_min, x_max, bx0, bx0 + bw)
        c.line(px, by0, px, by0 + bh, lw=0.45, rgb=GRAY_GRID)
        c.text(px, by0 - 12, str(xv), size=8.0, align="center")
    for yv in [0, 200, 400, 600, 800, 1000]:
        py = map_lin(yv, y_min, y_max_b, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}", size=8.0, align="right")

    sweep = h100_data["exp6a_tc_gemm"]
    pb_gemm = h100_data["production_baselines"]["gemm"]
    cutlass_by_n = {r["N"]: r["cutlass_128x128_warm_tflops"] for r in pb_gemm["cutlass"]["rows"]}
    triton_by_n = {r["N"]: r["warm_tflops"] for r in pb_gemm["triton_autotuned"]}

    c.clip_begin(bx0, by0, bw, bh)
    series_e6a = [
        ("unpadded_tflops", GRAY_MID, "1.5 1.5", 1.1, "plus"),
        ("tma_2wg_none_tflops", GRAY_DARK, "2.5 2", 1.25, "plus"),
        ("swizzle128_tflops", OI_PURPLE, "2 1.2", 1.35, "fillsq"),
        ("pad72_tflops", OI_ORANGE, "4 2", 1.35, "circ"),
        ("tma_2wg_128b_tflops", OI_VERMILION, "", 2.0, "fillcirc"),
        ("cublas_tflops", OI_BLUE, "3 2", 1.4, "sq"),
    ]
    for key, col, dash, lw, mk in series_e6a:
        pts = [(map_lin(r["N"], x_min, x_max, bx0, bx0 + bw), map_lin(r[key], y_min, y_max_b, by0, by0 + bh)) for r in sweep]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.9)

    for mp, col, dash, lw, mk in [
        (cutlass_by_n, OI_SKY, "", 1.6, "tri"),
        (triton_by_n, OI_GREEN, "", 1.5, "sq"),
    ]:
        pts = [(map_lin(nv, x_min, x_max, bx0, bx0 + bw), map_lin(mp[nv], y_min, y_max_b, by0, by0 + bh)) for nv in sorted(mp)]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.9)
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 18, "Square Matrix Dimension N (NVIDIA H100 Silicon)", size=9.0, align="center")
    c.text(380, by0 + bh / 2, "Achieved Throughput (TFLOPS)", size=9.0, align="center", angle=90)

    # Clear top band above y=760 (all curves <= 752 TFLOPS) -> guaranteed zero overlap
    nmax = sweep[-1]
    cu_top = nmax["cublas_tflops"]
    tr_top = triton_by_n[max(triton_by_n)]
    tw_top = nmax["tma_2wg_128b_tflops"]
    ct_top = cutlass_by_n[max(cutlass_by_n)]
    pd_top = nmax["pad72_tflops"]
    sw_top = nmax["swizzle128_tflops"]
    sw_pk = max(r["swizzle128_tflops"] for r in sweep)
    tn_top = nmax["tma_2wg_none_tflops"]
    un_top = nmax["unpadded_tflops"]
    lx2, ly2 = bx0 + 4, by0 + bh - 56
    c.rect(lx2, ly2, 267, 52, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    # Col 1
    c.line(lx2 + 4, ly2 + 42, lx2 + 17, ly2 + 42, lw=1.4, rgb=OI_BLUE, dash="3 2"); c.marker("sq", lx2 + 10.5, ly2 + 42, OI_BLUE, 0.7); c.text(lx2 + 20, ly2 + 39, f"cuBLAS (Vendor, {cu_top:.0f} TF)", size=6.0)
    c.line(lx2 + 4, ly2 + 31, lx2 + 17, ly2 + 31, lw=1.5, rgb=OI_GREEN); c.marker("sq", lx2 + 10.5, ly2 + 31, OI_GREEN, 0.7); c.text(lx2 + 20, ly2 + 28, f"Triton Auto ({tr_top:.0f} TF)", size=6.0)
    c.line(lx2 + 4, ly2 + 20, lx2 + 17, ly2 + 20, lw=2.0, rgb=OI_VERMILION); c.marker("fillcirc", lx2 + 10.5, ly2 + 20, OI_VERMILION, 0.7); c.text(lx2 + 20, ly2 + 17, f"2WG TMA Swz128 ({tw_top:.0f} TF)", size=6.0, bold=True, rgb=OI_VERMILION)
    c.line(lx2 + 4, ly2 + 9, lx2 + 17, ly2 + 9, lw=1.25, rgb=GRAY_DARK, dash="2.5 2"); c.marker("plus", lx2 + 10.5, ly2 + 9, GRAY_DARK, 0.7); c.text(lx2 + 20, ly2 + 6, f"2WG TMA None ({tn_top:.0f} TF)", size=6.0)
    # Col 2
    c2 = lx2 + 135
    c.line(c2, ly2 + 42, c2 + 13, ly2 + 42, lw=1.6, rgb=OI_SKY); c.marker("tri", c2 + 6.5, ly2 + 42, OI_SKY, 0.7); c.text(c2 + 16, ly2 + 39, f"CUTLASS 128x128 ({ct_top:.0f})", size=6.0, rgb=BLACK)
    c.line(c2, ly2 + 31, c2 + 13, ly2 + 31, lw=1.35, rgb=OI_ORANGE, dash="4 2"); c.marker("circ", c2 + 6.5, ly2 + 31, OI_ORANGE, 0.7); c.text(c2 + 16, ly2 + 28, f"Aligned Pad ld=72 ({pd_top:.0f})", size=6.0)
    c.line(c2, ly2 + 20, c2 + 13, ly2 + 20, lw=1.35, rgb=OI_PURPLE, dash="2 1.2"); c.marker("fillsq", c2 + 6.5, ly2 + 20, OI_PURPLE, 0.7); c.text(c2 + 16, ly2 + 17, f"1WG SW Swz128 ({sw_top:.0f}; pk {sw_pk:.0f})", size=6.0)
    c.line(c2, ly2 + 9, c2 + 13, ly2 + 9, lw=1.1, rgb=GRAY_MID, dash="1.5 1.5"); c.marker("plus", c2 + 6.5, ly2 + 9, GRAY_MID, 0.7); c.text(c2 + 16, ly2 + 6, f"Unpadded ({un_top:.0f})", size=6.0)

    c.save_and_convert("fig2_gpu_stages")


# =============================================================================
# Figure 3: Cycle-Accurate DRAMsim3 HBM Replay (1-Ch & 8-Ch vs Practitioner Baselines)
# =============================================================================

def make_fig3(dram_data: dict) -> None:
    c = EPSCanvas(720, 294)

    gm1 = dram_data["gemv_mean_2048_4096_8192"]
    kv1 = dram_data["paged_kv_cache_L4096"]
    st8 = dram_data["multi_channel_8ch_stack"]
    gm8 = st8["gemv_mean_2048_4096_8192"]
    kv8 = st8["paged_kv_cache_L4096"]

    # --- Panel (a): 1-Channel DRAMsim3 FR-FCFS & FIFO Bandwidth (% of 16 GB/s Peak) ---
    ax0, ay0, aw, ah = 54, 48, 295, 182
    c.text(ax0 + aw / 2, 274, "(a) 1-Ch HBM2 DRAMsim3 BW (% of 16 GB/s)", size=9.6, bold=True, align="center")

    # 1-line horizontal legend above Panel (a) frame
    c.rect(ax0 + 22, ay0 + ah + 8, 9, 7, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45)
    c.text(ax0 + 34, ay0 + ah + 8, "FR-FCFS (Out-of-Order)", size=7.4)
    c.rect(ax0 + 158, ay0 + ah + 8, 9, 7, fill=OI_SKY, stroke=BAR_EDGE, lw=0.45)
    c.text(ax0 + 170, ay0 + ah + 8, "FIFO (In-Order)", size=7.4)

    slot_w = aw / 9.0
    for idx_ht in (4, 8):
        c.rect(ax0 + idx_ht * slot_w + 1.0, ay0 + 0.5, slot_w - 2.0, ah - 1.0, fill=HILITE_BAND, stroke=None)

    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}%", size=8.0, align="right")

    bars_1ch = [
        ("Sep", gm1["Separate W+S"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Separate W+S"]["fifo"]["pct_of_16gbps_peak"], False),
        ("1DBDL", gm1["Single-Array BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Single-Array BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("WavBDL", gm1["Wave-Striped BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Wave-Striped BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("Nat1KB", gm1["Natural 1KB Row-BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Natural 1KB Row-BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("HT-G", gm1["Coupled Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Coupled Hyperblocking"]["fifo"]["pct_of_16gbps_peak"], True),
        ("Contig", kv1["Contiguous Strided KV"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Contiguous Strided KV"]["fifo"]["pct_of_16gbps_peak"], False),
        ("4KBClr", kv1["Bank-Colored 4KB PagedAttn"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-Colored 4KB PagedAttn"]["fifo"]["pct_of_16gbps_peak"], False),
        ("1KBXOR", kv1["Bank-XOR 1KB Sub-Paged KV"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-XOR 1KB Sub-Paged KV"]["fifo"]["pct_of_16gbps_peak"], False),
        ("HT-KV", kv1["Bank-Partitioned KV Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-Partitioned KV Hyperblocking"]["fifo"]["pct_of_16gbps_peak"], True),
    ]
    sep_x = ax0 + aw * (5.0 / 9.0)
    c.line(sep_x, ay0, sep_x, ay0 + ah, lw=0.8, rgb=SLATE_LIGHT, dash="3 2")
    c.text(ax0 + aw * (2.5 / 9.0), ay0 + ah - 12, "INT4 GEMV", size=8.0, bold=True, align="center", rgb=BLACK)
    c.text(ax0 + aw * (7.0 / 9.0), ay0 + ah - 12, "Paged KV-Cache", size=8.0, bold=True, align="center", rgb=BLACK)

    bw_p = slot_w * 0.34
    for i, (lbl, v_fr, v_fi, is_ht) in enumerate(bars_1ch):
        gx = ax0 + i * slot_w + slot_w * 0.13
        h_fr = map_lin(v_fr, 0, 118, ay0, ay0 + ah) - ay0
        h_fi = map_lin(v_fi, 0, 118, ay0, ay0 + ah) - ay0
        c.rect(gx, ay0, bw_p, h_fr, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45)
        c.rect(gx + bw_p + 0.8, ay0, bw_p, h_fi, fill=OI_SKY, stroke=BAR_EDGE, lw=0.45)
        c.text(gx + bw_p / 2, ay0 + h_fr + 3, f"{v_fr:.0f}", size=5.6, bold=is_ht, align="center")
        c.text(gx + bw_p * 1.5 + 0.8, ay0 + h_fi + 3, f"{v_fi:.0f}", size=5.4, bold=is_ht, align="center")
        c.text(ax0 + (i + 0.5) * slot_w, ay0 - 12, lbl, size=5.9, bold=is_ht, rgb=(OI_BLUE if is_ht else BLACK), align="center")

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(16, ay0 + ah / 2, "Achieved HBM Bus BW (% Peak)", size=9.0, align="center", angle=90)

    # --- Panel (b): 8-Channel DRAMsim3 Stack Bandwidth (rorababgchco vs rochrababgco FR-FCFS) ---
    bx0, by0, bw, bh = 418, 48, 282, 182
    c.text(bx0 + bw / 2, 274, "(b) 8-Ch HBM2 Stack (% of 128 GB/s FR-FCFS)", size=9.6, bold=True, align="center")

    # 1-line horizontal legend above Panel (b) frame
    c.rect(bx0 + 12, by0 + bh + 8, 9, 7, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45)
    c.text(bx0 + 24, by0 + bh + 8, "rorababgchco (Fine Ch.)", size=7.2)
    c.rect(bx0 + 140, by0 + bh + 8, 9, 7, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.45)
    c.text(bx0 + 152, by0 + bh + 8, "rochrababgco (Coarse PIM)", size=7.2)

    slot_w2 = bw / 9.0
    for idx_ht in (4, 8):
        c.rect(bx0 + idx_ht * slot_w2 + 1.0, by0 + 0.5, slot_w2 - 2.0, bh - 1.0, fill=HILITE_BAND, stroke=None)

    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}%", size=8.0, align="right")

    bars_8ch = [
        ("Sep", gm8["Separate W+S"]["frfcfs_8ch"]["pct_of_peak"], gm8["Separate W+S"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("1DBDL", gm8["Single-Array BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Single-Array BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("WavBDL", gm8["Wave-Striped BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Wave-Striped BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("Nat1KB", gm8["Natural 1KB Row-BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Natural 1KB Row-BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("HT-G", gm8["Coupled Hyperblocking"]["frfcfs_8ch"]["pct_of_peak"], gm8["Coupled Hyperblocking"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], True),
        ("Contig", kv8["Contiguous Strided KV"]["frfcfs_8ch"]["pct_of_peak"], kv8["Contiguous Strided KV"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("4KBClr", kv8["Bank-Colored 4KB PagedAttn"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-Colored 4KB PagedAttn"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("1KBXOR", kv8["Bank-XOR 1KB Sub-Paged KV"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-XOR 1KB Sub-Paged KV"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("HT-KV", kv8["Bank-Partitioned KV Hyperblocking"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-Partitioned KV Hyperblocking"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], True),
    ]
    sep_x2 = bx0 + bw * (5.0 / 9.0)
    c.line(sep_x2, by0, sep_x2, by0 + bh, lw=0.8, rgb=SLATE_LIGHT, dash="3 2")
    c.text(bx0 + bw * (2.5 / 9.0), by0 + bh - 12, "INT4 GEMV", size=8.0, bold=True, align="center", rgb=BLACK)
    c.text(bx0 + bw * (7.0 / 9.0), by0 + bh - 12, "Paged KV-Cache", size=8.0, bold=True, align="center", rgb=BLACK)

    bw_p2 = slot_w2 * 0.34
    for i, (lbl, v_ro, v_ch, is_ht) in enumerate(bars_8ch):
        gx = bx0 + i * slot_w2 + slot_w2 * 0.13
        h_ro = map_lin(v_ro, 0, 118, by0, by0 + bh) - by0
        h_ch = map_lin(v_ch, 0, 118, by0, by0 + bh) - by0
        c.rect(gx, by0, bw_p2, h_ro, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45)
        c.rect(gx + bw_p2 + 0.8, by0, bw_p2, h_ch, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.45)
        c.text(gx + bw_p2 / 2, by0 + h_ro + 3, f"{v_ro:.0f}", size=5.6, bold=is_ht, align="center")
        c.text(gx + bw_p2 * 1.5 + 0.8, by0 + h_ch + 3, f"{v_ch:.0f}", size=5.4, bold=is_ht, align="center")
        c.text(bx0 + (i + 0.5) * slot_w2, by0 - 12, lbl, size=5.8, bold=is_ht, rgb=(OI_BLUE if is_ht else BLACK), align="center")

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(380, by0 + bh / 2, "8-Ch Stack BW (% Peak)", size=9.0, align="center", angle=90)

    c.save_and_convert("fig3_hbm_pim_llm")


# =============================================================================
# Figure 4: Measured H100 MoE Equal-Shape Controls + Multi-GPU M_crit Shift
# =============================================================================

def make_fig4(data: dict, t4_data: dict, a100_data: dict, h100_data: dict) -> None:
    c = EPSCanvas(720, 275)

    # --- Panel (a): Measured NVIDIA H100 MoE Kernel Latency vs M_e ---
    ax0, ay0, aw, ah = 54, 48, 290, 184
    c.text(ax0 + aw / 2, 250, "(a) Measured H100 MoE Latency & 64x64 Controls", size=9.6, bold=True, align="center")

    x_lo, x_hi = 7.0, 1180.0
    for xv in [8, 16, 32, 64, 128, 256, 512, 1024]:
        px = map_log(xv, x_lo, x_hi, ax0, ax0 + aw)
        c.line(px, ay0, px, ay0 + ah, lw=0.45, rgb=GRAY_GRID)
        c.text(px, ay0 - 12, str(xv), size=7.6, align="center")
    y_lo, y_hi = 0.04, 0.275
    for yv in [0.05, 0.10, 0.15, 0.20, 0.25]:
        py = map_lin(yv, y_lo, y_hi, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv:.2f}", size=7.8, align="right")

    rows_h100 = h100_data["exp4_moe_ragged"]["rows"]
    m_hat_h100 = data["pillar0_calibration_sensitivity"]["multi_gpu_prospective_calibration"]["gpus"]["h100"]["m_crit_prospective"]
    m_emp_h100 = h100_data["exp4_moe_ragged"]["empirical_m_crit"]

    c.clip_begin(ax0, ay0, aw, ah)
    for key, col, dash, lw, mk in [
        ("full_pad128_ms", OI_ORANGE, "3 2", 1.25, "plus"),
        ("packed_unswizzled_ms", OI_PURPLE, "2 2", 1.2, "tri"),
        ("unpacked_64x64_ms", OI_GREEN, "4 2", 1.2, "circ"),
        ("always_hb_ms", OI_BLUE, "5 2", 1.3, "circ"),
        ("unpacked_ms", GRAY_DARK, "", 1.25, "sq"),
    ]:
        pts = [(map_log(r["M_e"], x_lo, x_hi, ax0, ax0 + aw), map_lin(r[key], y_lo, y_hi, ay0, ay0 + ah)) for r in rows_h100]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.8)

    pts_gui = [
        (
            map_log(r["M_e"], x_lo, x_hi, ax0, ax0 + aw),
            map_lin(r["unpacked_ms"] if r["M_e"] < m_hat_h100 else r["always_hb_ms"], y_lo, y_hi, ay0, ay0 + ah),
        )
        for r in rows_h100
    ]
    c.polyline(pts_gui, lw=2.05, rgb=OI_VERMILION)
    for px, py in pts_gui:
        c.marker("fillcirc", px, py, OI_VERMILION)

    emp_x = map_log(m_emp_h100, x_lo, x_hi, ax0, ax0 + aw)
    hat_x = map_log(m_hat_h100, x_lo, x_hi, ax0, ax0 + aw)
    c.line(hat_x, ay0, hat_x, ay0 + ah, lw=1.0, rgb=OI_VERMILION, dash="4 2")
    c.line(emp_x, ay0, emp_x, ay0 + ah, lw=0.85, rgb=GRAY_DARK, dash="2 2")
    c.text(hat_x - 3, map_lin(0.202, y_lo, y_hi, ay0, ay0 + ah), f"Prosp={m_hat_h100}", size=7.2, bold=True, align="right", rgb=OI_VERMILION)
    c.text(emp_x + 3, map_lin(0.218, y_lo, y_hi, ay0, ay0 + ah), f"Emp={m_emp_h100}", size=7.2, align="left", rgb=GRAY_DARK)
    c.clip_end()

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 16, "Dynamic Expert Token Count M_e (log scale, H100)", size=8.8, align="center")
    c.text(16, ay0 + ah / 2, "Measured H100 Kernel Latency (ms)", size=8.8, align="center", angle=90)

    # Clear band between Full-Pad-128 (0.241 ms) and 64x64 curves (<= 0.103 ms) for M_e in [8..128]
    lx, ly = ax0 + 6, ay0 + 58
    c.rect(lx, ly, 142, 78, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.line(lx + 6, ly + 68, lx + 22, ly + 68, lw=1.25, rgb=OI_ORANGE, dash="3 2"); c.text(lx + 26, ly + 65, "Full-Pad-128 (128x128)", size=7.0)
    c.line(lx + 6, ly + 56, lx + 22, ly + 56, lw=1.2, rgb=OI_PURPLE, dash="2 2"); c.text(lx + 26, ly + 53, "Pack-Unsw (64x64)", size=7.0)
    c.line(lx + 6, ly + 44, lx + 22, ly + 44, lw=1.2, rgb=OI_GREEN, dash="4 2"); c.text(lx + 26, ly + 41, "Unpacked (64x64)", size=7.0)
    c.line(lx + 6, ly + 32, lx + 22, ly + 32, lw=1.25, rgb=GRAY_DARK); c.text(lx + 26, ly + 29, "Unpacked (16x64)", size=7.0)
    c.line(lx + 6, ly + 20, lx + 22, ly + 20, lw=1.3, rgb=OI_BLUE, dash="5 2"); c.text(lx + 26, ly + 17, "Always-HB (64x64)", size=7.0)
    cal_h100 = data["pillar0_calibration_sensitivity"]["multi_gpu_prospective_calibration"]["gpus"]["h100"]
    c.line(lx + 6, ly + 8, lx + 22, ly + 8, lw=2.05, rgb=OI_VERMILION); c.text(lx + 26, ly + 5, f"M_crit-Guided ({cal_h100['heldout_accuracy']}, {cal_h100['heldout_mean_regret_pct']:.1f}% reg)", size=6.8, bold=True, rgb=OI_VERMILION)

    # --- Panel (b): End-to-End Decoder + Top-2 Skewed MoE Layer Latency (Exp 8, H100 FP16 TC) ---
    bx0, by0, bw, bh = 420, 48, 275, 184
    c.text(bx0 + bw / 2, 250, "(b) E2E Decoder + Top-2 MoE (Exp 8, H100 FP16)", size=9.2, bold=True, align="center")

    e8_a = {r["B_tok"]: r for r in a100_data["production_baselines"]["exp8_e2e_decoder_moe"]["rows"]}
    e8_h = {r["B_tok"]: r for r in h100_data["production_baselines"]["exp8_e2e_decoder_moe"]["rows"]}
    b_toks = [16, 32, 64, 128, 256, 512, 1024]
    y_min_e8, y_max_e8 = 0.35, 0.66
    for yv in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        py = map_lin(yv, y_min_e8, y_max_e8, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv:.2f}", size=7.6, align="right")

    x_map_b = [bx0 + bw * (0.08 + 0.84 * i / (len(b_toks) - 1)) for i in range(len(b_toks))]
    for i, b in enumerate(b_toks):
        c.line(x_map_b[i], by0, x_map_b[i], by0 + bh, lw=0.4, rgb=GRAY_GRID)
        c.text(x_map_b[i], by0 - 12, str(b), size=7.6, align="center")

    e8_series = [
        (e8_h, "hb_always_unpacked", OI_ORANGE, "4 2", 1.45, "sq"),
        (e8_h, "triton_grouped_moe", OI_SKY, "3 2", 1.45, "diam"),
        (e8_h, "cutlass_grouped_moe", OI_GREEN, "5 2", 1.55, "tri"),
        (e8_h, "hb_always_hb", OI_BLUE, "", 1.55, "circ"),
        (e8_h, "hb_guided_hybrid", OI_VERMILION, "", 2.0, "fillcirc"),
    ]
    c.clip_begin(bx0, by0, bw, bh)
    for mp, key, col, dash, lw, mk in e8_series:
        pts = [(x_map_b[i], map_lin(mp[b][key]["warm_ms"], y_min_e8, y_max_e8, by0, by0 + bh)) for i, b in enumerate(b_toks)]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.85)
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 16, "Batch Tokens B_tok (Top-2 Zipf Routing, E=8, K=2048, N=1408)", size=8.4, align="center")
    c.text(378, by0 + bh / 2, "End-to-End Layer Time (ms)", size=8.8, align="center", angle=90)

    # Clear top-left band above 0.46 ms (curves stay <= 0.45 ms for B<=256 and PyTorch eager is ~0.88 ms off-scale)
    sp_a_py = a100_data["production_baselines"]["exp8_e2e_decoder_moe"]["summary_geomeans_ge64"]["guided_vs_pytorch_eager_warm"]["geomean"]
    sp_h_py = h100_data["production_baselines"]["exp8_e2e_decoder_moe"]["summary_geomeans_ge64"]["guided_vs_pytorch_eager_warm"]["geomean"]
    lx2, ly2 = bx0 + 5, by0 + bh - 67
    c.rect(lx2, ly2, 198, 62, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.line(lx2 + 5, ly2 + 54, lx2 + 19, ly2 + 54, lw=1.45, rgb=OI_ORANGE, dash="4 2"); c.marker("sq", lx2 + 12, ly2 + 54, OI_ORANGE, 0.7); c.text(lx2 + 23, ly2 + 51, "Always-Unpacked (16x64)", size=6.4)
    c.line(lx2 + 5, ly2 + 43, lx2 + 19, ly2 + 43, lw=1.55, rgb=OI_BLUE); c.marker("circ", lx2 + 12, ly2 + 43, OI_BLUE, 0.7); c.text(lx2 + 23, ly2 + 40, "Always-HB (64x64)", size=6.4)
    c.line(lx2 + 5, ly2 + 32, lx2 + 19, ly2 + 32, lw=2.0, rgb=OI_VERMILION); c.marker("fillcirc", lx2 + 12, ly2 + 32, OI_VERMILION, 0.7); c.text(lx2 + 23, ly2 + 29, f"M_crit-Guided (PyTorch {sp_h_py:.2f}x; A100 {sp_a_py:.2f}x)", size=6.4, bold=True, rgb=OI_VERMILION)
    c.line(lx2 + 5, ly2 + 21, lx2 + 19, ly2 + 21, lw=1.45, rgb=OI_SKY, dash="3 2"); c.marker("diam", lx2 + 12, ly2 + 21, OI_SKY, 0.7); c.text(lx2 + 23, ly2 + 18, "Triton Grouped (0.99x H100 / 0.97x A100)", size=6.3)
    c.line(lx2 + 5, ly2 + 10, lx2 + 19, ly2 + 10, lw=1.55, rgb=OI_GREEN, dash="5 2"); c.marker("tri", lx2 + 12, ly2 + 10, OI_GREEN, 0.7); c.text(lx2 + 23, ly2 + 7, "CUTLASS Grouped (0.91x H100 / 0.89x A100)", size=6.3)
    c.text(bx0 + bw - 5, by0 + bh - 10, "PyTorch Eager off-scale (~0.88 ms)", size=6.2, align="right", rgb=GRAY_DARK)

    c.save_and_convert("fig4_npu_moe_ragged")


def main() -> None:
    data = json.loads(SIM_JSON.read_text())
    dram_data = json.loads(DRAM_JSON.read_text())
    t4_data = json.loads(T4_JSON.read_text())
    a100_data = json.loads(A100_JSON.read_text())
    h100_data = json.loads(H100_JSON.read_text())
    make_fig1(data)
    make_fig2(data, h100_data)
    make_fig3(dram_data)
    make_fig4(data, t4_data, a100_data, h100_data)


if __name__ == "__main__":
    main()
