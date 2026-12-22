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
import re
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


SYM_MAP = {"{eps}": "e", "{kappa}": "k", "{rho}": "r"}
SYM_RE = re.compile(r"(\{(?:eps|kappa|rho)\})")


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
            "/FSym { /Symbol findfont exch scalefont setfont } def",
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
        if SYM_RE.search(txt):
            runs = [(p in SYM_MAP, SYM_MAP.get(p, p)) for p in SYM_RE.split(txt) if p]
            width_parts = ["0"]
            draw_parts = []
            for is_sym, seg in runs:
                esc = ps_escape(seg)
                seg_font = "FSym" if is_sym else font_cmd
                width_parts.append(f"{size:.1f} {seg_font} ({esc}) stringwidth pop add")
                if is_sym and bold:
                    draw_parts.append(
                        f"{size:.1f} FSym gsave {size * 0.028:.2f} 0 rmoveto ({esc}) show grestore ({esc}) show"
                    )
                else:
                    draw_parts.append(f"{size:.1f} {seg_font} ({esc}) show")
            align_op = {"left": "pop", "center": "-2 div 0 rmoveto", "right": "neg 0 rmoveto"}[align]
            body = f"{' '.join(width_parts)} {align_op} {' '.join(draw_parts)}"
            if abs(angle) > 0.1:
                self.cmds.append(
                    f"gsave {x:.2f} {y:.2f} translate {angle:.1f} rotate 0 0 moveto {body} grestore"
                )
            else:
                self.cmds.append(f"{x:.2f} {y:.2f} moveto {body}")
            return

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
             "-dPDFSETTINGS=/prepress", "-dEmbedAllFonts=true",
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
# Figure 1: Analytical 1998 CCM* Surface + Analytical Cost Surface J*
# =============================================================================

def make_fig1(data: dict) -> None:
    p0 = data["pillar0_ccm_and_unified_j"]
    c = EPSCanvas(720, 275)

    # --- Panel (a): 1998 CCM*(eps, rho) on log-log [1, 256] x [1, 256] ---
    ax0, ay0, aw, ah = 54, 44, 275, 196
    c.text(ax0 + aw / 2, 256, "(a) Miss-Ratio Surface CCM*({eps}, {rho}) (N = 128-512)", size=10.0, bold=True, align="center")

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
        px = map_log(min(256.0, max(1.06, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.06, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("sq", px, py, GRAY_DARK, lw=0.85)
    for pt in p0["lrw_sample"]:
        px = map_log(min(256.0, max(1.06, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.06, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("circ", px, py, OI_BLUE, lw=0.85)
    for pt in p0["tss_sample"]:
        px = map_log(min(256.0, max(1.06, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.06, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("plus", px, py, OI_ORANGE, lw=0.95)

    hx = map_log(1.05, 1, 256, ax0, ax0 + aw)
    hy_98 = map_log(4.0, 1, 256, ay0, ay0 + ah)
    c.text_box(hx + 8, hy_98 - 2, "HB-98 (1.25)", size=7.8, bold=True, rgb=OI_VERMILION, pad_x=1.4, pad_y=0.9)
    c.marker("fillcirc", hx + 2, hy_98, OI_VERMILION)
    c.clip_end()

    for tgt, lbl_str, col_lbl in (
        (1.25, "1.25", OI_VERMILION),
        (1.75, "1.75", CONTOUR_TEXT),
        (3.0, "3.0", CONTOUR_TEXT),
        (6.0, "6.0", CONTOUR_TEXT),
    ):
        s = math.sqrt(tgt)
        e_diag = (s + math.sqrt(s * s - 1.0)) ** 2
        lx_c = map_log(e_diag, 1, 256, ax0, ax0 + aw) - 7
        ly_c = map_log(e_diag, 1, 256, ay0, ay0 + ah) - 2
        c.text_box(lx_c, ly_c, lbl_str, size=7.2, rgb=col_lbl, pad_x=1.4, pad_y=0.9)

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 14, "Tile Eccentricity ({eps})", size=9.0, align="center")
    c.text(18, ay0 + ah / 2, "Inverse Working Set ({rho})", size=9.0, align="center", angle=90)

    lx, ly, lw_b, lh_b = ax0 + aw - 104, ay0 + ah - 68, 98, 62
    c.rect(lx, ly, lw_b, lh_b, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.marker("sq", lx + 12, ly + 50, GRAY_DARK); c.text(lx + 22, ly + 47, "ESS (mean 5.47)", size=7.8)
    c.marker("circ", lx + 12, ly + 36, OI_BLUE); c.text(lx + 22, ly + 33, "LRW (mean 1.40)", size=7.8)
    c.marker("plus", lx + 12, ly + 22, OI_ORANGE); c.text(lx + 22, ly + 19, "TSS (mean 1.30)", size=7.8)
    c.marker("fillcirc", lx + 12, ly + 9, OI_VERMILION); c.text(lx + 22, ly + 6, "HB-98 (fixed 1.25)", size=7.8)

    # --- Panel (b): Analytical Cost Surface J*(epsilon, kappa) ---
    bx0, by0, bw, bh = 415, 44, 275, 196
    c.text(bx0 + bw / 2, 256, "(b) Diagnostic Cost Surface J*({eps}, {kappa})", size=10.0, bold=True, align="center")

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
            idx_lbl = int(len(pts) * 0.88) if j_tgt <= 1.26 else (int(len(pts) * 0.78) if j_tgt <= 1.5 else len(pts) // 2)
            mid_pt = pts[idx_lbl]
            c.text_box(mid_pt[0] + 2, mid_pt[1] + 3, f"J*={j_tgt:g}", size=7.2, rgb=CONTOUR_TEXT, pad_x=1.4, pad_y=0.9)

    ops = p0["unified_operating_points"]
    style_map = {
        "Unpadded PoT": ("fillsq", GRAY_DARK, (8, -11), "Unpadded PoT (J*=4.50; GPU: 3.42-3.59x)"),
        "Aligned Pad (ld=132)": ("fillsq", OI_ORANGE, (8, -2), "Aligned Pad (J*=2.51, 3.0% waste)"),
        "1998 Dummy HT": ("tri", OI_PURPLE, (20, 62), "Dummy-Padded HB (J*=1.09, 25% waste)"),
        "Goto/BLIS Panel": ("circ", OI_GREEN, (22, 2), "Goto/BLIS Panel (J*=1.03)"),
        "Gen. Hyperblocking": ("fillcirc", OI_VERMILION, (20, 16), "Gen. HB (J*=1.00, 0% waste)"),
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
    c.line(x_unp, y_unp - 4, x_unp, y_pad + 4, lw=0.85, rgb=SLATE_LIGHT, dash="2 2")
    c.line(x_unp, y_pad - 4, x_unp, y_ht + 9, lw=0.85, rgb=SLATE_LIGHT, dash="2 2")
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 14, "Tile Eccentricity ({eps})", size=9.0, align="center")
    c.text(377, by0 + bh / 2, "Bank Serialization ({kappa})", size=9.0, align="center", angle=90)

    c.save_and_convert("fig1_unified_contour")


# =============================================================================
# Figure 2: GPU SMEM Wavefronts (incl. CuTe/Triton) + Measured H100 GEMM N-Sweep
# =============================================================================

def make_fig2(data: dict, h100_data: dict) -> None:
    p1 = data["pillar1_gpu_smem"]
    c = EPSCanvas(720, 430)

    # Top row: y=250..394 (h=144); Bottom row: y=42..186 (h=144)
    # --- Panel (a): Grouped bar chart of Intra-Tile SMEM Wavefront Multipliers ---
    ax0, ay0, aw, ah = 52, 252, 296, 144
    c.text(ax0 + aw / 2, 412, "(a) SMEM Intra-Tile Serialization (128x128x32 FP32)", size=9.2, bold=True, align="center")

    scheme_order = [
        ("Unpadded (ld=128)", "Unpad"),
        ("Aligned Pad (ld=132)", "Pad132"),
        ("CuTe Swizzle<3,2,3>", "CuTe323"),
        ("CuTe Swizzle<3,2,7>", "CuTe327"),
        ("Composed CuTe <3,2,3>o<3,2,7>", "CompCuTe"),
        ("Dense GF(2) (nnz=10)", "DenseF2"),
        ("GF(2) Intra-Swizzle Only", "MinGF2"),
    ]
    y_max = 8.9
    for yv in [1, 2, 4, 6, 8]:
        py = map_lin(yv, 0, y_max, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}x", size=7.6, align="right")
    py1 = map_lin(1.0, 0, y_max, ay0, ay0 + ah)
    c.line(ax0, py1, ax0 + aw, py1, lw=0.85, rgb=OI_VERMILION, dash="3 2")

    grp_w = aw / len(scheme_order)
    bar_w = grp_w * 0.24
    for idx, (key, short) in enumerate(scheme_order):
        sc = p1["schemes"][key]
        gx = ax0 + idx * grp_w + grp_w * 0.12
        vals = [
            (sc["intra"]["kappa_a_stage"], OI_BLUE),
            (sc["intra"]["kappa_a_frag_S"], OI_SKY),
            (sc["total_ratio_S"], OI_GREEN),
        ]
        for b_i, (val, col) in enumerate(vals):
            bx = gx + b_i * (bar_w + 1.0)
            bh_val = map_lin(val, 0, y_max, ay0, ay0 + ah) - ay0
            c.rect(bx, ay0, bar_w, bh_val, fill=col, stroke=BAR_EDGE, lw=0.45)
            if val >= 1.0:
                c.text(bx + bar_w / 2, ay0 + bh_val + 2.5, f"{val:.1f}", size=5.0, align="center")
        c.text(ax0 + (idx + 0.5) * grp_w, ay0 - 11, short, size=6.1, bold=(short == "MinGF2"),
               rgb=(OI_VERMILION if short == "MinGF2" else BLACK), align="center")

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(17, ay0 + ah / 2, "Wavefront Ratio (x Ideal)", size=8.6, align="center", angle=90)

    lx, ly = ax0 + aw - 122, ay0 + ah - 45
    c.rect(lx, ly, 117, 41, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.rect(lx + 5, ly + 29, 8, 6.5, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45); c.text(lx + 16, ly + 29, "A_stage Store (Transp.)", size=6.9)
    c.rect(lx + 5, ly + 17, 8, 6.5, fill=OI_SKY, stroke=BAR_EDGE, lw=0.45); c.text(lx + 16, ly + 17, "A_frag Load (Model S)", size=6.9)
    c.rect(lx + 5, ly + 5, 8, 6.5, fill=OI_GREEN, stroke=BAR_EDGE, lw=0.45); c.text(lx + 16, ly + 5, "Total Intra WF / Ideal", size=6.9)

    # --- Panel (b): Static SASS LOP3 vs. nnz(F) across Strata ---
    bx0, by0, bw, bh = 418, 252, 278, 144
    c.text(bx0 + bw / 2, 412, "(b) H100 Static LOP3 Count vs. nnz(F) (SASS)", size=9.2, bold=True, align="center")

    sass_k = h100_data["sass_summary"]["kernels"]
    def get_param_lop3(c5: int, c9: int, c10: int, c11: int) -> int:
        pat = f"ILi{c5}ELi{c9}ELi{c10}ELi{c11}EE"
        for k, v in sass_k.items():
            if "fp32_gemm_gf2_param_kernel" in k and pat in k:
                return int(v["LOP3"])
        return 0
    def get_sec4_lop3(mode: int) -> int:
        pat = f"fp32_gemm_128x128_kernelILi{mode}ELb0EE"
        for k, v in sass_k.items():
            if pat in k:
                return int(v["LOP3"])
        return 0

    lop_cats = [
        ("CuTe327\n(3)", get_param_lop3(0, 1, 2, 4), get_sec4_lop3(6)),
        ("Min-F2\n(4)", get_param_lop3(1, 1, 2, 4), get_sec4_lop3(3)),
        ("Alt4\n(4)", get_param_lop3(1, 4, 2, 1), None),
        ("F2-5\n(5)", get_param_lop3(1, 5, 2, 1), None),
        ("F2-6\n(6)", get_param_lop3(1, 5, 3, 1), None),
        ("CompCT\n(6)", None, get_sec4_lop3(8)),
        ("Med-F2\n(7)", get_param_lop3(3, 3, 5, 4), get_sec4_lop3(9)),
        ("F2-8\n(8)", get_param_lop3(3, 7, 3, 1), None),
        ("F2-9\n(9)", get_param_lop3(7, 7, 3, 1), None),
        ("Dense\n(10)", get_param_lop3(7, 7, 5, 3), get_sec4_lop3(7)),
    ]
    y_max_lop = 122.0
    for yv in [20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, y_max_lop, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, str(yv), size=7.6, align="right")

    cw = bw / len(lop_cats)
    bw_l = cw * 0.34
    for i, (lbl, v_hoist, v_sec4) in enumerate(lop_cats):
        cx = bx0 + (i + 0.5) * cw
        if v_hoist is not None and v_sec4 is not None:
            bh1 = map_lin(v_hoist, 0, y_max_lop, by0, by0 + bh) - by0
            bh2 = map_lin(v_sec4, 0, y_max_lop, by0, by0 + bh) - by0
            c.rect(cx - bw_l - 0.5, by0, bw_l, bh1, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.4)
            c.rect(cx + 0.5, by0, bw_l, bh2, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.4)
            c.text(cx - bw_l / 2 - 0.5, by0 + bh1 + 2.5, str(v_hoist), size=5.1, align="center")
            c.text(cx + bw_l / 2 + 0.5, by0 + bh2 + 2.5, str(v_sec4), size=5.1, align="center")
        elif v_hoist is not None:
            bh1 = map_lin(v_hoist, 0, y_max_lop, by0, by0 + bh) - by0
            c.rect(cx - bw_l / 2, by0, bw_l, bh1, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.4)
            c.text(cx, by0 + bh1 + 2.5, str(v_hoist), size=5.1, align="center")
        elif v_sec4 is not None:
            bh2 = map_lin(v_sec4, 0, y_max_lop, by0, by0 + bh) - by0
            c.rect(cx - bw_l / 2, by0, bw_l, bh2, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.4)
            c.text(cx, by0 + bh2 + 2.5, str(v_sec4), size=5.1, align="center")
        lines_lbl = lbl.split("\n")
        c.text(cx, by0 - 9.5, lines_lbl[0], size=5.6, align="center")
        c.text(cx, by0 - 16.5, lines_lbl[1], size=5.5, align="center", rgb=GRAY_DARK)

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(381, by0 + bh / 2, "Static SASS LOP3 Ops", size=8.6, align="center", angle=90)
    lx_b, ly_b = bx0 + 5, by0 + bh - 26
    c.rect(lx_b, ly_b, 206, 22, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.rect(lx_b + 5, ly_b + 12, 8, 6, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.4); c.text(lx_b + 16, ly_b + 12, "Hoisted (param.)", size=6.5)
    c.rect(lx_b + 98, ly_b + 12, 8, 6, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.4); c.text(lx_b + 109, ly_b + 12, "Unhoisted", size=6.5)
    c.text(lx_b + 5, ly_b + 2.5, "CuTe<3,2,7> / leg. Triton 3.2 fails LDS.32 (64 ld conf.)", size=5.9, rgb=OI_VERMILION)

    # --- Panel (c): H100 FP32 GEMM vs. nnz(F) across ALL 672 Solutions ---
    cx0, cy0, cw_p, ch_p = 52, 42, 296, 144
    c.text(cx0 + cw_p / 2, 202, "(c) H100 FP32 GEMM Across All 672 GF(2) Solutions", size=9.2, bold=True, align="center")

    r2 = h100_data["rev2_probe"]
    all672 = r2["gf2_all_672_n2048"]
    strata = r2["gf2_nnz_strata"]
    sec4_map = {r["label"]: r for r in h100_data["sec4_probe"]["exp1_sec4_variants"]}

    x_nnz0, x_nnz1 = 2.5, 10.6
    y_tf0, y_tf1 = 17.5, 44.5
    for xv in [3, 4, 5, 6, 7, 8, 9, 10]:
        px = map_lin(xv, x_nnz0, x_nnz1, cx0, cx0 + cw_p)
        c.line(px, cy0, px, cy0 + ch_p, lw=0.45, rgb=GRAY_GRID)
        c.text(px, cy0 - 11, str(xv), size=7.6, align="center")
    for yv in [20, 25, 30, 35, 40]:
        py = map_lin(yv, y_tf0, y_tf1, cy0, cy0 + ch_p)
        c.line(cx0, py, cx0 + cw_p, py, lw=0.45, rgb=GRAY_GRID)
        c.text(cx0 - 5, py - 3, f"{yv}", size=7.6, align="right")

    c.clip_begin(cx0, cy0, cw_p, ch_p)
    # 1) All 672 solutions in uniform packed hoisted kernel (N=2048)
    by_nnz_672: dict[int, list[float]] = {}
    for row in all672:
        by_nnz_672.setdefault(int(row["nnz"]), []).append(float(row["tflops_2048"]))
        # deterministic jitter in [-0.22, +0.22]
        jit = (((row["idx"] * 73 + 19) % 45) - 22) / 100.0
        px = map_lin(row["nnz"] + jit, x_nnz0, x_nnz1, cx0, cx0 + cw_p)
        py = map_lin(row["tflops_2048"], y_tf0, y_tf1, cy0, cy0 + ch_p)
        c.set_color(OI_SKY)
        c.cmds.append(f"newpath {px:.2f} {py:.2f} 1.3 0 360 arc fill")

    med672_pts = []
    for nnz_v in sorted(by_nnz_672):
        vs = sorted(by_nnz_672[nnz_v])
        med_v = vs[len(vs) // 2]
        med672_pts.append((map_lin(nnz_v, x_nnz0, x_nnz1, cx0, cx0 + cw_p), map_lin(med_v, y_tf0, y_tf1, cy0, cy0 + ch_p)))
    c.polyline(med672_pts, lw=1.6, rgb=OI_BLUE)
    for px, py in med672_pts:
        c.marker("fillcirc", px, py, OI_BLUE)

    # 2) Hoisted templated strata (exclude nnz=6 Composed CuTe which runs unhoisted kernel<8>)
    hoisted_strata = [s for s in strata if "Composed" not in s["label"]]
    pts_st_4k = []
    for s in hoisted_strata:
        x_val = float(s["nnz"])
        if s["nnz"] == 4:
            x_val = 3.92 if s["cols"][1] == 1 else 4.10
        pts_st_4k.append((map_lin(x_val, x_nnz0, x_nnz1, cx0, cx0 + cw_p), map_lin(s["tflops_4096"], y_tf0, y_tf1, cy0, cy0 + ch_p)))
    c.polyline(pts_st_4k, lw=1.45, rgb=OI_GREEN, dash="3 1.5")
    for px, py in pts_st_4k:
        c.marker("tri", px, py, OI_GREEN)
    c.text(cx0 + 5, pts_st_4k[1][1] - 15, "nnz=3: CuTe<3,2,7>", size=5.4, rgb=OI_GREEN)
    c.text(cx0 + 5, pts_st_4k[1][1] - 22, "(LDS.128 only)", size=5.4, rgb=OI_GREEN)

    # 3) Unhoisted sec4 N=2048 series (shows the 20.33 TF artifact fixed by hoisting)
    sec4_pts = [
        (3, sec4_map["CuTe Swizzle<3,2,7>"]["gemm_2048_tflops"]),
        (4, sec4_map["Min-nnz GF(2) (nnz=4)"]["gemm_2048_tflops"]),
        (6, sec4_map["Composed CuTe <3,2,3>o<3,2,7>"]["gemm_2048_tflops"]),
        (7, sec4_map["Median GF(2) (nnz=7)"]["gemm_2048_tflops"]),
        (10, sec4_map["Dense GF(2) (nnz=10)"]["gemm_2048_tflops"]),
    ]
    pts_sec4_px = [(map_lin(xv, x_nnz0, x_nnz1, cx0, cx0 + cw_p), map_lin(yv, y_tf0, y_tf1, cy0, cy0 + ch_p)) for xv, yv in sec4_pts]
    c.polyline(pts_sec4_px, lw=1.5, rgb=OI_VERMILION, dash="2 1.5")
    for px, py in pts_sec4_px:
        c.marker("sq", px, py, OI_VERMILION)
    c.text(pts_sec4_px[1][0] + 5, pts_sec4_px[1][1] - 6, "Min-nnz unhoisted (20.3 TF)", size=6.0, bold=True, rgb=OI_VERMILION)
    c.clip_end()

    c.rect(cx0, cy0, cw_p, ch_p, fill=None, stroke=BLACK, lw=0.9)
    c.text(cx0 + cw_p / 2, 16, "Swizzle Nonzero Count nnz(F) Across 672 Solutions", size=8.6, align="center")
    c.text(17, cy0 + ch_p / 2, "H100 FP32 GEMM (TFLOPS)", size=8.6, align="center", angle=90)

    lx_c, ly_c = cx0 + 5, cy0 + ch_p - 43
    c.rect(lx_c, ly_c, 180, 39, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.marker("fillcirc", lx_c + 10, ly_c + 31, OI_BLUE); c.text(lx_c + 18, ly_c + 28, "All 672 Packed (34.3-34.5 TF, 0.52%)", size=6.1, bold=True, rgb=OI_BLUE)
    c.marker("tri", lx_c + 10, ly_c + 20, OI_GREEN); c.text(lx_c + 18, ly_c + 17, "Hoisted Templated N=4096 (30.0-33.3 TF)", size=6.1)
    c.marker("sq", lx_c + 10, ly_c + 9, OI_VERMILION); c.text(lx_c + 18, ly_c + 6, "Unhoisted N=2048 (20.3-22.3 TF)", size=6.1, rgb=OI_VERMILION)

    # --- Panel (d): Measured Hopper FP16 GEMM (Single-Session Fixed-SKU rev3 when present) ---
    dx0, dy0, dw, dh = 418, 42, 278, 144
    has_r3_h = "rev3_unified" in h100_data
    if has_r3_h:
        r3_h = h100_data["rev3_unified"]
        sku_h = r3_h.get("telemetry", {}).get("mid", {}).get("name", "Hopper").replace("NVIDIA ", "")
        c.text(dx0 + dw / 2, 202, "(d) H100 FP16 GEMM: Emitted TMA vs CUTLASS/Triton/cuBLAS", size=9.0, bold=True, align="center")
        sweep = r3_h["rev3_probe"]["tc_gemm_exp6a"]
        pb_gemm = r3_h["prod_rev3"]["gemm"]
        cutlass_by_n = {r["N"]: r["cutlass_128x128_warm_tflops"] for r in pb_gemm["cutlass"]["rows"]}
        triton_by_n = {r["N"]: r["warm_tflops"] for r in pb_gemm["triton_autotuned"]}
        k_tma, k_tnone, k_1wg = "emitted_tma_tflops", "tma_none_tflops", "emitted_ampere_tflops"
        lbl_tma, lbl_1wg = "Emitted TMA 128B", "Emitted 1WG Swz"
    else:
        c.text(dx0 + dw / 2, 202, "(d) H100 FP16 GEMM: TMA, CUTLASS, Triton, cuBLAS", size=9.2, bold=True, align="center")
        sweep = h100_data["exp6a_tc_gemm"]
        pb_gemm = h100_data["production_baselines"]["gemm"]
        cutlass_by_n = {r["N"]: r["cutlass_128x128_warm_tflops"] for r in pb_gemm["cutlass_sec6"]["rows"]}
        triton_by_n = {r["N"]: r["warm_tflops"] for r in pb_gemm["triton_autotuned"]}
        k_tma, k_tnone, k_1wg = "tma_2wg_128b_tflops", "tma_2wg_none_tflops", "swizzle128_tflops"
        lbl_tma, lbl_1wg = "2WG TMA Swz128", "1WG Swz"

    x_min, x_max = 820.0, 10200.0
    max_tf_d = max(
        [r["cublas_tflops"] for r in sweep]
        + [r[k_tma] for r in sweep]
        + list(cutlass_by_n.values())
        + list(triton_by_n.values())
    )
    y_min, y_max_b = 0.0, max(1220.0, math.ceil(max_tf_d / 200.0) * 200.0 + 260.0)
    for xv in [1024, 2048, 4096, 8192]:
        px = map_log(xv, x_min, x_max, dx0, dx0 + dw)
        c.line(px, dy0, px, dy0 + dh, lw=0.45, rgb=GRAY_GRID)
        c.text(px, dy0 - 11, str(xv), size=7.6, align="center")
    step_y = 250 if y_max_b > 1300 else 200
    for yv in range(0, int(y_max_b) - 100, step_y):
        py = map_lin(yv, y_min, y_max_b, dy0, dy0 + dh)
        c.line(dx0, py, dx0 + dw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(dx0 - 5, py - 3, f"{yv}", size=7.6, align="right")

    c.clip_begin(dx0, dy0, dw, dh)
    series_e6a = [
        ("unpadded_tflops", GRAY_MID, "1.5 1.5", 1.1, "plus"),
        (k_tnone, GRAY_DARK, "2.5 2", 1.25, "plus"),
        (k_1wg, OI_PURPLE, "2 1.2", 1.35, "fillsq"),
        ("pad72_tflops", OI_ORANGE, "4 2", 1.35, "circ"),
        (k_tma, OI_VERMILION, "", 2.0, "fillcirc"),
        ("cublas_tflops", OI_BLUE, "3 2", 1.4, "sq"),
    ]
    for key, col, dash, lw, mk in series_e6a:
        pts = [(map_log(r["N"], x_min, x_max, dx0, dx0 + dw), map_lin(r[key], y_min, y_max_b, dy0, dy0 + dh)) for r in sweep]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.8)

    for mp, col, dash, lw, mk in [
        (cutlass_by_n, OI_SKY, "", 1.6, "tri"),
        (triton_by_n, OI_GREEN, "", 1.5, "sq"),
    ]:
        pts = [(map_log(nv, x_min, x_max, dx0, dx0 + dw), map_lin(mp[nv], y_min, y_max_b, dy0, dy0 + dh)) for nv in sorted(mp)]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.8)
    c.clip_end()

    c.rect(dx0, dy0, dw, dh, fill=None, stroke=BLACK, lw=0.9)
    c.text(dx0 + dw / 2, 16, "Square Matrix Dimension N (Single-Session Hopper Silicon)", size=8.4, align="center")
    c.text(381, dy0 + dh / 2, "Achieved Throughput (TFLOPS)", size=8.6, align="center", angle=90)

    nmax = sweep[-1]
    cu_top = nmax["cublas_tflops"]
    tr_top = triton_by_n[max(triton_by_n)]
    tw_top = nmax[k_tma]
    ct_top = cutlass_by_n[max(cutlass_by_n)]
    pd_top = nmax["pad72_tflops"]
    sw_top = nmax[k_1wg]
    tn_top = nmax[k_tnone]
    un_top = nmax["unpadded_tflops"]
    lx2, ly2 = dx0 + 4, dy0 + dh - 50
    c.rect(lx2, ly2, 270, 46, fill=WHITE, stroke=SLATE_LIGHT, lw=0.6)
    c.line(lx2 + 4, ly2 + 38, lx2 + 16, ly2 + 38, lw=1.4, rgb=OI_BLUE, dash="3 2"); c.marker("sq", lx2 + 10, ly2 + 38, OI_BLUE, 0.7); c.text(lx2 + 19, ly2 + 35, f"cuBLAS ({cu_top:.1f} TF)", size=5.8)
    c.line(lx2 + 4, ly2 + 28, lx2 + 16, ly2 + 28, lw=1.5, rgb=OI_GREEN); c.marker("sq", lx2 + 10, ly2 + 28, OI_GREEN, 0.7); c.text(lx2 + 19, ly2 + 25, f"Triton Auto ({tr_top:.1f} TF)", size=5.8)
    c.line(lx2 + 4, ly2 + 18, lx2 + 16, ly2 + 18, lw=2.0, rgb=OI_VERMILION); c.marker("fillcirc", lx2 + 10, ly2 + 18, OI_VERMILION, 0.7); c.text(lx2 + 19, ly2 + 15, f"{lbl_tma} ({tw_top:.1f} TF)", size=5.8, bold=True, rgb=OI_VERMILION)
    c.line(lx2 + 4, ly2 + 8, lx2 + 16, ly2 + 8, lw=1.25, rgb=GRAY_DARK, dash="2.5 2"); c.marker("plus", lx2 + 10, ly2 + 8, GRAY_DARK, 0.7); c.text(lx2 + 19, ly2 + 5, f"TMA_NONE ({tn_top:.1f} TF)", size=5.8)
    c2 = dx0 + 135
    c.line(c2, ly2 + 38, c2 + 12, ly2 + 38, lw=1.6, rgb=OI_SKY); c.marker("tri", c2 + 6, ly2 + 38, OI_SKY, 0.7); c.text(c2 + 15, ly2 + 35, f"CUTLASS 128x128 ({ct_top:.1f} TF)", size=5.8, rgb=BLACK)
    c.line(c2, ly2 + 28, c2 + 12, ly2 + 28, lw=1.35, rgb=OI_ORANGE, dash="4 2"); c.marker("circ", c2 + 6, ly2 + 28, OI_ORANGE, 0.7); c.text(c2 + 15, ly2 + 25, f"Pad72 ({pd_top:.1f} TF)", size=5.8)
    c.line(c2, ly2 + 18, c2 + 12, ly2 + 18, lw=1.35, rgb=OI_PURPLE, dash="2 1.2"); c.marker("fillsq", c2 + 6, ly2 + 18, OI_PURPLE, 0.7); c.text(c2 + 15, ly2 + 15, f"{lbl_1wg} ({sw_top:.1f} TF)", size=5.8)
    c.line(c2, ly2 + 8, c2 + 12, ly2 + 8, lw=1.1, rgb=GRAY_MID, dash="1.5 1.5"); c.marker("plus", c2 + 6, ly2 + 8, GRAY_MID, 0.7); c.text(c2 + 15, ly2 + 5, f"Unpadded ({un_top:.1f} TF)", size=5.8)

    c.save_and_convert("fig2_gpu_stages")


# =============================================================================
# Figure 3: Cycle-Accurate DRAMsim3 HBM Replay (1-Ch & 8-Ch vs Practitioner Baselines)
# =============================================================================

def make_fig3(dram_data: dict) -> None:
    c = EPSCanvas(720, 430)

    gm1 = dram_data["gemv_mean_2048_4096_8192"]
    kv1 = dram_data["paged_kv_cache_L4096"]
    st8 = dram_data["multi_channel_8ch_stack"]
    gm8 = st8["gemv_mean_2048_4096_8192"]
    kv8 = st8["paged_kv_cache_L4096"]
    pch = dram_data["jedec_pch_64b_32B_burst_check"]["pch_1KB_row_32B_burst_16GBs"]
    st64_1k = dram_data["stock_hbm2_128b_64B_burst_check"]["1KB_row_64B_burst_32GBs"]
    st64_2k = dram_data["stock_hbm2_128b_64B_burst_check"]["stock_HBM2_8Gb_x128_2KB_row_32GBs"]

    # --- Panel (a): 1-Ch Hypothetical 16B-Burst DRAMsim3 BW (% of 16 GB/s) ---
    ax0, ay0, aw, ah = 52, 252, 296, 144
    c.text(ax0 + aw / 2, 412, "(a) 1-Ch Hypothetical 16 B-Burst HBM2 (% of 16 GB/s)", size=9.2, bold=True, align="center")

    slot_w = aw / 9.0
    for idx_ht in (4, 8):
        c.rect(ax0 + idx_ht * slot_w + 1.0, ay0 + 0.5, slot_w - 2.0, ah - 1.0, fill=HILITE_BAND, stroke=None)
    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}%", size=7.6, align="right")

    bars_1ch = [
        ("Sep", gm1["Separate W+S"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Separate W+S"]["fifo"]["pct_of_16gbps_peak"], False),
        ("1DBDL", gm1["Single-Array BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Single-Array BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("WavBDL", gm1["Wave-Striped BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Wave-Striped BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("Dense", gm1["Natural 1KB Row-BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Natural 1KB Row-BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("Capsule", gm1["Coupled Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Coupled Hyperblocking"]["fifo"]["pct_of_16gbps_peak"], True),
        ("Contig", kv1["Contiguous Strided KV"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Contiguous Strided KV"]["fifo"]["pct_of_16gbps_peak"], False),
        ("4KBClr", kv1["Bank-Colored 4KB PagedAttn"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-Colored 4KB PagedAttn"]["fifo"]["pct_of_16gbps_peak"], False),
        ("1KBXOR", kv1["Bank-XOR 1KB Sub-Paged KV"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-XOR 1KB Sub-Paged KV"]["fifo"]["pct_of_16gbps_peak"], False),
        ("BankHalf", kv1["Bank-Partitioned KV Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-Partitioned KV Hyperblocking"]["fifo"]["pct_of_16gbps_peak"], True),
    ]
    sep_x = ax0 + aw * (5.0 / 9.0)
    c.line(sep_x, ay0, sep_x, ay0 + ah, lw=0.8, rgb=SLATE_LIGHT, dash="3 2")
    c.text(ax0 + aw * (2.5 / 9.0), ay0 + ah - 11, "INT4 GEMV", size=7.4, bold=True, align="center")
    c.text(ax0 + aw * (7.0 / 9.0), ay0 + ah - 11, "Paged KV", size=7.4, bold=True, align="center")

    bw_p = slot_w * 0.34
    for i, (lbl, v_fr, v_fi, is_ht) in enumerate(bars_1ch):
        gx = ax0 + i * slot_w + slot_w * 0.13
        h_fr = map_lin(v_fr, 0, 118, ay0, ay0 + ah) - ay0
        h_fi = map_lin(v_fi, 0, 118, ay0, ay0 + ah) - ay0
        c.rect(gx, ay0, bw_p, h_fr, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45)
        c.rect(gx + bw_p + 0.8, ay0, bw_p, h_fi, fill=OI_SKY, stroke=BAR_EDGE, lw=0.45)
        c.text(gx + bw_p / 2, ay0 + h_fr + 2.5, f"{v_fr:.0f}", size=5.3, bold=is_ht, align="center")
        c.text(gx + bw_p * 1.5 + 0.8, ay0 + h_fi + 2.5, f"{v_fi:.0f}", size=5.2, bold=is_ht, align="center")
        c.text(ax0 + (i + 0.5) * slot_w, ay0 - 11, lbl, size=5.7, bold=is_ht, rgb=(OI_BLUE if is_ht else BLACK), align="center")

    c.rect(ax0 + 18, ay0 + ah - 23, 128, 12, fill=WHITE, stroke=SLATE_LIGHT, lw=0.5)
    c.rect(ax0 + 21, ay0 + ah - 20, 7, 6, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.4); c.text(ax0 + 30, ay0 + ah - 20, "FR-FCFS", size=6.2)
    c.rect(ax0 + 74, ay0 + ah - 20, 7, 6, fill=OI_SKY, stroke=BAR_EDGE, lw=0.4); c.text(ax0 + 83, ay0 + ah - 20, "FIFO (In-Ord)", size=6.2)
    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(17, ay0 + ah / 2, "Raw Bus BW (% Peak)", size=8.6, align="center", angle=90)

    # --- Panel (b): 8-Channel 16B Stack Bandwidth ---
    bx0, by0, bw, bh = 418, 252, 278, 144
    c.text(bx0 + bw / 2, 412, "(b) 8-Ch Hypothetical Stack (% of 128 GB/s FR-FCFS)", size=9.0, bold=True, align="center")

    slot_w2 = bw / 9.0
    for idx_ht in (4, 8):
        c.rect(bx0 + idx_ht * slot_w2 + 1.0, by0 + 0.5, slot_w2 - 2.0, bh - 1.0, fill=HILITE_BAND, stroke=None)
    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}%", size=7.6, align="right")

    bars_8ch = [
        ("Sep", gm8["Separate W+S"]["frfcfs_8ch"]["pct_of_peak"], gm8["Separate W+S"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("1DBDL", gm8["Single-Array BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Single-Array BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("WavBDL", gm8["Wave-Striped BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Wave-Striped BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("Dense", gm8["Natural 1KB Row-BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Natural 1KB Row-BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("Capsule", gm8["Coupled Hyperblocking"]["frfcfs_8ch"]["pct_of_peak"], gm8["Coupled Hyperblocking"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], True),
        ("Contig", kv8["Contiguous Strided KV"]["frfcfs_8ch"]["pct_of_peak"], kv8["Contiguous Strided KV"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("4KBClr", kv8["Bank-Colored 4KB PagedAttn"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-Colored 4KB PagedAttn"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("1KBXOR", kv8["Bank-XOR 1KB Sub-Paged KV"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-XOR 1KB Sub-Paged KV"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("BankHalf", kv8["Bank-Partitioned KV Hyperblocking"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-Partitioned KV Hyperblocking"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], True),
    ]
    sep_x2 = bx0 + bw * (5.0 / 9.0)
    c.line(sep_x2, by0, sep_x2, by0 + bh, lw=0.8, rgb=SLATE_LIGHT, dash="3 2")
    c.text(bx0 + bw * (2.5 / 9.0), by0 + bh - 11, "INT4 GEMV", size=7.4, bold=True, align="center")
    c.text(bx0 + bw * (7.0 / 9.0), by0 + bh - 11, "Paged KV", size=7.4, bold=True, align="center")

    bw_p2 = slot_w2 * 0.34
    for i, (lbl, v_ro, v_ch, is_ht) in enumerate(bars_8ch):
        gx = bx0 + i * slot_w2 + slot_w2 * 0.13
        h_ro = map_lin(v_ro, 0, 118, by0, by0 + bh) - by0
        h_ch = map_lin(v_ch, 0, 118, by0, by0 + bh) - by0
        c.rect(gx, by0, bw_p2, h_ro, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.45)
        c.rect(gx + bw_p2 + 0.8, by0, bw_p2, h_ch, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.45)
        c.text(gx + bw_p2 / 2, by0 + h_ro + 2.5, f"{v_ro:.0f}", size=5.3, bold=is_ht, align="center")
        c.text(gx + bw_p2 * 1.5 + 0.8, by0 + h_ch + 2.5, f"{v_ch:.0f}", size=5.2, bold=is_ht, align="center")
        c.text(bx0 + (i + 0.5) * slot_w2, by0 - 11, lbl, size=5.6, bold=is_ht, rgb=(OI_BLUE if is_ht else BLACK), align="center")

    c.rect(bx0 + 10, by0 + bh - 23, 142, 12, fill=WHITE, stroke=SLATE_LIGHT, lw=0.5)
    c.rect(bx0 + 13, by0 + bh - 20, 7, 6, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.4); c.text(bx0 + 22, by0 + bh - 20, "rorab (Fine)", size=6.1)
    c.rect(bx0 + 70, by0 + bh - 20, 7, 6, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.4); c.text(bx0 + 79, by0 + bh - 20, "rochr (Coarse)", size=6.1)
    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(381, by0 + bh / 2, "8-Ch Stack BW (% Peak)", size=8.6, align="center", angle=90)

    # --- Panel (c): Burst-Width Sensitivity (16B Hyp. vs 32B JEDEC PC vs 64B Legacy) ---
    cx0, cy0, cw_p, ch_p = 52, 42, 296, 144
    c.text(cx0 + cw_p / 2, 202, "(c) Burst-Size Sensitivity: 1-Ch Useful BW (% Peak)", size=9.2, bold=True, align="center")

    d4 = dram_data["gemv_by_dimension"]["D=4096"]
    burst_groups = [
        ("16 B Hyp\n(1 KB)",
         d4["Natural 1KB Row-BDL"]["fifo"]["pct_of_16gbps_peak"],
         d4["Coupled Hyperblocking"]["fifo"]["pct_of_16gbps_peak"] * (63.0 / 64.0),
         d4["Natural 1KB Row-BDL"]["frfcfs"]["pct_of_16gbps_peak"],
         d4["Coupled Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"] * (63.0 / 64.0)),
        ("32 B PC\n(1 KB)",
         pch["fifo"]["Natural 1KB Row-BDL"]["useful_pct_of_16gbps_peak"],
         pch["fifo"]["Coupled Hyperblocking"]["useful_pct_of_16gbps_peak"],
         pch["frfcfs"]["Natural 1KB Row-BDL"]["useful_pct_of_16gbps_peak"],
         pch["frfcfs"]["Coupled Hyperblocking"]["useful_pct_of_16gbps_peak"]),
        ("64 B Leg\n(1 KB)",
         st64_1k["fifo"]["Natural 1KB Row-BDL"]["useful_pct_of_32gbps_peak"],
         st64_1k["fifo"]["Coupled Hyperblocking"]["useful_pct_of_32gbps_peak"],
         st64_1k["frfcfs"]["Natural 1KB Row-BDL"]["useful_pct_of_32gbps_peak"],
         st64_1k["frfcfs"]["Coupled Hyperblocking"]["useful_pct_of_32gbps_peak"]),
        ("64 B Leg\n(2 KB)",
         st64_2k["fifo"]["Natural 1KB Row-BDL"]["useful_pct_of_32gbps_peak"],
         st64_2k["fifo"]["Coupled Hyperblocking"]["useful_pct_of_32gbps_peak"],
         st64_2k["frfcfs"]["Natural 1KB Row-BDL"]["useful_pct_of_32gbps_peak"],
         st64_2k["frfcfs"]["Coupled Hyperblocking"]["useful_pct_of_32gbps_peak"]),
    ]
    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, cy0, cy0 + ch_p)
        c.line(cx0, py, cx0 + cw_p, py, lw=0.45, rgb=GRAY_GRID)
        c.text(cx0 - 5, py - 3, f"{yv}%", size=7.6, align="right")

    gw_c = cw_p / len(burst_groups)
    bw_c = gw_c * 0.18
    cols_c = [OI_SKY, OI_VERMILION, GRAY_MID, OI_BLUE]
    for gi, (lbl, nf, hf, no, ho) in enumerate(burst_groups):
        gx = cx0 + gi * gw_c + gw_c * 0.12
        for bi, val in enumerate((nf, hf, no, ho)):
            bx = gx + bi * (bw_c + 1.2)
            bh_v = map_lin(val, 0, 118, cy0, cy0 + ch_p) - cy0
            c.rect(bx, cy0, bw_c, bh_v, fill=cols_c[bi], stroke=BAR_EDGE, lw=0.45)
            c.text(bx + bw_c / 2, cy0 + bh_v + 2.5, f"{val:.1f}", size=5.2, bold=(bi == 1), align="center")
        l1, l2 = lbl.split("\n")
        c.text(cx0 + (gi + 0.5) * gw_c, cy0 - 10, l1, size=6.6, bold=True, align="center")
        c.text(cx0 + (gi + 0.5) * gw_c, cy0 - 17, l2, size=6.2, rgb=GRAY_DARK, align="center")

    c.rect(cx0, cy0, cw_p, ch_p, fill=None, stroke=BLACK, lw=0.9)
    c.text(17, cy0 + ch_p / 2, "Useful BW (% Peak)", size=8.6, align="center", angle=90)
    lx_c, ly_c = cx0 + 6, cy0 + ch_p - 21
    c.rect(lx_c, ly_c, 284, 16, fill=WHITE, stroke=SLATE_LIGHT, lw=0.5)
    c.rect(lx_c + 4, ly_c + 5, 7, 6, fill=OI_SKY, stroke=BAR_EDGE, lw=0.4); c.text(lx_c + 13, ly_c + 5, "Dense FIFO", size=6.0)
    c.rect(lx_c + 72, ly_c + 5, 7, 6, fill=OI_VERMILION, stroke=BAR_EDGE, lw=0.4); c.text(lx_c + 81, ly_c + 5, "Capsule FIFO", size=6.0, bold=True, rgb=OI_VERMILION)
    c.rect(lx_c + 142, ly_c + 5, 7, 6, fill=GRAY_MID, stroke=BAR_EDGE, lw=0.4); c.text(lx_c + 151, ly_c + 5, "Dense FR-FCFS", size=6.0)
    c.rect(lx_c + 214, ly_c + 5, 7, 6, fill=OI_BLUE, stroke=BAR_EDGE, lw=0.4); c.text(lx_c + 223, ly_c + 5, "Capsule FR-FCFS", size=6.0)

    # --- Panel (d): FIFO Row-Buffer Miss Rate Across Burst Configs ---
    dx0, dy0, dw, dh = 418, 42, 278, 144
    c.text(dx0 + dw / 2, 202, "(d) 1-Ch FIFO Row-Buffer Miss Rate (%)", size=9.2, bold=True, align="center")

    miss_groups = [
        ("16 B Hyp\n(1 KB)",
         d4["Natural 1KB Row-BDL"]["fifo"]["row_miss_pct"],
         d4["Row-Aligned Wave-BDL"]["fifo"]["row_miss_pct"],
         d4["Wave-Striped BDL"]["fifo"]["row_miss_pct"],
         d4["Coupled Hyperblocking"]["fifo"]["row_miss_pct"]),
        ("32 B PC\n(1 KB)",
         pch["fifo"]["Natural 1KB Row-BDL"]["row_miss_pct"],
         pch["fifo"]["Row-Aligned Wave-BDL"]["row_miss_pct"],
         pch["fifo"]["Wave-Striped BDL"]["row_miss_pct"],
         pch["fifo"]["Coupled Hyperblocking"]["row_miss_pct"]),
        ("64 B Leg\n(1 KB)",
         st64_1k["fifo"]["Natural 1KB Row-BDL"]["row_miss_pct"],
         st64_1k["fifo"]["Row-Aligned Wave-BDL"]["row_miss_pct"],
         st64_1k["fifo"]["Wave-Striped BDL"]["row_miss_pct"],
         st64_1k["fifo"]["Coupled Hyperblocking"]["row_miss_pct"]),
        ("64 B Leg\n(2 KB)",
         st64_2k["fifo"]["Natural 1KB Row-BDL"]["row_miss_pct"],
         st64_2k["fifo"]["Row-Aligned Wave-BDL"]["row_miss_pct"],
         st64_2k["fifo"]["Wave-Striped BDL"]["row_miss_pct"],
         st64_2k["fifo"]["Coupled Hyperblocking"]["row_miss_pct"]),
    ]
    y_max_d = 14.5
    for yv in [0, 3, 6, 9, 12]:
        py = map_lin(yv, 0, y_max_d, dy0, dy0 + dh)
        c.line(dx0, py, dx0 + dw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(dx0 - 5, py - 3, f"{yv}%", size=7.6, align="right")

    gw_d = dw / len(miss_groups)
    bw_d = gw_d * 0.18
    cols_d = [OI_SKY, OI_ORANGE, OI_GREEN, OI_VERMILION]
    for gi, (lbl, m_nat, m_ral, m_wav, m_ht) in enumerate(miss_groups):
        gx = dx0 + gi * gw_d + gw_d * 0.12
        for bi, val in enumerate((m_nat, m_ral, m_wav, m_ht)):
            bx = gx + bi * (bw_d + 1.2)
            bh_v = map_lin(val, 0, y_max_d, dy0, dy0 + dh) - dy0
            c.rect(bx, dy0, bw_d, bh_v, fill=cols_d[bi], stroke=BAR_EDGE, lw=0.45)
            c.text(bx + bw_d / 2, dy0 + bh_v + 2.5, f"{val:.1f}", size=5.0, bold=(bi == 3), align="center")
        l1, l2 = lbl.split("\n")
        c.text(dx0 + (gi + 0.5) * gw_d, dy0 - 10, l1, size=6.6, bold=True, align="center")
        c.text(dx0 + (gi + 0.5) * gw_d, dy0 - 17, l2, size=6.2, rgb=GRAY_DARK, align="center")

    c.rect(dx0, dy0, dw, dh, fill=None, stroke=BLACK, lw=0.9)
    c.text(381, dy0 + dh / 2, "Row-Buffer Miss Rate (%)", size=8.6, align="center", angle=90)
    lx_d, ly_d = dx0 + 4, dy0 + dh - 21
    c.rect(lx_d, ly_d, 270, 16, fill=WHITE, stroke=SLATE_LIGHT, lw=0.5)
    c.rect(lx_d + 4, ly_d + 5, 7, 6, fill=OI_SKY, stroke=BAR_EDGE, lw=0.4); c.text(lx_d + 13, ly_d + 5, "Dense", size=6.0)
    c.rect(lx_d + 44, ly_d + 5, 7, 6, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.4); c.text(lx_d + 53, ly_d + 5, "Padded", size=6.0)
    c.rect(lx_d + 90, ly_d + 5, 7, 6, fill=OI_GREEN, stroke=BAR_EDGE, lw=0.4); c.text(lx_d + 99, ly_d + 5, "WavBDL", size=6.0)
    c.rect(lx_d + 140, ly_d + 5, 7, 6, fill=OI_VERMILION, stroke=BAR_EDGE, lw=0.4); c.text(lx_d + 149, ly_d + 5, "Capsule (-31% to -44% vs Dense)", size=5.8, bold=True, rgb=OI_VERMILION)

    c.save_and_convert("fig3_hbm_pim_llm")


# =============================================================================
# Figure 4: FP32 Calibration Constant vs. Policies + E2E FP32 & FP16+Unp64 MoE
# =============================================================================

def make_fig4(data: dict, t4_data: dict, a100_data: dict, h100_data: dict) -> None:
    c = EPSCanvas(720, 430)

    # --- Panel (a): Measured H100 FP32 MoE Kernel Latency vs M_e (Exp 4) ---
    ax0, ay0, aw, ah = 52, 252, 296, 144
    c.text(ax0 + aw / 2, 412, "(a) Measured H100 Exp 4 FP32 Latency & Controls", size=9.2, bold=True, align="center")

    x_lo, x_hi = 7.0, 1180.0
    for xv in [8, 16, 32, 64, 128, 256, 512, 1024]:
        px = map_log(xv, x_lo, x_hi, ax0, ax0 + aw)
        c.line(px, ay0, px, ay0 + ah, lw=0.45, rgb=GRAY_GRID)
        c.text(px, ay0 - 11, str(xv), size=7.2, align="center")
    y_lo, y_hi = 0.04, 0.275
    for yv in [0.05, 0.10, 0.15, 0.20, 0.25]:
        py = map_lin(yv, y_lo, y_hi, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv:.2f}", size=7.4, align="right")

    rows_h100 = h100_data["exp4_moe_ragged"]["rows"]
    m_hat_h100 = data["pillar0_calibration_sensitivity"]["multi_gpu_prospective_calibration"]["gpus"]["h100"]["m_crit_prospective"]
    m_emp_h100 = h100_data["exp4_moe_ragged"]["empirical_m_crit"]

    c.clip_begin(ax0, ay0, aw, ah)
    for key, col, dash, lw, mk in [
        ("full_pad128_ms", OI_ORANGE, "3 2", 1.2, "plus"),
        ("packed_unswizzled_ms", OI_PURPLE, "2 2", 1.15, "tri"),
        ("unpacked_64x64_ms", OI_GREEN, "4 2", 1.15, "circ"),
        ("always_hb_ms", OI_BLUE, "5 2", 1.25, "circ"),
        ("unpacked_ms", GRAY_DARK, "", 1.2, "sq"),
    ]:
        pts = [(map_log(r["M_e"], x_lo, x_hi, ax0, ax0 + aw), map_lin(r[key], y_lo, y_hi, ay0, ay0 + ah)) for r in rows_h100]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.75)

    pts_gui = [
        (
            map_log(r["M_e"], x_lo, x_hi, ax0, ax0 + aw),
            map_lin(r["unpacked_ms"] if r["M_e"] < m_hat_h100 else r["always_hb_ms"], y_lo, y_hi, ay0, ay0 + ah),
        )
        for r in rows_h100
    ]
    c.polyline(pts_gui, lw=1.9, rgb=OI_VERMILION)
    for px, py in pts_gui:
        c.marker("fillcirc", px, py, OI_VERMILION)

    emp_x = map_log(m_emp_h100, x_lo, x_hi, ax0, ax0 + aw)
    hat_x = map_log(m_hat_h100, x_lo, x_hi, ax0, ax0 + aw)
    c.line(hat_x, ay0, hat_x, ay0 + ah, lw=1.0, rgb=OI_VERMILION, dash="4 2")
    c.line(emp_x, ay0, emp_x, ay0 + ah, lw=0.85, rgb=GRAY_DARK, dash="2 2")
    c.text(hat_x - 3, map_lin(0.202, y_lo, y_hi, ay0, ay0 + ah), f"Fit={m_hat_h100}", size=6.8, bold=True, align="right", rgb=OI_VERMILION)
    c.text(emp_x + 3, map_lin(0.218, y_lo, y_hi, ay0, ay0 + ah), f"Emp={m_emp_h100}", size=6.8, align="left", rgb=GRAY_DARK)
    c.clip_end()

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 224, "Expert Token Count M_e (Exp 4, E=8, K=1024, N=128)", size=7.8, align="center")
    c.text(17, ay0 + ah / 2, "H100 FP32 Latency (ms)", size=8.4, align="center", angle=90)

    lx, ly = ax0 + 6, ay0 + 50
    c.rect(lx, ly, 138, 66, fill=WHITE, stroke=SLATE_LIGHT, lw=0.5)
    cal_h100 = data["pillar0_calibration_sensitivity"]["multi_gpu_prospective_calibration"]["gpus"]["h100"]
    c.line(lx + 5, ly + 57, lx + 18, ly + 57, lw=1.2, rgb=OI_ORANGE, dash="3 2"); c.text(lx + 21, ly + 54, "Full-Pad-128", size=6.4)
    c.line(lx + 5, ly + 47, lx + 18, ly + 47, lw=1.15, rgb=OI_PURPLE, dash="2 2"); c.text(lx + 21, ly + 44, "Pack-Unsw (64x64)", size=6.4)
    c.line(lx + 5, ly + 37, lx + 18, ly + 37, lw=1.15, rgb=OI_GREEN, dash="4 2"); c.text(lx + 21, ly + 34, "Unpacked (64x64)", size=6.4)
    c.line(lx + 5, ly + 27, lx + 18, ly + 27, lw=1.2, rgb=GRAY_DARK); c.text(lx + 21, ly + 24, "Unpacked (16x64)", size=6.4)
    c.line(lx + 5, ly + 17, lx + 18, ly + 17, lw=1.25, rgb=OI_BLUE, dash="5 2"); c.text(lx + 21, ly + 14, "Always-HB (64x64)", size=6.4)
    c.line(lx + 5, ly + 7, lx + 18, ly + 7, lw=1.9, rgb=OI_VERMILION); c.text(lx + 21, ly + 4, f"M_crit-Guided ({cal_h100['heldout_mean_regret_pct']:.2f}% reg)", size=6.3, bold=True, rgb=OI_VERMILION)

    # --- Panel (b): FP32 Cross-Shape Regret Tail (Mean, p95, & Max Tail) ---
    bx0, by0, bw, bh = 418, 252, 278, 144
    cm6 = data["pillar6_rev3_unified"]["combined_moe_fp32_tail_safeguard"]
    n_u_moe = cm6["n_unseen_points"]
    c.text(bx0 + bw / 2, 412, f"(b) {n_u_moe}-Pt Unseen FP32 MoE Regret: Mean vs p95/Max Tail", size=8.6, bold=True, align="center")

    pols_b = [
        ("Per-GPU\nConst", cm6["per_gpu_const"], OI_ORANGE),
        ("Wave-\nScaled", cm6["eq4_wave_scaled"], OI_BLUE),
        ("Band\n(0-Probe)", cm6["zero_probe_band_vs_2arm"], OI_PURPLE),
        ("Band\n(1-Shot)", cm6["band_1shot_amort100_vs_2arm"], OI_GREEN),
    ]
    max_p95_b = max(st["p95_regret_pct"] for _, st, _ in pols_b)
    y_top_b = max(20.0, math.ceil((max_p95_b + 5.0) / 5.0) * 5.0)
    step_yb = 5 if y_top_b <= 30 else 10
    for yv in range(0, int(y_top_b) + 1, step_yb):
        if yv == 0:
            continue
        py = map_lin(yv, 0, y_top_b, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}%", size=7.4, align="right")

    cw_b = bw / len(pols_b)
    bw_r = cw_b * 0.26
    for i, (lbl, st, col) in enumerate(pols_b):
        cx = bx0 + (i + 0.5) * cw_b
        m_v = st["mean_regret_pct"]
        p95_v = st["p95_regret_pct"]
        max_v = st["max_regret_pct"]
        bh_m = map_lin(m_v, 0, y_top_b, by0, by0 + bh) - by0
        bh_p = map_lin(p95_v, 0, y_top_b, by0, by0 + bh) - by0
        c.rect(cx - bw_r - 1.5, by0, bw_r, bh_m, fill=col, stroke=BAR_EDGE, lw=0.5)
        c.rect(cx + 1.5, by0, bw_r, bh_p, fill=OI_SKY if i != 3 else OI_VERMILION, stroke=BAR_EDGE, lw=0.5)
        c.text(cx - bw_r / 2 - 2.0, by0 + bh_m + 3.0, f"{m_v:.2f}%", size=5.6, bold=True, align="center", rgb=BLACK)
        bh_r_lbl = max(bh_p, bh_m + 13.0) if bh_p < 14.0 else bh_p
        c.text(cx + bw_r / 2 + 2.5, by0 + bh_r_lbl + 10.5, f"p95 {p95_v:.1f}%", size=5.6, bold=True, align="center", rgb=OI_VERMILION)
        c.text(cx + bw_r / 2 + 2.5, by0 + bh_r_lbl + 2.5, f"max {max_v:.1f}%", size=5.2, align="center", rgb=GRAY_DARK)
        l1, l2 = lbl.split("\n")
        c.text(cx, by0 - 10, l1, size=6.1, bold=(i >= 2), align="center", rgb=BLACK)
        c.text(cx, by0 - 17.5, l2, size=5.8, align="center", rgb=GRAY_DARK)

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(381, by0 + bh / 2, "Regret vs. 2-Arm Oracle (%)", size=8.2, align="center", angle=90)
    lx_m, ly_m = bx0 + bw - 108, by0 + bh - 26
    c.rect(lx_m, ly_m, 103, 22, fill=WHITE, stroke=SLATE_LIGHT, lw=0.55)
    c.rect(lx_m + 4, ly_m + 12, 8, 6, fill=OI_ORANGE, stroke=BAR_EDGE, lw=0.4); c.text(lx_m + 15, ly_m + 12, "Mean Regret", size=6.1)
    c.rect(lx_m + 4, ly_m + 3, 8, 6, fill=OI_SKY, stroke=BAR_EDGE, lw=0.4); c.text(lx_m + 15, ly_m + 3, "p95 Tail (max label)", size=6.1)

    # --- Panel (c): E2E Decoder + Top-2 Zipf MoE under FP32 (Guarded Band + Baselines) ---
    cx0, cy0, cw_p, ch_p = 52, 42, 296, 144
    r3_pr = h100_data.get("rev3_unified", {}).get("prod_rev3", {})
    has_r3_moe32 = bool(r3_pr.get("exp8_e2e_fp32", {}).get("available"))
    moe32_src = r3_pr["exp8_e2e_fp32"] if has_r3_moe32 else h100_data["prod_rev2"]["exp8_e2e_fp32"]
    sku_moe = h100_data.get("rev3_unified", {}).get("telemetry", {}).get("mid", {}).get("name", "H100").replace("NVIDIA ", "")
    c.text(cx0 + cw_p / 2, 202, f"(c) E2E Decoder MoE ({sku_moe} FP32, M_crit={moe32_src['m_crit_hat']})", size=8.8, bold=True, align="center")

    rows_fp32 = {r["B_tok"]: r for r in moe32_src["rows"]}
    b_toks = [16, 32, 64, 128, 256, 512, 1024]
    f32_series = [
        ("hb_always_unpacked", OI_ORANGE, "4 2", 1.3, "sq"),
        ("hb_always_hb", OI_BLUE, "", 1.4, "circ"),
        ("cutlass_grouped_moe", OI_GREEN, "5 2", 1.35, "tri"),
        ("per_expert_cublas_fp32", OI_SKY, "3 2", 1.35, "diam"),
        ("pytorch_eager_loop", GRAY_DARK, "2 2", 1.15, "plus"),
        ("hb_guided_hybrid", OI_PURPLE, "2 1.2", 1.55, "circ"),
    ]
    has_band_c = all("hb_guarded_band" in rows_fp32[b] for b in b_toks)
    if has_band_c:
        f32_series.append(("hb_guarded_band", OI_VERMILION, "", 2.0, "fillcirc"))
    else:
        f32_series[-1] = ("hb_guided_hybrid", OI_VERMILION, "", 2.0, "fillcirc")

    all_y_c = [rows_fp32[b][k]["warm_ms"] for b in b_toks for k, _, _, _, _ in f32_series if k in rows_fp32[b]]
    y_min_f32 = max(0.0, math.floor(min(all_y_c) * 10.0) / 10.0 - 0.1)
    y_max_f32 = max(2.75, math.ceil(max(all_y_c) * 4.0) / 4.0 + 0.35)
    for yv_i in range(1, 10):
        yv = round(y_min_f32 + yv_i * 0.5, 2)
        if yv >= y_max_f32 - 0.1:
            break
        py = map_lin(yv, y_min_f32, y_max_f32, cy0, cy0 + ch_p)
        c.line(cx0, py, cx0 + cw_p, py, lw=0.45, rgb=GRAY_GRID)
        c.text(cx0 - 5, py - 3, f"{yv:.1f}", size=7.6, align="right")

    x_map_c = [cx0 + cw_p * (0.07 + 0.86 * i / (len(b_toks) - 1)) for i in range(len(b_toks))]
    for i, b in enumerate(b_toks):
        c.line(x_map_c[i], cy0, x_map_c[i], cy0 + ch_p, lw=0.4, rgb=GRAY_GRID)
        c.text(x_map_c[i], cy0 - 11, str(b), size=7.4, align="center")

    c.clip_begin(cx0, cy0, cw_p, ch_p)
    for key, col, dash, lw, mk in f32_series:
        pts = [(x_map_c[i], map_lin(rows_fp32[b][key]["warm_ms"], y_min_f32, y_max_f32, cy0, cy0 + ch_p)) for i, b in enumerate(b_toks)]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.8)
    c.clip_end()

    c.rect(cx0, cy0, cw_p, ch_p, fill=None, stroke=BLACK, lw=0.9)
    c.text(cx0 + cw_p / 2, 16, "Batch Tokens B_tok (Top-2 Zipf, E=8, K=2048, N=1408)", size=8.2, align="center")
    c.text(17, cy0 + ch_p / 2, f"{sku_moe} FP32 Time (ms)", size=8.2, align="center", angle=90)

    s_f32 = moe32_src["summary_geomeans_ge64"]
    lx_f32, ly_f32 = cx0 + 5, cy0 + ch_p - (76 if has_band_c else 68)
    c.rect(lx_f32, ly_f32, 198, 72 if has_band_c else 64, fill=WHITE, stroke=SLATE_LIGHT, lw=0.55)
    top_off = 64 if has_band_c else 56
    if has_band_c:
        c.line(lx_f32 + 5, ly_f32 + top_off, lx_f32 + 18, ly_f32 + top_off, lw=2.0, rgb=OI_VERMILION)
        c.text(lx_f32 + 21, ly_f32 + top_off - 3, f"Guarded Band ({s_f32['guarded_band_vs_guided_hybrid_warm']['geomean']:.3f}x Gui)", size=5.9, bold=True, rgb=OI_VERMILION)
        top_off -= 10
    c.line(lx_f32 + 5, ly_f32 + top_off, lx_f32 + 18, ly_f32 + top_off, lw=1.55, rgb=OI_PURPLE if has_band_c else OI_VERMILION, dash=("2 1.2" if has_band_c else ""))
    c.text(lx_f32 + 21, ly_f32 + top_off - 3, f"Guided (M={moe32_src['m_crit_hat']}: {s_f32['guided_vs_pytorch_eager_warm']['geomean']:.2f}x PyT)", size=5.9, bold=(not has_band_c), rgb=(BLACK if has_band_c else OI_VERMILION))
    c.line(lx_f32 + 5, ly_f32 + top_off - 10, lx_f32 + 18, ly_f32 + top_off - 10, lw=1.35, rgb=OI_SKY, dash="3 2"); c.text(lx_f32 + 21, ly_f32 + top_off - 13, f"Per-Exp cuBLAS (G: {s_f32['guided_vs_grouped_baseline_warm']['geomean']:.2f}x)", size=5.9)
    c.line(lx_f32 + 5, ly_f32 + top_off - 20, lx_f32 + 18, ly_f32 + top_off - 20, lw=1.35, rgb=OI_GREEN, dash="5 2"); c.text(lx_f32 + 21, ly_f32 + top_off - 23, f"CUTLASS Grp (G: {s_f32['guided_vs_cutlass_grouped_warm']['geomean']:.2f}x)", size=5.9)
    c.line(lx_f32 + 5, ly_f32 + top_off - 30, lx_f32 + 18, ly_f32 + top_off - 30, lw=1.4, rgb=OI_BLUE); c.text(lx_f32 + 21, ly_f32 + top_off - 33, "Always-HB (64x64)", size=5.9)
    c.line(lx_f32 + 5, ly_f32 + top_off - 40, lx_f32 + 18, ly_f32 + top_off - 40, lw=1.3, rgb=OI_ORANGE, dash="4 2"); c.text(lx_f32 + 21, ly_f32 + top_off - 43, "Always-Unp (16x64)", size=5.9)
    c.line(lx_f32 + 5, ly_f32 + top_off - 50, lx_f32 + 18, ly_f32 + top_off - 50, lw=1.15, rgb=GRAY_DARK, dash="2 2"); c.text(lx_f32 + 21, ly_f32 + top_off - 53, "PyTorch Eager Loop", size=5.9)

    # --- Panel (d): E2E MoE Controls incl. Emitted Unpacked 64x64 (Hopper FP16) ---
    dx0, dy0, dw, dh = 418, 42, 278, 144
    has_r3_moe16 = bool((r3_pr.get("exp8_e2e_fp16") or {}).get("available"))
    moe16_src = r3_pr["exp8_e2e_fp16"] if has_r3_moe16 else h100_data["prod_rev2"]["exp8_e2e_fp16_with_u64"]
    c.text(dx0 + dw / 2, 202, f"(d) E2E MoE Controls incl. Unp64 ({sku_moe} FP16, M={moe16_src['m_crit_hat']})", size=8.6, bold=True, align="center")

    rows_fp16 = {r["B_tok"]: r for r in moe16_src["rows"]}
    e8_series = [
        ("hb_always_unpacked", OI_ORANGE, "4 2", 1.35, "sq"),
        ("triton_grouped_moe", OI_SKY, "3 2", 1.35, "diam"),
        ("cutlass_grouped_moe", OI_PURPLE, "5 2", 1.4, "tri"),
        ("hb_unpacked_64x64", OI_GREEN, "", 1.75, "circ"),
        ("hb_always_hb", OI_BLUE, "2 1.2", 1.4, "circ"),
        ("hb_guided_hybrid", OI_VERMILION, "", 1.85, "fillcirc"),
    ]
    all_y_d = [rows_fp16[b][k]["warm_ms"] for b in b_toks for k, _, _, _, _ in e8_series if k in rows_fp16[b]]
    y_min_e8 = max(0.0, math.floor(min(all_y_d) * 20.0) / 20.0 - 0.04)
    y_max_e8 = math.ceil((y_min_e8 + (max(all_y_d) - y_min_e8) / (1.0 - 50.0 / dh)) * 20.0) / 20.0
    span_e8 = y_max_e8 - y_min_e8
    yv_step = 0.05 if span_e8 <= 0.35 else (0.10 if span_e8 <= 0.85 else 0.20)
    cur_yv = round(y_min_e8 + yv_step, 2)
    while cur_yv < y_max_e8 - 0.02:
        py = map_lin(cur_yv, y_min_e8, y_max_e8, dy0, dy0 + dh)
        c.line(dx0, py, dx0 + dw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(dx0 - 5, py - 3, f"{cur_yv:.2f}", size=7.4, align="right")
        cur_yv = round(cur_yv + yv_step, 2)

    x_map_b = [dx0 + dw * (0.07 + 0.86 * i / (len(b_toks) - 1)) for i in range(len(b_toks))]
    for i, b in enumerate(b_toks):
        c.line(x_map_b[i], dy0, x_map_b[i], dy0 + dh, lw=0.4, rgb=GRAY_GRID)
        c.text(x_map_b[i], dy0 - 11, str(b), size=7.4, align="center")

    c.clip_begin(dx0, dy0, dw, dh)
    for key, col, dash, lw, mk in e8_series:
        pts = [(x_map_b[i], map_lin(rows_fp16[b][key]["warm_ms"], y_min_e8, y_max_e8, dy0, dy0 + dh)) for i, b in enumerate(b_toks)]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.75)
    c.clip_end()

    c.rect(dx0, dy0, dw, dh, fill=None, stroke=BLACK, lw=0.9)
    c.text(dx0 + dw / 2, 16, "Batch Tokens B_tok (FP16 Tensor Core, M_crit=8 Static 64x64)", size=8.0, align="center")
    c.text(381, dy0 + dh / 2, f"{sku_moe} FP16 Time (ms)", size=8.2, align="center", angle=90)

    s_f16 = moe16_src["summary_geomeans_ge64"]
    lx2, ly2 = dx0 + 4, dy0 + dh - 44
    c.rect(lx2, ly2, 270, 40, fill=WHITE, stroke=SLATE_LIGHT, lw=0.55)
    c.line(lx2 + 4, ly2 + 31, lx2 + 16, ly2 + 31, lw=1.75, rgb=OI_GREEN); c.text(lx2 + 19, ly2 + 28, f"Unpacked 64x64 (G/U64: {s_f16['guided_vs_unpacked_64x64_warm']['geomean']:.2f}x)", size=5.9, bold=True, rgb=OI_GREEN)
    c.line(lx2 + 4, ly2 + 21, lx2 + 16, ly2 + 21, lw=1.85, rgb=OI_VERMILION); c.text(lx2 + 19, ly2 + 18, f"M=8 Guided ({s_f16['guided_vs_pytorch_eager_warm']['geomean']:.2f}x PyT)", size=5.9, bold=True, rgb=OI_VERMILION)
    c.line(lx2 + 4, ly2 + 11, lx2 + 16, ly2 + 11, lw=1.35, rgb=OI_ORANGE, dash="4 2"); c.text(lx2 + 19, ly2 + 8, "Always-Unp (16x64)", size=5.9)
    c2 = dx0 + 148
    c.line(c2, ly2 + 31, c2 + 12, ly2 + 31, lw=1.4, rgb=OI_BLUE, dash="2 1.2"); c.text(c2 + 15, ly2 + 28, "Always-HB (64x64)", size=5.9)
    c.line(c2, ly2 + 21, c2 + 12, ly2 + 21, lw=1.35, rgb=OI_SKY, dash="3 2"); c.text(c2 + 15, ly2 + 18, f"Triton ({s_f16['guided_vs_grouped_baseline_warm']['geomean']:.2f}x)", size=5.9)
    c.line(c2, ly2 + 11, c2 + 12, ly2 + 11, lw=1.4, rgb=OI_PURPLE, dash="5 2"); c.text(c2 + 15, ly2 + 8, f"CUTLASS ({s_f16['guided_vs_cutlass_grouped_warm']['geomean']:.2f}x)", size=5.9)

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
    # make_fig4(data, t4_data, a100_data, h100_data)  # unused fig4_npu_moe_ragged


if __name__ == "__main__":
    main()
