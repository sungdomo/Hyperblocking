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

# Colorblind-friendly Okabe-Ito / publication palette (RGB in 0..1)
NAVY = (0.10, 0.24, 0.48)
CRIMSON = (0.80, 0.16, 0.16)
TEAL = (0.04, 0.52, 0.46)
AMBER = (0.86, 0.48, 0.04)
PURPLE = (0.48, 0.22, 0.62)
SLATE = (0.38, 0.42, 0.48)
GRAY_GRID = (0.86, 0.88, 0.90)
BLACK = (0.08, 0.08, 0.10)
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
                 rgb: Tuple[float, float, float] = NAVY, dash: str = "") -> None:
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
        col = (0.76, 0.36, 0.36) if tgt != 1.25 else (0.65, 0.15, 0.15)
        dash = "3 2" if tgt > 1.25 else ""
        if upper_pts:
            c.polyline(upper_pts, lw=0.85, rgb=col, dash=dash)
        if lower_pts:
            c.polyline(lower_pts, lw=0.85, rgb=col, dash=dash)

    for pt in p0["ess_sample"]:
        px = map_log(min(256.0, max(1.0, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.0, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("sq", px, py, NAVY, lw=0.85)
    for pt in p0["lrw_sample"]:
        px = map_log(min(256.0, max(1.0, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.0, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("circ", px, py, TEAL, lw=0.85)
    for pt in p0["tss_sample"]:
        px = map_log(min(256.0, max(1.0, pt["epsilon"])), 1, 256, ax0, ax0 + aw)
        py = map_log(min(256.0, max(1.0, pt["rho"])), 1, 256, ay0, ay0 + ah)
        c.marker("plus", px, py, AMBER, lw=0.95)

    hx = map_log(1.05, 1, 256, ax0, ax0 + aw)
    hy_98 = map_log(4.0, 1, 256, ay0, ay0 + ah)
    c.marker("fillcirc", hx + 2, hy_98, CRIMSON)
    c.text(hx + 8, hy_98 - 2, "HT-98 (1.25)", size=7.8, bold=True, rgb=CRIMSON)
    c.clip_end()

    c.text(map_log(2.2, 1, 256, ax0, ax0 + aw), map_log(2.0, 1, 256, ay0, ay0 + ah), "1.25", size=7.2, rgb=CRIMSON)
    c.text(map_log(8.0, 1, 256, ax0, ax0 + aw), map_log(7.5, 1, 256, ay0, ay0 + ah), "1.75", size=7.2, rgb=(0.65, 0.25, 0.25))
    c.text(map_log(22.0, 1, 256, ax0, ax0 + aw), map_log(22.0, 1, 256, ay0, ay0 + ah), "3.0", size=7.2, rgb=(0.65, 0.25, 0.25))
    c.text(map_log(60.0, 1, 256, ax0, ax0 + aw), map_log(70.0, 1, 256, ay0, ay0 + ah), "6.0", size=7.2, rgb=(0.65, 0.25, 0.25))

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 14, "Tile Eccentricity (epsilon = max/min)", size=9.0, align="center")
    c.text(18, ay0 + ah / 2, "Inverse Working Set (rho = C / W)", size=9.0, align="center", angle=90)

    lx, ly, lw_b, lh_b = ax0 + aw - 104, ay0 + ah - 68, 98, 62
    c.rect(lx, ly, lw_b, lh_b, fill=WHITE, stroke=SLATE, lw=0.6)
    c.marker("sq", lx + 12, ly + 50, NAVY); c.text(lx + 22, ly + 47, "ESS (mean 5.47)", size=7.8)
    c.marker("circ", lx + 12, ly + 36, TEAL); c.text(lx + 22, ly + 33, "LRW (mean 1.40)", size=7.8)
    c.marker("plus", lx + 12, ly + 22, AMBER); c.text(lx + 22, ly + 19, "TSS (mean 1.30)", size=7.8)
    c.marker("fillcirc", lx + 12, ly + 9, CRIMSON); c.text(lx + 22, ly + 6, "HT-98 (fixed 1.25)", size=7.8)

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
            c.polyline(pts, lw=0.85, rgb=(0.68, 0.30, 0.30), dash="3 2")
            idx_lbl = int(len(pts) * 0.85) if j_tgt <= 1.26 else (int(len(pts) * 0.72) if j_tgt <= 1.5 else len(pts) // 2)
            mid_pt = pts[idx_lbl]
            c.text(mid_pt[0] + 2, mid_pt[1] + 3, f"J*={j_tgt:g}", size=7.2, rgb=(0.55, 0.18, 0.18))

    ops = p0["unified_operating_points"]
    style_map = {
        "Unpadded PoT": ("fillsq", SLATE, (8, -11), "Unpadded PoT (J*=4.50; GPU: 3.54)"),
        "Aligned Pad (ld=132)": ("fillsq", AMBER, (8, -2), "Aligned Pad (J*=2.51, 3.0% waste)"),
        "1998 Dummy HT": ("tri", PURPLE, (52, 24), "1998 Dummy HT (J*=1.09, 25% waste)"),
        "Goto/BLIS Panel": ("circ", TEAL, (36, 3), "Goto/BLIS Panel (J*=1.03)"),
        "Gen. Hyperblocking": ("fillcirc", CRIMSON, (16, 12), "Gen. HT (J*=1.00, 0% waste)"),
    }
    for op in ops:
        mk, col, (dx, dy), lbl = style_map[op["name"]]
        px = map_log(max(1.03, op["epsilon"]), 1, 32, bx0, bx0 + bw)
        py = map_log(max(1.03, op["kappa"]), 1, 10, by0, by0 + bh)
        if op["name"] == "1998 Dummy HT":
            py += 4
        c.marker(mk, px, py, col, lw=1.2)
        if op["name"] in ("1998 Dummy HT", "Goto/BLIS Panel", "Gen. Hyperblocking"):
            c.line(px + 2, py, px + dx - 2, py + dy + 2, lw=0.6, rgb=col)
        c.text(px + dx, py + dy, lbl, size=7.4, bold=(op["name"] == "Gen. Hyperblocking"), rgb=col)

    x_unp = map_log(1.03, 1, 32, bx0, bx0 + bw)
    y_unp = map_log(8.0, 1, 10, by0, by0 + bh)
    y_pad = map_log(4.0, 1, 10, by0, by0 + bh)
    y_ht = map_log(1.06, 1, 10, by0, by0 + bh)
    c.line(x_unp, y_unp - 4, x_unp, y_pad + 4, lw=1.1, rgb=NAVY, dash="2 2")
    c.line(x_unp, y_pad - 4, x_unp, y_ht + 4, lw=1.1, rgb=NAVY, dash="2 2")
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

    # --- Panel (a): Grouped bar chart of Intra-Tile SMEM Wavefront Multipliers (6 schemes) ---
    ax0, ay0, aw, ah = 54, 52, 296, 184
    c.text(ax0 + aw / 2, 253, "(a) SMEM Intra-Tile Serialization (128x128x32 fp32)", size=9.6, bold=True, align="center")

    scheme_order = [
        ("Unpadded (ld=128)", "Unpad"),
        ("Aligned Pad (ld=132)", "Pad132"),
        ("CuTe Swizzle<3,2,3>", "CuTe323"),
        ("CuTe Swizzle<3,2,7>", "CuTe327"),
        ("Dense GF(2) (nnz=10)", "DenseF2"),
        ("GF(2) Intra-Swizzle Only", "MinGF2"),
    ]
    y_max = 8.8
    for yv in [1, 2, 4, 6, 8]:
        py = map_lin(yv, 0, y_max, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}x", size=8.0, align="right")
    py1 = map_lin(1.0, 0, y_max, ay0, ay0 + ah)
    c.line(ax0, py1, ax0 + aw, py1, lw=0.9, rgb=CRIMSON, dash="3 2")

    grp_w = aw / len(scheme_order)
    bar_w = grp_w * 0.24
    for idx, (key, short) in enumerate(scheme_order):
        sc = p1["schemes"][key]
        gx = ax0 + idx * grp_w + grp_w * 0.12
        v_stage = sc["intra"]["kappa_a_stage"]
        v_frag = sc["intra"]["kappa_a_frag_S"]
        v_tot = sc["total_ratio_S"]
        vals = [(v_stage, NAVY), (v_frag, AMBER), (v_tot, TEAL)]
        for b_i, (val, col) in enumerate(vals):
            bx = gx + b_i * (bar_w + 1.2)
            bh_val = map_lin(val, 0, y_max, ay0, ay0 + ah) - ay0
            c.rect(bx, ay0, bar_w, bh_val, fill=col, stroke=BLACK, lw=0.4)
            if val >= 1.0:
                c.text(bx + bar_w / 2, ay0 + bh_val + 3, f"{val:.1f}", size=5.8, align="center")
        c.text(ax0 + (idx + 0.5) * grp_w, ay0 - 12, short, size=7.1, bold=(short == "MinGF2"), align="center")

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(18, ay0 + ah / 2, "Wavefront Serialization Ratio (x Ideal)", size=9.0, align="center", angle=90)

    lx, ly = ax0 + aw - 126, ay0 + ah - 50
    c.rect(lx, ly, 120, 44, fill=WHITE, stroke=SLATE, lw=0.6)
    c.rect(lx + 6, ly + 31, 9, 7, fill=NAVY, stroke=BLACK, lw=0.3); c.text(lx + 19, ly + 31, "A_stage Store (Transp.)", size=7.3)
    c.rect(lx + 6, ly + 18, 9, 7, fill=AMBER, stroke=BLACK, lw=0.3); c.text(lx + 19, ly + 18, "A_frag Load (Model S)", size=7.3)
    c.rect(lx + 6, ly + 5, 9, 7, fill=TEAL, stroke=BLACK, lw=0.3); c.text(lx + 19, ly + 5, "Total Intra WF / Ideal", size=7.3)

    # --- Panel (b): Measured NVIDIA H100 FP16 Tensor-Core GEMM Throughput vs. N (Exp 6A) ---
    bx0, by0, bw, bh = 420, 52, 275, 184
    c.text(bx0 + bw / 2, 253, "(b) Measured H100 FP16 Tensor-Core GEMM", size=9.6, bold=True, align="center")

    x_min, x_max = 700.0, 8600.0
    y_min, y_max_b = 0.0, 830.0
    for xv in [1024, 2048, 4096, 6144, 8192]:
        px = map_lin(xv, x_min, x_max, bx0, bx0 + bw)
        c.line(px, by0, px, by0 + bh, lw=0.45, rgb=GRAY_GRID)
        c.text(px, by0 - 12, str(xv), size=8.0, align="center")
    for yv in [0, 200, 400, 600, 800]:
        py = map_lin(yv, y_min, y_max_b, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}", size=8.0, align="right")

    sweep = h100_data["exp6a_tc_gemm"]
    c.clip_begin(bx0, by0, bw, bh)
    series = [
        ("unpadded_tflops", NAVY, "2 2", 1.25, "plus"),
        ("pad72_tflops", AMBER, "4 2", 1.35, "circ"),
        ("tma_wgmma_tflops", CRIMSON, "", 1.65, "fillcirc"),
        ("swizzle128_tflops", TEAL, "", 1.85, "tri"),
        ("cublas_tflops", SLATE, "3 2", 1.45, "sq"),
    ]
    for key, col, dash, lw, mk in series:
        pts = [(map_lin(r["N"], x_min, x_max, bx0, bx0 + bw), map_lin(r[key], y_min, y_max_b, by0, by0 + bh)) for r in sweep]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.9)
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 18, "Square Matrix Dimension N (NVIDIA H100 Silicon)", size=9.0, align="center")
    c.text(380, by0 + bh / 2, "Achieved Throughput (TFLOPS)", size=9.0, align="center", angle=90)

    lx2, ly2 = bx0 + bw - 134, map_lin(410.0, y_min, y_max_b, by0, by0 + bh)
    c.rect(lx2, ly2, 128, 63, fill=WHITE, stroke=SLATE, lw=0.6)
    c.line(lx2 + 5, ly2 + 53, lx2 + 20, ly2 + 53, lw=1.45, rgb=SLATE, dash="3 2"); c.marker("sq", lx2 + 12.5, ly2 + 53, SLATE, 0.8); c.text(lx2 + 24, ly2 + 50, "cuBLAS Ref (Vendor)", size=6.9)
    c.line(lx2 + 5, ly2 + 41, lx2 + 20, ly2 + 41, lw=1.85, rgb=TEAL); c.marker("tri", lx2 + 12.5, ly2 + 41, TEAL, 0.8); c.text(lx2 + 24, ly2 + 38, "Swizzle 128B (HMMA)", size=6.9, bold=True, rgb=TEAL)
    c.line(lx2 + 5, ly2 + 29, lx2 + 20, ly2 + 29, lw=1.65, rgb=CRIMSON); c.marker("fillcirc", lx2 + 12.5, ly2 + 29, CRIMSON, 0.8); c.text(lx2 + 24, ly2 + 26, "Hopper TMA+wgmma", size=6.9, rgb=CRIMSON)
    c.line(lx2 + 5, ly2 + 17, lx2 + 20, ly2 + 17, lw=1.35, rgb=AMBER, dash="4 2"); c.marker("circ", lx2 + 12.5, ly2 + 17, AMBER, 0.8); c.text(lx2 + 24, ly2 + 14, "Aligned Pad (ld=72)", size=6.9)
    c.line(lx2 + 5, ly2 + 5, lx2 + 20, ly2 + 5, lw=1.25, rgb=NAVY, dash="2 2"); c.marker("plus", lx2 + 12.5, ly2 + 5, NAVY, 0.8); c.text(lx2 + 24, ly2 + 2, "Unpadded (ld=64)", size=6.9)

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
    c.text(ax0 + aw / 2, 274, "(a) 1-Ch DRAMsim3 Bandwidth (% of 16 GB/s)", size=9.8, bold=True, align="center")

    # 1-line horizontal legend above Panel (a) frame
    c.rect(ax0 + 22, ay0 + ah + 8, 9, 7, fill=NAVY, stroke=BLACK, lw=0.3)
    c.text(ax0 + 34, ay0 + ah + 8, "FR-FCFS (Out-of-Order)", size=7.4)
    c.rect(ax0 + 158, ay0 + ah + 8, 9, 7, fill=TEAL, stroke=BLACK, lw=0.3)
    c.text(ax0 + 170, ay0 + ah + 8, "FIFO (In-Order)", size=7.4)

    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}%", size=8.0, align="right")

    bars_1ch = [
        ("Sep", gm1["Separate W+S"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Separate W+S"]["fifo"]["pct_of_16gbps_peak"], False),
        ("1DBDL", gm1["Single-Array BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Single-Array BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("WavBDL", gm1["Wave-Striped BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Wave-Striped BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("RowBDL", gm1["Row-Aligned Wave-BDL"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Row-Aligned Wave-BDL"]["fifo"]["pct_of_16gbps_peak"], False),
        ("HT-G", gm1["Coupled Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"], gm1["Coupled Hyperblocking"]["fifo"]["pct_of_16gbps_peak"], True),
        ("Contig", kv1["Contiguous Strided KV"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Contiguous Strided KV"]["fifo"]["pct_of_16gbps_peak"], False),
        ("4KBClr", kv1["Bank-Colored 4KB PagedAttn"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-Colored 4KB PagedAttn"]["fifo"]["pct_of_16gbps_peak"], False),
        ("1KBXOR", kv1["Bank-XOR 1KB Sub-Paged KV"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-XOR 1KB Sub-Paged KV"]["fifo"]["pct_of_16gbps_peak"], False),
        ("HT-KV", kv1["Bank-Partitioned KV Hyperblocking"]["frfcfs"]["pct_of_16gbps_peak"], kv1["Bank-Partitioned KV Hyperblocking"]["fifo"]["pct_of_16gbps_peak"], True),
    ]
    sep_x = ax0 + aw * (5.0 / 9.0)
    c.line(sep_x, ay0, sep_x, ay0 + ah, lw=0.8, rgb=SLATE, dash="3 2")
    c.text(ax0 + aw * (2.5 / 9.0), ay0 + ah - 12, "INT4 GEMV", size=8.0, bold=True, align="center", rgb=NAVY)
    c.text(ax0 + aw * (7.0 / 9.0), ay0 + ah - 12, "Paged KV-Cache", size=8.0, bold=True, align="center", rgb=NAVY)

    slot_w = aw / len(bars_1ch)
    bw_p = slot_w * 0.34
    for i, (lbl, v_fr, v_fi, is_ht) in enumerate(bars_1ch):
        gx = ax0 + i * slot_w + slot_w * 0.13
        h_fr = map_lin(v_fr, 0, 118, ay0, ay0 + ah) - ay0
        h_fi = map_lin(v_fi, 0, 118, ay0, ay0 + ah) - ay0
        c.rect(gx, ay0, bw_p, h_fr, fill=NAVY, stroke=BLACK, lw=0.45)
        c.rect(gx + bw_p + 0.8, ay0, bw_p, h_fi, fill=TEAL, stroke=BLACK, lw=0.45)
        c.text(gx + bw_p / 2, ay0 + h_fr + 3, f"{v_fr:.0f}", size=5.6, bold=is_ht, align="center")
        c.text(gx + bw_p * 1.5 + 0.8, ay0 + h_fi + 3, f"{v_fi:.0f}", size=5.4, bold=is_ht, align="center")
        c.text(ax0 + (i + 0.5) * slot_w, ay0 - 12, lbl, size=5.9, bold=is_ht, align="center")

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(16, ay0 + ah / 2, "Achieved HBM Bus BW (% Peak)", size=9.0, align="center", angle=90)

    # --- Panel (b): 8-Channel DRAMsim3 Stack Bandwidth (rorababgchco vs rochrababgco FR-FCFS) ---
    bx0, by0, bw, bh = 418, 48, 282, 182
    c.text(bx0 + bw / 2, 274, "(b) 8-Ch DRAMsim3 Stack (% of 128 GB/s FR-FCFS)", size=9.8, bold=True, align="center")

    # 1-line horizontal legend above Panel (b) frame
    c.rect(bx0 + 12, by0 + bh + 8, 9, 7, fill=NAVY, stroke=BLACK, lw=0.3)
    c.text(bx0 + 24, by0 + bh + 8, "rorababgchco (Fine Ch.)", size=7.2)
    c.rect(bx0 + 140, by0 + bh + 8, 9, 7, fill=CRIMSON, stroke=BLACK, lw=0.3)
    c.text(bx0 + 152, by0 + bh + 8, "rochrababgco (Coarse PIM)", size=7.2)

    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 118, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}%", size=8.0, align="right")

    bars_8ch = [
        ("Sep", gm8["Separate W+S"]["frfcfs_8ch"]["pct_of_peak"], gm8["Separate W+S"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("1DBDL", gm8["Single-Array BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Single-Array BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("WavBDL", gm8["Wave-Striped BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Wave-Striped BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("RowBDL", gm8["Row-Aligned Wave-BDL"]["frfcfs_8ch"]["pct_of_peak"], gm8["Row-Aligned Wave-BDL"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("HT-G", gm8["Coupled Hyperblocking"]["frfcfs_8ch"]["pct_of_peak"], gm8["Coupled Hyperblocking"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], True),
        ("Contig", kv8["Contiguous Strided KV"]["frfcfs_8ch"]["pct_of_peak"], kv8["Contiguous Strided KV"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("4KBClr", kv8["Bank-Colored 4KB PagedAttn"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-Colored 4KB PagedAttn"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("1KBXOR", kv8["Bank-XOR 1KB Sub-Paged KV"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-XOR 1KB Sub-Paged KV"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], False),
        ("HT-KV", kv8["Bank-Partitioned KV Hyperblocking"]["frfcfs_8ch"]["pct_of_peak"], kv8["Bank-Partitioned KV Hyperblocking"]["frfcfs_8ch_rochrababgco"]["pct_of_peak"], True),
    ]
    sep_x2 = bx0 + bw * (5.0 / 9.0)
    c.line(sep_x2, by0, sep_x2, by0 + bh, lw=0.8, rgb=SLATE, dash="3 2")
    c.text(bx0 + bw * (2.5 / 9.0), by0 + bh - 12, "INT4 GEMV", size=8.0, bold=True, align="center", rgb=NAVY)
    c.text(bx0 + bw * (7.0 / 9.0), by0 + bh - 12, "Paged KV-Cache", size=8.0, bold=True, align="center", rgb=NAVY)

    slot_w2 = bw / len(bars_8ch)
    bw_p2 = slot_w2 * 0.34
    for i, (lbl, v_ro, v_ch, is_ht) in enumerate(bars_8ch):
        gx = bx0 + i * slot_w2 + slot_w2 * 0.13
        h_ro = map_lin(v_ro, 0, 118, by0, by0 + bh) - by0
        h_ch = map_lin(v_ch, 0, 118, by0, by0 + bh) - by0
        c.rect(gx, by0, bw_p2, h_ro, fill=NAVY, stroke=BLACK, lw=0.45)
        c.rect(gx + bw_p2 + 0.8, by0, bw_p2, h_ch, fill=CRIMSON, stroke=BLACK, lw=0.45)
        c.text(gx + bw_p2 / 2, by0 + h_ro + 3, f"{v_ro:.0f}", size=5.6, bold=is_ht, align="center")
        c.text(gx + bw_p2 * 1.5 + 0.8, by0 + h_ch + 3, f"{v_ch:.0f}", size=5.4, bold=is_ht, align="center")
        c.text(bx0 + (i + 0.5) * slot_w2, by0 - 12, lbl, size=5.8, bold=is_ht, align="center")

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
        ("full_pad128_ms", AMBER, "3 2", 1.25, "plus"),
        ("packed_unswizzled_ms", PURPLE, "2 2", 1.2, "tri"),
        ("unpacked_64x64_ms", TEAL, "4 2", 1.2, "circ"),
        ("always_hb_ms", NAVY, "5 2", 1.25, "circ"),
        ("unpacked_ms", SLATE, "", 1.2, "sq"),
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
    c.polyline(pts_gui, lw=2.0, rgb=CRIMSON)
    for px, py in pts_gui:
        c.marker("fillcirc", px, py, CRIMSON)

    emp_x = map_log(m_emp_h100, x_lo, x_hi, ax0, ax0 + aw)
    hat_x = map_log(m_hat_h100, x_lo, x_hi, ax0, ax0 + aw)
    c.line(hat_x, ay0, hat_x, ay0 + ah, lw=1.0, rgb=CRIMSON, dash="4 2")
    c.line(emp_x, ay0, emp_x, ay0 + ah, lw=0.85, rgb=SLATE, dash="2 2")
    c.text(hat_x - 3, map_lin(0.202, y_lo, y_hi, ay0, ay0 + ah), f"Prosp={m_hat_h100}", size=7.2, bold=True, align="right", rgb=CRIMSON)
    c.text(emp_x + 3, map_lin(0.218, y_lo, y_hi, ay0, ay0 + ah), f"Emp={m_emp_h100}", size=7.2, align="left", rgb=SLATE)
    c.clip_end()

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 16, "Dynamic Expert Token Count M_e (log scale, H100)", size=8.8, align="center")
    c.text(16, ay0 + ah / 2, "Measured H100 Kernel Latency (ms)", size=8.8, align="center", angle=90)

    # Clear band between Full-Pad-128 (0.241 ms) and 64x64 curves (<= 0.103 ms) for M_e in [8..128]
    lx, ly = ax0 + 6, ay0 + 58
    c.rect(lx, ly, 134, 78, fill=WHITE, stroke=SLATE, lw=0.6)
    c.line(lx + 6, ly + 68, lx + 22, ly + 68, lw=1.25, rgb=AMBER, dash="3 2"); c.text(lx + 26, ly + 65, "Full-Pad-128 (128x128)", size=7.0)
    c.line(lx + 6, ly + 56, lx + 22, ly + 56, lw=1.2, rgb=PURPLE, dash="2 2"); c.text(lx + 26, ly + 53, "Pack-Unsw (64x64)", size=7.0)
    c.line(lx + 6, ly + 44, lx + 22, ly + 44, lw=1.2, rgb=TEAL, dash="4 2"); c.text(lx + 26, ly + 41, "Unpacked (64x64)", size=7.0)
    c.line(lx + 6, ly + 32, lx + 22, ly + 32, lw=1.2, rgb=SLATE); c.text(lx + 26, ly + 29, "Unpacked (16x64)", size=7.0)
    c.line(lx + 6, ly + 20, lx + 22, ly + 20, lw=1.25, rgb=NAVY, dash="5 2"); c.text(lx + 26, ly + 17, "Always-HB (64x64)", size=7.0)
    c.line(lx + 6, ly + 8, lx + 22, ly + 8, lw=2.0, rgb=CRIMSON); c.text(lx + 26, ly + 5, "J*-Guided (20/21, 0.3% reg)", size=7.0, bold=True, rgb=CRIMSON)

    # --- Panel (b): Multi-GPU Speedup Ratio T_unp(16x64) / T_HB(64x64) & 8x M_crit Shift ---
    bx0, by0, bw, bh = 420, 48, 275, 184
    c.text(bx0 + bw / 2, 250, "(b) Multi-GPU MoE Speedup & Out-of-Sample M_crit", size=9.6, bold=True, align="center")

    y_lo_b, y_hi_b = 0.36, 1.62
    for xv in [8, 16, 32, 64, 128, 256, 512, 1024]:
        px = map_log(xv, x_lo, x_hi, bx0, bx0 + bw)
        c.line(px, by0, px, by0 + bh, lw=0.45, rgb=GRAY_GRID)
        c.text(px, by0 - 12, str(xv), size=7.6, align="center")
    for yv in [0.5, 0.75, 1.0, 1.25, 1.5]:
        py = map_lin(yv, y_lo_b, y_hi_b, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv:.2f}x", size=7.6, align="right")

    cal_gpus = data["pillar0_calibration_sensitivity"]["multi_gpu_prospective_calibration"]["gpus"]
    gpu_curves = [
        ("t4", t4_data, TEAL, "tri", 1.55),
        ("h100", h100_data, CRIMSON, "fillcirc", 1.85),
        ("a100", a100_data, NAVY, "sq", 1.55),
    ]

    c.clip_begin(bx0, by0, bw, bh)
    py_one = map_lin(1.0, y_lo_b, y_hi_b, by0, by0 + bh)
    c.line(bx0, py_one, bx0 + bw, py_one, lw=1.0, rgb=SLATE, dash="3 2")

    for gkey, gdata, col, mk, lw in gpu_curves:
        grows = gdata["exp4_moe_ragged"]["rows"]
        pts = [
            (
                map_log(r["M_e"], x_lo, x_hi, bx0, bx0 + bw),
                map_lin(r["unpacked_ms"] / r["always_hb_ms"], y_lo_b, y_hi_b, by0, by0 + bh),
            )
            for r in grows
        ]
        c.polyline(pts, lw=lw, rgb=col)
        for px, py in pts:
            c.marker(mk, px, py, col, lw=0.85)
        m_hat = cal_gpus[gkey]["m_crit_prospective"]
        mx = map_log(m_hat, x_lo, x_hi, bx0, bx0 + bw)
        c.line(mx, by0, mx, py_one + 14, lw=0.9, rgb=col, dash="3 2")

    m_t4 = cal_gpus["t4"]["m_crit_prospective"]
    m_h100 = cal_gpus["h100"]["m_crit_prospective"]
    m_a100 = cal_gpus["a100"]["m_crit_prospective"]
    c.text(map_log(m_t4, x_lo, x_hi, bx0, bx0 + bw) - 3, map_lin(0.40, y_lo_b, y_hi_b, by0, by0 + bh), f"M={m_t4}", size=7.0, bold=True, align="right", rgb=TEAL)
    c.text(map_log(m_h100, x_lo, x_hi, bx0, bx0 + bw) - 3, map_lin(0.40, y_lo_b, y_hi_b, by0, by0 + bh), str(m_h100), size=7.0, bold=True, align="right", rgb=CRIMSON)
    c.text(map_log(m_a100, x_lo, x_hi, bx0, bx0 + bw) + 3, map_lin(0.40, y_lo_b, y_hi_b, by0, by0 + bh), str(m_a100), size=7.0, bold=True, align="left", rgb=NAVY)
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 16, "Dynamic Expert Token Count M_e (log scale, 3 GPUs)", size=8.8, align="center")
    c.text(378, by0 + bh / 2, "Always-HB Speedup vs. Unp (16x64)", size=8.8, align="center", angle=90)

    lx2, ly2 = bx0 + 6, by0 + bh - 50
    c.rect(lx2, ly2, 128, 44, fill=WHITE, stroke=SLATE, lw=0.6)
    c.line(lx2 + 5, ly2 + 34, lx2 + 19, ly2 + 34, lw=1.55, rgb=TEAL); c.marker("tri", lx2 + 12, ly2 + 34, TEAL, 0.8); c.text(lx2 + 23, ly2 + 31, f"T4 (M={m_t4}, 8/9)", size=7.1)
    c.line(lx2 + 5, ly2 + 21, lx2 + 19, ly2 + 21, lw=1.85, rgb=CRIMSON); c.marker("fillcirc", lx2 + 12, ly2 + 21, CRIMSON, 0.8); c.text(lx2 + 23, ly2 + 18, f"H100 (M={m_h100}, 20/21)", size=7.1, bold=True, rgb=CRIMSON)
    c.line(lx2 + 5, ly2 + 8, lx2 + 19, ly2 + 8, lw=1.55, rgb=NAVY); c.marker("sq", lx2 + 12, ly2 + 8, NAVY, 0.8); c.text(lx2 + 23, ly2 + 5, f"A100 (M={m_a100}, 20/21)", size=7.1)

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
