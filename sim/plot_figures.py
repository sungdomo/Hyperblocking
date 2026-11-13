#!/usr/bin/env python3
"""
Pure-Python vector EPS figure generator for Hyperblocking Revisited.
Reads sim/results_summary.json, emits publication-quality EPS figures in figures/,
and compiles lossless vector PDF + 250-DPI PNG via Ghostscript (`gs`).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Callable, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parent.parent
SIM_JSON = ROOT / "sim" / "results_summary.json"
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
            self.cmds.append(f"gsave {x:.2f} {y:.2f} translate {angle:.1f} rotate 0 0 moveto ({ps_escape(txt)}) {show_cmd} grestore")
        else:
            self.cmds.append(f"{x:.2f} {y:.2f} moveto ({ps_escape(txt)}) {show_cmd}")

    def marker(self, kind: str, x: float, y: float, rgb: Tuple[float, float, float], lw: float = 0.9) -> None:
        self.set_color(rgb)
        self.cmds.append("[] 0 setdash")
        self.cmds.append(f"{lw:.2f} setlinewidth")
        if kind in ("circ", "fillcirc"):
            self.cmds.append(f"gsave {x:.2f} {y:.2f} 0 0 pop pop")
            self.cmds.pop()
            if kind == "circ":
                self.cmds.append(f"newpath {x:.2f} {y:.2f} 2.6 0 360 arc stroke")
            else:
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
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        subprocess.run(
            ["gs", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=png16m",
             "-r250", f"-sOutputFile={png_path}", str(eps_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        print(f"Generated {stem}.{{eps,pdf,png}}")


def map_lin(val: float, v0: float, v1: float, p0: float, p1: float) -> float:
    return p0 + (val - v0) / (v1 - v0) * (p1 - p0)


def map_log(val: float, v0: float, v1: float, p0: float, p1: float) -> float:
    return p0 + (math.log10(val) - math.log10(v0)) / (math.log10(v1) - math.log10(v0)) * (p1 - p0)


# =============================================================================
# Figure 1: 1998 CCM* Contour Map + 2026 Unified J* Contour Map
# =============================================================================

def make_fig1(data: dict) -> None:
    p0 = data["pillar0_ccm_and_unified_j"]
    c = EPSCanvas(720, 275)

    # --- Panel (a): 1998 CCM*(eps, rho) on log-log [1, 256] x [1, 256] ---
    ax0, ay0, aw, ah = 54, 44, 275, 196
    c.text(ax0 + aw / 2, 256, "(a) 1998 CCM* Diagnostic Map (N = 128..512)", size=10.5, bold=True, align="center")

    ticks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    for tv in ticks:
        tx = map_log(tv, 1, 256, ax0, ax0 + aw)
        ty = map_log(tv, 1, 256, ay0, ay0 + ah)
        c.line(tx, ay0, tx, ay0 + ah, lw=0.45, rgb=GRAY_GRID)
        c.line(ax0, ty, ax0 + aw, ty, lw=0.45, rgb=GRAY_GRID)
        c.text(tx, ay0 - 11, str(tv), size=8.0, align="center")
        c.text(ax0 - 5, ty - 3, str(tv), size=8.0, align="right")

    c.clip_begin(ax0, ay0, aw, ah)
    # Draw analytic CCM* contour curves: rho = solve(ccm*(eps, rho) = target)
    # Solve (rho + 1) / sqrt(rho) = 4 * target * sqrt(eps) / (eps + 1) = K
    # rho - K*sqrt(rho) + 1 = 0 => sqrt(rho) = (K +/- sqrt(K^2 - 4)) / 2
    contour_levels = [1.05, 1.25, 1.75, 3.0, 6.0]
    for idx, tgt in enumerate(contour_levels):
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
        # Combine branch seamlessly
        col = (0.76, 0.36, 0.36) if tgt != 1.25 else (0.65, 0.15, 0.15)
        dash = "3 2" if tgt > 1.25 else ""
        if upper_pts:
            c.polyline(upper_pts, lw=0.85, rgb=col, dash=dash)
        if lower_pts:
            c.polyline(lower_pts, lw=0.85, rgb=col, dash=dash)

    # Plot ESS, LRW, TSS samples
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

    # 1998 HT point (eps=1, rho=4) and 2026 Zero-waste HT (eps=1, rho=1.33)
    hx = map_log(1.05, 1, 256, ax0, ax0 + aw)
    hy_98 = map_log(4.0, 1, 256, ay0, ay0 + ah)
    c.marker("fillcirc", hx + 2, hy_98, CRIMSON)
    c.text(hx + 8, hy_98 - 2, "HT-98 (1.25)", size=7.8, bold=True, rgb=CRIMSON)
    c.clip_end()

    # Label contour levels cleanly along top/right inside panel
    c.text(map_log(2.2, 1, 256, ax0, ax0 + aw), map_log(2.0, 1, 256, ay0, ay0 + ah), "1.25", size=7.2, rgb=CRIMSON)
    c.text(map_log(8.0, 1, 256, ax0, ax0 + aw), map_log(7.5, 1, 256, ay0, ay0 + ah), "1.75", size=7.2, rgb=(0.65, 0.25, 0.25))
    c.text(map_log(22.0, 1, 256, ax0, ax0 + aw), map_log(22.0, 1, 256, ay0, ay0 + ah), "3.0", size=7.2, rgb=(0.65, 0.25, 0.25))
    c.text(map_log(60.0, 1, 256, ax0, ax0 + aw), map_log(70.0, 1, 256, ay0, ay0 + ah), "6.0", size=7.2, rgb=(0.65, 0.25, 0.25))

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 14, "Tile Eccentricity (epsilon = max/min)", size=9.0, align="center")
    c.text(18, ay0 + ah / 2, "Inverse Working Set (rho = C / W)", size=9.0, align="center", angle=90)

    # Legend for Panel (a) in top-right
    lx, ly, lw_b, lh_b = ax0 + aw - 104, ay0 + ah - 68, 98, 62
    c.rect(lx, ly, lw_b, lh_b, fill=WHITE, stroke=SLATE, lw=0.6)
    c.marker("sq", lx + 12, ly + 50, NAVY); c.text(lx + 22, ly + 47, "ESS (mean 5.47)", size=7.8)
    c.marker("circ", lx + 12, ly + 36, TEAL); c.text(lx + 22, ly + 33, "LRW (mean 1.40)", size=7.8)
    c.marker("plus", lx + 12, ly + 22, AMBER); c.text(lx + 22, ly + 19, "TSS (mean 1.30)", size=7.8)
    c.marker("fillcirc", lx + 12, ly + 9, CRIMSON); c.text(lx + 22, ly + 6, "HT-98 (fixed 1.25)", size=7.8)

    # --- Panel (b): 2026 Unified J*(epsilon, kappa) ---
    bx0, by0, bw, bh = 415, 44, 275, 196
    c.text(bx0 + bw / 2, 256, "(b) Unified J*(eps, kappa) Design Space", size=10.5, bold=True, align="center")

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
    # J*(eps, kappa) contours with rho=1, omega=0, alpha_mem=alpha_sram=1:
    # J* = 0.5 * ((eps+1)/(2*sqrt(eps)) + kappa) => kappa = 2*J* - (eps+1)/(2*sqrt(eps))
    for j_tgt in [1.25, 1.5, 2.0, 3.0, 4.5]:
        pts = []
        for i in range(180):
            eps = 1.0 * (32.0 ** (i / 179.0))
            kap = 2.0 * j_tgt - (eps + 1.0) / (2.0 * math.sqrt(eps))
            if 1.0 <= kap <= 10.0:
                pts.append((map_log(eps, 1, 32, bx0, bx0 + bw), map_log(kap, 1, 10, by0, by0 + bh)))
        if pts:
            c.polyline(pts, lw=0.85, rgb=(0.68, 0.30, 0.30), dash="3 2")
            # Put label near mid-right of curve (avoid bottom-left operating point labels)
            idx_lbl = int(len(pts) * 0.72) if j_tgt <= 1.5 else len(pts) // 2
            mid_pt = pts[idx_lbl]
            c.text(mid_pt[0] + 2, mid_pt[1] + 3, f"J*={j_tgt:.2g}", size=7.2, rgb=(0.55, 0.18, 0.18))

    # Plot operating points from data
    ops = p0["unified_operating_points"]
    style_map = {
        "Unpadded PoT": ("fillsq", SLATE, (8, -11), "Unpadded PoT (J*=4.50)"),
        "Aligned Pad (ld=132)": ("fillsq", AMBER, (8, -2), "Aligned Pad (J*=2.51, 3.0% waste)"),
        "1998 Dummy HT": ("tri", PURPLE, (52, 24), "1998 Dummy HT (J*=1.09, 25% waste)"),
        "Goto/BLIS Panel": ("circ", TEAL, (36, 3), "Goto/BLIS Panel (J*=1.04)"),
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

    # Trajectory arrow: Unpadded -> Aligned Pad -> Gen. HT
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
# Figure 2: GPU Shared Memory / TMEM Stage Contention & N-Sweep
# =============================================================================

def make_fig2(data: dict) -> None:
    p1 = data["pillar1_gpu_smem"]
    c = EPSCanvas(720, 270)

    # --- Panel (a): Grouped bar chart of Wavefront Serialization ---
    ax0, ay0, aw, ah = 54, 52, 285, 182
    c.text(ax0 + aw / 2, 250, "(a) SMEM Wavefront Serialization (128x128x32 fp32)", size=10.0, bold=True, align="center")

    scheme_order = [
        ("Unpadded (ld=128)", "Unpadded"),
        ("Odd-Pad (ld=129, scalar)", "Odd-Pad"),
        ("Aligned Pad (ld=132)", "Pad-132"),
        ("GF(2) Intra-Swizzle Only", "GF(2) Only"),
        ("Full Hyperblocking (GF(2)+Rot)", "Full HT"),
    ]
    y_max = 8.5
    for yv in [1, 2, 4, 6, 8]:
        py = map_lin(yv, 0, y_max, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}x", size=8.0, align="right")
    # Ideal line at 1.0x
    py1 = map_lin(1.0, 0, y_max, ay0, ay0 + ah)
    c.line(ax0, py1, ax0 + aw, py1, lw=0.9, rgb=CRIMSON, dash="3 2")

    grp_w = aw / len(scheme_order)
    bar_w = grp_w * 0.25
    for idx, (key, short) in enumerate(scheme_order):
        sc = p1["schemes"][key]
        gx = ax0 + idx * grp_w + grp_w * 0.14
        v_intra = sc["intra"]["total_wf_S"] / 1280.0
        v_cross = sc["kappa_cross_port"]
        v_eff = sc["kappa_effective_concurrent"]
        vals = [(v_intra, NAVY), (v_cross, AMBER), (v_eff, TEAL)]
        for b_i, (val, col) in enumerate(vals):
            bx = gx + b_i * (bar_w + 1.5)
            bh = map_lin(val, 0, y_max, ay0, ay0 + ah) - ay0
            c.rect(bx, ay0, bar_w, bh, fill=col, stroke=BLACK, lw=0.4)
            if val >= 1.0:
                c.text(bx + bar_w / 2, ay0 + bh + 3, f"{val:.1f}", size=6.5, align="center")
        c.text(ax0 + (idx + 0.5) * grp_w, ay0 - 12, short, size=8.0, align="center")

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(18, ay0 + ah / 2, "Normalized Wavefront Penalty (x Ideal)", size=9.0, align="center", angle=90)

    # Legend inside top-right of Panel (a)
    lx, ly = ax0 + aw - 118, ay0 + ah - 50
    c.rect(lx, ly, 112, 44, fill=WHITE, stroke=SLATE, lw=0.6)
    c.rect(lx + 6, ly + 31, 9, 7, fill=NAVY, stroke=BLACK, lw=0.3); c.text(lx + 19, ly + 31, "Intra-Tile (Model S)", size=7.5)
    c.rect(lx + 6, ly + 18, 9, 7, fill=AMBER, stroke=BLACK, lw=0.3); c.text(lx + 19, ly + 18, "Cross-Stage Port", size=7.5)
    c.rect(lx + 6, ly + 5, 9, 7, fill=TEAL, stroke=BLACK, lw=0.3); c.text(lx + 19, ly + 5, "Concurrent Total", size=7.5)

    # --- Panel (b): Problem-size N sweep (256..4096) ---
    bx0, by0, bw, bh = 415, 52, 275, 182
    c.text(bx0 + bw / 2, 250, "(b) Memory + SMEM Cost vs. Problem Size N", size=10.0, bold=True, align="center")

    for xv in [512, 1024, 2048, 3072, 4096]:
        px = map_lin(xv, 256, 4096, bx0, bx0 + bw)
        c.line(px, by0, px, by0 + bh, lw=0.45, rgb=GRAY_GRID)
        c.text(px, by0 - 12, str(xv), size=8.0, align="center")
    for yv in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        py = map_lin(yv, 0.8, 4.85, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv:.1f}x", size=8.0, align="right")

    sweep = p1["n_sweep"]
    c.clip_begin(bx0, by0, bw, bh)
    series = [
        ("unpadded", SLATE, "1 0", 1.1),
        ("aligned_pad", AMBER, "3 2", 1.2),
        ("gf2_intra_only", NAVY, "5 2", 1.3),
        ("full_hyperblocking", CRIMSON, "", 1.8),
    ]
    for key, col, dash, lw in series:
        pts = [(map_lin(r["n"], 256, 4096, bx0, bx0 + bw), map_lin(r[key], 0.8, 4.85, by0, by0 + bh)) for r in sweep]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
    c.clip_end()

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(bx0 + bw / 2, 18, "Matrix Dimension N", size=9.0, align="center")
    c.text(377, by0 + bh / 2, "Normalized Kernel Memory Cost", size=9.0, align="center", angle=90)

    lx2, ly2 = bx0 + bw - 134, by0 + bh - 62
    c.rect(lx2, ly2, 128, 56, fill=WHITE, stroke=SLATE, lw=0.6)
    c.line(lx2 + 6, ly2 + 46, lx2 + 22, ly2 + 46, lw=1.2, rgb=SLATE); c.text(lx2 + 26, ly2 + 43, "Unpadded (ld=128)", size=7.5)
    c.line(lx2 + 6, ly2 + 33, lx2 + 22, ly2 + 33, lw=1.2, rgb=AMBER, dash="3 2"); c.text(lx2 + 26, ly2 + 30, "Aligned Pad (ld=132)", size=7.5)
    c.line(lx2 + 6, ly2 + 20, lx2 + 22, ly2 + 20, lw=1.3, rgb=NAVY, dash="5 2"); c.text(lx2 + 26, ly2 + 17, "GF(2) Swizzle Only", size=7.5)
    c.line(lx2 + 6, ly2 + 7, lx2 + 22, ly2 + 7, lw=1.8, rgb=CRIMSON); c.text(lx2 + 26, ly2 + 4, "Full Hyperblocking", size=7.5, bold=True, rgb=CRIMSON)

    c.save_and_convert("fig2_gpu_stages")


# =============================================================================
# Figure 3: HBM-PIM DRAM Row-Buffer Conflicts & Decode Bandwidth
# =============================================================================

def make_fig3(data: dict) -> None:
    p2 = data["pillar2_hbm_pim_llm"]
    c = EPSCanvas(720, 275)

    # --- Panel (a): Row-buffer conflict rate vs D in [1024, 8192] ---
    ax0, ay0, aw, ah = 54, 48, 290, 188
    c.text(ax0 + aw / 2, 253, "(a) HBM-PIM Row-Buffer Conflict Rate (INT4 GEMV)", size=10.0, bold=True, align="center")

    for xv in [1024, 2048, 4096, 6144, 8192]:
        px = map_lin(xv, 1024, 8192, ax0, ax0 + aw)
        c.line(px, ay0, px, ay0 + ah, lw=0.45, rgb=GRAY_GRID)
        c.text(px, ay0 - 12, str(xv), size=8.0, align="center")
    for yv in [0, 15, 30, 45, 60, 75]:
        py = map_lin(yv, 0, 75, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv}%", size=8.0, align="right")

    c.clip_begin(ax0, ay0, aw, ah)
    ds = p2["d_sweep"]
    for key, col, dash, lw in [
        ("separate_miss_pct", SLATE, "2 2", 1.2),
        ("tiled_miss_pct", NAVY, "", 1.15),
        ("bdl_miss_pct", TEAL, "4 2", 1.4),
        ("hyper_miss_pct", CRIMSON, "", 2.0),
    ]:
        pts = [(map_lin(r["D"], 1024, 8192, ax0, ax0 + aw), map_lin(r[key], 0, 75, ay0, ay0 + ah)) for r in ds]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)
    c.clip_end()

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 16, "LLM Hidden Dimension D", size=9.0, align="center")
    c.text(16, ay0 + ah / 2, "DRAM Row-Buffer Miss Rate (%)", size=9.0, align="center", angle=90)

    lx, ly = ax0 + 8, ay0 + ah - 62
    c.rect(lx, ly, 138, 56, fill=WHITE, stroke=SLATE, lw=0.6)
    c.line(lx + 6, ly + 46, lx + 22, ly + 46, lw=1.2, rgb=SLATE, dash="2 2"); c.text(lx + 26, ly + 43, "Separate W + S", size=7.5)
    c.line(lx + 6, ly + 33, lx + 22, ly + 33, lw=1.2, rgb=NAVY); c.text(lx + 26, ly + 30, "Tiled Unpacked", size=7.5)
    c.line(lx + 6, ly + 20, lx + 22, ly + 20, lw=1.4, rgb=TEAL, dash="4 2"); c.text(lx + 26, ly + 17, "Single-Array BDL", size=7.5)
    c.line(lx + 6, ly + 7, lx + 22, ly + 7, lw=2.0, rgb=CRIMSON); c.text(lx + 26, ly + 4, "Coupled Hyperblocking", size=7.5, bold=True, rgb=CRIMSON)

    # --- Panel (b): Effective HBM-PIM Bandwidth (% of peak) ---
    bx0, by0, bw, bh = 415, 48, 275, 188
    c.text(bx0 + bw / 2, 253, "(b) Effective Decode Bandwidth (% of Peak)", size=10.0, bold=True, align="center")

    for yv in [0, 20, 40, 60, 80, 100]:
        py = map_lin(yv, 0, 120, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, f"{yv}%", size=8.0, align="right")

    gs = p2["gemv_summary"]
    kvs = p2["kv_cache_summary"]
    bars = [
        ("Sep W+S", gs["separate_mean_bw_pct"], SLATE),
        ("Tiled", gs["tiled_mean_bw_pct"], NAVY),
        ("1D BDL", gs["bdl_mean_bw_pct"], TEAL),
        ("HT-GEMV", gs["hyper_mean_bw_pct"], CRIMSON),
        ("Contig KV", kvs["Contiguous Strided KV"]["bw_pct"], SLATE),
        ("Paged KV", kvs["Naive PagedAttention"]["bw_pct"], AMBER),
        ("HT-KV", kvs["Bank-Partitioned KV Hyperblocking"]["bw_pct"], CRIMSON),
    ]
    # Vertical separator between GEMV (first 4) and KV (last 3)
    sep_x = bx0 + bw * (4.0 / 7.0)
    c.line(sep_x, by0, sep_x, by0 + bh, lw=0.8, rgb=SLATE, dash="3 2")
    c.text(bx0 + bw * (2.0 / 7.0), by0 + bh - 13, "INT4 GEMV", size=8.2, bold=True, align="center", rgb=NAVY)
    c.text(bx0 + bw * (5.5 / 7.0), by0 + bh - 13, "Paged KV-Cache", size=8.2, bold=True, align="center", rgb=NAVY)

    slot_w = bw / len(bars)
    for i, (lbl, val, col) in enumerate(bars):
        x_b = bx0 + i * slot_w + slot_w * 0.2
        w_b = slot_w * 0.6
        h_b = map_lin(val, 0, 120, by0, by0 + bh) - by0
        c.rect(x_b, by0, w_b, h_b, fill=col, stroke=BLACK, lw=0.5)
        c.text(x_b + w_b / 2, by0 + h_b + 4, f"{val:.1f}%", size=7.0, bold=("HT" in lbl), align="center")
        c.text(x_b + w_b / 2, by0 - 12, lbl, size=7.3, align="center")

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(377, by0 + bh / 2, "Effective HBM Bandwidth (% Peak)", size=9.0, align="center", angle=90)

    c.save_and_convert("fig3_hbm_pim_llm")


# =============================================================================
# Figure 4: NPU Ragged MoE Crossover M_crit & 64-Rank Straggler Latency
# =============================================================================

def make_fig4(data: dict) -> None:
    p3 = data["pillar3_npu_moe"]
    c = EPSCanvas(720, 270)

    # --- Panel (a): Normalized per-expert cost J*(M_e) ---
    ax0, ay0, aw, ah = 54, 48, 285, 184
    c.text(ax0 + aw / 2, 249, "(a) Ragged MoE Expert Cost & Crossover M_crit", size=10.0, bold=True, align="center")

    for xv in [16, 64, 128, 256, 512, 1024]:
        px = map_log(xv, 8, 1024, ax0, ax0 + aw)
        c.line(px, ay0, px, ay0 + ah, lw=0.45, rgb=GRAY_GRID)
        c.text(px, ay0 - 12, str(xv), size=8.0, align="center")
    for yv in [1.0, 1.5, 2.0, 2.5, 3.0]:
        py = map_lin(yv, 0.9, 3.2, ay0, ay0 + ah)
        c.line(ax0, py, ax0 + aw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(ax0 - 5, py - 3, f"{yv:.1f}", size=8.0, align="right")

    c.clip_begin(ax0, ay0, aw, ah)
    sw = p3["me_sweep"]
    for key, col, dash, lw in [
        ("j_unpacked", SLATE, "", 1.15),
        ("j_always_pad", AMBER, "3 2", 1.3),
        ("j_always_hb", NAVY, "5 2", 1.25),
        ("j_guided", CRIMSON, "", 2.0),
    ]:
        pts = [(map_log(r["m_e"], 8, 1024, ax0, ax0 + aw), map_lin(min(3.15, r[key]), 0.9, 3.2, ay0, ay0 + ah)) for r in sw]
        c.polyline(pts, lw=lw, rgb=col, dash=dash)

    mc = p3["m_crit_analytical"]
    mc_x = map_log(mc, 8, 1024, ax0, ax0 + aw)
    c.line(mc_x, ay0, mc_x, ay0 + ah, lw=1.0, rgb=TEAL, dash="2 2")
    c.text(mc_x + 4, ay0 + ah - 18, f"M_crit = {mc}", size=8.0, bold=True, rgb=TEAL)
    c.clip_end()

    c.rect(ax0, ay0, aw, ah, fill=None, stroke=BLACK, lw=0.9)
    c.text(ax0 + aw / 2, 16, "Dynamic Expert Token Count M_e (log scale)", size=9.0, align="center")
    c.text(16, ay0 + ah / 2, "Normalized Cost Ratio J*(M_e)", size=9.0, align="center", angle=90)

    lx, ly = ax0 + aw - 128, ay0 + ah - 62
    c.rect(lx, ly, 122, 56, fill=WHITE, stroke=SLATE, lw=0.6)
    c.line(lx + 6, ly + 46, lx + 22, ly + 46, lw=1.2, rgb=SLATE); c.text(lx + 26, ly + 43, "Unpacked Tiled", size=7.5)
    c.line(lx + 6, ly + 33, lx + 22, ly + 33, lw=1.3, rgb=AMBER, dash="3 2"); c.text(lx + 26, ly + 30, "Always Pad-128", size=7.5)
    c.line(lx + 6, ly + 20, lx + 22, ly + 20, lw=1.3, rgb=NAVY, dash="5 2"); c.text(lx + 26, ly + 17, "Always Hyperblock", size=7.5)
    c.line(lx + 6, ly + 7, lx + 22, ly + 7, lw=2.0, rgb=CRIMSON); c.text(lx + 26, ly + 4, "J*-Guided Selective", size=7.5, bold=True, rgb=CRIMSON)

    # --- Panel (b): 256-expert EP64 Decode latency (mean rank, barrier max, p99) ---
    bx0, by0, bw, bh = 415, 48, 275, 184
    c.text(bx0 + bw / 2, 249, "(b) EP64 Decode Latency (256 Experts, ms)", size=10.0, bold=True, align="center")

    ymax_b = 11.2
    for yv in [0, 2, 4, 6, 8, 10]:
        py = map_lin(yv, 0, ymax_b, by0, by0 + bh)
        c.line(bx0, py, bx0 + bw, py, lw=0.45, rgb=GRAY_GRID)
        c.text(bx0 - 5, py - 3, str(yv), size=8.0, align="right")

    dist = p3["distributed_moe_ep64_decode"]
    cats = [
        ("Unpacked Tiled", "Unpacked"),
        ("Always Full-Pad-128", "Pad-128"),
        ("Always Hyperblock", "Always HT"),
        ("J*-Guided Hyperblocking", "J*-Guided"),
    ]
    cw = bw / len(cats)
    bw_sub = cw * 0.23
    for i, (k, lbl) in enumerate(cats):
        st = dist[k]
        gx = bx0 + i * cw + cw * 0.12
        items = [
            (st["mean_rank_ms"], TEAL),
            (st["mean_step_barrier_ms"], NAVY),
            (st["p99_straggler_ms"], CRIMSON),
        ]
        for j, (v, col) in enumerate(items):
            xb = gx + j * (bw_sub + 1.8)
            hb = map_lin(v, 0, ymax_b, by0, by0 + bh) - by0
            c.rect(xb, by0, bw_sub, hb, fill=col, stroke=BLACK, lw=0.45)
            c.text(xb + bw_sub / 2, by0 + hb + 3, f"{v:.1f}", size=6.6, align="center")
        c.text(bx0 + (i + 0.5) * cw, by0 - 12, lbl, size=7.6, bold=(k.startswith("J*-Guided")), align="center")

    c.rect(bx0, by0, bw, bh, fill=None, stroke=BLACK, lw=0.9)
    c.text(377, by0 + bh / 2, "Execution Time per MoE Layer (ms)", size=9.0, align="center", angle=90)

    lx2, ly2 = bx0 + bw - 120, by0 + bh - 50
    c.rect(lx2, ly2, 114, 44, fill=WHITE, stroke=SLATE, lw=0.6)
    c.rect(lx2 + 6, ly2 + 31, 9, 7, fill=TEAL, stroke=BLACK, lw=0.3); c.text(lx2 + 19, ly2 + 31, "Mean Rank Time", size=7.5)
    c.rect(lx2 + 6, ly2 + 18, 9, 7, fill=NAVY, stroke=BLACK, lw=0.3); c.text(lx2 + 19, ly2 + 18, "Mean Barrier (Max)", size=7.5)
    c.rect(lx2 + 6, ly2 + 5, 9, 7, fill=CRIMSON, stroke=BLACK, lw=0.3); c.text(lx2 + 19, ly2 + 5, "p99 Straggler", size=7.5)

    c.save_and_convert("fig4_npu_moe_ragged")


def main() -> None:
    data = json.loads(SIM_JSON.read_text())
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)


if __name__ == "__main__":
    main()
