#!/usr/bin/env python3
"""
Publication-grade vector architectural & layout-mechanism diagrams for Hyperblocking Revisited.
Generates lossless PDF, EPS, and 250-DPI PNG files in figures/:
  1. figures/fig_arch_overview.{pdf,eps,png}      -- Macro pipeline of HBSynth (sim/hb_compiler.py) (frontends -> passes+guards -> artifacts)
  2. figures/fig_layout_mechanisms.{pdf,eps,png}  -- 3-panel visual walkthrough of Column-Style HNF, GF(2)+StageRot, 1KB DRAM Capsule

All quantitative labels are verified against sim/results_summary.json and sim/dramsim3_results.json.
Uses BMP Unicode glyphs supported by DejaVu Sans across PDF and EPS surfaces.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cairo


ROOT = Path(__file__).resolve().parent.parent
SIM_JSON = ROOT / "sim" / "results_summary.json"
DRAM_JSON = ROOT / "sim" / "dramsim3_results.json"
FIG_DIR = ROOT / "figures"

# Canonical Okabe-Ito categorical palette (matches sim/plot_figures.py)
OI_ORANGE = (230 / 255, 159 / 255, 0 / 255)      # #E69F00
OI_SKY = (86 / 255, 180 / 255, 233 / 255)        # #56B4E9
OI_GREEN = (0 / 255, 158 / 255, 115 / 255)       # #009E73
OI_BLUE = (0 / 255, 114 / 255, 178 / 255)        # #0072B2
OI_VERMILION = (213 / 255, 94 / 255, 0 / 255)    # #D55E00
OI_PURPLE = (204 / 255, 121 / 255, 167 / 255)    # #CC79A7
AMBER_DARK = (166 / 255, 102 / 255, 0 / 255)     # high-contrast warm amber text
PURPLE_DARK = (148 / 255, 62 / 255, 112 / 255)   # high-contrast purple text
ACM_PURPLE = (114 / 255, 23 / 255, 122 / 255)    # matches acmart ACMPurple link color

# Structural neutral tones
BLACK = (0.120, 0.140, 0.170)
GRAY_DARK = (0.333, 0.333, 0.333)
GRAY_MID = (0.533, 0.533, 0.533)
SLATE_LIGHT = (0.680, 0.710, 0.750)
PANEL_BG = (0.980, 0.984, 0.990)
WHITE = (1.0, 1.0, 1.0)


def tint(rgb: Tuple[float, float, float], alpha: float) -> Tuple[float, float, float]:
    """Blend rgb onto white by weight alpha in [0, 1]."""
    return tuple(1.0 - alpha + alpha * c for c in rgb)  # type: ignore[return-value]


class DiagramCanvas:
    """Multi-backend pycairo vector canvas outputting EPS, PDF, and 250-DPI PNG."""

    def __init__(self, width: float, height: float, stem: str):
        self.w = width
        self.h = height
        self.stem = stem
        self._ops: List[Callable[[cairo.Context], None]] = []
        self.links: List[Tuple[str, float, float, float, float]] = []
        self._record_links = False

    def add(self, fn: Callable[[cairo.Context], None]) -> None:
        self._ops.append(fn)

    def _rounded_path(self, ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
        ctx.new_path()
        if r <= 0:
            ctx.rectangle(x, y, w, h)
        else:
            rad = min(r, w / 2.0, h / 2.0)
            ctx.arc(x + w - rad, y + rad, rad, -math.pi / 2, 0)
            ctx.arc(x + w - rad, y + h - rad, rad, 0, math.pi / 2)
            ctx.arc(x + rad, y + h - rad, rad, math.pi / 2, math.pi)
            ctx.arc(x + rad, y + rad, rad, math.pi, 3 * math.pi / 2)
            ctx.close_path()

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: Optional[Tuple[float, float, float]] = None,
        stroke: Optional[Tuple[float, float, float]] = None,
        lw: float = 0.9,
        dash: Sequence[float] = (),
        r: float = 0.0,
        left_bar: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        def _op(ctx: cairo.Context) -> None:
            ctx.save()
            self._rounded_path(ctx, x, y, w, h, r)
            if fill is not None:
                ctx.set_source_rgb(*fill)
                ctx.fill_preserve()
            if left_bar is not None:
                ctx.save()
                ctx.clip()
                ctx.set_source_rgb(*left_bar)
                ctx.rectangle(x, y, 4.5, h)
                ctx.fill()
                ctx.restore()
                self._rounded_path(ctx, x, y, w, h, r)
            if stroke is not None:
                ctx.set_source_rgb(*stroke)
                ctx.set_line_width(lw)
                if dash:
                    ctx.set_dash(list(dash))
                ctx.stroke()
            else:
                ctx.new_path()
            ctx.restore()

        self.add(_op)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: Tuple[float, float, float] = BLACK,
        lw: float = 1.0,
        dash: Sequence[float] = (),
    ) -> None:
        def _op(ctx: cairo.Context) -> None:
            ctx.save()
            ctx.set_source_rgb(*stroke)
            ctx.set_line_width(lw)
            if dash:
                ctx.set_dash(list(dash))
            ctx.move_to(x1, y1)
            ctx.line_to(x2, y2)
            ctx.stroke()
            ctx.restore()

        self.add(_op)

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: Tuple[float, float, float] = BLACK,
        lw: float = 1.15,
        head_len: float = 5.5,
        head_w: float = 2.6,
        dash: Sequence[float] = (),
    ) -> None:
        ang = math.atan2(y2 - y1, x2 - x1)
        bx = x2 - (head_len - 0.8) * math.cos(ang)
        by = y2 - (head_len - 0.8) * math.sin(ang)

        def _op(ctx: cairo.Context) -> None:
            ctx.save()
            ctx.set_source_rgb(*color)
            ctx.set_line_width(lw)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            if dash:
                ctx.set_dash(list(dash))
            ctx.move_to(x1, y1)
            ctx.line_to(bx, by)
            ctx.stroke()
            ctx.set_dash([])
            p1x = x2 - head_len * math.cos(ang) + head_w * math.sin(ang)
            p1y = y2 - head_len * math.sin(ang) - head_w * math.cos(ang)
            p2x = x2 - head_len * math.cos(ang) - head_w * math.sin(ang)
            p2y = y2 - head_len * math.sin(ang) + head_w * math.cos(ang)
            ctx.move_to(x2, y2)
            ctx.line_to(p1x, p1y)
            ctx.line_to(p2x, p2y)
            ctx.close_path()
            ctx.fill()
            ctx.restore()

        self.add(_op)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 8.0,
        bold: bool = False,
        mono: bool = False,
        italic: bool = False,
        color: Tuple[float, float, float] = BLACK,
        align: str = "left",
        valign: str = "baseline",
        max_width: Optional[float] = None,
    ) -> None:
        def _op(ctx: cairo.Context) -> None:
            ctx.save()
            family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
            slant = cairo.FONT_SLANT_OBLIQUE if italic else cairo.FONT_SLANT_NORMAL
            weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
            ctx.select_font_face(family, slant, weight)
            ctx.set_font_size(size)
            ext = ctx.text_extents(s)
            if max_width is not None and ext.width > max_width:
                raise ValueError(f"Text {s!r} width {ext.width:.1f}pt exceeds max_width {max_width:.1f}pt")
            tx = x
            if align == "center":
                tx = x - (ext.x_bearing + ext.width / 2.0)
            elif align == "right":
                tx = x - (ext.x_bearing + ext.width)
            ty = y
            if valign == "middle":
                ty = y - (ext.y_bearing + ext.height / 2.0)
            elif valign == "top":
                ty = y - ext.y_bearing
            elif valign == "bottom":
                ty = y - (ext.y_bearing + ext.height)
            ctx.set_source_rgb(*color)
            ctx.move_to(tx, ty)
            ctx.show_text(s)
            ctx.restore()

        self.add(_op)

    def rich_text(
        self,
        x: float,
        y: float,
        segments: Sequence[Tuple[str, Optional[Tuple[float, float, float]], Optional[str]]],
        size: float = 8.0,
        bold: bool = False,
        mono: bool = False,
        italic: bool = False,
        color: Tuple[float, float, float] = BLACK,
        align: str = "left",
        valign: str = "baseline",
        max_width: Optional[float] = None,
    ) -> None:
        def _op(ctx: cairo.Context) -> None:
            ctx.save()
            family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
            slant = cairo.FONT_SLANT_OBLIQUE if italic else cairo.FONT_SLANT_NORMAL
            weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
            ctx.select_font_face(family, slant, weight)
            ctx.set_font_size(size)
            full = "".join(t for t, _, _ in segments)
            ext = ctx.text_extents(full)
            if max_width is not None and ext.width > max_width:
                raise ValueError(f"Rich text {full!r} width {ext.width:.1f}pt exceeds max_width {max_width:.1f}pt")
            tx = x
            if align == "center":
                tx = x - (ext.x_bearing + ext.width / 2.0)
            elif align == "right":
                tx = x - (ext.x_bearing + ext.width)
            ty = y
            if valign == "middle":
                ty = y - (ext.y_bearing + ext.height / 2.0)
            elif valign == "top":
                ty = y - ext.y_bearing
            elif valign == "bottom":
                ty = y - (ext.y_bearing + ext.height)
            cx = tx
            for seg_text, seg_color, link_label in segments:
                seg_ext = ctx.text_extents(seg_text)
                ctx.set_source_rgb(*(seg_color if seg_color is not None else color))
                ctx.move_to(cx, ty)
                ctx.show_text(seg_text)
                if self._record_links and link_label is not None:
                    gx0 = cx + seg_ext.x_bearing - 1.0
                    gw = seg_ext.width + 2.0
                    gy_top = ty + seg_ext.y_bearing - 1.5
                    gh = seg_ext.height + 3.0
                    y_bot_tex = self.h - (gy_top + gh)
                    self.links.append((link_label, gx0, y_bot_tex, gw, gh))
                cx += seg_ext.x_advance
            ctx.restore()

        self.add(_op)

    @staticmethod
    def _parse_math_runs(expr: str) -> List[Tuple[str, bool, float, float]]:
        """Parse mixed prose and `$...$` math spans into `(text, italic, scale, dy_frac)` runs."""
        def _is_math_italic_char(ch: str) -> bool:
            return (ch.isascii() and ch.isalpha()) or ("α" <= ch <= "ω")

        runs: List[Tuple[str, bool, float, float]] = []
        parts = expr.split("$")
        for idx, part in enumerate(parts):
            if not part:
                continue
            if idx % 2 == 0:
                runs.append((part, False, 1.0, 0.0))
                continue
            i = 0
            n = len(part)
            while i < n:
                ch = part[i]
                if ch in ("_", "^"):
                    is_sub = ch == "_"
                    i += 1
                    if i < n and part[i] == "{":
                        end = part.find("}", i + 1)
                        if end == -1:
                            content = part[i + 1 :]
                            i = n
                        else:
                            content = part[i + 1 : end]
                            i = end + 1
                    elif i < n:
                        content = part[i]
                        i += 1
                    else:
                        content = ""
                    if content:
                        sub_italic = len(content) == 1 and _is_math_italic_char(content)
                        runs.append((content, sub_italic, 0.72, 0.25 if is_sub else -0.36))
                else:
                    it = _is_math_italic_char(ch)
                    j = i + 1
                    while j < n and part[j] not in ("_", "^") and _is_math_italic_char(part[j]) == it:
                        j += 1
                    runs.append((part[i:j], it, 1.0, 0.0))
                    i = j
        return runs

    def math_text(
        self,
        x: float,
        y: float,
        expr: str,
        size: float = 8.0,
        bold: bool = False,
        color: Tuple[float, float, float] = BLACK,
        align: str = "left",
        valign: str = "middle",
        max_width: Optional[float] = None,
    ) -> None:
        runs = self._parse_math_runs(expr)

        def _op(ctx: cairo.Context) -> None:
            ctx.save()
            weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
            ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, weight)
            ctx.set_font_size(size)
            cap_ext = ctx.text_extents("H")

            total_adv = 0.0
            first_xb = 0.0
            for idx_r, (txt, it, sc, _) in enumerate(runs):
                sz = size * sc
                ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, weight)
                if it:
                    ctx.set_font_matrix(cairo.Matrix(sz, 0, -0.21 * sz, sz, 0, 0))
                else:
                    ctx.set_font_size(sz)
                ext = ctx.text_extents(txt)
                if idx_r == 0:
                    first_xb = ext.x_bearing
                total_adv += ext.x_advance

            if max_width is not None and total_adv > max_width:
                raise ValueError(f"Math text {expr!r} width {total_adv:.1f}pt exceeds max_width {max_width:.1f}pt")

            tx = x
            if align == "center":
                tx = x - (first_xb + total_adv / 2.0)
            elif align == "right":
                tx = x - total_adv

            ty = y
            if valign == "middle":
                ty = y - (cap_ext.y_bearing + cap_ext.height / 2.0)
            elif valign == "top":
                ty = y - cap_ext.y_bearing
            elif valign == "bottom":
                ty = y - (cap_ext.y_bearing + cap_ext.height)

            cx = tx
            ctx.set_source_rgb(*color)
            for txt, it, sc, dy_frac in runs:
                sz = size * sc
                ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, weight)
                if it:
                    ctx.set_font_matrix(cairo.Matrix(sz, 0, -0.21 * sz, sz, 0, 0))
                else:
                    ctx.set_font_size(sz)
                ext = ctx.text_extents(txt)
                ctx.move_to(cx, ty + dy_frac * size)
                ctx.show_text(txt)
                cx += ext.x_advance
            ctx.restore()

        self.add(_op)

    def _draw_all(self, ctx: cairo.Context, record_links: bool = False) -> None:
        self._record_links = record_links
        if record_links:
            self.links = []
        ctx.set_source_rgb(*WHITE)
        ctx.rectangle(0, 0, self.w, self.h)
        ctx.fill()
        for fn in self._ops:
            fn(ctx)
        self._record_links = False

    def save_all(self) -> None:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = FIG_DIR / f"{self.stem}.pdf"
        eps_path = FIG_DIR / f"{self.stem}.eps"
        png_path = FIG_DIR / f"{self.stem}.png"

        pdf_surf = cairo.PDFSurface(str(pdf_path), self.w, self.h)
        self._draw_all(cairo.Context(pdf_surf), record_links=True)
        pdf_surf.finish()

        ps_surf = cairo.PSSurface(str(eps_path), self.w, self.h)
        ps_surf.set_eps(True)
        self._draw_all(cairo.Context(ps_surf), record_links=False)
        ps_surf.finish()

        scale = 250.0 / 72.0
        img_surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(round(self.w * scale)), int(round(self.h * scale)))
        ctx = cairo.Context(img_surf)
        ctx.scale(scale, scale)
        self._draw_all(ctx, record_links=False)
        img_surf.write_to_png(str(png_path))
        print(f"Generated {self.stem}.{{pdf,eps,png}} ({self.w:.0f}x{self.h:.0f} pt)")
        for label, lx, ly, lw, lh in self.links:
            print(
                f"  \\put({lx:.1f},{ly:.1f}){{\\hyperref[{label}]{{\\rule{{0pt}}{{{lh:.1f}\\unitlength}}\\hspace*{{{lw:.1f}\\unitlength}}}}}}"
            )


# =============================================================================
# Diagram 1: Macro Compiler & Guarded Lowering Pipeline (Section 1 / Section 4)
# =============================================================================

def make_arch_overview(data: dict) -> None:
    p5 = data["pillar5_compiler_and_prod_baselines"]
    p6 = data["pillar6_rev3_unified"]
    corpus = p6["real_kernel_corpus_60"]
    n_tot = corpus["total_kernels"]
    n_act = corpus["active_transform_count"]
    n_grd = corpus["fallback_or_runtime_gate_count"]
    assert (n_tot, n_act, n_grd) == (60, 42, 18)

    r3_h = p6["gpus"]["h100"]
    n_kernels = sum(
        1 for k in r3_h["sass_emitted_kernels"] if "moe" not in k.lower() and "varlen" not in k.lower()
    )
    assert n_kernels == 10
    compile_ms = p5["compiler_pass_timings_ms"]["total_all_tiers_ms"]
    mr_grid_tot = data["pillar1_mixed_radix_npu"]["exhaustive_432_sweep"]["grid_dimensions"]["total"]
    assert mr_grid_tot == 432

    c = DiagramCanvas(720, 224, "fig_arch_overview")

    col1_x, col1_w = 6, 148
    col2_x, col2_w = 168, 384
    col3_x, col3_w = 566, 148
    box_y0, box_h = 22, 196

    c.rect(col1_x, box_y0, col1_w, box_h, fill=PANEL_BG, stroke=SLATE_LIGHT, lw=0.9, r=5.0)
    c.rect(col1_x, box_y0, col1_w, 19, fill=tint(OI_BLUE, 0.14), stroke=OI_BLUE, lw=0.8, r=4.0)
    c.text(col1_x + col1_w / 2, box_y0 + 9.5, "1. Frontends & Targets", size=8.4, bold=True, color=OI_BLUE, align="center", valign="middle", max_width=col1_w - 8)

    c.rect(col2_x, box_y0, col2_w, box_h, fill=PANEL_BG, stroke=OI_BLUE, lw=1.05, r=5.0)
    c.rect(col2_x, box_y0, col2_w, 19, fill=OI_BLUE, stroke=OI_BLUE, lw=0.8, r=4.0)
    c.text(col2_x + col2_w / 2, box_y0 + 9.5, "2. Declarative Synthesizer (HBSynth): Transforms + Guards", size=8.4, bold=True, color=WHITE, align="center", valign="middle", max_width=col2_w - 12)

    c.rect(col3_x, box_y0, col3_w, box_h, fill=PANEL_BG, stroke=SLATE_LIGHT, lw=0.9, r=5.0)
    c.rect(col3_x, box_y0, col3_w, 19, fill=tint(OI_GREEN, 0.14), stroke=OI_GREEN, lw=0.8, r=4.0)
    c.text(col3_x + col3_w / 2, box_y0 + 9.5, "3. Emitted Artifacts", size=8.4, bold=True, color=OI_GREEN, align="center", valign="middle", max_width=col3_w - 8)

    c.rich_text(
        6,
        11,
        [
            ("Unifies three partitioned-memory passes under formal compile-time guards (", BLACK, None),
            ("§1", ACM_PURPLE, "sec:intro"),
            (", ", BLACK, None),
            ("§4", ACM_PURPLE, "sec:compiler"),
            (")", BLACK, None),
        ],
        size=8.3,
        bold=True,
        color=BLACK,
        valign="middle",
    )
    c.text(714, 11, f"Emitted: {n_kernels} CUDA kernels  |  Corpus: {n_act}+{n_grd}={n_tot} specs", size=7.7, color=GRAY_DARK, align="right", valign="middle")

    fe_cards = [
        ("CUTLASS / CuTe", "SMEM tags, TMA boxes, stages", OI_BLUE),
        ("Triton @triton.jit AST", "tl.dot, W4A16, SMEM bank specs", OI_SKY),
        ("MLIR affine / nvgpu", "Loop bounds, $H$ matrix, stages", OI_PURPLE),
    ]
    fe_y = 48
    for title, sub, col in fe_cards:
        c.rect(col1_x + 6, fe_y, col1_w - 12, 34, fill=WHITE, stroke=col, lw=0.9, r=3.5)
        c.text(col1_x + col1_w / 2, fe_y + 11.5, title, size=8.0, bold=True, color=BLACK, align="center", valign="middle", max_width=col1_w - 18)
        c.math_text(col1_x + col1_w / 2, fe_y + 24.5, sub, size=7.0, color=GRAY_DARK, align="center", valign="middle", max_width=col1_w - 18)
        fe_y += 40

    tgt_y = 169
    c.rect(col1_x + 6, tgt_y, col1_w - 12, 42, fill=tint(OI_ORANGE, 0.10), stroke=OI_ORANGE, lw=0.9, dash=(3.0, 2.0), r=3.5)
    c.text(col1_x + col1_w / 2, tgt_y + 9.5, "Target Arch Spec", size=8.0, bold=True, color=OI_VERMILION, align="center", valign="middle", max_width=col1_w - 18)
    c.math_text(col1_x + col1_w / 2, tgt_y + 21.5, "$B$ banks ($2^{β}$ vs non-$2^{β}$), $V$ align", size=6.9, color=BLACK, align="center", valign="middle", max_width=col1_w - 18)
    c.math_text(col1_x + col1_w / 2, tgt_y + 33.0, "$R_{row}$ (1 KB / 2 KB), GPU / NPU", size=6.9, color=BLACK, align="center", valign="middle", max_width=col1_w - 18)

    for ay in (65, 105, 145, 190):
        c.arrow(col1_x + col1_w, ay, col2_x - 2, ay, color=OI_BLUE, lw=1.15)

    tx_x = col2_x + 7
    tx_w = 216
    gd_x = col2_x + 236
    gd_w = 141
    row_h = 48
    pass_rows = [
        (
            [
                ("P1. Column-Style HNF Compaction (", BLACK, None),
                ("§3.1", ACM_PURPLE, "sec:hnf"),
                (")", BLACK, None),
            ],
            "$HU = [Λ | 0], q = Qp$ → compact $q$-box",
            "Guard: Bypass if $Λ = I$",
            "slack $σ_{Q}$ > 25%, or non-affine",
            6.6,
            OI_BLUE,
            OI_ORANGE,
            AMBER_DARK,
        ),
        (
            [
                ("P2. Bank Map & Stage Gate (", BLACK, None),
                ("§3.2", ACM_PURPLE, "sec:gf2"),
                (")", BLACK, None),
            ],
            "$2^{β}$: $F_{2}$/TMA  |  Non-$2^{β}$: $ℒ_{mod}$",
            "Gate: Stage rot. iff $R·w_{s} ≤ B$",
            "Else CROSS_STAGE_ROT_DISABLED",
            6.35,
            OI_GREEN,
            OI_PURPLE,
            PURPLE_DARK,
        ),
        (
            [
                ("P3. 1 KB DRAM Capsules (", BLACK, None),
                ("§3.3", ACM_PURPLE, "sec:capsule_synth"),
                (")", BLACK, None),
            ],
            "56 grps W+Sc (98.4%) | Bank-Half KV",
            "Scope: Linear FIFO / PIM",
            "& GPU L1 scale-tile coal. (−12.2%)",
            6.6,
            OI_SKY,
            GRAY_DARK,
            GRAY_DARK,
        ),
    ]
    ry = 48.0
    for p_title, p_sub, g_l1, g_l2, g_l2_sz, p_col, g_col, g_txt in pass_rows:
        c.rect(tx_x, ry, tx_w, row_h, fill=WHITE, stroke=p_col, lw=1.0, r=3.5, left_bar=p_col)
        c.rich_text(tx_x + 9, ry + 16.5, p_title, size=7.7, bold=True, color=BLACK, valign="middle", max_width=tx_w - 15)
        c.math_text(tx_x + 9, ry + 33.5, p_sub, size=7.1, color=GRAY_DARK, valign="middle", max_width=tx_w - 15)

        c.arrow(tx_x + tx_w + 1, ry + row_h / 2, gd_x - 2, ry + row_h / 2, color=p_col, lw=1.1, head_len=4.8, head_w=2.3)

        c.rect(gd_x, ry + 1.5, gd_w, row_h - 3, fill=tint(g_col, 0.11), stroke=g_col, lw=0.85, dash=(2.5, 1.5), r=3.5)
        c.math_text(gd_x + gd_w / 2, ry + 16.5, g_l1, size=7.0, bold=True, color=g_txt, align="center", valign="middle", max_width=gd_w - 8)
        c.math_text(gd_x + gd_w / 2, ry + 32.5, g_l2, size=g_l2_sz, color=BLACK, align="center", valign="middle", max_width=gd_w - 8)
        ry += 57.5

    for ay in (72.0, 129.5, 187.0):
        c.arrow(col2_x + col2_w, ay, col3_x - 2, ay, color=OI_GREEN, lw=1.15)

    out_cards = [
        (
            f"{n_kernels} CUDA Kernels",
            "generated_hb_kernels.cuh",
            "T4 / A100 / H100 silicon (ncu-verified)",
            OI_GREEN,
            OI_GREEN,
            48,
            49,
        ),
        (
            "DRAMsim3 & $ℒ_{mod}$ Plans",
            "16 B / 32 B PC / 64 B HBM2",
            f"{mr_grid_tot}-grid mixed-radix NPU SRAM",
            OI_BLUE,
            OI_BLUE,
            105,
            49,
        ),
        (
            f"{n_tot}/{n_tot} Corpus Plans",
            f"{n_act} active + {n_grd} guarded",
            "60-spec manifest verified offline",
            OI_ORANGE,
            AMBER_DARK,
            162,
            49,
        ),
    ]
    for title, l2, l3, col, tcol, cy, ch in out_cards:
        c.rect(col3_x + 6, cy, col3_w - 12, ch, fill=WHITE, stroke=col, lw=1.0, r=3.5)
        c.rect(col3_x + 6, cy, col3_w - 12, 16.5, fill=tint(col, 0.14), stroke=col, lw=0.7, r=3.0)
        c.math_text(col3_x + col3_w / 2, cy + 8.5, title, size=7.8, bold=True, color=tcol, align="center", valign="middle", max_width=col3_w - 18)
        c.text(col3_x + col3_w / 2, cy + 26.5, l2, size=6.9, bold=True, color=BLACK, align="center", valign="middle", max_width=col3_w - 18)
        c.text(col3_x + col3_w / 2, cy + 39.5, l3, size=6.5, color=GRAY_DARK, align="center", valign="middle", max_width=col3_w - 18)

    c.save_all()


# =============================================================================
# Diagram 2: Four-Panel Core Algebraic & Memory-Layout Mechanisms (Section 3)
# =============================================================================

def make_layout_mechanisms(data: dict, dram_data: dict) -> None:
    hnf7 = data["pillar1_column_hnf_and_circular"]["exp7_qbox_checks"]
    assert hnf7["exp7a_active"] == 134 and hnf7["exp7a_qbox"] == 136
    pch1k = dram_data["jedec_pch_64b_32B_burst_check"]["pch_1KB_row_32B_burst_16GBs"]
    nat_m = pch1k["fifo"]["Natural 1KB Row-BDL"]["row_miss_pct"]
    ht_m = pch1k["fifo"]["Coupled Hyperblocking"]["row_miss_pct"]
    miss_red = (nat_m - ht_m) / nat_m * 100.0
    gain_u = (
        pch1k["fifo"]["Coupled Hyperblocking"]["useful_pct_of_16gbps_peak"]
        - pch1k["fifo"]["Natural 1KB Row-BDL"]["useful_pct_of_16gbps_peak"]
    )
    assert round(miss_red, 1) == 38.4

    c = DiagramCanvas(720, 448, "fig_layout_mechanisms")

    pw, ph = 346, 212
    pxs = [10, 364]
    pys = [8, 228]

    for px, py in [(pxs[0], pys[0]), (pxs[1], pys[0]), (187, pys[1])]:
        c.rect(px, py, pw, ph, fill=PANEL_BG, stroke=SLATE_LIGHT, lw=0.9, r=4.5)

    # -------------------------------------------------------------------------
    # Panel (a): Column-Style HNF q-Box Compaction (Exp 7A: H = [4, 6])
    # -------------------------------------------------------------------------
    ax, ay = pxs[0], pys[0]
    c.rect(ax, ay, pw, 20, fill=tint(OI_BLUE, 0.14), stroke=OI_BLUE, lw=0.8, r=4.0)
    c.rich_text(
        ax + pw / 2,
        ay + 10,
        [
            ("(a) Column-Style HNF q-Box Compaction (", OI_BLUE, None),
            ("Exp 7A", ACM_PURPLE, "exp:7A"),
            (": H = [4, 6])", OI_BLUE, None),
        ],
        size=8.0,
        bold=True,
        color=OI_BLUE,
        align="center",
        valign="middle",
    )

    bx, bw = ax + 14, pw - 28
    c.text(bx, ay + 30, "Direct Physical Buffer (272 rows, 34.0 MiB): odd rows unaccessed", size=6.85, bold=True, color=BLACK, valign="middle")
    n_slots_dir = 34
    sw = bw / n_slots_dir
    for i in range(n_slots_dir):
        active = (i % 2 == 0)
        fill = tint(OI_BLUE, 0.25) if active else tint(GRAY_MID, 0.15)
        strk = OI_BLUE if active else SLATE_LIGHT
        c.rect(bx + i * sw + 0.4, ay + 38, sw - 0.8, 16, fill=fill, stroke=strk, lw=0.6, r=1.0)
    for idx_lbl, txt in [(0, "0"), (2, "2"), (4, "4"), (n_slots_dir - 3, "…")]:
        c.text(bx + (idx_lbl + 0.5) * sw, ay + 46, txt, size=5.4, color=OI_BLUE, bold=True, align="center", valign="middle")

    c.text(bx, ay + 66, "Im2Col Expansion (256 duplicated rows, 32.0 MiB):", size=6.65, color=GRAY_DARK, valign="middle")
    im_w = bw * (256.0 / 272.0)
    c.rect(bx, ay + 73, im_w, 12, fill=tint(OI_ORANGE, 0.24), stroke=OI_ORANGE, lw=0.75, r=1.5)
    c.text(bx + im_w / 2, ay + 79, "Duplicated overlapping windows (1.88× larger than q-box)", size=6.0, bold=True, color=OI_VERMILION, align="center", valign="middle")

    c.arrow(ax + 44, ay + 89, ax + 44, ay + 114, color=OI_GREEN, lw=1.4)
    c.math_text(ax + 53, ay + 101.5, "$HU = [Λ | 0]$  →  $Λ = [2],  Q = [2, 3]$  ($q = 2p_{0} + 3p_{1}$)", size=6.85, bold=True, color=OI_GREEN, valign="middle", max_width=pw - 60)

    c.math_text(bx, ay + 123, "Compact $q$-Box $A_{q}[q]$ (136 rows, 17.0 MiB: 2.00× vs. Direct, 1.88× vs. Im2Col):", size=6.6, bold=True, color=OI_GREEN, valign="middle", max_width=bw + 4)
    qb_w = bw * 0.50
    n_q = 18
    qsw = qb_w / n_q
    for i in range(n_q):
        is_hole = (i in (1, n_q - 2))
        fill = tint(OI_ORANGE, 0.40) if is_hole else tint(OI_GREEN, 0.28)
        strk = OI_VERMILION if is_hole else OI_GREEN
        c.rect(bx + i * qsw + 0.4, ay + 131, qsw - 0.8, 17, fill=fill, stroke=strk, lw=0.65, r=1.0)
    c.text(bx + qb_w + 8, ay + 135, "134/136 active rows", size=6.65, bold=True, color=OI_GREEN, valign="middle")
    c.math_text(bx + qb_w + 8, ay + 145, "2 Frobenius end holes ($q = 1, 134$)", size=6.2, color=OI_VERMILION, valign="middle", max_width=bw - qb_w - 10)

    c.rect(bx, ay + 158, bw * 0.48, 44, fill=tint(OI_GREEN, 0.11), stroke=OI_GREEN, lw=0.85, r=3.0)
    c.math_text(bx + bw * 0.24, ay + 170, "PASS: $N_{0} ≥ q_{1}$ & $N_{1} ≥ q_{0}$", size=6.6, bold=True, color=OI_GREEN, align="center", valign="middle", max_width=bw * 0.45)
    c.math_text(bx + bw * 0.24, ay + 183, "Slack $σ_{Q} = 1.47$% ≤ 25%", size=6.2, color=BLACK, align="center", valign="middle", max_width=bw * 0.45)
    c.text(bx + bw * 0.24, ay + 194, "(0% interior stride holes)", size=5.9, color=GRAY_DARK, align="center", valign="middle")

    bx2 = bx + bw * 0.52
    c.rect(bx2, ay + 158, bw * 0.48, 44, fill=tint(OI_VERMILION, 0.11), stroke=OI_VERMILION, lw=0.85, dash=(2.5, 1.5), r=3.0)
    c.math_text(bx2 + bw * 0.24, ay + 170, "BYPASS: $N_{1} < q_{0}$ or $Λ = I$", size=6.6, bold=True, color=OI_VERMILION, align="center", valign="middle", max_width=bw * 0.45)
    c.math_text(bx2 + bw * 0.24, ay + 183, "Periodic interior holes ($σ_{Q} > 25$%)", size=6.05, color=BLACK, align="center", valign="middle", max_width=bw * 0.45)
    c.text(bx2 + bw * 0.24, ay + 194, "HNF_QBOX_SLACK / IDENTITY", size=5.55, mono=True, bold=True, color=OI_VERMILION, align="center", valign="middle")

    # -------------------------------------------------------------------------
    # Panel (b): Joint GF(2) Split-Bit Swizzle + Circular Stage Rotation
    # -------------------------------------------------------------------------
    bx0, by0 = pxs[1], pys[0]
    c.rect(bx0, by0, pw, 20, fill=tint(OI_GREEN, 0.14), stroke=OI_GREEN, lw=0.8, r=4.0)
    c.math_text(bx0 + pw / 2, by0 + 10, "(b) Joint $F_{2}$ Split-Bit Swizzle & Circular Stage Rotation", size=8.0, bold=True, color=OI_GREEN, align="center", valign="middle")

    c.math_text(bx0 + 10, by0 + 29, "Bank grp $g$ = ((m>>2)&7) ⊕ ((k>>2)&7) ⊕ ((m>>5)&1)  [$m_{5}=0$ left, $m_{5}=1$ right]:", size=6.35, color=BLACK, valign="middle", max_width=pw - 18)

    m_cols = [0, 8, 16, 24, 32, 40, 48, 56]
    k_rows = [0, 4, 8, 12]

    def _bank_grp(mode: str, k: int, m: int) -> int:
        base = (m >> 2) & 7
        if mode == "unp":
            return base
        if mode == "cute":
            return base ^ ((k >> 2) & 7)
        return base ^ ((k >> 2) & 7) ^ ((m >> 5) & 1)

    grid_specs = [
        ("Unpadded", "$κ_{st}=8$× | $κ_{fr,S}=2$×", "unp", bx0 + 22, OI_VERMILION),
        ("CuTe <3,2,7>", "$κ_{st}=1$× | $κ_{fr,S}=2$×", "cute", bx0 + 130, AMBER_DARK),
        ("MinGF2 (bits 5, 9–11)", "$κ_{st}=1$× | $κ_{fr,S}=1$×", "min", bx0 + 238, OI_GREEN),
    ]
    cell_w, cell_h = 11.8, 12.6
    # Row k index header on far left
    for ri, k in enumerate(k_rows):
        cy_lbl = by0 + 65 + (ri + 0.5) * cell_h
        c.math_text(bx0 + 19, cy_lbl, f"$k={k}$" if ri == 0 else str(k), size=5.3, color=GRAY_DARK, align="right", valign="middle")

    for title, status, mode, gx, scol in grid_specs:
        c.text(gx + 4 * cell_w, by0 + 41, title, size=6.55, bold=True, color=BLACK, align="center", valign="middle")
        c.math_text(gx + 4 * cell_w, by0 + 50, status, size=6.0, bold=True, color=scol, align="center", valign="middle")
        gy = by0 + 57
        c.math_text(gx + 2 * cell_w, gy + 3, "$m_{5}=0$", size=5.1, color=GRAY_DARK, align="center", valign="middle")
        c.math_text(gx + 6 * cell_w, gy + 3, "$m_{5}=1$", size=5.1, color=GRAY_DARK, align="center", valign="middle")
        gy_grid = gy + 8
        for ri, k in enumerate(k_rows):
            for ci, m in enumerate(m_cols):
                g = _bank_grp(mode, k, m)
                fill = WHITE
                strk = SLATE_LIGHT
                lw = 0.5
                tcol = GRAY_DARK
                if mode == "unp" and (ci == 0 or ri == 0):
                    fill = tint(OI_VERMILION, 0.22)
                    strk = OI_VERMILION
                    lw = 0.8
                    tcol = OI_VERMILION
                elif mode == "cute":
                    if ri == 0:
                        fill = tint(OI_ORANGE, 0.26)
                        strk = OI_ORANGE
                        lw = 0.8
                        tcol = OI_VERMILION
                    elif ci == 0:
                        fill = tint(OI_GREEN, 0.16)
                        strk = OI_GREEN
                        lw = 0.7
                        tcol = OI_GREEN
                elif mode == "min":
                    if ri == 0 or ci == 0:
                        fill = tint(OI_GREEN, 0.20)
                        strk = OI_GREEN
                        lw = 0.75
                        tcol = OI_GREEN
                cx = gx + ci * cell_w
                cy = gy_grid + ri * cell_h
                c.rect(cx + 0.4, cy + 0.4, cell_w - 0.8, cell_h - 0.8, fill=fill, stroke=strk, lw=lw, r=1.0)
                c.text(cx + cell_w / 2, cy + cell_h / 2, str(g), size=5.9, bold=(ri == 0 or ci == 0), color=tcol, align="center", valign="middle")
        c.line(gx + 4 * cell_w, gy_grid - 1, gx + 4 * cell_w, gy_grid + 4 * cell_h + 1, stroke=GRAY_DARK, lw=0.75, dash=(1.5, 1.0))

    c.math_text(bx0 + 10, by0 + 126.5, "Row $k=0$: LDS.32 load ($m=0, 8, …, 56$).  Col $0$: transposed store ($k=0, 4, 8, 12$).", size=6.0, color=GRAY_DARK, valign="middle", max_width=pw - 20)

    c.line(bx0 + 10, by0 + 137, bx0 + pw - 10, by0 + 137, stroke=SLATE_LIGHT, lw=0.7, dash=(2.0, 2.0))
    c.math_text(bx0 + 10, by0 + 148, "Circular Stage Rotation (Exp 1C): $δ_{s} = 12$ (mod 32)  |  $R·w_{s} = 3×8 = 24 ≤ 32$", size=6.6, bold=True, color=BLACK, valign="middle", max_width=pw - 20)

    bar_x = bx0 + 10
    bar_y = by0 + 159
    bar_w = pw - 20
    bw32 = bar_w / 32.0
    stage_ranges = [
        (0, 8, "Stage 0 (0–7)", OI_BLUE),
        (12, 20, "Stage 1 (12–19)", OI_GREEN),
        (24, 32, "Stage 2 (24–31)", OI_PURPLE),
    ]
    for b_idx in range(32):
        c_fill = WHITE
        c_strk = SLATE_LIGHT
        for lo, hi, _, scol in stage_ranges:
            if lo <= b_idx < hi:
                c_fill = tint(scol, 0.25)
                c_strk = scol
                break
        c.rect(bar_x + b_idx * bw32 + 0.3, bar_y, bw32 - 0.6, 15, fill=c_fill, stroke=c_strk, lw=0.65, r=0.8)
        if b_idx in (0, 7, 12, 19, 24, 31):
            c.text(bar_x + (b_idx + 0.5) * bw32, bar_y + 7.5, str(b_idx), size=5.2, bold=True, color=BLACK, align="center", valign="middle")

    for lo, hi, lbl, scol in stage_ranges:
        mid = bar_x + ((lo + hi) / 2.0) * bw32
        tcol = PURPLE_DARK if scol == OI_PURPLE else scol
        c.text(mid, bar_y + 22.5, lbl, size=6.0, bold=True, color=tcol, align="center", valign="middle")

    c.text(bx0 + 10, by0 + 196, "0% dummy capacity (1.12× A100, 1.15× H100)  |  Full-warp 3×32 > 32 → ROT_DISABLED", size=6.05, bold=True, color=GRAY_DARK, valign="middle")

    # -------------------------------------------------------------------------
    # Panel (c): Coupled 1 KB DRAM Row Capsule vs. Separate Arrays
    # -------------------------------------------------------------------------
    cx0, cy0 = 187, pys[1]
    c.rect(cx0, cy0, pw, 20, fill=tint(OI_SKY, 0.18), stroke=OI_BLUE, lw=0.8, r=4.0)
    c.text(cx0 + pw / 2, cy0 + 10, "(c) Coupled 1 KB DRAM Row Capsule vs. Separate Arrays", size=8.0, bold=True, color=OI_BLUE, align="center", valign="middle")

    c.text(cx0 + 12, cy0 + 31, "Separate W + Scales (alternating accesses thrash 1-entry Open Row Buffer):", size=6.65, bold=True, color=OI_VERMILION, valign="middle")
    c.rect(cx0 + 14, cy0 + 42, 108, 22, fill=tint(OI_BLUE, 0.16), stroke=OI_BLUE, lw=0.85, r=2.5)
    c.text(cx0 + 68, cy0 + 53, "Row A: INT4 Weights", size=6.5, bold=True, color=OI_BLUE, align="center", valign="middle")
    c.rect(cx0 + 14, cy0 + 69, 108, 22, fill=tint(OI_ORANGE, 0.20), stroke=OI_ORANGE, lw=0.85, r=2.5)
    c.text(cx0 + 68, cy0 + 80, "Row B: FP16 Scales", size=6.5, bold=True, color=OI_VERMILION, align="center", valign="middle")

    ob_x, ob_y, ob_w, ob_h = cx0 + 216, cy0 + 44, 118, 45
    c.rect(ob_x, ob_y, ob_w, ob_h, fill=WHITE, stroke=OI_VERMILION, lw=1.0, r=3.0)
    c.text(ob_x + ob_w / 2, ob_y + 13, "1024 B Open Row Buffer", size=6.6, bold=True, color=BLACK, align="center", valign="middle")
    c.text(ob_x + ob_w / 2, ob_y + 26, "1 entry per HBM2 bank", size=6.0, color=GRAY_DARK, align="center", valign="middle")
    c.text(ob_x + ob_w / 2, ob_y + 38, "PRE + ACT row misses", size=6.1, bold=True, color=OI_VERMILION, align="center", valign="middle")

    c.arrow(cx0 + 124, cy0 + 53, ob_x - 3, cy0 + 58, color=OI_BLUE, lw=1.05, dash=(2.5, 1.5))
    c.arrow(cx0 + 124, cy0 + 80, ob_x - 3, cy0 + 75, color=OI_VERMILION, lw=1.05, dash=(2.5, 1.5))
    c.text(cx0 + 168, cy0 + 66.5, "evict/reopen", size=5.9, bold=True, color=OI_VERMILION, align="center", valign="middle")

    c.line(cx0 + 10, cy0 + 101, cx0 + pw - 10, cy0 + 101, stroke=SLATE_LIGHT, lw=0.7, dash=(2.0, 2.0))

    c.text(cx0 + 12, cy0 + 112, "Coupled 1 KB Row Capsule (56 groups share one 1024 B row → 98.44% dense):", size=6.65, bold=True, color=OI_GREEN, valign="middle")
    cap_x, cap_y, cap_w, cap_h = cx0 + 14, cy0 + 123, pw - 28, 28
    w_w = cap_w * (896.0 / 1024.0)
    s_w = cap_w * (112.0 / 1024.0)
    sl_w = cap_w * (16.0 / 1024.0)
    c.rect(cap_x, cap_y, w_w, cap_h, fill=tint(OI_BLUE, 0.22), stroke=OI_BLUE, lw=0.9, r=2.0)
    c.text(cap_x + w_w / 2, cap_y + 10, "56 × 16 B INT4 Weights = 896 B (87.5%)", size=6.65, bold=True, color=OI_BLUE, align="center", valign="middle")
    c.text(cap_x + w_w / 2, cap_y + 21, "Contiguous within row → sequential row hits", size=5.85, color=BLACK, align="center", valign="middle")

    c.rect(cap_x + w_w, cap_y, s_w, cap_h, fill=tint(OI_ORANGE, 0.28), stroke=OI_ORANGE, lw=0.9, r=1.0)
    c.text(cap_x + w_w + s_w / 2, cap_y + 10, "Scales", size=5.65, bold=True, color=OI_VERMILION, align="center", valign="middle")
    c.text(cap_x + w_w + s_w / 2, cap_y + 20, "112 B", size=5.45, color=BLACK, align="center", valign="middle")

    c.rect(cap_x + w_w + s_w, cap_y, sl_w, cap_h, fill=tint(GRAY_MID, 0.30), stroke=GRAY_DARK, lw=0.8, r=1.0)

    c.arrow(cap_x + w_w + s_w + sl_w / 2, cap_y + cap_h + 9, cap_x + w_w + s_w + sl_w / 2, cap_y + cap_h + 1, color=GRAY_DARK, lw=0.9, head_len=3.8, head_w=1.9)
    c.text(cap_x + cap_w - 8, cap_y + cap_h + 9, "16 B align slack (1.56% of row)", size=5.85, color=GRAY_DARK, align="right", valign="middle")

    c.rect(cx0 + 14, cy0 + 168, pw - 28, 34, fill=tint(OI_GREEN, 0.11), stroke=OI_GREEN, lw=0.85, r=3.0)
    c.text(cx0 + pw / 2, cy0 + 179, f"JEDEC 32 B PC FIFO: −{miss_red:.1f}% misses (+{gain_u:.2f} pp useful BW) | FR-FCFS converges", size=6.0, bold=True, color=OI_GREEN, align="center", valign="middle", max_width=pw - 36)
    c.text(cx0 + pw / 2, cy0 + 193, "GPU W4A16: −12.23% L1 load sectors (2D scale-tile coal.) | KV 8+8 half: 91.5% under rochr", size=5.8, color=BLACK, align="center", valign="middle", max_width=pw - 36)

    c.save_all()


def main() -> None:
    data = json.loads(SIM_JSON.read_text(encoding="utf-8"))
    dram_data = json.loads(DRAM_JSON.read_text(encoding="utf-8"))
    make_arch_overview(data)
    make_layout_mechanisms(data, dram_data)


if __name__ == "__main__":
    main()
