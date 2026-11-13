# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report on **Hyperblocking** for direct-mapped and zero-associativity memory hierarchies.

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: Ailing Cache Performance of Tiled Codes* (Sungdo Moon, Byoungro So, Mary W. Hall, and Brian R. Murphy) analyzed conflict and capacity misses in direct-mapped caches and demonstrated non-linear speedup from deterministic staging and layout control.
- **2026 Unified Continuation:** *Hyperblocking Revisited: A Unified Theory of Conflict-Free Tiled Layouts and Deterministic Staging Across Zero-Associativity Memory Hierarchies* generalizes the Zero-Associativity Parallel Memory (ZAPM) model to three modern hardware regimes:
  1. **GPU `SMEM`/`TMEM` & Asynchronous `TMA` Stages:** Conflict-free shared-memory swizzling and multi-stage double/triple buffering.
  2. **`HBM-PIM` DRAM Row Buffers:** Row-buffer locality and bank-group conflicts in quantized LLM decode.
  3. **NPU `DMA` Scratchpads:** Deterministic `DMA` staging and ragged Mixture-of-Experts (`MoE`) workloads.

## Repository Structure

- [`original.pdf`](original.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled 10-page, two-column PDF of the 2026 unified paper.
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) & [`references.bib`](references.bib) — LaTeX source and BibTeX bibliography.
- [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Standalone GitHub-Flavored Markdown edition with embedded figures.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/results_summary.json`](sim/results_summary.json) — Pure-Python 3 analytical and address-trace ZAPM simulator and deterministic output (`seed = 42`).
- [`sim/plot_figures.py`](sim/plot_figures.py) & `figures/` — Zero-dependency PostScript figure generator and vector/raster outputs (`fig1`–`fig4` in `.eps`, `.pdf`, and `.png`).

## Reproducibility

```bash
# 1. Run analytical + trace simulations (zero third-party dependencies)
python3 sim/hyperblocking_sim.py

# 2. Regenerate EPS, PDF, and PNG figures (requires Ghostscript `gs`)
python3 sim/plot_figures.py

# 3. Compile the LaTeX paper
pdflatex -interaction=nonstopmode hyperblocking_revisited.tex
bibtex hyperblocking_revisited
pdflatex -interaction=nonstopmode hyperblocking_revisited.tex
pdflatex -interaction=nonstopmode hyperblocking_revisited.tex
```
