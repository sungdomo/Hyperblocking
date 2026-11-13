# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report on **Hyperblocking** for direct-mapped and zero-associativity memory hierarchies.

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (Sungdo Moon and Rafael H. Saavedra) analyzed conflict and capacity misses in direct-mapped caches and demonstrated input-size-invariant execution through deterministic data reorganization and prefetching.
- **2026 Unified Continuation:** *Hyperblocking Revisited: A Unified Theory of Conflict-Free Tiled Layouts and Deterministic Staging Across Zero-Associativity Memory Hierarchies* generalizes the Zero-Associativity Partitioned Memory (ZAPM) model to three modern hardware regimes:
  1. **GPU `SMEM`/`TMEM` & Asynchronous `TMA` Stages:** Conflict-free shared-memory swizzling and multi-stage double/triple buffering.
  2. **`HBM-PIM` DRAM Row Buffers:** Row-buffer locality and bank-group conflicts in quantized LLM decode.
  3. **NPU `DMA` Scratchpads:** Deterministic `DMA` staging and ragged Mixture-of-Experts (`MoE`) workloads.

## Repository Structure

- [`original.pdf`](original.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled 11-page, two-column PDF of the 2026 unified paper.
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`hyperblocking_revisited.bbl`](hyperblocking_revisited.bbl), & [`references.bib`](references.bib) — LaTeX source, pre-compiled arXiv bibliography (`.bbl`), and BibTeX bibliography.
- [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Standalone GitHub-Flavored Markdown edition with embedded figures.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/results_summary.json`](sim/results_summary.json) — Pure-Python 3 analytical and address-trace ZAPM simulator and deterministic output (`seed = 42`).
- [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), [`sim/dramsim3_runner.cc`](sim/dramsim3_runner.cc), `sim/hbm2_pim_1ch_{fifo,frfcfs}.ini`, & [`sim/dramsim3_results.json`](sim/dramsim3_results.json) — Cycle-accurate JEDEC HBM2/HBM-PIM validation harness (`DRAMsim3`) and verified outputs.
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py), [`sim/colab_silicon_bench.ipynb`](sim/colab_silicon_bench.ipynb), & [`sim/silicon_results_t4.json`](sim/silicon_results_t4.json) — Real-silicon CUDA benchmark suite (32-bank SMEM `clock64()`, 3-stage overlap, $N$-stride sweep, `INT4` capsule GEMV, and ragged MoE $M_ {\mathrm{crit}}$) for free Google Colab / Kaggle (`T4`) and Modal (`T4` / `L4` / `A100` / `H100`), plus verified NVIDIA Tesla T4 (`sm_75`) measurements.
- [`sim/plot_figures.py`](sim/plot_figures.py) & `figures/` — Zero-dependency PostScript figure generator and vector/raster outputs (`fig1`–`fig4` in `.eps`, `.pdf`, and `.png`).
- [`sim/package_arxiv.py`](sim/package_arxiv.py) & [`arxiv_submission.tar.gz`](arxiv_submission.tar.gz) — Self-verifying arXiv source packager and clean compilation test.

## Reproducibility

```bash
# 1. Run analytical + trace simulations (zero third-party dependencies)
python3 sim/hyperblocking_sim.py

# 2. Run cycle-accurate DRAMsim3 HBM validation (clones & builds DRAMSim3 in /tmp/DRAMSim3)
python3 sim/run_dramsim3_validation.py

# 3. Regenerate EPS, PDF, and PNG figures (requires Ghostscript `gs`)
python3 sim/plot_figures.py

# 4. Compile the LaTeX paper (including pre-generated .bbl for arXiv)
pdflatex -interaction=nonstopmode hyperblocking_revisited.tex
bibtex hyperblocking_revisited
pdflatex -interaction=nonstopmode hyperblocking_revisited.tex
pdflatex -interaction=nonstopmode hyperblocking_revisited.tex

# 5. Build and verify the standalone arXiv source archive
python3 sim/package_arxiv.py

# 6. Verify algebraic invariants locally (CPU) or run real GPU silicon benchmarks
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_self_test && /tmp/hb_self_test
modal run sim/run_modal_gpu.py --gpu H100   # or T4 / L4 / A100 (or open sim/colab_silicon_bench.ipynb)
```
