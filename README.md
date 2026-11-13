# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report on **Hyperblocking** for direct-mapped and zero-associativity memory hierarchies.

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (Sungdo Moon and Rafael H. Saavedra) analyzed conflict and capacity misses in direct-mapped caches and demonstrated input-size-invariant execution through deterministic data reorganization and prefetching.
- **2026 Unified Continuation:** *Hyperblocking Revisited: A Unified Theory of Conflict-Free Tiled Layouts and Deterministic Staging Across Zero-Associativity Memory Hierarchies* generalizes the Zero-Associativity Partitioned Memory (ZAPM) model to three modern hardware regimes:
  1. **GPU `SMEM`/`TMEM` & Asynchronous `TMA` Stages:** Conflict-free shared-memory swizzling and multi-stage double/triple buffering.
  2. **`HBM-PIM` DRAM Row Buffers:** Row-buffer locality and bank-group conflicts in quantized LLM decode.
  3. **NPU `DMA` Scratchpads:** Deterministic `DMA` staging and ragged Mixture-of-Experts (`MoE`) workloads.

## Key Contributions

1. **Exact Lattice & Zero-Waste Repair of `USC-CS-98-671`:** Replaces fractional rational matrix inversion ($H^{-1}$) on non-unimodular affine references with integer column Hermite Normal Form ($\tilde{H} U = \Lambda$), fixes loop-bound and multi-reference self-aliasing defects (such as 4-way self-interference in in-place LU and skew overhead in stencil halos), and eliminates the 25–50% "dummy array" memory waste through coprime bank-phase rotation ($\Delta_ r$) and bounded panel workspaces.
2. **Unified Partitioned-Memory Cost Model ($\mathcal{J}^{\ast}$ and $M_ {\mathrm{crit}}$):** Generalizes the 1998 $CCM^{\ast}(\varepsilon, \rho)$ cache diagnostic to $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$, capturing tile eccentricity, effective capacity pressure, bank/row serialization $\kappa$, and amortized copy cost $\eta_ {\mathrm{copy}}$, and derives a closed-form token threshold $M_ {\mathrm{crit}}$ for dynamic tensor shapes.
3. **Cross-Hierarchy Layouts from `SMEM` to `HBM-PIM` and NPU `SBUF`:** Combines minimum-ALU $\mathbb{F}_ 2$ intra-tile XOR swizzle synthesis with cross-stage bank rotation for multi-stage GPU pipelines, introduces offline `1024 B` coupled weight+scale DRAM row capsules and bank-partitioned paged KV-caches for LLM decode, and applies $\mathcal{J}^{\ast}$-guided selective hyperblocking to ragged Mixture-of-Experts (`MoE`) token routing.

## Major Results

| Regime & Evaluation Tier | Workload | Baseline | Hyperblocking | Key Result |
| :--- | :--- | :--- | :--- | :--- |
| **GPU `SMEM`/`TMEM`** (Exact Trace) | $128 \times 128 \times 32$ `fp32` tile, 3 stages | $\kappa_ {\mathrm{eff}} = 4.20\times$ (unpadded) / $2.00\times$ ($\mathbb{F}_ 2$ only) | **$\kappa_ {\mathrm{eff}} = 1.00\times$** ($\mathbb{F}_ 2$ + stage rotation) | **$4.20\times$ / $2.00\times$** conflict reduction at **0% waste** |
| **`HBM-PIM` Row Buffer** (`DRAMsim3`) | `INT4` ($G=32$) GEMV ($D = 2048..8192$) | 9.00% (`FIFO`) / 52.40% (`FR-FCFS`) raw peak BW | **78.73% / 90.99%** raw peak BW (1.7% miss) | **$10.29\times$ (`FIFO`) / $1.86\times$ (`FR-FCFS`)**, $3.5\times$ lower `FIFO` energy |
| **`HBM-PIM` Row Buffer** (`DRAMsim3`) | Paged KV-Cache decode ($L = 4096$) | 2.05% (`FIFO`) / 63.34% Contig., 49.26% PagedAttn (`FR-FCFS`) | **81.88% / 91.06%** raw peak BW (2.0% miss) | **$39.91\times$ (`FIFO`) / $1.44\times$ to $1.85\times$ (`FR-FCFS`)**, $9.9\times$ lower `FIFO` energy |
| **NPU `SBUF` Ragged `MoE`** (EP64 Sim) | 256-expert decode ($\bar{M}_ e = 24$) & prefill ($\bar{M}_ e = 200$) | 3.55 ms decode rank (`Pad-128`); 23.59 ms prefill p99 (`Unpacked`) | **1.70 ms** decode rank; **12.46 ms** prefill p99 ($\mathcal{J}^{\ast}$-guided) | **$2.09\times$** faster decode rank ($1.35\times$ barrier); **$1.89\times$** lower prefill p99 |
| **Tesla T4 Silicon** (`sm_75` CUDA) | 32-bank `SMEM` `clock64()` & `FP32` GEMM ($N \ge 3072$) | 16.10 / 8.19 `A_stage` cyc; 3.98–4.12 TFLOPS ($N = 4032..4096$) | **4.48 cyc** (`A_stage`); **4.22–4.30 TFLOPS** end-to-end (4.40–4.48 kernel) | **$3.60\times$** stage (**$2.33\times$** total `SMEM`); **+4.3% to +5.9%** end-to-end GEMM |
| **Tesla T4 Silicon** (`sm_75` CUDA) | Cold-L2 `INT4` GEMV & ragged `MoE` ($M_ e \in [8, 512]$) | 66.5–68.4 GB/s GEMV ($D = 4096..8192$); 0.441 ms `Pad-128` ($M_ e = 24$), 0.268 ms `Unpacked` ($M_ e = 128$) | **74.3–76.2 GB/s** (`1024 B` capsule); **0.096 ms** ($M_ e = 24$), **0.178 ms** ($M_ e = 128$) | **+6.6% to +11.7%** cold GEMV; **$4.58\times$ to $5.20\times$** vs. `Pad-128` ($\lt M_ {\mathrm{crit}}$) & up to **$1.50\times$** vs. `Unpacked` ($\ge M_ {\mathrm{crit}}$) |

## Repository Structure

- [`original.pdf`](original.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled 14-page, single-column (NeurIPS-style) PDF of the 2026 unified paper.
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`neurips_2025.sty`](neurips_2025.sty), [`hyperblocking_revisited.bbl`](hyperblocking_revisited.bbl), & [`references.bib`](references.bib) — LaTeX source, NeurIPS preprint style file, pre-compiled arXiv bibliography (`.bbl`), and BibTeX bibliography.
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

## Acknowledgments

This repository revisits and extends `USC-CS-98-671` (*Hyperblocking: A Technique for Eliminating Conflict Misses in Large Arrays*, 1998), originally co-authored by Sungdo Moon and Rafael H. Saavedra at the University of Southern California. Research formulation, simulation and CUDA benchmark development, literature curation, and manuscript writing for this 2026 revisit were heavily assisted by **Antigravity** (Google DeepMind). All derivations, code, empirical results, and text were reviewed and verified by Sungdo Moon, who bears full responsibility for the work.
