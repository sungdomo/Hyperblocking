# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report on **Hyperblocking** for direct-mapped and zero-associativity memory hierarchies.

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (Sungdo Moon and Rafael H. Saavedra) analyzed conflict and capacity misses in direct-mapped caches and demonstrated input-size-invariant execution through deterministic data reorganization and prefetching.
- **2026 Continuation:** *Hyperblocking Revisited: Conflict-Free Layouts for Partitioned Memories* extends the Zero-Associativity Partitioned Memory (ZAPM) formulation to three accelerator memory regimes (with physical **Tesla T4 `sm_75`, A100 `sm_80`, and H100 `sm_90a`** CUDA/`ncu`/SASS measurements, cycle-accurate `DRAMsim3` replay, and modeled `TMEM`/NPU `SBUF` trace targets):
  1. **GPU `SMEM`/`TMEM` & Asynchronous `TMA` Stages:** Conflict-free shared-memory swizzling, `(3s)%8` sub-beat phase rotation, and Hopper `UTMALDG` descriptor swizzling.
  2. **`HBM-PIM` DRAM Row Buffers:** Row-buffer locality and bank-group conflicts in quantized LLM decode.
  3. **NPU `DMA` Scratchpads:** Deterministic `DMA` staging and ragged Mixture-of-Experts (`MoE`) workloads.

## Key Contributions

1. **Exact Lattice & Zero-Waste Repair of `USC-CS-98-671`:** Replaces fractional rational matrix inversion ($D = \tilde{H}^{-1}$) on non-unimodular affine references with full-matrix integer column Hermite Normal Form, $H U = [\Lambda \enspace \mathbf{0}]$ with $U \in \mathrm{GL}_ d(\mathbb{Z})$, plus deduplicated write-back, fixes loop-bound and multi-reference self-aliasing defects (such as 4-way self-interference in in-place LU and skew overhead in stencil halos), and eliminates the 25–50% "dummy array" memory waste through circular bank-window phase rotation ($\Delta_ r$) and bounded panel workspaces.
2. **Staging Cost Envelope ($\mathcal{J}^{\ast}$) and Multi-GPU $M_ {\mathrm{crit}}$:** Generalizes the 1998 $CCM^{\ast}(\varepsilon, \rho)$ cache diagnostic to an additive staging cost envelope $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ covering area- and perimeter-constrained tiers, uses a non-circular 3-probe calibration fixture ($\varepsilon=1, \omega=0 \implies \Phi(1,1)\equiv 1$; $\alpha_ {\mathrm{sram}} \in \lbrace 0.59, 0.53, 0.58 \rbrace$), and validates 3-anchor out-of-sample $M_ {\mathrm{crit}}$ classification on **29/31 (93.5%)** held-out interior MoE shapes across T4 (`8/9`), A100 (`10/11`), and H100 (`11/11`, 0.00% regret) across an $8\times$ crossover shift (`96 -> 512 -> 768`).
3. **Cross-Hierarchy Layouts Evaluated Against Practitioner Baselines:** Pairs minimal-gate $\mathbb{F}_ 2$ intra-tile XOR swizzles (and modular rotation $\mathcal{L}_ {\mathrm{mod}}$ for mixed-radix scratchpads) with `(3s)%8` cross-stage phase rotation against `CuTe Swizzle<3,2,3>` and `Triton` $\mathbb{F}_ 2$ layouts (including physical H100 `TMA SWIZZLE_128B` + `ncu` hardware counters and equal-tiling GEMM/MoE controls), evaluates 1024 B coupled `INT4` weight+scale capsules (98.44% useful payload density) and bank-partitioned paged KV caches against `Wave-Striped BDL`, `Bank-Colored 4 KB PagedAttn`, and `Bank-XOR 1 KB Sub-Paged KV` in 1- and 8-channel `DRAMsim3`, and evaluates T4/A100/H100 silicon-driven EP64 MoE collective replay across 25 seeds.

## Major Results

| Regime & Evaluation Tier | Workload | Baseline | Hyperblocking | Key Result |
| :--- | :--- | :--- | :--- | :--- |
| **GPU `SMEM` & Mixed-Radix** (Trace Model) | $128 \times 128 \times 32$ `fp32` tile, 3 stages; $B \in \lbrace 12, 24, 31, 36, 48 \rbrace$ | $\kappa_ {\mathrm{eff}} = 4.20\times$ (unpadded), $3.40\times$ (`CuTe`), $2.00\times$ (`Triton` unrot.); $\kappa_ {\mathrm{in}} \le 31\times$ | **$\kappa_ {\mathrm{eff}} = 1.00\times$**; **$\kappa_ {\mathrm{in}}=\kappa_ {\mathrm{cr}}=1.00\times$** ($\mathcal{L}_ {\mathrm{mod}}$) | **$2.00\times$ to $4.20\times$** GPU reduction & **$1.00\times$ mixed-radix** at **0% waste** |
| **`HBM-PIM` 1-Ch & 8-Ch Stack** (`DRAMsim3` + $2\times 2$ Abl.) | `INT4` ($G=32$) GEMV ($D = 2048..8192$) | 1-ch: 52.40% (`FR-FCFS` Sep) / 88.88% (`Wave-BDL`); 8-ch: 45.79% `rochr` (`Wave-BDL`), 9.00%/6.44% `FIFO` | **90.99%** raw (**89.57%** useful, 1-ch); **91.15% `ror` / 90.61% `rochr`** (116.67 GB/s, 8-ch); 78.63%–78.73% `FIFO` | **$1.86\times$** (`FR-FCFS` 1-ch), **$1.98\times$** vs. `Wave-BDL` (`rochr`), **$10.29\times$** 1-ch `FIFO` |
| **`HBM-PIM` 1-Ch & 8-Ch Stack** (`DRAMsim3` + Abl.) | Paged KV-Cache decode ($L = 4096$) | 1-ch: 63.34% Contig / 47.27% `4 KB Color` / 91.93% `Bank-XOR`; 8-ch `rochr`: 45.27% (`Bank-XOR`), 2.05%/0.26% `FIFO` | **91.06%** (`FR-FCFS` 1-ch); **91.18% `ror` / 90.54% `rochr`** (116.71 GB/s, 8-ch); 81.88%–82.09% `FIFO` | **$1.44\times$** 1-ch vs. Contig, **$2.00\times$** vs. `Bank-XOR` (`rochr`), **$39.91\times$** 1-ch `FIFO`, `1.000` balance |
| **T4 / A100 / H100 `SMEM` + `ncu`** (`sm_75`, `sm_80`, `sm_90a`) | `Exp 1A` single-warp & `Exp 1C` `128 B` sub-beat | `20.56`/`20.60`/`20.29` cyc (`Unp`/`CuTe`); H100 `ncu`: `504` `st` / `128+130` `1C` confl. | **`8.81`/`9.07`/`8.79`** cyc (`1A`); **`0` `ncu` confl.** (`1A`: `704 -> 200` WF; `1C`: `192 -> 64` `ld` WF) | **$2.27\times$ to $2.33\times$** (`1A`), **$1.12\times$ to $1.15\times$** (`1C`), **3.00x–3.52x WF**, **0% waste** |
| **H100 Hardware `TMA` + Equal-Tile** (`sm_90a`, `ncu`, SASS) | `Exp 5` `UTMALDG` (`SWIZZLE_NONE`), `Exp 2` `Unp`, fixed-`64x64` MoE | `TMA` `609` cyc (`119` `ld` confl.); `Unp` `36.38 TFLOPS` (`8192`); `Unp64` & `PackUnsw64` | `SWIZZLE_128B` **`609` cyc & `0` confl.**; `PackUnsw` **`39.72 TFLOPS`**; `Always-HB` wins **14/14 MoE** | **`119 -> 0` `TMA` confl.**; **+9.2%** pack win (`58` vs. `12` `LOP3`); **$1.02\times$ to $1.21\times$ MoE** |
| **Cold-L2 `INT4` GEMV** (`sm_75`, `sm_80`, `sm_90a`) | `Exp 3` $D=1024..8192$ ($M=16\text{K}/32\text{K}$) | `68.4` (T4), `321.3` (A100), `536.3` (H100) GB/s at $D=8192$ | **`76.2` (T4), `357.9` (A100), `599.8` (H100) GB/s** (`max_err = 0.0`) | **+6.6% to +11.9%** pure-layout GEMV across all 3 GPUs |
| **Multi-GPU EP64 `MoE` Replay** (25-Seed T4 / A100 / H100) | Decode ($\bar{M}_ e=24$) & Prefill ($\bar{M}_ e \in \lbrace 200, 384 \rbrace$) | T4 Decode `0.672 ms`; H100 Prefill `0.167 ms` (`Unp`) / `0.248 ms` (`Pad-128`) | T4 Decode **`0.610 ms`** (p99 `0.883`); H100 Prefill **`0.136 ms`** (mean `0.077`, p99 `0.159`) | **29/31 (93.5%)** `M_crit` acc.; **$1.23\times$ H100** & **$1.10\times$ T4** barrier (**$1.40\times$ p99**) |

## Repository Structure

- [`original.pdf`](original.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled 19-page, single-column (NeurIPS-style) PDF of the 2026 revised paper.
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`neurips_2025.sty`](neurips_2025.sty), [`hyperblocking_revisited.bbl`](hyperblocking_revisited.bbl), & [`references.bib`](references.bib) — LaTeX source, NeurIPS preprint style file, pre-compiled arXiv bibliography (`.bbl`), and BibTeX bibliography.
- [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Standalone GitHub-Flavored Markdown edition with embedded figures.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/results_summary.json`](sim/results_summary.json) — Pure-Python 3 analytical and address-trace ZAPM simulator and deterministic output (`seed = 42`).
- [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), [`sim/dramsim3_runner.cc`](sim/dramsim3_runner.cc), `sim/hbm2_pim_{1ch,8ch}_*.ini`, & [`sim/dramsim3_results.json`](sim/dramsim3_results.json) — Cycle-accurate 1-channel and 8-channel JEDEC HBM2/HBM-PIM validation harness (`DRAMsim3`) and verified outputs.
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py), [`sim/colab_silicon_bench.ipynb`](sim/colab_silicon_bench.ipynb), [`sim/silicon_results_t4.json`](sim/silicon_results_t4.json), [`sim/silicon_results_a100.json`](sim/silicon_results_a100.json), & [`sim/silicon_results_h100.json`](sim/silicon_results_h100.json) — Real-silicon CUDA benchmark suite (32-bank SMEM `clock64()` + `CuTe Swizzle<3,2,3>`, `128 B` `3s%8` sub-beat rotation, $N$-stride sweep with equal-tiling `Pack-Unswizzled`, `INT4` capsule GEMV, ragged MoE with fixed-`64x64` controls, and Hopper `sm_90a` hardware `TMA`) plus verified T4, A100, and H100 (`cuobjdump` SASS + `ncu`) measurements.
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

This repository revisits and extends `USC-CS-98-671` (*Hyperblocking: A Data Reorganization Method to Eliminate Conflict Misses in Large Arrays*, 1998), originally co-authored by Sungdo Moon and Rafael H. Saavedra at the University of Southern California. Research formulation, simulation and CUDA benchmark development, literature curation, and manuscript writing for this 2026 revisit were assisted by **Antigravity** (Google DeepMind). All derivations, code invariants (`HOST_SELF_TEST` checking 8 algebraic, HNF, `Swizzle<3,4,3>`, `CuTe Swizzle<3,2,3>`, and capsule invariants, `DRAMsim3` zero-coalescing `num_read_cmds == completed` guards, and CUDA bit-exact/FP32 parity checks across T4, A100, and H100), `cuobjdump` SASS counts, H100 Nsight Compute counters, external DOI/arXiv citations, empirical results, and text were programmatically verified and reviewed by Sungdo Moon, who bears full responsibility for the work.
