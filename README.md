# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report on **Hyperblocking** for direct-mapped and zero-associativity memory hierarchies.

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (Sungdo Moon and Rafael H. Saavedra) analyzed conflict and capacity misses in direct-mapped caches and demonstrated input-size-invariant execution through deterministic data reorganization and prefetching.
- **2026 Continuation:** *Hyperblocking Revisited: Conflict-Free Layouts for Partitioned Memories* extends the Zero-Associativity Partitioned Memory (ZAPM) formulation to three accelerator memory regimes (with physical **Tesla T4 `sm_75`, A100 `sm_80`, and H100 `sm_90a`** CUDA/Tensor-Core/`ncu`/SASS measurements, cycle-accurate `DRAMsim3` replay, and simulation-evaluated `HBM-PIM`, Blackwell `TMEM`, and NPU `SBUF` targets):
  1. **GPU `SMEM`/`TMEM` & Asynchronous `TMA` Stages:** Minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ shared-memory swizzling, `FP16` Tensor-Core GEMM and FlashAttention, narrow sub-beat `(3s)%8` rotation, and Hopper `UTMALDG`+`wgmma` descriptor swizzling (dropping cross-stage rotation on full-warp GPU kernels where it degrades throughput by 3.3%–18.7%).
  2. **`HBM` / `HBM-PIM` DRAM Row Buffers:** Row-buffer locality, 1 KB coupled capsules, and bank-partitioned paged KV caches in quantized LLM decode.
  3. **NPU `DMA` Scratchpads:** Mixed-radix modular rotation ($\mathcal{L}_ {\mathrm{mod}}$) and calibrated dynamic packing cutoffs ($M_ {\mathrm{crit}}$) for ragged Mixture-of-Experts (`MoE`) workloads.

## Key Contributions

1. **Exact Lattice & Zero-Waste Repair of `USC-CS-98-671`:** Replaces fractional rational matrix inversion ($D = \tilde{H}^{-1}$) on non-unimodular affine references with full-matrix integer column Hermite Normal Form, $H U = [\Lambda \enspace \mathbf{0}]$ with $U \in \mathrm{GL}_ d(\mathbb{Z})$, plus deduplicated write-back, fixes loop-bound and multi-reference self-aliasing defects (such as 4-way self-interference in in-place LU and skew overhead in stencil halos), and eliminates the 25%–50% "dummy array" memory waste through circular bank-window phase rotation ($\Delta_ r$) and bounded panel workspaces.
2. **Affine Heuristic ($\mathcal{J}^{\ast}$) and Multi-GPU $M_ {\mathrm{crit}}$:** Generalizes the 1998 $CCM^{\ast}(\varepsilon, \rho)$ cache diagnostic to an additive staging cost heuristic $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ covering area- and perimeter-constrained tiers, uses a 3-probe calibration fixture ($\varepsilon=1, \omega=0 \implies \Phi(1,1)\equiv 1$; $\alpha_ {\mathrm{sram}} \in \lbrace 0.59, 0.56, 0.57 \rbrace$), and validates homoskedastic 3-anchor out-of-sample $M_ {\mathrm{crit}} \in \lbrace 103, 669, 283 \rbrace$ classification on **48/51 (94.1%)** held-out interior MoE shapes across 59 total shapes (`8/9` T4, `20/21` A100, `20/21` H100; **0.83%** mean regret vs. $\ge 5.51$% for fixed thresholds).
3. **Cross-Hierarchy Layouts Evaluated Against Practitioner Baselines:** Pairs minimal-gate $\mathbb{F}_ 2$ intra-tile XOR swizzles (-30% `LOP3` ops vs. dense $\mathbb{F}_ 2$, clearing `504 -> 0` stores vs. `CuTe<3,2,3>` and `33 -> 0` `LDS.32` loads vs. `CuTe<3,2,7>`) with `FP16` Tensor-Core GEMM & FlashAttention (`Exp 6A/6B`, `2.67x–5.19x` over unpadded, +6.1%–30.7% and up to `3.6x` lower L2 read sectors vs. `Pad+72B`, Hopper `TMA+wgmma` reaching `145.4 TFLOPS` = 98.4% of `cuBLAS` at $N=1024$ with 6 `LOP3` ops), evaluates 1 KB coupled `INT4` capsules (98.44% useful payload density) and bank-partitioned KV pages against `Row-Aligned Wave-BDL`, `Wave-Striped BDL`, `Bank-Colored 4 KB PagedAttn`, and `Bank-XOR 1 KB Sub-Paged KV` in 1- and 8-channel `DRAMsim3`, benchmarks cold-L2 `INT4` GEMV against `Separate` and `Marlin`-aligned W4A16 (`+3.2%–11.9%` / `+2.5%–11.3%`, -12.2% L1 global sectors), and evaluates modular rotation $\mathcal{L}_ {\mathrm{mod}}$ plus 25-seed EP64 MoE collective replay.

## Major Results

| Regime & Evaluation Tier | Workload | Baseline | Hyperblocking | Key Result |
| :--- | :--- | :--- | :--- | :--- |
| **GPU `SMEM` & Mixed-Radix** (Model + `ncu`) | $128 \times 128 \times 32$ `fp32` tile (`Exp 1A`/`1D`); $B \in \lbrace 12, 24, 31, 36, 48 \rbrace$ | `Unp` 2,688 WF / 504 `st`; `CuTe<3,2,3>` 2,176 WF; `CuTe<3,2,7>` 1,792 WF (Model S) / 33 `LDS.32` `ld`; $\kappa_ {\mathrm{in}} \le 31\times$ | **Min-nnz $\mathbb{F}_ 2$** 1,280 WF / **0 `st`, 0 `ld`** (`56` vs. `80` `LOP3`); **$\kappa_ {\mathrm{in}}=\kappa_ {\mathrm{cr}}=1.00\times$** ($\mathcal{L}_ {\mathrm{mod}}$) | **Exact $1.0\times$ Model S/Q bound**, **-30% `LOP3`** vs. dense $\mathbb{F}_ 2$, **$1.00\times$ mixed-radix** at **0% waste** |
| **A100 / H100 `FP16` Tensor Cores** (`Exp 6A/6B`, `ncu`, `cuBLAS`) | `FP16` GEMM ($N=1\text{K}..8\text{K}$) & FlashAttention ($L=1\text{K}..4\text{K}$) | `Unpadded` (4.1M–5.5M SMEM `ld` confl.) & `Pad+72B` (`0` confl., high L2 sec.) | **`Swizzle 128B`** (`0` SMEM confl., 0% waste); **`TMA+wgmma`** ($N=1024$) | **$2.67\times$ to $5.19\times$** vs. `Unpad` (to 319.1 TF); **+6.1%–30.7%** & up to **$3.61\times$** lower L2 vs. `Pad72`; **98.4% `cuBLAS`** (`TMA`); `Rot` hurts (-3.3% to -18.7%) |
| **`HBM-PIM` 1-Ch & 8-Ch Stack** (`DRAMsim3` + $2\times 2$ Abl.) | `INT4` ($G=32$) GEMV ($D = 2048..8192$) | 1-ch: 52.40% (`Sep`) / 89.64% (`Row-Aligned Wave-BDL`); 8-ch `rochr`: 45.79% (`Wave-BDL`) / 89.37% (`Row-Aligned Wave-BDL`), 71.9%–72.4% `FIFO` | **90.99%** raw (89.57% useful, 1-ch); **91.15% `ror` / 90.61% `rochr`** (116.67 GB/s, 8-ch); 78.63%–78.73% `FIFO` | Matches/edges `Row-Aligned Wave-BDL` (**90.6%–91.2%** `FR-FCFS`), **halves row misses** (`3.50% -> 1.94%`), **+6.2–6.8 pp `FIFO`**, **-10.9% footprint** |
| **`HBM-PIM` 1-Ch & 8-Ch Stack** (`DRAMsim3` + Abl.) | Paged KV-Cache decode ($L = 4096$) | 1-ch: 63.34% Contig / 47.27% `4 KB Color` / 91.93% `Bank-XOR`; 8-ch `rochr`: 45.27% (`Bank-XOR`), 2.05%/0.26% `FIFO` | **91.06%** (`FR-FCFS` 1-ch); **91.18% `ror` / 90.54% `rochr`** (116.71 GB/s, 8-ch); 81.88%–82.09% `FIFO` | **$1.44\times$** 1-ch vs. Contig, **$2.00\times$** vs. `Bank-XOR` (`rochr`), **$39.91\times$** 1-ch `FIFO`, `1.000` balance |
| **T4 / A100 / H100 `SMEM` + `TMA`** (`sm_75`, `sm_80`, `sm_90a`, `ncu`) | `Exp 1A` single-warp, `Exp 1C` sub-beat, `Exp 5a/5c` `TMA`, `Exp 2` `N`-sweep | `Exp 1A`: `20.56`/`20.43`/`20.30` cyc; `Exp 1C`: `15.57`/`16.53` cyc (`128/130` confl.); `TMA`: `614` cyc (`119` confl.) | `Exp 1A`: **`8.81`/`8.90`/`8.80`** (`0` confl.); `Exp 1C`: **`13.94`/`14.42`** (`0` confl.); `TMA`: **`614` cyc, `0` confl., `bo=0` at `+384 B`** | **$2.30\times$ to $2.33\times$** (`1A`), **$1.12\times$ to $1.15\times$** (`1C`), **3.00x–3.52x WF**, exact `UTMALDG` (`119 -> 0`), `Exp 2` isolates +9.3% pack vs. `58` `LOP3` |
| **Cold-L2 `INT4` GEMV** (`sm_75`, `sm_80`, `sm_90a`, `ncu`) | `Exp 3` $D=1024..8192$ ($M=16\text{K}/32\text{K}$) | At $D=8192$: `68.4` (T4 Sep); `322.0`/`322.7` (A100 Sep/Marlin); `536.7`/`539.6` GB/s (H100 Sep/Marlin) | At $D=8192$: **`76.2` (T4), `358.8` (A100), `600.8` (H100) GB/s** (`max_err = 0.0`) | **+3.2%–11.9%** vs. Sep & **+2.5%–11.3%** vs. Marlin (**-12.2% L1 sectors** on H100) |
| **Multi-GPU `MoE` & EP64 Replay** (25-Seed T4 / A100 / H100) | `Exp 4/6C` MoE; Decode ($\bar{M}_ e=24$) & Prefill ($\bar{M}_ e \in \lbrace 200, 384 \rbrace$) | T4 Decode `0.672 ms`; H100 Prefill `0.167 ms` (`Unp`) / `0.245 ms` (`Pad-128`); A100 Prefill `0.404 ms` | `Always-HB` wins **24/24** fixed $64 \times 64$ shapes (`1.01x–1.22x` SIMT, `2.20x–4.12x` TC `Unpad64`); T4 Decode **`0.599 ms`**; H100 Prefill **`0.144 ms`** | **48/51 (94.1%)** `M_crit` acc. (0.83% regret); **$1.122\times$ T4**, **$1.156\times$ to $1.410\times$ H100**, **$1.095\times$ A100** barrier |

## Repository Structure

- [`original.pdf`](original.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled 20-page, single-column (NeurIPS-style) PDF of the 2026 revised paper.
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`neurips_2025.sty`](neurips_2025.sty), [`hyperblocking_revisited.bbl`](hyperblocking_revisited.bbl), & [`references.bib`](references.bib) — LaTeX source, NeurIPS preprint style file, pre-compiled arXiv bibliography (`.bbl`), and BibTeX bibliography.
- [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Standalone GitHub-Flavored Markdown edition with embedded figures.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/results_summary.json`](sim/results_summary.json) — Pure-Python 3 analytical and address-trace ZAPM simulator and deterministic output (`seed = 42`).
- [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), [`sim/dramsim3_runner.cc`](sim/dramsim3_runner.cc), `sim/hbm2_pim_{1ch,8ch}_*.ini`, & [`sim/dramsim3_results.json`](sim/dramsim3_results.json) — Cycle-accurate 1-channel and 8-channel JEDEC HBM2/HBM-PIM validation harness (`DRAMsim3`, incl. `Row-Aligned Wave-BDL`) and verified outputs.
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py), [`sim/colab_silicon_bench.ipynb`](sim/colab_silicon_bench.ipynb), [`sim/silicon_results_t4.json`](sim/silicon_results_t4.json), [`sim/silicon_results_a100.json`](sim/silicon_results_a100.json), & [`sim/silicon_results_h100.json`](sim/silicon_results_h100.json) — Real-silicon CUDA benchmark suite (`Exp 1`–`Exp 6`: 32-bank SMEM `clock64()` + `CuTe<3,2,3>`/`<3,2,7>` + `LDS.32` `Exp 1D`, `128 B` `3s%8` sub-beat rotation, $N$-stride sweep with equal-tiling `Pack-Unswizzled`, cold-L2 `INT4` capsule GEMV vs. `Separate`/`Marlin`, ragged MoE with fixed-`64x64` controls, Hopper `sm_90a` hardware `TMA` `Exp 5a/5b/5c` `tma_offset_probe`, and `FP16` Tensor-Core GEMM/FlashAttention/MoE linked with `-lcublas`) plus verified T4, A100, and H100 (`cuobjdump` SASS + `ncu`) measurements.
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
g++ -std=c++17 -O3 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_self_test && /tmp/hb_self_test
modal run sim/run_modal_gpu.py --gpu H100   # or T4 / L4 / A100 (or open sim/colab_silicon_bench.ipynb)
```

## Acknowledgments

This repository revisits and extends `USC-CS-98-671` (*Hyperblocking: A Data Reorganization Method to Eliminate Conflict Misses in Large Arrays*, 1998), originally co-authored by Sungdo Moon and Rafael H. Saavedra at the University of Southern California. Research formulation, simulation and CUDA benchmark development, literature curation, and manuscript writing for this 2026 revisit were assisted by **Antigravity** (Google DeepMind). All derivations, code invariants (`HOST_SELF_TEST` checking 10 algebraic, HNF, `Swizzle<3,4,3>`, `CuTe Swizzle<3,2,3>`/`<3,2,7>`, dense $\mathbb{F}_ 2$, and capsule invariants, `DRAMsim3` zero-coalescing `num_read_cmds == completed` guards, and CUDA bit-exact/`FP16`/`FP32` parity checks against `cuBLAS` and CPU references across T4, A100, and H100), `cuobjdump` SASS counts, A100/H100 Nsight Compute counters, external DOI/arXiv citations, empirical results, and text were programmatically verified and reviewed by Sungdo Moon, who bears full responsibility for the work.
