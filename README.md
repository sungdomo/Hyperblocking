# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report (`USC-CS-98-671`) on **Hyperblocking** for direct-mapped and zero-associativity partitioned memory hierarchies.

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (Sungdo Moon and Rafael H. Saavedra) analyzed conflict and capacity misses in direct-mapped caches and introduced analytical hyperarray blocking ($CCM^{\ast}$).
- **Unified Compiler Pass (`sim/hb_compiler.py`):** Modernizes hyperblocking around one primary contribution—an automated AST-to-CUDA layout-synthesis pass targeting a common `ZAPMTarget` / `WorkloadSpec` representation (8.4 ms total compile time across all suites, emitting [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh))—paired with strict four-tier evidence separation:
  1. **`[Physical GPU]` SMEM, Hopper `TMA+wgmma`, Column-HNF Conv, & End-to-End MoE (`T4 sm_75`, `A100 sm_80`, `H100 sm_90a`):** Joint minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ shared-memory swizzling ($\mathrm{nnz}=4$, -30% `LOP3` vs. dense $\mathbb{F}_ 2$, 0/0 `ncu` conflicts vs. `CuTe<3,2,3>`/`<3,2,7>`), 2-warpgroup Hopper `TMA+wgmma` (516.8 TFLOPS, $3.99\times$ isolated vs. `SWIZZLE_NONE`, matching matched-tile `CUTLASS 3.x` at 502.1 TFLOPS vs. 751.7 TFLOPS `cuBLAS`), `Exp 6B` FlashAttention (260.9 TFLOPS vs. `FA-2` / `Triton` / `cuDNN`), compiler-generated Column-HNF conv (`Exp 7`: $1.88\times$ smaller workspace, $1.58\times$ to $2.10\times$ faster pack), end-to-end Decoder+Top-2 Zipf MoE (`Exp 8`: $1.65\times$ to $2.34\times$ A100 / $1.76\times$ to $1.96\times$ H100 vs. PyTorch eager, $0.95\times$ to $1.09\times$ vs. grouped Triton), negative full-warp GPU stage rotation (-3.2% to -19.1%, automatically disabled), and frozen-parameter zero-shot cross-model $M_ {\mathrm{crit}}$ transfer.
  2. **`[DRAMsim3 HBM2 Model]` Coupled Row Capsules & Paged KV:** Cycle-accurate JEDEC **HBM2** (`HBM2_8Gb_x128`) replay showing 1 KB coupled `W4A16` capsules (98.44% vs. 88.73% density, -9.9% allocation vs. `Row-Aligned Wave-BDL`), halved row misses, and +6.2–6.8 pp `FIFO` gains while `FR-FCFS` remains within 1.2–1.4 pp of `Row-Aligned Wave-BDL`. Does not establish physical HBM3e or deployed HBM-PIM behavior.
  3. **`[Analytical / Trace]` Formal Proofs & Deterministic Checks:** $CCM^{\ast}$ / $\mathcal{J}^{\ast}$ surfaces, exact integer Column-HNF ($H U = [\Lambda \enspace \mathbf{0}]$) with deduplicated write-back, Theorem 1 $\mathbb{F}_ 2$ / `HOST_SELF_TEST` invariants (12/12 C++17 checks), and `AstExtractor` `NON_AFFINE_INDEX` guards.
  4. **`[NPU / PIM Projection]` Mixed-Radix $\mathcal{L}_ {\mathrm{mod}}$ & Modeled SBUF:** Modular rotation removing odd-radix ($B = 2^\beta q$) NPU scratchpad conflicts at 0% waste and EP64 NPU barrier modeling.

## Key Results (Isolated Layout Speedup & Production Baseline Comparison)

| Evidence Tier & Experiment | Workload | (a) Isolated Layout Gain (Matched Control) | (b) Ratio vs. Production Baselines | Scope / Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **`[Physical GPU]` `Exp 1A/1D` (`ncu`)** | $128 \times 128 \times 32$ `fp32` | **0 / 0 confl.** vs. `Unp` (504 `st`), `CuTe<3,2,7>` (33 `ld`); -30% `LOP3` vs. dense | 3.42x–3.59x `A_stage` cyc | Full-warp dynamic stage rot. hurts (-3% to -19%) |
| **`[Physical GPU]` `Exp 6A` `TMA` GEMM** | H100 `FP16` ($N=8192$) | **3.99x** vs. matched 2-WG `NONE` (516.8 vs. 129.6 TF) | **1.03x** `CUTLASS 128x128` (502.1), $0.74\times$ `Triton` (694.7), **0.69x** `cuBLAS` (751.7) | Persistent CTA clusters not yet integrated |
| **`[Physical GPU]` `Exp 6B` FlashAttn** | H100 `FP16` ($L=4096$, FP32 ref) | **5.19x** vs. `Unpad` (260.9 vs. 50.3 TF); +26.4% `Pad72` | **1.98x** `PyTorch MemEff`, $0.84\times$ `FA-2` (312.0), $0.78\times$ `Triton`, **0.49x** `cuDNN` | Single-WG schedule trails warp-spec. `cuDNN` |
| **`[Physical GPU]` `Exp 7` HNF Conv** | $X[b, 4h_ o+6t, c]$ (`hb_compiler`) | **1.88x** less mem (17 vs. 32 MiB), **1.58–2.10x** faster pack vs. `Im2Col` | `im2col_gf2` $0.97 / 0.93 / 0.82\times$ `cuBLAS`; `hnf_gf2` $0.95 / 0.82 / 0.68\times$ | `hnf_gf2` trades -31.6% DRAM rd for in-loop ALU |
| **`[Physical GPU]` `Exp 8` E2E MoE** | Top-2 Zipf ($B_ {\mathrm{tok}} \le 1024$) | `Always-HB` beats `Pack-Unpad` 24/24 (`Exp 6C` $2.18\times$ to $4.12\times$) | **1.65–2.34x** A100 & **1.76–1.96x** H100 vs. PT; **0.95–1.09x** grouped Triton | T4 `Exp 8` trails PyTorch/Triton for $B_ {\mathrm{tok}} \ge 128$ |
| **`[Physical GPU]` $M_ {\mathrm{crit}}$ Transfer** | 4 unseen LLMs (300 pts) + 3-tile `Exp 4` | **94.0%** (282/300, 1.00% reg.); 0.01%–1.86% reg. across `16x64`/`64x64`/`128x128` | **$1.042\times$** A100 `FP32` vs. grouped `cuBLAS` ($0.73\times$ to $0.86\times$ other splits) | A100 2nd wave causes 57.9% max; $\gamma \ge 1.10$ hits $M_ e=8$ `FP16` cliff |
| **`[Physical GPU]` `Exp 3` Cold W4A16** | $D=8192$ ($M=1, 16$) | **+11.4%–12.0%** vs. Sep./Marlin-SIMT (-12.2% L1 sec.) | **2.10–2.15x** `Triton W4A16`; $0.41\times$ `Marlin` A100 (`Xid 13` H100); $0.47\times$ `int4pack` | Capsule not yet fused into async Tensor-Core loader |
| **`[DRAMsim3 HBM2]` & `[NPU Proj.]`** | `INT4` GEMV / KV; $B \in \lbrace 12..48 \rbrace$ | **-9.9%** alloc. vs. Wave-BDL, **~2x** fewer misses, **$\mathcal{L}_ {\mathrm{mod}}$ 0%** waste | Within 1.2–1.4 pp of Wave-BDL on `FR-FCFS`; +6.2–6.8 pp `FIFO` | HBM2 simulation & analytical NPU only |

## Repository Structure

- [`hyperblocking.pdf`](hyperblocking.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled 20-page **ACM TACO** (`acmart` `acmsmall`) PDF (including `\ifanonymous` toggle in `.tex` for clean 20-page `[anonymous,review]` double-blind builds with line numbers and Appendices A–C).
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`hyperblocking_revisited.bbl`](hyperblocking_revisited.bbl), & [`references.bib`](references.bib) — `acmart` (`acmsmall`) LaTeX source, pre-compiled `ACM-Reference-Format` `.bbl`, and BibTeX bibliography.
- [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Standalone GitHub-Flavored Markdown edition with embedded figures and Appendices A–C.
- [`sim/hb_compiler.py`](sim/hb_compiler.py) & [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) — Unified `ZAPMTarget` / `WorkloadSpec` Python AST compiler pass (`NON_AFFINE_INDEX` guard, Column-HNF + invariant hoisting, minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$, Hopper `TMA`, $\mathcal{L}_ {\mathrm{mod}}$, 1 KB capsules, $M_ {\mathrm{crit}}$, compile-time timings) and generated CUDA header.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/results_summary.json`](sim/results_summary.json) — Python ZAPM trace simulator, 3-tile / threshold-perturbation ($\gamma$) / frozen cross-model $M_ {\mathrm{crit}}$ evaluator, and dual-baseline summaries.
- [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), [`sim/dramsim3_runner.cc`](sim/dramsim3_runner.cc), `sim/hbm2_pim_{1ch,8ch}_*.ini`, & [`sim/dramsim3_results.json`](sim/dramsim3_results.json) — Cycle-accurate JEDEC HBM2 validation harness (`DRAMsim3`).
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/bench_production_baselines.py`](sim/bench_production_baselines.py), [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py), [`sim/colab_silicon_bench.ipynb`](sim/colab_silicon_bench.ipynb), & `sim/silicon_results_{t4,a100,h100}.json` — Multi-generation CUDA/Hopper 2-WG `TMA` suite (`Exp 1`–`Exp 8`), production baselines (`CUTLASS 3.x`, `Triton`, `FlashAttention-2`/`cuDNN`, `IST-DASLab/marlin`, `torch._weight_int4pack_mm`), and `ncu`/`cuobjdump` telemetry.
- [`sim/plot_figures.py`](sim/plot_figures.py) & `figures/` — Zero-dependency figure generator (`fig1`–`fig4` in `.eps`, `.pdf`, `.png`).
- [`sim/package_arxiv.py`](sim/package_arxiv.py) & [`arxiv_submission.tar.gz`](arxiv_submission.tar.gz) — Standalone arXiv source packager and 2-pass AutoTeX check.

## Reproducibility

```bash
# 0. Run compiler self-tests, measure pass latency, & emit CUDA header (zero dependencies)
python3 sim/hb_compiler.py --self-test --emit-cuda sim/generated_hb_kernels.cuh

# 1. Run analytical + trace + cross-model M_crit & sensitivity simulations
python3 sim/hyperblocking_sim.py

# 2. Run cycle-accurate JEDEC HBM2 DRAMsim3 validation (clones & builds DRAMSim3 in /tmp/DRAMSim3)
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

# 6. Verify 12 algebraic invariants locally (CPU) or run real GPU silicon + production baselines
g++ -std=c++17 -O3 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_self_test && /tmp/hb_self_test
modal run sim/run_modal_gpu.py --gpu H100   # or T4 / A100 (or open sim/colab_silicon_bench.ipynb)
```

## Acknowledgments

This repository revisits and extends `USC-CS-98-671` (*Hyperblocking: A Data Reorganization Method to Eliminate Conflict Misses in Large Arrays*, 1998), originally co-authored by Sungdo Moon and Rafael H. Saavedra at the University of Southern California. Research formulation, compiler pass, simulation and CUDA benchmark development, literature curation, and manuscript writing for this 2026 revisit were assisted by **Antigravity** (Google DeepMind). All derivations, compiler/host self-tests (`hb_compiler.py --self-test` and `HOST_SELF_TEST` checking 12 algebraic, HNF, `Swizzle<3,4,3>`, `CuTe Swizzle<3,2,3>`/`<3,2,7>`, dense $\mathbb{F}_ 2$, and capsule invariants), `DRAMsim3` burst checks, FP32/FP16 parity checks (`cuBLAS`, `CUTLASS 3.x`, `Triton`, `FlashAttention-2`, `IST-DASLab/marlin`, `F.scaled_dot_product_attention`), `cuobjdump` SASS counts, A100/H100 Nsight Compute counters, external DOI/arXiv citations, and text were programmatically verified and reviewed by Sungdo Moon, who bears full responsibility for the work.
