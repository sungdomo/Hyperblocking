# Hyperblocking

Research archive and modernized continuation of the 1998 USC Computer Science technical report (`USC-CS-98-671`) on **Hyperblocking** for partitioned, zero-associativity accelerator memory hierarchies.

> **Review Snapshot Note:** Artifact source, synthesizer, traces, and silicon benchmarks are packaged under [`sim/`](sim/) as an archival review snapshot (`https://github.com/sungdomo/Hyperblocking` is currently private during review).

## Overview

- **Foundational Work (`USC-CS-98-671`, 1998):** *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (Sungdo Moon and Rafael H. Saavedra) analyzed conflict and capacity misses on direct-mapped CPU caches ($CCM^{\ast}$) and introduced hyperarray blocking.
- **Declarative Synthesizer (`sim/hb_compiler.py`):** Modernizes hyperblocking into a single specification-driven Python pass (`compile_workload(spec, target)`, ~13.6 ms all-tier warm compile time) lowering user-supplied subscripts and access patterns into [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh). `Exp 7a` executes the emitted HNF kernel directly, while the remaining GPU benchmarks and `DRAMsim3` harnesses instantiate hand-written C++/CUDA templates parameterized by emitted swizzles, `TMA` modes, capsule structs, and $M_ {\mathrm{crit}}$ thresholds (verified bit-for-bit against [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) in `HOST_SELF_TEST`).
- **Four-Tier Evidence Discipline:** *Our silicon results are parity, capacity, and instruction-count results, not end-to-end speedups over tuned vendor libraries:*
  1. **`[Physical GPU]` (`T4 sm_75`, `A100 sm_80` PCIe & SXM4, `H100 sm_90a`):**
     - **Sparse $\mathbb{F}_ 2$ Swizzles & Hopper `TMA+wgmma` (`Exp 1A/1C/1D, 2, 5, 6A, 6B`):** Under 32-bit `LDS.32` reads on a 128×128×32 `fp32` tile (`Exp 1D`, Theorem 4.1), minimizing $\mathrm{nnz}(F)$ clears all `ncu` conflicts across T4/A100/H100 (`504/33 → 0/0`) with 30% fewer static SIMT `LOP3` ops than median/dense $\mathbb{F}_ 2$ (`56` vs. `80`) and 15% fewer than manually composed `CuTe` (`66`), at microbenchmark cycle parity (`4.42` vs. `4.42–4.45` cycles) and with **no end-to-end SIMT GEMM speedup** (`Pack+HB` trails `Pack-Unsw` by -22.2% at $N=8192$ H100). Under 128-bit `LDS.128` (`Exp 1A/2`), a 3-nonzero functor (`CuTe<3,2,7>`, `48 LOP3`) suffices. On Hopper `FP16`, lowering to hardware `SWIZZLE_128B` (extended to non-128B, non-power-of-two, and N-major operands) reaches `516.8 TFLOPS` at $N=8192$—preserving `0.96×–1.05×` of equal-tile `CUTLASS 3.x` across $N \in \lbrace 1024, 4096, 8192 \rbrace$ while remaining at `0.66×–0.72×` of `cuBLAS` (`751.7 TF`). Single-warpgroup FlashAttention (`Exp 6B`) reaches `260.9 TF` (`1.98×` PyTorch `MemEff`) while trailing `FA-2` (`0.84×`), `Triton` (`0.78×`), and `cuDNN` (`0.49×`). Structural gating ($R w_ {\mathrm{slice}} \gt B$) disables full-warp stage rotation in every end-to-end GPU kernel (forcing it loses `-2.7%` to `-19.1%`) while enabling it on narrow 8-bank `Exp 1C` sub-beats (`1.12×–1.15×`).
     - **Column-HNF Convolutions (`Exp 7a/7b`):** Shrinks 1D strided-convolution workspaces `1.88×` (`Exp 7a` $H=[4,6]$, `17.0` vs. `32.0 MiB`, `-31.6%` H100 DRAM reads, `-95.0%` `st` conflicts) and `3.37×` (`Exp 7b` $H=[2,1]$, `16.6` vs. `56.0 MiB`, `0 ms` pack) while trading indexing ALU against `Im2Col+cuBLAS` (`0.68×–0.95×` `7a`; `0.70×` `7b` H100).
     - **Ragged MoE Cutoff & End-to-End Dispatch (`Exp 4, 6C, 8`):** A 3-anchor SM-wave-debiased cutoff transfers to unseen `FP32` LLM shapes at `1.67%` mean regret (`90.0%` accuracy on 180 points). At fixed 64×64 tile size, `Always-HB` strictly beats unswizzled `Pack-Unsw` on `48/48` A100/H100 shapes (medians `1.18×`/`1.12×` `FP32` and `3.27×`/`3.11×` `FP16`) and `21/24` T4 `FP32` shapes (median `1.13×`), whereas pack-free `Unpacked 64x64` wins `FP16` `Exp 6C` (`24/24` A100, `16/24` H100). In `Exp 8` Decoder+Top-2 Zipf MoE ($B_ {\mathrm{tok}} \ge 64$), hybrid dispatch achieves `1.86×` over PyTorch eager, `0.98×` (95% CI `[0.97, 0.99]`) of grouped `Triton`, and `0.90×` (`[0.89, 0.91]`) of `CUTLASS GemmGrouped` on A100-SXM4/H100 `FP16` (T4 `FP32`: `1.08×` `CUTLASS GemmGrouped`, `0.85×` per-expert `cuBLAS`).
  2. **`[DRAMsim3 HBM2 Model]` Coupled Row Capsules & Paged KV:** Custom 64-bit `16 B`-burst JEDEC HBM2 (`1 KB` row, `16 GB/s/ch`) simulation showing 56-group coupled capsules (`896 B` W + `112 B` S + `16 B` slack = `98.44%` density, `+1.59%` slack vs. `100%`-dense `Natural 1 KB Row-BDL` [`Nat-1KB`]) cut row misses `39%–44%` vs. `Nat-1KB` (`45%–52%` vs. `Row-Aligned Wave-BDL`), lift in-order `FIFO` useful BW `+3.8–4.8 pp` (`+5.0–5.2 pp` raw; `FR-FCFS` raw parity to `+1.25 pp`, useful within `-0.3` to `+1.0 pp`), hold `90.54%` on 8-ch `rochr` Paged KV (vs. `45.27%` unadapted `rorab` or `91.92%` `rochr`-aware `Bank-XOR`), and converge under stock `64 B`-burst HBM2 `FR-FCFS` (and by $Q \ge 8$). Physical GPU `Exp 3` gains (`+6.0%–11.6%` vs. `Marlin-T` for $D \ge 4\text{K}$, `-12.23%` L1 sectors; `0.47×` `int4pack`) reflect cache/L1-sector co-locality rather than opaque hashed GPU DRAM row co-residence.
  3. **`[Analytical / Trace]` Formal Proofs & Deterministic Checks:** $CCM^{\ast}$ and diagnostic $\mathcal{J}^{\ast}$ surfaces, integer Column-HNF ($H U = [\Lambda \enspace \mathbf{0}]$) with deduplicated write-back, Theorem 4.1 $\mathbb{F}_ 2$ and Proposition 4.2 $\mathcal{L}_ {\mathrm{mod}}$ proofs, `NON_AFFINE_INDEX` guards, and **13/13** C++17 `HOST_SELF_TEST` invariants. Appendix A items (3)–(4) (`LU`/`SOR`) are analytical archival notes neither implemented in `hb_compiler.py` nor evaluated on silicon.
  4. **`[NPU / PIM Projection]` Mixed-Radix $\mathcal{L}_ {\mathrm{mod}}$ & Modeled SBUF:** Modular rotation eliminates modeled mixed-radix ($B = 2^\beta q$) intra- and cross-stage conflicts at **0.00% waste when $B \mid \mathrm{ld}$ (`5/6` configs) and 8.79% total waste otherwise** (`B=24, ld=128`), plus zero-network `EP64` / analytical `SBUF` (`1.331×`) projections (unmeasured on NPU, HBM-PIM, or HBM3e silicon).

## Key Results Summary

| Evidence Tier & Experiment | Workload | (a) Isolated Layout Gain (Matched Control) | (b) Ratio vs. Production Baselines | Scope / Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **`[Physical GPU]` `Exp 1A/1D` (`ncu`)** | 128×128×32 `fp32` | **0 / 0 confl.** vs. `Unp` (`504 st`), `CuTe<3,2,7>` (`33 ld`); -30% static `LOP3` vs. median/dense $\mathbb{F}_ 2$ (`56` vs. `80`; -15% vs. `66` comp. `CuTe`) | `4.42` vs. `4.42–4.46` cyc (`3.42×–3.59×` `A_stage`); `48 LOP3` (`CuTe<3,2,7>`) suffices on `LDS.128` | No E2E SIMT GEMM speedup (`-22.2%` at $N=8192$ H100); full-warp rot. hurts (`-2.7%` to `-19.1%`) |
| **`[Physical GPU]` `Exp 6A` `TMA` GEMM** | H100 `FP16` ($N \in \lbrace 1,4,8 \rbrace\text{K}$) | **3.99×** vs. matched 2-WG `TMA_NONE` (`516.8` vs. `129.6 TF` at `8K`) | **0.96–1.05×** equal-tile `CUTLASS 3.x` (`1.03–1.05×` at `8K`); `0.90–0.91×` `128x256`; **0.66–0.72×** `cuBLAS` (`751.7 TF`) | Persistent CTA clusters not integrated; Blackwell `TMEM` unmeasured |
| **`[Physical GPU]` `Exp 6B` FlashAttn** | H100 `FP16` ($L=4096$, `FP64` ref) | **5.19×** vs. `Unpad` (`260.9` vs. `50.3 TF`); +26.4% `Pad72` (`3.68×` L2 sec.) | **1.98×** `PyTorch MemEff` (`131.5`), `0.84×` `FA-2` (`312.0`), `0.78×` `Triton`, **0.49×** `cuDNN` (`534.2`) | Single-WG schedule trails warp-spec. `cuDNN` (`rel_err` ≤ `2.52e-4`) |
| **`[Physical GPU]` `Exp 7a/7b` HNF Conv** | $H=[4,6]$ (`7a`) & $[2,1]$ (`7b`) | **1.88×** (`7a`, `17` vs. `32 MiB`) & **3.37×** (`7b`, `16.6` vs. `56 MiB`, `0 ms` pack) vs. `Im2Col` | `hnf_gf2`: `0.88–1.03×` direct, `0.68–0.95×` `im2col_cublas` (`34.67` vs. `49.20 TF` `7b` H100) | `hnf_gf2` trades `-31.6%` DRAM reads (`7a`) for inner-loop HNF ALU |
| **`[Physical GPU]` `Exp 8` E2E MoE** | Top-2 Zipf ($B_ {\mathrm{tok}} \ge 64$) | `Always-HB` beats `Pack-Unsw` `48/48` A100/H100 (`Exp 4/6C`); `Guided` beats `Always-Unp` `1.152×` (`[1.145, 1.159]`) | **1.862×** PyTorch eager (`[1.852, 1.872]`), **0.978×** grouped `Triton` (`[0.968, 0.987]`), **0.900×** `CUTLASS GemmGrouped` (`[0.893, 0.907]`) on A100/H100 | `FP16` `Exp 6C`: `Unpacked 64x64` wins `24/24` A100 / `16/24` H100; T4 `FP32` `0.849×` per-expert `cuBLAS` ($B_ {\mathrm{tok}} \ge 64$) |
| **`[Physical GPU]` $M_ {\mathrm{crit}}$ Transfer** | 4 unseen LLMs (`180` `FP32` + `120` `FP16` pts) + `Exp 4` | **90.0%** (`162/180`, `1.67%` `FP32` regret vs. `20.3%–29.8%` static); `0.01%–1.86%` 3-tile `Exp 4` regret | **1.042×** A100 `FP32` vs. batched `cuBLAS` (`0.73–0.86×` other splits) | A100 2nd wave (`57.9%` max reg.); $\gamma \ge 1.10$ without clamp hits $M_ e=8$ `FP16` cliff (`383.8%`) |
| **`[Physical GPU]` `Exp 3` Cold W4A16** | $D=8192, M=1$ (`M=16` Triton/int4pack/Marlin) | **+6.0%–11.6%** vs. `Marlin-T` ($D \ge 4\text{K}$; `-12.23%` L1 sec.; `25.6%–29.9%` stream peak) | **2.10–2.15×** `Triton` A100/H100 (`0.80×` T4 `8K`); `0.41×` `Marlin` A100 (`Xid 13` H100); `0.47×` `int4pack` | SIMT L1-sector co-locality only (not GPU DRAM row co-residence); trails `int4pack` (`1275.3 GB/s`) |
| **`[DRAMsim3 HBM2]` & `[NPU Proj.]`** | Custom 64b `16 B` HBM2; $B \in \lbrace 12..48 \rbrace$ | **-39%–44%** misses vs. `Nat-1KB` (`-45%–52%` vs. Wave-BDL); $\mathcal{L}_ {\mathrm{mod}}$ **0%** (`5/6`) / **8.79%** (`24,128`) | `+3.8–4.8 pp` `FIFO` useful BW (`FR-FCFS` useful within `-0.3` to `+1.0 pp`); `90.54%` 8-ch `rochr` KV | Converges under stock `64 B` HBM2 `FR-FCFS` and $Q \ge 8$; NPU/HBM-PIM/HBM3e unmeasured |

## Repository Structure

- [`hyperblocking.pdf`](hyperblocking.pdf) — Original 1998 USC Computer Science Technical Report (`USC-CS-98-671`).
- [`hyperblocking_revisited.pdf`](hyperblocking_revisited.pdf) — Compiled **27-page** ACM TACO (`acmart` `acmsmall`) PDF (Sections 1–6 + Appendices A–D, with `\ifanonymous` toggle in `.tex` for double-blind `[anonymous,review]` builds).
- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`hyperblocking_revisited.bbl`](hyperblocking_revisited.bbl), & [`references.bib`](references.bib) — `acmart` (`acmsmall`) LaTeX source, compiled 70-entry `ACM-Reference-Format` `.bbl`, and BibTeX bibliography.
- [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Synchronized GitHub-Flavored Markdown edition matching all 6 sections, 14 tables, 4 embedded figures, Appendices A–D, and 70 references (`validate_gfm_math.py --github-api` verified).
- [`sim/hb_compiler.py`](sim/hb_compiler.py) & [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) — Declarative `WorkloadSpec` / `ZAPMTarget` Python synthesizer (`NON_AFFINE_INDEX` guard, Column-HNF + invariant hoisting, minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$, Hopper `TMA`, $\mathcal{L}_ {\mathrm{mod}}$, `1 KB` capsules, $M_ {\mathrm{crit}}$) and emitted CUDA header.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/results_summary.json`](sim/results_summary.json) — Wavefront counter, `EP64` collective replay, 3-tile / $\gamma$ sweep / cross-model $M_ {\mathrm{crit}}$, and $\mathcal{L}_ {\mathrm{mod}}$ simulator.
- [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), [`sim/dramsim3_runner.cc`](sim/dramsim3_runner.cc), `sim/hbm2_pim_{1ch,8ch}_*.ini`, & [`sim/dramsim3_results.json`](sim/dramsim3_results.json) — Cycle-accurate JEDEC HBM2 `DRAMsim3` replay (`64-bit 16 B-burst`, `64 B-burst` control, and $Q \in \lbrace 1..32 \rbrace$ sweep).
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/bench_production_baselines.py`](sim/bench_production_baselines.py), [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py), [`sim/colab_silicon_bench.ipynb`](sim/colab_silicon_bench.ipynb), & `sim/silicon_results_{t4,a100,h100}.json` — Multi-generation CUDA/Hopper benchmark suite (`Exp 1`–`Exp 8`), production baselines (`CUTLASS 3.x`, `Triton`, `FlashAttention-2`, `cuDNN`, `IST-DASLab/marlin`, `torch._weight_int4pack_mm`, `cuBLAS`), `Uniform[-1,1]` `FP64` error checks, and `ncu`/`cuobjdump` telemetry.
- [`sim/plot_figures.py`](sim/plot_figures.py) & `figures/` — Figure generator (`fig1`–`fig4` in `.eps`, `.pdf`, `.png`).
- [`sim/package_arxiv.py`](sim/package_arxiv.py) & [`arxiv_submission.tar.gz`](arxiv_submission.tar.gz) — Standalone arXiv source packager and 2-pass build check.

## Reproducibility

```bash
# 0. Run compiler self-tests, measure pass latency, & regenerate sim/generated_hb_kernels.cuh
python3 sim/hb_compiler.py --self-test

# 1. Verify all 13 C++17 host algebraic invariants locally (CPU)
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_host_test && /tmp/hb_host_test && rm -f /tmp/hb_host_test

# 2. Run analytical + EP64 replay + cross-model M_crit & sensitivity simulations
python3 sim/hyperblocking_sim.py

# 3. Run cycle-accurate JEDEC HBM2 DRAMsim3 validation (clones & builds DRAMSim3 in /tmp/DRAMSim3)
python3 sim/run_dramsim3_validation.py

# 4. Regenerate EPS, PDF, and PNG figures (requires Ghostscript `gs`)
python3 sim/plot_figures.py

# 5. Compile the 27-page LaTeX paper (3+ passes after bibtex for final cross-references)
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex
bibtex hyperblocking_revisited
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex

# 6. Run physical GPU silicon benchmarks & production baselines on Modal (with --sec6-probe-only / --sec6-only flags)
modal run sim/run_modal_gpu.py --gpu H100   # or T4 / A100; see Appendix D for --sec6-probe-only & --sec6-only
```

## Acknowledgments

This repository revisits and extends `USC-CS-98-671` (*Hyperblocking: A Data Reorganization Method to Eliminate Conflict Misses in Large Arrays*, 1998) by Sungdo Moon and Rafael H. Saavedra. Consistent with ACM's Policy on Authorship, **Antigravity** (Google DeepMind) assisted with algebraic derivations, CUDA/`DRAMsim3` benchmarks, compiler automation, plotting, verification scripts, and manuscript drafting. The author reviewed all generated code and analytical claims, executed all experiments, and takes full responsibility for all contents of this paper. Quantitative table and figure metrics are checked by the scripts in [`sim/`](sim/) (Python compiler self-tests `hb_compiler.py --self-test`, 13 C++17 `HOST_SELF_TEST` checks, `DRAMsim3` traces, IEEE `FP64` parity, plus `cuBLAS`, PyTorch, `CUTLASS`, `Triton`, `FA-2`, `IST-DASLab/marlin`, `cuobjdump`, and `ncu` checks); those scripts do not independently validate unmeasured NPU/`HBM-PIM`/HBM3e projections, physical GPU DRAM row co-residence, zero-network `EP64` bounds, unimplemented `LU`/`SOR` notes in Appendix A(3)–(4), or manual prose transcription across drafts.
