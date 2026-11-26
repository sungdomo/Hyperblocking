# Hyperblocking Revisited

Modernized continuation of the 1998 USC technical report (`USC-CS-98-671`, Sungdo Moon and Rafael H. Saavedra) synthesizing conflict-aware data layouts for partitioned accelerator memories—GPU shared memory, Hopper `TMA`, and HBM2 row buffers.

## Highlights

- **Declarative Synthesizer ([`sim/hb_compiler.py`](sim/hb_compiler.py)):** Lowers loop subscripts and target memory specs (`ZAPMTarget`) into [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) (~13.6 ms warm compile; 13/13 C++17 `HOST_SELF_TEST` invariants).
- **Index Compression & Bank Swizzling:** Integer Column-HNF shrinks 1D strided-convolution workspaces `1.88×–3.37×`; sparse $\mathbb{F}_ 2$ synthesis cuts static SIMT `LOP3` ops `30%` vs. dense $\mathbb{F}_ 2$ on `LDS.32` (at microbenchmark cycle parity), lowers Hopper `FP16` tiles to `TMA` descriptors (`0.96×–1.05×` equal-tile `CUTLASS 3.x`; `0.66×–0.72×` `cuBLAS`), and extends modular rotation ($\mathcal{L}_ {\mathrm{mod}}$) to modeled mixed-radix banks.
- **Coupled `1 KB` Row Capsules:** Co-locates `INT4` weights and scales to cut simulated `16 B`-burst HBM2 row misses `39%–44%` vs. `Nat-1KB` (converging under stock `64 B`-burst `FR-FCFS`) and lift cold-L2 GPU `W4A16` bandwidth `+6.0%–11.6%` over matched `Marlin-T` ($D \ge 4\text{K}$).

*Full results, production-library baselines, negative results, and evidence boundaries appear in [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) (build `hyperblocking_revisited.pdf` locally via Quick Start below) and [`hyperblocking_revisited.md`](hyperblocking_revisited.md).*

## Repository Layout

- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) / [`hyperblocking_revisited.md`](hyperblocking_revisited.md) — Manuscript source (`acmart` LaTeX + [`references.bib`](references.bib) and GFM Markdown; compile `hyperblocking_revisited.pdf` locally via `pdflatex`).
- [`hyperblocking.pdf`](hyperblocking.pdf) — Original 1998 technical report (`USC-CS-98-671`).
- [`sim/hb_compiler.py`](sim/hb_compiler.py) & [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) — Layout synthesizer and emitted CUDA header.
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/bench_production_baselines.py`](sim/bench_production_baselines.py), & [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py) — T4 / A100 / H100 benchmarks (`Exp 1`–`Exp 8`), baselines, and JSON logs.
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py) — Analytical/collective simulations and JEDEC HBM2 `DRAMsim3` replay.
- [`sim/plot_figures.py`](sim/plot_figures.py) & [`figures/`](figures/) — Figure generator and `.eps`/`.pdf`/`.png` plots.

## Quick Start

```bash
# Compiler self-tests & C++17 host algebraic checks
python3 sim/hb_compiler.py --self-test
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_test && /tmp/hb_test && rm -f /tmp/hb_test

# Analytical simulations, DRAMsim3 HBM2 replay, and figures
python3 sim/hyperblocking_sim.py
python3 sim/run_dramsim3_validation.py
python3 sim/plot_figures.py

# Build PDF (3+ pdflatex passes after bibtex) or run GPU benchmarks on Modal
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex && bibtex hyperblocking_revisited && pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex && pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex
modal run sim/run_modal_gpu.py --gpu H100   # or T4 / A100
```

## Acknowledgments

Revisits and extends `USC-CS-98-671` (Sungdo Moon and Rafael H. Saavedra, 1998). Consistent with ACM's Policy on Authorship, **Antigravity** (Google DeepMind) assisted with derivations, CUDA/`DRAMsim3` benchmarks, compiler/plotting scripts, and drafting; the author reviewed all code and claims, executed all experiments, and takes full responsibility for the work (see [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) Acknowledgments and Appendix D for full verification scope).
