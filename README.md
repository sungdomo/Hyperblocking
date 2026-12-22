# Hyperblocking Revisited

Modernized continuation of the 1998 USC technical report (`USC-CSTR-98-671`, Sungdo Moon and Rafael H. Saavedra) synthesizing conflict-aware data layouts for partitioned accelerator memories—GPU shared memory, Hopper `TMA`, mixed-radix scratchpads, and HBM2 row buffers.

## Highlights

- **Declarative Synthesizer (HBSynth, [`sim/hb_compiler.py`](sim/hb_compiler.py)):** Lowers loop subscripts and target memory specs into [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) (~`13.1 ms` compile time; `60/60` lowered corpus plans with `42` active transforms and `18` explicit compile-time guards; `10` evaluated standalone affine/capsule CUDA kernels; `17` C++17 `HOST_SELF_TEST` invariants).
- **Index Compression & Bank Swizzling:** Guarded integer column-style HNF compacts strided-convolution workspaces `2.00×–3.88×` over direct inputs (`Exp 7a`/`7c`, with `Exp 7b` identity guard control; trails implicit-GEMM `cuDNN` on A100/H100); loop-invariant bit hoisting clusters all `672` SIMT $\mathbb{F}_ 2$ maps within `≤0.52%` on H100; Hopper `FP16` `TMA` reaches `513.5` TFLOPS (`0.90×–1.10×` equal-tile `CUTLASS 3.x` across `N`; `0.90×–1.062×` on tabulated rows; `0.67×` `cuBLAS`); 2D row-to-column bitfield coalescing fixes the `Exp 6B` `128`-register cliff (`136.2`/`260.7` TFLOPS on A100/H100, `1.005×`/`0.994×` matched template); and modular rotation ($\mathcal{L}_ {\mathrm{mod}}$) passes `300/300` admissible mixed-radix configs on our `432`-grid sweep.
- **Modern Compilers (Standalone H100):** Benchmarked `Triton 3.8.0` (`611.2`/`633.8` TFLOPS GEMM, `381.0` TFLOPS FA), `TileLang 0.1.16` (`516.4`/`494.1` equal-tile `128×128`, `638.2`/`611.4` `128×256`, `269.9` FA; emits `TMA`+`wgmma`), and `Hexcute`'s official GHCR artifact (`747.5`/`787.3` TFLOPS GEMM, `460.0` attention vs. `526.1` FA-3), alongside static IR/CUDA/SASS inspection (dynamic `ncu` on these modern containers returns error code `11` under Modal gVisor).
- **Coupled `1 KB` Row Capsules & KV-Cache Halves:** Co-locates `INT4` weights and scales to cut JEDEC `32 B`-burst HBM2 pseudo-channel `FIFO` row misses by `38.4%` (`+3.09 pp` useful bandwidth; `FR-FCFS` converges by $Q_ {\mathrm{dep}}\ge 4$ on `32 B` PC and $Q_ {\mathrm{dep}}\ge 8$ on hypothetical `16 B` bursts), while `8+8` KV-cache bank halves sustain `>90%` `FR-FCFS` across both `rorab`/`rochr` mappings (and mismatched `8`-ch `rochr` `FIFO` collapses all `1 KB` KV and row-aligned `INT4` layouts to `12%–26%`; `Wave-Striped BDL` drops to `8.62%`). On GPUs, `1 KB` capsules trim `W4A16` L1 load sectors by `-12.23%` via 2D scale-tile coalescing; the emitted scalar kernel trails Tensor-Core `int4pack` and official `Marlin`, whereas a standalone `mma.sync.m16n8k16` capsule follow-up lifts `D=8192, M=1` bandwidth `1.94×–2.05×` over in-session scalar (`946.7` GB/s H100, `+1.6%` to `+19.0%` vs. same-loop `tc_sep_cp`), trailing `int4pack` at `M=1` (`0.64×–0.90×`) and H100 `(4096, 16)` (`0.91×`) while beating `int4pack` at A100 `(4096, 16)` (`1.21×`) and `D=8192, M=16` (`1.32×`/`1.23×`).

*Full results, production-library baselines, negative results, and evidence boundaries appear in [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) (build `hyperblocking_revisited.pdf` locally via Quick Start below).*

## Repository Layout

- [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) — Manuscript source (`acmart` LaTeX + [`references.bib`](references.bib) + [`paper_macros.tex`](paper_macros.tex); compile `hyperblocking_revisited.pdf` locally via `pdflatex`).
- [`hyperblocking.pdf`](hyperblocking.pdf) — Original 1998 technical report (`USC-CSTR-98-671`).
- [`sim/hb_compiler.py`](sim/hb_compiler.py), [`sim/real_kernel_corpus.py`](sim/real_kernel_corpus.py), & [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) — HBSynth layout synthesizer, 60-spec corpus driver (`sim/corpus_60_manifest.json`), and emitted CUDA header.
- [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/bench_production_baselines.py`](sim/bench_production_baselines.py), & [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py) — T4 / A100 / H100 benchmarks (`Exp 1–Exp 7c`), baselines, and JSON logs.
- Standalone Modal follow-ups: [`sim/bench_optionA_fa_modal.py`](sim/bench_optionA_fa_modal.py) (`optionA_fa_coalescing.json`), [`sim/bench_modern_compilers_modal.py`](sim/bench_modern_compilers_modal.py) (`modern_compilers_h100.json`), [`sim/bench_optionD_ncu_modal.py`](sim/bench_optionD_ncu_modal.py) (`optionD_ncu_modern_h100.json`), [`sim/bench_hexcute_modal.py`](sim/bench_hexcute_modal.py) (`hexcute_h100.json`), and [`sim/bench_optionE_tc_capsule_modal.py`](sim/bench_optionE_tc_capsule_modal.py) (`optionE_tc_capsule.json`).
- [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) & [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py) — Analytical surfaces, mixed-radix `432`-grid solver, and JEDEC HBM2 `DRAMsim3` replay (`16`/`32`/`64 B`, `Q_dep` sweeps, `8`-ch `rorab`/`rochr` `FIFO` & `FR-FCFS`, including `sim/hbm2_pim_8ch_rochrababgco_fifo.ini`).
- [`sim/plot_figures.py`](sim/plot_figures.py), [`sim/draw_diagrams.py`](sim/draw_diagrams.py), & [`figures/`](figures/) — Figure/diagram generators and `.eps`/`.pdf`/`.png` plots.
- [`sim/generate_paper_macros.py`](sim/generate_paper_macros.py), [`sim/verify_artifact.py`](sim/verify_artifact.py), & [`sim/package_review_artifact.py`](sim/package_review_artifact.py) — Deterministic LaTeX macro generator (`1004` macros), CPU-only offline verification, and self-contained tarball packager.

## Quick Start

```bash
# Offline compiler, corpus, macro, and artifact checks (CPU only)
python3 sim/hb_compiler.py --self-test
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_test && /tmp/hb_test && rm -f /tmp/hb_test
python3 sim/verify_artifact.py
python3 sim/package_review_artifact.py --verify

# Analytical simulations, DRAMsim3 HBM2 replay, and figures/diagrams
python3 sim/hyperblocking_sim.py
python3 sim/run_dramsim3_validation.py
python3 sim/plot_figures.py
python3 sim/draw_diagrams.py

# Build PDF (3+ pdflatex passes after bibtex) or run GPU benchmarks on Modal
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex && bibtex hyperblocking_revisited && pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex && pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex
modal run sim/run_modal_gpu.py --gpu H100 --rev3-unified   # or T4 / A100
```

## Acknowledgments

Revisits and extends `USC-CSTR-98-671` (Sungdo Moon and Rafael H. Saavedra, 1998). Consistent with ACM's Policy on Authorship, **Antigravity** (Google DeepMind) assisted with algebraic derivations, CUDA/`DRAMsim3` benchmarks, compiler/plotting scripts, and drafting; the author reviewed all code and claims, executed all experiments, and takes full responsibility for this paper (see [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) Acknowledgments and Appendix D for full verification scope).
