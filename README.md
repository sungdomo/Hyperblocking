<div align="center">

# Hyperblocking Revisited

**Data Layout Synthesis for Partitioned Accelerator Memories**

[![alphaXiv](https://img.shields.io/badge/alphaXiv-Paper-b31b1b.svg)](https://www.alphaxiv.org/abs/2612.hyperblocking-data-layout-synthesis)
[![Targets](https://img.shields.io/badge/Targets-NVIDIA%20T4%20%7C%20A100%20%7C%20H100%20%7C%20HBM2-76b900.svg)](#evaluation--scope)
[![Verification](https://img.shields.io/badge/Verification-CPU%20Offline%20Checks-2ea44f.svg)](#quick-start)

[Overview](#overview) · [Core Techniques](#core-techniques) · [Repository Structure](#repository-structure) · [Quick Start](#quick-start) · [Citation](#citation) · [Acknowledgments](#acknowledgments)

</div>

---

![HBSynth Overview](figures/fig_arch_overview.png)
*End-to-end HBSynth pipeline: loop subscripts and target memory specs flow through three guarded layout passes to emit CUDA kernels, HBM2/scratchpad plans, and corpus diagnostics.*

## Overview

**Hyperblocking Revisited** modernizes, corrects archival errata in, and extends the 1998 USC technical report *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests* (`USC-CSTR-98-671`, Sungdo Moon and Rafael H. Saavedra) for modern partitioned accelerator memories. It introduces **HBSynth**, a declarative layout synthesizer that decouples logical tile order from physical partition mapping across banked GPU shared memory, Hopper `TMA`, mixed-radix scratchpads (modeled analytically), and row-buffered HBM2 DRAM.

## Core Techniques

- **Guarded Index Compaction (HNF):** Uses integer column-style Hermite Normal Form to compact strided workspaces (such as strided convolutions) by 2×–4×, automatically falling back when capacity slack is too high or subscripts are non-affine.
- **Conflict-Free Bank Mapping & Stage Rotation:** Synthesizes power-of-two GF(2) shared-memory swizzles (SIMT, Tensor Core, and Hopper `TMA`) and mixed-radix modular mappings with circular stage rotation; hoisting loop-invariant bit arithmetic avoids instruction and register overhead.
- **Row-Aligned DRAM Capsules & KV-Cache Partitioning:** Packs quantized weights and scales into 1 KB DRAM rows to improve in-order row locality and GPU L1 scale-tile coalescing, and partitions KV-cache streams across dedicated bank halves for cross-mapping robustness.

### Evaluation & Scope

The artifact evaluates a 60-spec kernel corpus (42 active transforms, 18 explicit compile-time guards), emitted CUDA kernels benchmarked on NVIDIA T4, A100, and H100 GPUs, HBM2 `DRAMsim3` replay, and comparisons against production libraries (`cuBLAS`, `cuDNN`, `CUTLASS`, `FlashAttention-3`, `Marlin`) and modern layout compilers (`Triton`, `TileLang`, `Hexcute`). It explicitly documents negative results showing where layout-only synthesis stops. For complete methodology, formal proofs, tables, and measured results, read the [paper on alphaXiv](https://www.alphaxiv.org/abs/2612.hyperblocking-data-layout-synthesis) or inspect [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex).

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex), [`references.bib`](references.bib), [`paper_macros.tex`](paper_macros.tex) | Manuscript LaTeX source (`acmart`), bibliography, and generated result macros |
| [`hyperblocking.pdf`](hyperblocking.pdf) | Original 1998 technical report (`USC-CSTR-98-671`) |
| [`sim/hb_compiler.py`](sim/hb_compiler.py), [`sim/real_kernel_corpus.py`](sim/real_kernel_corpus.py), [`sim/generated_hb_kernels.cuh`](sim/generated_hb_kernels.cuh) | HBSynth synthesizer, 60-spec corpus driver (`sim/corpus_60_manifest.json`), and emitted CUDA kernels |
| [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/bench_production_baselines.py`](sim/bench_production_baselines.py), [`sim/run_modal_gpu.py`](sim/run_modal_gpu.py) | NVIDIA T4 / A100 / H100 CUDA benchmarks and production baselines |
| `sim/bench_*_modal.py` | Standalone A100/H100 Modal benchmarks (FlashAttention coalescing, modern layout compilers, Tensor-Core quantized capsules) |
| [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py), [`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py) | Analytical models, mixed-radix scratchpad solver, and HBM2 `DRAMsim3` validation |
| [`sim/plot_figures.py`](sim/plot_figures.py), [`sim/draw_diagrams.py`](sim/draw_diagrams.py), [`figures/`](figures/) | Figure and diagram generators plus exported plots |
| [`sim/generate_paper_macros.py`](sim/generate_paper_macros.py), [`sim/verify_artifact.py`](sim/verify_artifact.py), [`sim/package_review_artifact.py`](sim/package_review_artifact.py) | Deterministic LaTeX macro generation, CPU-only artifact verification, and snapshot packaging |

## Quick Start

### Offline Artifact Verification (CPU Only)

```bash
python3 sim/hb_compiler.py --self-test
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_test && /tmp/hb_test && rm -f /tmp/hb_test
python3 sim/verify_artifact.py
python3 sim/package_review_artifact.py --verify
```

### Analytical Models, DRAMsim3 Replay & Figures

```bash
python3 sim/hyperblocking_sim.py
python3 sim/run_dramsim3_validation.py
python3 sim/plot_figures.py
python3 sim/draw_diagrams.py
```

### Build Manuscript PDF

```bash
pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex \
  && bibtex hyperblocking_revisited \
  && pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex \
  && pdflatex -interaction=nonstopmode -halt-on-error hyperblocking_revisited.tex
```

### GPU Silicon Benchmarks (Optional, Modal)

```bash
modal run sim/run_modal_gpu.py --gpu H100 --rev3-unified   # or T4 / A100
```

## Citation

```bibtex
@misc{Moon2026HyperblockingRevisited,
  author = {Sungdo Moon},
  title  = {Hyperblocking Revisited: Data Layout Synthesis for Partitioned Memories},
  year   = {2026},
  month  = dec,
  url    = {https://www.alphaxiv.org/abs/2612.hyperblocking-data-layout-synthesis},
  note   = {Preprint on alphaXiv. Code and artifact at https://github.com/sungdomo/Hyperblocking}
}

@techreport{MoonSaavedra1998,
  author      = {Sungdo Moon and Rafael H. Saavedra},
  title       = {Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests},
  institution = {Department of Computer Science, University of Southern California},
  number      = {USC-CSTR-98-671},
  year        = {1998},
  address     = {Los Angeles, CA},
  doi         = {10.25549/cstechreports-oUC16270842}
}
```

## Acknowledgments

Revisits and extends `USC-CSTR-98-671` (Sungdo Moon and Rafael H. Saavedra, 1998). Consistent with ACM's Policy on Authorship, **Antigravity** (Google DeepMind) assisted with derivations, benchmarks, automation, plotting, and drafting. The author reviewed all code and claims, ran all experiments, and takes full responsibility for this work (see [`hyperblocking_revisited.tex`](hyperblocking_revisited.tex) Acknowledgments and Appendix D for full verification scope).
