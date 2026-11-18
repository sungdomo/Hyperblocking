# Hyperblocking Revisited: Data Layout Synthesis for Partitioned Memories

**Sungdo Moon** (`sungdo.moon@cyberperseus.com`)  
*PERSEUS, Co., Ltd.*  
*Modernizing and extending USC Technical Report USC–CS–98–671 (1998) • Archival snapshot under `sim/` • Repository: [github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking) (private during review)*  
November 2026

---

## Abstract

Associative caches largely hid CPU conflict misses, whereas accelerators expose partitioned memories (banked shared memory, scratchpads, and single-row DRAM banks) where even contiguous tiles serialize. Padding wastes capacity and breaks alignment, single-slice XOR swizzles miss split-bit conflicts, pure bitwise XOR fails on odd bank factors dividing the stride or across sliding waves, and unconditional Mixture-of-Experts (MoE) repacking penalizes small batches. We generalize classical hyperblocking into a declarative Python synthesizer (`sim/hb_compiler.py`) lowering access and target specifications to C++/CUDA. For affine subscripts, it compresses strided gathers via integer Hermite Normal Form (HNF), solves for the sparsest binary XOR swizzle clearing all write and read patterns (emitting modular rotation $\mathcal{L}_ {\mathrm{mod}}$ for modeled odd bank counts), co-locates weights and scales in 1 KB DRAM capsules, calibrates a cross-shape MoE repacking threshold from three anchors, and disables cross-stage rotation whenever stage windows exceed the bank count. Our silicon results are parity, capacity, and instruction-count results, not speedups over tuned libraries: on a $128{\times}128{\times}32$ `fp32` tile under `LDS.32` (`Exp 1D`, Theorem 4.1), joint swizzling clears all T4/A100/H100 `ncu` conflicts with 30% fewer static `LOP3` ops than median/dense $\mathbb{F}_ 2$ (56 vs. 80; 15% vs. 66 composed `CuTe`) at cycle parity (4.42 vs. 4.42–4.46) and no E2E SIMT GEMM speedup, while `CuTe<3,2,7>` (48 `LOP3`) suffices under `LDS.128`; Hopper `TMA` hardware descriptors reach 0.96×–1.05× of equal-tile `CUTLASS 3.x` ($N{\in}\lbrace 1024,4096,8192\rbrace$; 0.66×–0.72× `cuBLAS`); column HNF shrinks 1D strided-convolution workspaces 1.88× ($H{=}[4,6]$) and 3.37× ($H{=}[2,1]$, zero pack, 0.68×–0.95× `Im2Col`+`cuBLAS`); and the MoE cutoff holds unseen `FP32` regret to 1.67% (90.0% accuracy) while matching grouped `Triton` (0.98×) and trailing `CUTLASS GemmGrouped` (0.90×) on A100/H100 `FP16` (1.86× PyTorch eager; 0.85× per-expert `cuBLAS` on T4 `FP32`). In custom 64-bit `16 B`-burst HBM2 simulation, capsules cut row misses 39%–44% and raise `FIFO` useful bandwidth +3.8–4.8 pp over `100%`-dense `Nat-1KB` (converging under stock `64 B`-burst `FR-FCFS`), while modeled $\mathcal{L}_ {\mathrm{mod}}$ gives 0% waste when $B{\mid}\mathrm{ld}$ ($5/6$ configs) and 8.79% otherwise.

---

## 1. Introduction

Loop tiling stages sub-tensors into fast local memory so operands are reused before eviction, and it underlies dense linear algebra, stencil codes, and deep-learning kernels. On early direct-mapped CPU caches, power-of-two array strides mapped distinct elements of a tile onto the same cache set [35]. This motivated array padding [50], block data layouts [9, 48], and hyperblocking [44]. General-purpose processors later adopted 8- to 16-way set-associative caches [24], and high-performance BLAS libraries copy strided submatrices into contiguous panels (GotoBLAS [22], BLIS [67]). Together these largely removed severe conflict thrashing on host CPUs.

Accelerator memories differ in two ways. First, GPUs and NPUs expose software-managed memories (32-bank GPU shared memory `SMEM`, multi-bank NPU scratchpads) beside or instead of associative caches. These have no associativity: each address maps to one bank, so a contiguous tile can still serialize. For example, when a warp's scalar accesses stride by a multiple of 32 words, all 32 lanes hit one bank. Second, DRAM row buffers behave like one-entry direct-mapped caches whose state persists across accesses, so layout interacts with the scheduler (`FR-FCFS` or in-order); commercial GPUs hide their physical DRAM address mapping, so we study that row-buffer mechanism in simulation (Section 5.5). Section 3 models these partitioned tiers separately—stateless bank serialization on SRAM scratchpads and stateful row-buffer locality on DRAM banks: in both tiers, contention is analogous to a direct-mapped conflict without capacity misses, and copying a tile into a contiguous buffer no longer guarantees contention-free execution.

### Motivating Pathologies in AI Workloads and Limits of Point Fixes

Four access patterns in modern AI workloads show why isolated layout fixes fall short:

1. *Strided, overlapping reads and workspace bloat.* Strided convolutions and stencils step through a tensor at non-unit intervals with cross-window reuse. Materializing every window (`Im2Col`) multiplies workspace and off-chip traffic, whereas direct indexing pays inner-loop address arithmetic and unaligned gathers (Section 5.2). Partial stride inversion can also silently drop valid elements when multiple loop indices feed one dimension (Section 4.1).
2. *Conflicting write and read orders in scratchpads.* GEMM and attention kernels stage a tile row-wise into shared memory and read it column-wise or in sub-blocks. Padding avoids collisions at the cost of capacity, occupancy, and vector alignment. A single `CuTe Swizzle<B,M,S>` functor XORs one contiguous bit slice [58], leaving conflicts across non-adjacent bits unless composed manually (Section 5.1). General binary-linear layouts [68, 70] span power-of-two bank counts without keeping address arithmetic sparse, and bitwise XOR cannot eliminate odd-factor conflicts on non-power-of-two banks ($B = 2^\beta q$, $q \gt 1$ odd) when $q$ divides the stride or across sliding waves.
3. *Paired streams that thrash DRAM rows.* Quantized LLM decoding reads packed low-bit weights alongside per-group scales on every step. In row-mapped DRAM simulation, separating the two arrays alternates row activations, while padding each to a row boundary wastes capacity. The penalty peaks under in-order queues—typical of near-bank PIM sequencers [34, 47]—and narrows under out-of-order controllers (Section 5.3).
4. *Unpredictable MoE batch sizes.* Indirect token routing yields highly uneven expert batch sizes, defeating static layout selection. Unconditional repacking wastes copy time on tiny batches, while never repacking leaves large batches on narrow tiles or stalled by bank conflicts; the break-even batch shifts with tile shape, SM wave occupancy, and GPU architecture (Section 3.4).

### Revisiting Classical Hyperblocking

Moon and Saavedra [44] analyzed tile aspect ratio, working-set footprint, and conflict misses on direct-mapped CPU caches via hyperarray blocking, but relied on partial-column rational index inversion (which fails on dependent loop indices), whole-matrix copies with 25%–50% dummy-array waste, and unisolated multi-reference self-aliasing. Table 1 contrasts that 1998 CPU formulation with our declarative layout synthesizer (archival 1998 loop-bound errata appear in Appendix A).

**Table 1: Original 1998 Hyperblocking (Moon and Saavedra [44]) vs. This Work's Declarative Layout Synthesizer (`hb_compiler.py`).**

| **Dimension** | **Original Formulation [44] (1998)** | **Declarative Synthesizer (`hb_compiler.py`)** |
| :--- | :--- | :--- |
| Target memory | Direct-mapped L1 CPU cache (1-way associative) | Partitioned accelerator tiers (Section 3): stateless 32-bank `SMEM` / NPU `SBUF` & stateful DRAM row buffers |
| Cost model | Analytical conflict-and-capacity miss ratio | Diagnostic SRAM envelope ($\mathcal{J}^{\ast}$) + 3-anchor MoE repacking cutoff |
| Lattice compression | Rational subset inversion (breaks off-image & on dependent cols) | Exact integer column HNF with hoisted loop invariants & deduplicated write-back |
| Cross-array isolation | Whole-matrix copy + 25%–50% dummy padding | Zero-padding bank-offset rotation, bounded panels, or co-located DRAM capsules |
| Multi-ref / swizzling | Unhandled self-aliasing / stencil skew | Sparse joint binary XOR swizzles, Hopper `TMA` descriptors, modular rotation (App. A LU/SOR notes analytical only, unimplemented) |

### Contributions and Results Summary

Addressing pathologies (1)–(4) in order—where our silicon findings are parity, capacity, and instruction-count results rather than speedups over tuned libraries—this paper makes four contributions (full evidence tiers, baselines, and bounds in Tables 3 and 10):

- **Column-HNF compression (Section 4.1, Section 5.2).** Replaces 1998 rational subset inversion with full-matrix integer column HNF and deduplicated write-back for rank-deficient subscripts; on strided 1D convolutions, it cuts workspace 1.88× (`Exp 7a`, -31.6% H100 DRAM reads) and 3.37× (`Exp 7b`, 0 ms pack) while trailing `Im2Col`+`cuBLAS` (0.68×–0.95×) via indexing ALU.
- **Sparse joint swizzle synthesis and stage-rotation gating (Section 4.2–4.3, Section 5.1).** Gives a binary-linear criterion over $\mathbb{F}_ 2$ (Theorem 4.1) spanning the intra-tile space of `Triton Linear Layouts`, `Hexcute`, and composed `CuTe` while minimizing $\mathrm{nnz}(F)$: on `LDS.32` (`Exp 1D`), it clears T4/A100/H100 `ncu` conflicts with 30% fewer static `LOP3` ops than median/dense $\mathbb{F}_ 2$ (56 vs. 80; 15% vs. 66 composed `CuTe`) at cycle parity (4.42–4.45) and no E2E SIMT speedup, emits `CuTe<3,2,7>` (48 `LOP3`) on `LDS.128`, and lowers to Hopper `SWIZZLE_128B` (0.96×–1.05× equal-tile `CUTLASS 3.x`, 0.66×–0.72× `cuBLAS`). Structural gating ($R w_ {\mathrm{slice}} \gt B$) disables cross-stage rotation in E2E GPU kernels (forced rotation drops -2.7% to -19.1%) while lifting 8-bank sub-beats 1.12×–1.15×, and $\mathcal{L}_ {\mathrm{mod}}$ handles modeled odd banks (0% padding when $B{\mid}\mathrm{ld}$, $5/6$ configs; 8.79% total otherwise, Proposition 4.2).
- **Coupled DRAM capsules and cross-model MoE repacking (Section 3.3–3.4, Section 5.3–5.4).** Co-locates quantized weights and scales in 1 KB rows—cutting misses 39%–44% and lifting `FIFO` useful BW +3.8–4.8 pp vs. `100%`-dense `Nat-1KB` in custom 64-bit `16 B`-burst HBM2 simulation (converging under stock `64 B`-burst `FR-FCFS`), with +6.0%–+11.6% GPU `Exp 3` gains vs. `Marlin-T` via L1-sector co-locality (0.47× `int4pack`)—and transfers an SM-wave-debiased three-anchor MoE cutoff (Eq. (4)) at 1.67% `FP32` regret (90.0% acc.), strictly beating `Pack-Unsw` on $48/48$ A100/H100 fixed- $64{\times}64$ shapes and reaching 1.86× PyTorch eager, 0.98× grouped `Triton`, and 0.90× `CUTLASS GemmGrouped` on A100/H100 `FP16` ($B_ {\mathrm{tok}}{\ge}64$; 0.85× per-expert `cuBLAS` on T4 `FP32`).
- **Specification-driven synthesis and scope delimitation (Section 4.4, Section 5).** Lowers specs via `sim/hb_compiler.py` to `sim/generated_hb_kernels.cuh` (`Exp 7a` executes emitted code; remaining benchmarks instantiate hand-written templates). Only NVIDIA T4/A100/H100 GPUs are measured on silicon (delineating negatives including 1-WG FlashAttention at 0.84× `FA-2` / 0.49× `cuDNN` and large- $N$ SIMT XOR cost); HBM2 row buffers use `DRAMsim3`, and NPU/PIM models are analytical.

### Paper Organization

Section 2 surveys related work. Section 3 develops the stateless SRAM ($\mathcal{J}^{\ast}$) and stateful DRAM tiers plus the MoE cutoff model. Section 4 presents column-HNF, $\mathbb{F}_ 2$/ $\mathcal{L}_ {\mathrm{mod}}$ synthesis, rotation gating, and the compiler comparison. Section 5 integrates all four architectural case studies with our primary GPU silicon and secondary `DRAMsim3`/NPU evaluations, scope limits, and threats to validity. Section 6 concludes, and Appendices A–D give 1998 errata, extended GPU/HBM ablations, and the reproducibility map.

## 2. Related Work

### 2.1 Cache Conflict Elimination, Block Data Layouts, and Parallel-Memory Skewing

Early locality research showed that loop tiling alone cannot guarantee stable performance on low-associativity caches. Lam, Rothberg, and Wolf [35] demonstrated that tiled matrix multiplication on direct-mapped caches suffers problem-size-dependent self- and cross-interference misses, and showed that copying reused tiles into contiguous work buffers restores predictable miss rates, while Carr, McKinley, and Tseng [8] combined loop permutation, fusion, and distribution with strip-mine-and-interchange tiling to improve cache reuse. Because runtime copying adds memory traffic and loop overhead, Temam, Granston, and Jalby [57] formulated a compile-time cost test to decide when conflict-miss savings justify data copying—a static ancestor of our runtime MoE repacking threshold. Rather than copying data, Esseghir [16] and Coleman and McKinley [11] selected non-copying rectangular tile dimensions from cache capacity, line width, and column strides so a single tile avoids self-interference, though cross-array collisions can still arise across unfavorable base addresses.

Subsequent layout schemes targeted multi-array interference and streaming panel reuse. Rivera and Tseng [50] used inter-array base padding and intra-array leading-dimension padding to separate conflicting references without runtime copies, trading memory capacity and wide vector alignment. Moon and Saavedra [44] proposed classical *hyperblocking*, combining an analytical miss-ratio surface with hyperarray packing and dummy-block offsets, but copied entire matrices with 25%–50% dummy-block waste and rational index inversion that fails on dependent columns. Hierarchical Morton layouts [9] and tile-contiguous Block Data Layouts (BDL) [48] removed single-array self-conflicts statically, while BLAS libraries—PHiPAC [3], ATLAS [64], GotoBLAS [22], and BLIS [67]—standardized bounded on-the-fly panel packing. Rather than whole-matrix copying, our synthesizer emits bounded packing only where needed: HNF gather compression on strided convolutions and conditional repacking on ragged MoE experts.

Conflict-free banked access has an equally rich history in array processors. Skewing schemes [7, 23, 37] choose array layouts per access pattern so rows, columns, and diagonals hit distinct banks; prime-module systems [38] (like the 17-bank Burroughs BSP [31]) eliminate power-of-two stride conflicts via prime bank counts; and classical XOR-schemes [17] pick a binary linear ($\mathbb{F}_ 2$) address-to-bank map. Pseudo-random [49] and permutation-based page interleaving [69] apply similar hardware hashes to DRAM, while GPU address-mapping work [42] tunes physical channel and bank bits. Extending skewing and XOR-schemes, we solve jointly over $\mathbb{F}_ 2$ across patterns while minimizing $\mathrm{nnz}(F)$ as a SIMT ALU proxy and gating stage rotation, generalize skew offsets to $V$-aligned composite and prime banks ($B \in \lbrace 12,24,36,48,31\rbrace$) [62] via $\mathcal{L}_ {\mathrm{mod}}$, and pack coupled DRAM streams into shared rows under a known mapping.

### 2.2 Polyhedral Compilation, Scratchpad Promotion, and Analytical Accelerator Models

Polyhedral compilers represent loop nests and array accesses as integer lattices [5, 65]. Li and Pingali [41] applied Hermite Normal Form (HNF) access normalization to achieve unit-stride accesses on NUMA multiprocessors, while Lefebvre and Feautrier [39] and Darte, Schreiber, and Villard [15] developed modulo array contraction and lattice-based allocation to bound temporary buffer footprints. For GPUs and scratchpad accelerators, Baskaran et al. [2] automated global-to-shared data movement with heuristic bank-conflict padding, PPCG [60] automated polyhedral shared- and private-memory promotion for CUDA, Gareev, Grosser, and Kruse [20] embedded packed BLIS micro-kernels into tensor contractions, and Bondhugula [4] demonstrated structured packing (`linalg.pack`) and buffer promotion in MLIR [36]—schedules that deep-learning compilers such as TVM [10] instead select via learned cost models and autotuning.

Analytical cost models likewise span spatial accelerators and GPUs. Timeloop [46] and MAESTRO [32] model dataflow reuse, scratchpad banking, and bandwidth across spatial DNN accelerators; TileMind [66] decouples reuse axes and cache associativity to select affine tile sizes statically; Mullin [45] formalizes hierarchical blocking from machine capacity and occupancy ratios; and TileSight [43] models GPU pipelines from single cores to multi-GPU clusters. Rather than replacing full spatial-dataflow or cycle simulators, our synthesizer uses full-matrix integer column HNF solely to compress rank-deficient strided gathers (with hoisted invariants and deduplicated write-backs) and uses a compact calibrated cost functional to compare layout padding, bank serialization, and runtime repacking overhead.

### 2.3 GPU Shared-Memory Swizzling, Tensor-Core Schedules, and Conflict Analysis

Managing bank contention in GPU shared memory (`SMEM`) has evolved from padding to compiler-synthesized swizzling. Volkov and Demmel [61] established early GPU dense-linear-algebra rules pairing register blocking with padded shared-memory tiles to avoid 16-bank serialization on G80/GT200 GPUs, while Horga et al. [25] used symbolic execution to detect input-dependent bank conflicts without synthesizing replacement layouts. On Tensor Core GPUs, CUTLASS 3.x and `CuTe` [58] provide hierarchical layouts alongside contiguous-bit XOR functors (`Swizzle<B,M,S>`) and warp-specialized pipelines, ThunderKittens [56] encapsulates swizzled $16{\times}16$ tiles, FlashAttention-2 [14] and FlashAttention-3 [54] co-design shared-memory swizzling with warp partitioning and Hopper `TMA`+`wgmma` schedules, and Bose et al. [6] characterize when Hopper `TMA` outperforms `cp.async` or direct loads.

Several compilers automate shared-memory swizzling directly. Upstream MLIR [36] includes an `nvgpu-optimize-shared-memory` pass (`optimizeSharedMemoryReadsAndWrites`) that permutes shared-memory indices via XOR to reduce 128-byte-line bank conflicts; Triton [59] introduced tile-level `swizzled_shared` encodings and later generalized register, warp, and shared-memory mappings to composable $\mathbb{F}_ 2$ matrices in Triton Linear Layouts [70]; and Hexcute [68] cast GPU layout synthesis as constraint programming with type inference. Section 4.4 (Table 2) compares these systems directly: while composing multiple `CuTe` functors can express split-bit maps manually, a single `Swizzle<B,M,S>` functor shifts only one contiguous bit slice; on $2^\beta$ banks our solver spans the same intra-tile $\mathbb{F}_ 2$ space as Triton Linear Layouts and Hexcute while explicitly minimizing $\mathrm{nnz}(F)$, gating cross-stage rotation via $R w_ {\mathrm{slice}} \le B$, and emitting $\mathcal{L}_ {\mathrm{mod}}$ on modeled non-power-of-two scratchpads.

### 2.4 Off-Chip DRAM/PIM Row Locality, Block Quantization, and Mixture-of-Experts

At the off-chip tier, single-row-buffer DRAM banks penalize alternating row activations, particularly in near-bank Processing-in-Memory (`HBM-PIM`) designs. FIMDRAM [34] placed programmable SIMD units beside HBM2 banks, AttAcc [47] mapped Transformer attention across HBM-PIM banks and xPUs, PATTON [30] organized key and value cache blocks into hierarchical PIM granules with a commit zone for single-token writes, and RH+ [28] adjusted PIM inner-product strides to keep consecutive MACs within an open row. For quantized weights, packing a small block of low-bit values together with its scale inside one contiguous structure is standard in CPU/GPU inference formats such as GGML/`llama.cpp` [21] and OCP Microscaling (MX) [51], whereas GPU Tensor-Core kernels such as Marlin [18] and ExactMoE [52] store offline-permuted 4-bit weights separately from group scales, and PagedAttention [33] pages KV caches at block granularity. Rather than claiming weight–scale co-location itself, our capsule pass sizes and aligns multi-group weight-and-scale bundles to exact 1 KB DRAM row boundaries under a known row mapping (and optionally places interleaved key and value sub-pages on disjoint bank halves within a channel).

Finally, sparse Mixture-of-Experts models such as Mixtral [27] and DeepSeekMoE [13] route variable, input-dependent token counts to each expert. Production and research systems handle this raggedness via adaptive parallelism and fast all-to-all primitives in Tutel [26], block-sparse reformulation in MegaBlocks [19], grouped GEMM kernels in `CUTLASS` [58] and vLLM's grouped `Triton` `fused_moe` kernel [33, 59], expert-redundancy substitution under PCIe offload in BuddyMoE [63], tile-level communication overlap in Cui et al. [12], and wave-modeled polymorphic `CuTe` megakernels in RaMP [55]. Complementing those kernels and runtimes, our synthesizer flags indirect token-gather subscripts statically and emits an SM-wave-scaled three-anchor cutoff that chooses per expert at runtime between an unpacked narrow tile and repacking into a larger conflict-free tile.

## 3. Modeling Partitioned Memories and Dynamic Repacking

### 3.1 Classical 1998 $CCM^{\ast}$ Background

Consider an $N \times N$ matrix multiplication $C[i,j] \mathrel{+}= A[i,k]\cdot B[k,j]$ blocked onto a 1-way direct-mapped cache of $C$ words ($b$-word lines) with inner tile extents $(T_ j, T_ k)$, tile eccentricity $\varepsilon \equiv \max(T_ j,T_ k)/\min(T_ j,T_ k) \ge 1$, and inverse working-set fraction $\rho \equiv C/(T_ j T_ k) \ge 1$. Assuming intra-tile self-interference has already been eliminated (by array copying or non-self-interfering tile selection), Moon and Saavedra [44] expressed capacity plus cross-array replacement misses per iteration as $CCM = \frac{1}{b}(T_ j^{-1} + T_ k^{-1} + (T_ j+T_ k)/C)$ and normalized it against the square-tile minimum $CCM_ {\mathrm{ideal}} = 4/(b\sqrt{C})$ at $T_ j = T_ k = \sqrt{C}$:

$$
CCM^{\ast}(\varepsilon,\rho) \equiv \frac{CCM}{CCM_ {\mathrm{ideal}}} = \frac{(\varepsilon+1)(\rho+1)}{4\sqrt{\varepsilon\rho}} \ge 1. \qquad \text{(1)}
$$

Figure 1(a) plots Eq. (1) across $C{=}1024, b{=}4, N{\in}[128,512]$: at unfavorable strides $N$, non-copying selectors from Esseghir [16], Lam–Rothberg–Wolf [35], and Coleman–McKinley [11] shrink $(T_ j,T_ k)$ to avoid self-conflicts, collapsing the working set (large $\rho$) and driving $CCM^{\ast}$ up to 8.03, whereas 1998 hyperblocking holds $CCM^{\ast} = 1.250$ across all $N$ at the cost of whole-matrix copying and 25% dummy-array padding.

### 3.2 Stateless SRAM-Bank Contention and Diagnostic $\mathcal{J}^{\ast}$ Envelope

**Definition 3.1 (Stateless Banked Scratchpad Contention).** A stateless banked scratchpad $(B, w, S_ {\mathrm{cap}})$ of byte capacity $S_ {\mathrm{cap}}$ is partitioned into $B$ physical SRAM banks of word width $w$ bytes with intra-cycle crossbar arbitration and no tag store. For a concurrent access beat issuing $d$ distinct bank-word requests where $D_ b$ requests target bank $b$, hardware executes $W = \max_ {0 \le b \lt B} D_ b$ serialized wavefronts against the conflict-free lower bound $W^{\ast} = \lceil d / B \rceil$, giving serialization factor $\kappa \equiv W / W^{\ast} \ge 1$.

When layout padding reserves a fraction $\omega \in [0, 1)$ of scratchpad capacity, the effective inverse working-set fraction becomes $\rho_ {\mathrm{eff}} = \rho/(1-\omega)$. For a contraction tile $(T_ m, T_ n, T_ k)$ with $S$ circular stages, normalized backing-memory traffic $\Phi(\varepsilon,\rho_ {\mathrm{eff}}) \ge 1$ equals $\Phi_ {\mathrm{area}} = \frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}}$ under single-stage area bounds ($T_ m T_ n w \le S_ {\mathrm{cap}}(1-\omega)/\rho{}$) and $\Phi_ {\mathrm{perim}} = \frac{(\varepsilon+1)^2}{4\varepsilon}\rho_ {\mathrm{eff}}$ under multi-stage perimeter bounds ($S T_ k(T_ m{+}T_ n)w \le S_ {\mathrm{cap}}(1-\omega)/\rho{}$). Normalizing $\alpha_ {\mathrm{mem}} \equiv 1$ and writing $\eta_ {\mathrm{copy}} \ge 0$ for amortized packing traffic yields the diagnostic cost surface:

$$
\mathcal{J}^{\ast}(\varepsilon,\rho_ {\mathrm{eff}},\kappa,\eta_ {\mathrm{copy}})
= \frac{\Phi(\varepsilon,\rho_ {\mathrm{eff}}) + \alpha_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}}{1 + \alpha_ {\mathrm{sram}}} \ge 1. \qquad \text{(2)}
$$

![Figure 1](figures/fig1_unified_contour.png)

**Figure 1:** Analytical diagnostic surfaces (not silicon measurements): **(a)** 1998 $CCM^{\ast}(\varepsilon,\rho)$ contours vs. tile eccentricity $\varepsilon$ ($C{=}1024, b{=}4, N{\in}[128,512]$). **(b)** Diagnostic stateless-SRAM cost envelope $\mathcal{J}^{\ast}(\varepsilon,\kappa)$ ($\rho{=}1$, reference $\alpha_ {\mathrm{sram}}{=}1$): on $128\times 128\times 32$, unpadded power-of-two (`PoT`) sits at $\kappa{=}8$ ($\mathcal{J}^{\ast}{=}4.50$; 3.54–3.56 under H100 $\alpha_ {\mathrm{sram}}$), `Aligned Pad` at $\kappa{=}4, \omega{=}3.0$% ($\mathcal{J}^{\ast}{=}2.51$), `1998 Dummy HT` at $\kappa{=}1, \omega{=}25, \eta_ {\mathrm{copy}}{=}0.03$% ($\mathcal{J}^{\ast}{=}1.09$; 1.08 at $\eta_ {\mathrm{copy}}{=}0$), `Goto/BLIS Panel` at $\varepsilon{=}1.5, \eta_ {\mathrm{copy}}{=}0.04$ ($\mathcal{J}^{\ast}{=}1.03$), and `Generalized HT` at the normalization floor $\mathcal{J}^{\ast}{=}1.00$ by definition.

### Probe Calibration, Held-Out Ranking Check, and Role of $\mathcal{J}^{\ast}$

In the isolated single-warp shared-memory staging probe (`Exp 1A`, no global memory traffic), an 8-way store conflict ($\kappa{=}8$) slows execution by $r_ 8 = 3.59\times$ on T4, 3.42× on A100, and 3.56× on H100 relative to conflict-free staging (raw cycles in Appendix B). Solving $\mathcal{J}^{\ast}(1,1,8,0) = (1+8\alpha_ {\mathrm{sram}})/(1+\alpha_ {\mathrm{sram}}) = r_ 8$ yields $\alpha_ {\mathrm{sram}} = (r_ 8-1)/(8-r_ 8) \in \lbrace 0.59, 0.53, 0.58\rbrace$—measuring the conflict-sensitive cycle fraction $\theta_ {\mathrm{bank}} = (r_ 8-1)/7 \in \lbrace 0.37, 0.35, 0.37\rbrace$ of this probe rather than a global DRAM-to-SRAM weight. By construction, $\mathcal{J}^{\ast}{=}r_ 8$ on `Unpadded` (`ld=128`); across the remaining held-out vectorized layouts of Table 4, Eq. (2) ranks all schemes in exact measured cycle order across all three GPUs and predicts `Aligned Pad` ($\kappa{=}4, \omega{=}3.03$%) within 16%–17% (2.11× vs. 1.80× measured on H100; A100 and T4 in Appendix B). Because Eq. (2) omits `LOP3` cost, `Min-nnz GF(2)` (56 `LOP3`), `Dense GF(2)` (80 `LOP3`), and rotated full-warp layouts all tie at $\mathcal{J}^{\ast}{=}1.00$. We therefore treat $\mathcal{J}^{\ast}$ strictly as a diagnostic visualization (Figure 1(b)), while `hb_compiler.py` drives selection directly via $\min\mathrm{nnz}(F)$ (Section 4.2) and $R w_ {\mathrm{slice}} \le B$ (Section 4.3).

### 3.3 Stateful DRAM Row-Buffer Tier

Unlike stateless SRAM banks, each DRAM bank maintains a single open row buffer of size $R_ {\mathrm{row}}$ bytes (1024 B on JEDEC HBM2) acting as a one-entry direct-mapped cache whose state persists across commands. Contention therefore depends on temporal command order and memory-controller scheduling—out-of-order first-ready first-come-first-served (`FR-FCFS`) versus in-order `FIFO`—rather than intra-cycle $\kappa$. When coupled streams (such as quantized weights and group scales) reside in separate row-aligned regions, alternating reads either reopen rows (raising row-buffer miss rate $m_ {\mathrm{row}}$) or waste row-alignment slack $\omega_ {\mathrm{row}} \in [0,1)$. Under a known linear row mapping (`ZAPMTarget` with container width $R_ {\mathrm{row}}$), our capsule pass (Section 5.3) packs coupled streams into shared $R_ {\mathrm{row}}$-byte capsules to minimize $\omega_ {\mathrm{row}}$ and cross-row activations, evaluated via cycle-accurate `DRAMsim3` bandwidth and $m_ {\mathrm{row}}$ (Section 5.3).

### 3.4 Ragged MoE Repacking Cutoff, Regret Baselines, and Cross-Shape De-Biasing

For ragged MoE expert dispatch over $M_ e$ routed tokens, `hb_compiler.py` chooses per expert between direct-gather execution on a narrow unpacked $16{\times}64$ tile ($T_ {\mathrm{unp}}(M_ e){}$) and gathering tokens into a contiguous buffer followed by a conflict-free swizzled $64{\times}64$ kernel ($T_ {\mathrm{hb}}(M_ e){}$). Approximating the latency difference as piecewise affine, $\Delta T(M_ e) \equiv T_ {\mathrm{hb}}(M_ e) - T_ {\mathrm{unp}}(M_ e) \approx c_ 0 - s\enspace M_ e$ with fixed setup/wave-padding cost $c_ 0 \gt 0$ and per-token slope $s$, packing wins ($\Delta T(M_ e) \lt 0{}$) for $s \gt 0$ when

$$
M_ e \ge M_ {\mathrm{crit}} \equiv \left\lfloor \frac{c_ 0}{s} \right\rfloor + 1 \qquad (M_ {\mathrm{crit}} = +\infty \text{ if } s \le 0). \qquad \text{(3)}
$$

Here $(c_ 0, s)$ are fitted directly by ordinary least squares on three microbenchmark anchors on each target GPU (independent of $\alpha_ {\mathrm{sram}}$ and $\mathcal{J}^{\ast}$). Measurement standard deviation grows with $M_ e$ (e.g., $\pm 0.001\text{ ms}$ at $M_ e{=}8$ to $\pm 0.073\text{ ms}$ at $M_ e{=}512$ on T4), so fitting $\Delta T(M_ e)$ directly avoids dividing small- $M_ e$ noise by $M_ e$ while giving larger anchors higher leverage; our cross-shape protocol therefore uses moderate interior anchors $M_ e \in \lbrace 16, 64, 256\rbrace$ rather than extreme endpoints. Note that reduction depth $K$ cancels in $c_ 0/s$ to first order: on small batches ($M_ e \ll 64$), both the wasted row-padding work in $c_ 0$ ($(64{-}M_ e)$ inactive rows stepping across $K/T_ k$ reduction tiles) and the per-token gather-plus-conflict savings $s$ scale proportionally with $K$. Conversely, SM-wave quantization introduces step discontinuities that violate global linearity (causing A100's secondary dip at $M_ e \in \lbrace 64, 128\rbrace$).

### Training-Underfill De-Biasing Across Shapes

Consider an MoE layer with $E$ experts, output width $N$ (64-column blocks), and GPU SM count $N_ {\mathrm{SM}}$, launching $G(E,N) = E\lceil N/64 \rceil$ column blocks per row wave with single-wave under-fill factor $u(E,N) = \max(1,\enspace N_ {\mathrm{SM}} / G(E,N))$. We calibrate $\hat{M}_ {\mathrm{crit}}^{\mathrm{train}}$ once per GPU and precision on a small synthetic shape (`Train_E8_K1024_N512`, $G_ {\mathrm{train}}{=}64$, where $u_ {\mathrm{train}} = 1.00$ on T4, 1.69 on A100, and 2.06 on H100) and scale to target shape $(E', N')$ via

$$
\hat{M}_ {\mathrm{crit}}(E', N') = \max\left(8,\enspace \mathrm{round}\left(\hat{M}_ {\mathrm{crit}}^{\mathrm{train}} \cdot \frac{u(E', N')}{u(E_ {\mathrm{train}}, N_ {\mathrm{train}})}\right)\right). \qquad \text{(4)}
$$

Across all four evaluated LLM shapes (`Qwen`, `DeepSeek`, `Mixtral`, `WideFFN`), $G(E',N') \in [128, 192]$, so $u(E',N') = 1.00$ on T4/A100 and 1.00–1.03 on H100: Eq. (4) therefore acts on full-wave LLM layers as a *per-GPU training-underfill de-biasing constant* ($\approx \hat{M}_ {\mathrm{crit}}^{\mathrm{train}} / u_ {\mathrm{train}}$) rather than exercising shape-varying $u' \gt 1$. Applying linear $u'/u_ {\mathrm{train}}$ scaling backward to deeply under-filled 16-tile shapes (`Exp 4`, $E{=}8, N{=}128$, $u' \in \lbrace 2.50, 6.75, 8.25\rbrace$) over-predicts empirical crossovers ($\lbrace 118, 808, 456\rbrace$ vs. $\lbrace 56, 384, 320\rbrace$), showing that under-fill shift is sublinear when $u' \gg 1$. Empirical validation of Eqs. (3)–(4) across T4, A100, and H100 shapes, `EP64` replays, and end-to-end MoE dispatch appears in Section 5.4 (sensitivity sweeps in Appendix B).

## 4. Index Compression, Bank Synthesis, and Declarative Code Generator

### 4.1 Column-HNF Compression for Non-Unimodular References

Consider an affine tensor subscript $\vec{f}(\vec{p}) = H\vec{p} + \vec{c}$ indexed by an integer loop-iteration vector $\vec{p} \in \mathbb{Z}^d$ across $d$ nested loops into an $m$-dimensional array, with integer stride matrix $H \in \mathbb{Z}^{m \times d}$ of rank $r \le \min(m,d)$ and constant offset $\vec{c} \in \mathbb{Z}^m$. When $H$ has non-unit strides or dependent columns ($r \lt d$), naive column-subset inversion [44] fails outside the subset column span and silently drops valid elements reachable via dependent indices (proof and 1998 errata appear in Appendix A). Instead, `hb_compiler.py` applies *full-matrix integer column Hermite Normal Form* (HNF) [15, 29, 39, 41, 53] using a unimodular integer change-of-basis matrix $U \in \mathbb{Z}^{d \times d}$ ($\mid \det U\mid {=}1$, guaranteed to exist and computable in polynomial time):

$$
H U = [\Lambda \enspace \enspace \mathbf{0}_ {m \times (d-r)}], \qquad \mid \det U\mid =1,\quad \Lambda \in \mathbb{Z}^{m \times r},\quad Q \equiv (U^{-1})_ {0..r-1,:} \in \mathbb{Z}^{r \times d}. \qquad \text{(5)}
$$

Defining integer compressed coordinates $\vec{q} = Q\vec{p} \in \mathbb{Z}^r$ yields $H\vec{p} = (HU)(U^{-1}\vec{p}) = \Lambda\vec{q}$, isolating all stride dilation into prologue/epilogue gather–scatter ($\vec{q} \mapsto \Lambda\vec{q}$) in exact bijection with every accessed lattice point. When $r \lt d$, multiple loop iterations map to the same compressed coordinate $\vec{q}$, enabling a hoisted prologue to load each active element $A[\Lambda\vec{q}+\vec{c}]$ once into a compact tile $H_ {\mathrm{blk}}[\vec{q}]$ and a deduplicated single-owner epilogue write-back to flush each modified $\vec{q}$ once. Write-back and read-modify-write accumulation are legal whenever either (i) all loop iterations sharing $\vec{q}$ store identical output values, or (ii) updates to $H_ {\mathrm{blk}}[\vec{q}]$ form an associative reduction (preloaded with $A[\Lambda\vec{q}+\vec{c}]$ in the prologue for read-modify-write) whose loop-level dependences permit reordering.

To avoid hash tables on the fast path, the emitted C++/CUDA allocator allocates the Cartesian $\vec{q}$-box $\prod_ {j=0}^{r-1}(q_ {j,\max}-q_ {j,\min}+1)$ enclosing all active compressed coordinates $\vec{q} = Q\vec{p}$. For $r{=}1$, box overhead is at most the sparse boundary gap: on strided dilated 1D convolution $X[b, 4h_ o + 6t, c]$ (`Exp 7a`, 64 steps $h_ o$, 4 filter taps $t$, so $H{=}[4,6]$), Eq. (5) yields $\Lambda{=}[2]$, $Q{=}[2,3]$, and $U{=}[[-1, 3;\enspace 1, -2]]$, packing 256 pairs onto 134 active rows inside a 136-row contiguous box $q \in [0..135]$ (0 dropped points, $256/136 = 1.88\times$ smaller workspace than replicated `Im2Col`). On standard unit-dilation strided convolution $X[b, 2h_ o + t, c]$ (`Exp 7b`, $R{=}7$ taps, $H{=}[2,1]$), HNF returns $\Lambda{=}[1]$, $Q{=}[2,1]$, and $U{=}[[0, 1;\enspace 1, -2]]$, where $\vec{q}$ equals the physical row coordinate and fills all $133/133$ slots of the box (0 ms prologue copy, 3.37× smaller workspace than `Im2Col`; both measured in Section 5.2). For $r \ge 2$, skewed parallelogram images can leave empty box corners (e.g. 332 active points inside the minimal $36{\times}15 = 540$ box over $GL_ 2(\mathbb{Z})$ in Appendix A), where secondary unimodular skewing or flat key packing would be required if slack exceeds tolerance.

### 4.2 Intra-Tile Binary Field and Mixed-Radix Bank Synthesis

Let a scratchpad have $B = 2^\beta$ banks ($\beta{=}5$ on 32-bank GPU `SMEM`) and aligned vector access width $V = 2^v$ words spanning low address bits $[0..v-1]$, and let $\mathbb{F}_ 2 = \lbrace 0,1\rbrace$ denote the binary field under bitwise XOR ($\oplus$). Given word address $a$ with bank-selector bits at positions $[v..\beta-1]$ and $n_ s$ higher source address bits $s(a)$ at positions $\ge \beta$, any $(\beta-v) \times n_ s$ binary matrix $F$ over $\mathbb{F}_ 2$ defines a zero-padding ($\omega{=}0$) self-inverse permutation:

$$
\mathcal{L}_ F(a) = a \oplus ((F \cdot s(a)) \ll v), \qquad \mathcal{L}_ F(\mathcal{L}_ F(a)) = a. \qquad \text{(6)}
$$

Preserving bits $[0..v-1]$ is required for $2^v$-word alignment, and any invertible transform $G \in GL_ {\beta-v}(\mathbb{F}_ 2)$ on bank bits $[v..\beta-1]$ only relabels bank indices without changing any conflict multiplicity; hence fixing the $[v..\beta-1]$ diagonal block to $I_ {\beta-v}$ loses no conflict-free binary-linear solutions while guaranteeing involution ($\mathcal{L}_ F^2 = \mathrm{id}$). The nonzero count $\mathrm{nnz}(F)$ measures XOR-tree density per address, directly governing static address-arithmetic instructions (`LOP3` on NVIDIA GPUs).

**Theorem 4.1 (Joint Conflict-Free Synthesis over $\mathbb{F}_ 2$).** Let access pattern $X$ on execution phase $\phi$ map warp lane bits into an affine coset $a_ 0^{(\phi)} \oplus U_ X$ of a vector subspace $U_ X$ ($d = 2^{\dim U_ X}$ distinct word addresses), with vector-aligned subspace $U_ X^{(0)} = \lbrace u \in U_ X : u_ {[0..v-1]} = 0\rbrace$ of dimension $r_ 0$, sub-vector bit rank $v_ X \equiv \dim U_ X - r_ 0 \in [0, v]$, and bank/high bit projections $(L_ X, H_ X)$ on $U_ X^{(0)}$. Assume $v_ X = v$ (otherwise $v$ must relax to $v_ X$, breaking $2^v$-word vector alignment). Then $X$ is conflict-free ($\kappa_ X = W/W^{\ast} = 1$ against $W^{\ast} = \lceil d/B \rceil$) under $\mathcal{L}_ F$ iff $M_ F \equiv L_ X \oplus F H_ X$ on $U_ X^{(0)}$ satisfies:

1. **(Injective, $r_ 0 \le \beta - v$):** $M_ F u \neq 0$ for all nonzero $u \in U_ X^{(0)}$ ($\mathrm{rank}(M_ F) = r_ 0{}$);
2. **(Surjective, $r_ 0 \gt \beta - v$):** $\mathrm{rank}(M_ F) = \beta - v$.

Across multiple patterns $\lbrace X_ 1,\dots,X_ P\rbrace$, searching binary $F$ over active split source bits ($n_ s \le 5$) minimizes $\mathrm{nnz}(F)$ in $O(P \cdot 2^{(\beta-v)n_ s})$ time and returns `FALLBACK("NO_FEASIBLE_GF2_INVOLUTION")` when no feasible $F$ exists.

*Proof.* Because $\mathcal{L}_ F$ fixes bits $[0..v-1]$ and acts linearly over $\mathbb{F}_ 2$, any fixed phase base $a_ 0^{(\phi)}$ cancels in pairwise differences $a \oplus a' \in U_ X$, partitioning the $2^{r_ 0+v_ X}$ addresses into $2^{v_ X}$ disjoint cosets modulo $2^v$. Within each coset, $a$ and $a'$ collide modulo $B=2^\beta$ iff $u = a \oplus a' \in U_ X^{(0)}$ satisfies $M_ F u = 0$, giving uniform bank multiplicity $W = 2^{r_ 0 - \mathrm{rank}(M_ F)}$ against $W^{\ast} = 2^{\max(0,\enspace r_ 0 + v_ X - \beta)}$. When $v_ X = v$, $\kappa_ X = 1 \iff \mathrm{rank}(M_ F) = \min(r_ 0, \beta-v)$, proving (1)–(2); when $v_ X \lt v$ and $r_ 0 \gt \beta - v$, only relaxing $v \gets v_ X$ can reach $W^{\ast}$. Exhaustive pure-Python search over $2^{3\times 4} = 4{,}096$ split-bit masks takes 6.96 ms ($1.70\enspace \mu\text{s}$/mask; 0.79 ms on canonical 3-bit `FP16` `TMA`). $\square$

**Proposition 4.2 (Mixed-Radix Modular Rotation $\mathcal{L}_ {\mathrm{mod}}$).** On a non-power-of-two bank count $B = 2^\beta q$ ($q \gt 1$ odd, e.g., $B \in \lbrace 12,24,36,48,31\rbrace$), pure $\mathbb{F}_ 2$ bit-XORs do not preserve addition modulo $q$: an XOR permutation can only avoid intra-wave collisions across sliding $R_ {\mathrm{grp}}{=}B/V$-row windows when $\gcd(\mathrm{ld}, q) = 1$ (e.g. $B{=}24, \mathrm{ld}{=}128$), while retaining $\kappa_ {\mathrm{in}} = 2.00$ across sliding waves when $q \mid \mathrm{ld}$ ($B\in\lbrace 12,24\rbrace , \mathrm{ld}{=}96$, even though wave 0 passes) or on wave 0 itself when $q \mid \mathrm{ld}$ on $B\in\lbrace 36,48,31\rbrace$, and leaving 3.00× cross-stage contention. Instead, `hb_compiler.py` emits modular rotation across row $r$, column $c$, stage $s$, and leading stride $\mathrm{ld}$:

1. **Zero-waste barrel mode ($B \mid \mathrm{ld}$):** $\mathcal{L}_ {\mathrm{mod}}(r,c;s) = s(\mathrm{rows}\cdot\mathrm{ld}) + r\enspace \mathrm{ld} + ((c + r\delta_ {\mathrm{row}} + s\delta_ {\mathrm{stage}})\bmod \mathrm{ld})$ is a zero-waste bijection ($\omega = 0$%) achieving $\kappa_ {\mathrm{in}} = \kappa_ {\mathrm{cr}} = 1$.
2. **Linear stride skew ($B \nmid \mathrm{ld}$):** $\mathcal{L}_ {\mathrm{mod}}(r,c;s) = s(\mathrm{rows}(\mathrm{ld}+\delta_ {\mathrm{row}})+\delta_ {\mathrm{stage}}) + r(\mathrm{ld}+\delta_ {\mathrm{row}}) + c$ selects minimal $V$-aligned offsets with $\gcd(\mathrm{ld}+\delta_ {\mathrm{row}}, B) = \gcd(B,V)$ and disjoint stage windows, achieving $\kappa_ {\mathrm{in}} = \kappa_ {\mathrm{cr}} = 1$ at row-skew waste $\delta_ {\mathrm{row}}/(\mathrm{ld}+\delta_ {\mathrm{row}})$ plus inter-stage offset slack (8.57% row, 8.79% total on $B{=}24,\mathrm{ld}{=}128$).

*Proof.* When $B \mid \mathrm{ld}$ and $V \mid \delta_ {\mathrm{row}}$, reducing $\mathcal{L}_ {\mathrm{mod}}$ modulo $\mathrm{ld}$ yields a bijection within every row, and reducing modulo $B$ adds the coprime skew $r\delta_ {\mathrm{row}} \pmod B$ (and disjoint stage shift $s\delta_ {\mathrm{stage}} \pmod B$), clearing both intra-tile sliding waves and 3-stage windows at $\omega=0$%. When $B \nmid \mathrm{ld}$, in-row wrap-around modulo $\mathrm{ld}$ would alter residues modulo $B$; linear stride $\mathrm{ld}+\delta_ {\mathrm{row}}$ keeps $\gcd(\mathrm{ld}+\delta_ {\mathrm{row}}, B) = \gcd(B,V)$, matching coprime row padding's capacity cost while adding $\kappa_ {\mathrm{cr}}: 3.00 \to 1.00$. $\square$

### 4.3 Eliminating Dummy Arrays via Circular Bank-Phase Rotation

To eliminate the 25%–50% dummy padding of [44], only active tiles ($O(S_ {\mathrm{stage}})$ per stage) reside in circular scratchpads. When $R$ concurrently live buffers ($r \in \lbrace 0,\dots,R-1\rbrace$) each span $w_ {\mathrm{slice}}$ consecutive banks, a modular stage offset can separate them iff $R w_ {\mathrm{slice}} \le B$ (a structural pigeonhole feasibility test), assigning each buffer a $V$-aligned modular bank offset:

$$
\mathrm{base}(r) = (r\delta_ 0) \bmod B,\quad \min((\mathrm{base}(r){-}\mathrm{base}(r'))\bmod B,\enspace (\mathrm{base}(r'){-}\mathrm{base}(r))\bmod B) \ge w_ {\mathrm{slice}}, \qquad \text{(7)}
$$

for all $0 \le r \lt r' \lt R$, with $V \mid \delta_ 0$. When $B \mid S_ {\mathrm{stage}}$ (e.g. $32 \mid 4096$ words), circular wrap `(raw_idx + r * delta_0) mod S_stage` incurs 0% inter-stage capacity gap. The structural solver finds minimal $\delta_ 0 = 8$ ($\mathrm{base}=\lbrace 0,8,16\rbrace$) or maximal-spacing $\delta_ 0 = 44 \equiv 12 \pmod{32}$ ($\mathrm{base}=\lbrace 0,12,24\rbrace$ in `Exp 1C`). When $R w_ {\mathrm{slice}} \gt B$ (full-warp pipelines such as 3-stage $128{\times}128$ GEMM where each stage already touches all $B{=}32$ banks), rotation fails the structural test and is disabled because it adds inner-loop ALU without reducing conflicts (verified by 2.7%–19.1% slowdowns in Section 5.1).

### 4.4 Declarative Synthesizer Workflow and Comparison Against Layout Systems

In `sim/hb_compiler.py`, `compile_workload(spec: WorkloadSpec, target: ZAPMTarget)` provides a single specification interface lowering user-supplied affine subscripts and lane-bit access patterns into `sim/generated_hb_kernels.cuh` (0.005 ms single-HNF, 6.96 ms split-bit $\mathbb{F}_ 2$, 0.79 ms `FP16` `TMA`, 5.83 ms mixed-radix, 13.6 ms all-tier warm synthesis). In `sim/cuda_silicon_bench.cu`, `Exp 7a` invokes the emitted HNF packing kernel and inline swizzle helpers directly, while the remaining GPU benchmarks instantiate hand-written CUDA kernel templates from the synthesizer's emitted swizzles, `TMA` modes, capsule structs, and $M_ {\mathrm{crit}}$ thresholds (verified bit-for-bit against `generated_hb_kernels.cuh` in `HOST_SELF_TEST`). Table 2 compares `hb_compiler.py` against classical and modern layout systems (`LOP3` denotes NVIDIA's 3-input bitwise LUT instruction).

**Table 2: Exact Input, Output, Failure/Fallback Behavior, Expressibility Boundary, and Overhead vs. Prior Layout Systems.**

| **System** | **Exact Input** | **Exact Output** | **Failure / Fallback Mode** | **Expressibility vs. Ours** | **Compile / Runtime Cost** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Skewing / XOR-Schemes [17, 37, 38]** | Array stride family + bank count $B$ (prime or $2^\beta$) | Linear skew $(ai{+}bj)\bmod B$ or $\mathbb{F}_ 2$ bank hash | Manual per-pattern design; prime $B$ needs mod HW | Direct ancestor of $\mathbb{F}_ 2$ & $\mathcal{L}_ {\mathrm{mod}}$; no joint minimum $\mathrm{nnz}$, $V$-aligned composite $B$, HNF, or capsules | Analytical construction; extra ALU unless $\mathrm{nnz}$ minimized |
| **CuTe `<B,M,S>` [58]** | Manual $(B,M,S)$ or composed functors on pow-2 SMEM | XOR $a \oplus ((a{\gg}(M{+}S)\mathbin{\mathrm{AND}}\text{m}){\ll}M)$ | Silent conflicts unless user composes multiple functors | Single functor `<3,2,7>` suffices on `LDS.128`; `LDS.32` needs 2-functor `<3,2,3>o<3,2,7>` ($\mathrm{nnz}{=}6$); no odd- $B$/HNF | 0 ms solve; `<3,2,7>` emits 48 `LOP3`, `<3,2,3>o<3,2,7>` emits 66 `LOP3` |
| **`MLIR nvgpu` `opt-smem` [36]** | `nvgpu`/`memref` SMEM reads & writes | Contiguous-slice XOR index permutation (128 B lines) | No-op if memref strides/align miss pass rules | Automates standard pow-2 line swizzles; misses general split-bit pairs, odd- $B$, HNF, capsules | Fast MLIR pass; inline shift/XOR address ops |
| **`Triton Lin. L.` [70]** | `TritonGPU` MLIR layout encodings on pow-2 HW axes | $\mathbb{F}_ 2$ linear basis matrices across register/SMEM axes | Rejects non-pow-2 bank counts or non-affine subscripts | **Equivalent** on intra-tile pow-2 $\mathbb{F}_ 2$; lacks explicit $\min\mathrm{nnz}(F)$, HNF, $\mathcal{L}_ {\mathrm{mod}}$, capsules | Compile-time pass; spans pow-2 $\mathbb{F}_ 2$ space (SIMT `LOP3` unmeasured) |
| **`Hexcute` [68]** | Python `Hidet` tile-DSL + target spec | Constraint-solved TV + pow-2 SMEM XOR layout | Fails outside pow-2 affine DSL / CP bounds | **Equivalent** on intra-tile pow-2 $\mathbb{F}_ 2$; uses SMT/CP solver without explicit minimum $\mathrm{nnz}$, HNF, odd- $B$ | Constraint solve at compile time (`LOP3` unmeasured) |
| **`PPCG` / `MLIR pack` [2, 4, 60]** | Affine loop nests | Polyhedral SMEM promotion, pad, `linalg.pack` | Bails on non-affine gather (`idx[m]`); pad wastes SMEM | Automates affine tile staging; uses padding rather than $\mathbb{F}_ 2$ XOR, odd- $B$ $\mathcal{L}_ {\mathrm{mod}}$, or capsules | Polyhedral ILP compile; zero runtime XOR ALU |
| **`hb_-compiler.py`** (Ours) | `Workload-Spec` ($A[H\vec{p}{+}\vec{c}]$, patterns, quant, $S$) + `ZAPM-Target` | `generated_-hb_-kernels.cuh`: HNF, minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$/`TMA`, $\mathcal{L}_ {\mathrm{mod}}$, capsule, $M_ {\mathrm{crit}}$ | (1) `NON_-AFFINE_-INDEX` $\to M_ {\mathrm{crit}}$; (2) $v_ X{\lt }v\to$ relax $v$; (3) $R w_ {\mathrm{slice}}{\gt }B\to$ no rot.; (4) odd $B\to\mathcal{L}_ {\mathrm{mod}}$ | $\gt$ single `CuTe` on `LDS.32`; matches `Triton`/`Hexcute` on pow-2 $\mathbb{F}_ 2$ + odd- $B$ (0% if $B{\mid}\mathrm{ld}$), HNF, capsules, `TMA` | **Comp.:** 0.005 ms HNF, 6.96 ms $\mathbb{F}_ 2$, 0.79 ms TMA, 13.6 ms tot. *Run:* 48/56 `LOP3` (`Q/S`); 0 ALU `TMA`; 0–0.017 ms pack |

In summary, `hb_compiler.py` spans the same power-of-two intra-tile $\mathbb{F}_ 2$ space as `Triton Linear Layouts` [70], `Hexcute` [68], and manual composed `CuTe` while adding automated split-bit synthesis beyond single `Swizzle<B,M,S>` / `MLIR nvgpu` passes, $\min\mathrm{nnz}(F)$ SIMT `LOP3` reduction, rank-deficient Column-HNF compression, modeled $\mathcal{L}_ {\mathrm{mod}}$, 1 KB DRAM capsules, non-128B/non-PoT Hopper `TMA` plans, and cross-model $M_ {\mathrm{crit}}$ gating under one specification.

### Unified Theory-to-Artifact and Evidence Matrix

Table 3 links every mathematical formulation to its routine in `hb_compiler.py`, its emitted-vs.-template execution boundary, its evidence tier, and its empirical scope limit.

**Table 3: Unified Theory-to-Artifact and Evidence Matrix Across Synthesized Passes (Emitted Code vs. Parameterized Templates, Hardware/Sim Scope, and Proven Boundaries).**

| **Formulation / Pass** | **Compiler Routine & Emitted vs. Template Boundary** | **Evidence Tier & Scope** | **Key Finding & Explicit Boundary** |
| :--- | :--- | :--- | :--- |
| Column HNF (Eq. 5) | `parse_-subscript_-spec()`, `compute_-column_-hnf()`; *Exec:* direct emitted `hb_-gen_-hnf_-conv_-pack_-kernel` (`7a`), template from constants (`7b`) | **`[Physical GPU]`** (`Exp 7a/7b`; T4, A100, H100, `ncu`) | **1.88×** (`7a`) & **3.37×** (`7b`) less mem; -31.6% H100 DRAM rd & -95.0% `st` conflicts (`7a`); 0 ms pack (`7b`). *Limit:* HNF ALU puts `hnf_gf2` at 0.88–1.03× direct and 0.68–0.95× `im2col_cublas`. |
| minimum $\mathrm{nnz}$ SIMT $\mathbb{F}_ 2$ (Thm. 4.1) | `synthesize_-gf2_-swizzle()`; *Exec:* inline helpers & bit-identical template params (`Model S/Q`) | **`[Physical GPU]`** (`Exp 1A/1D/2`; T4, A100, H100, `ncu`, SASS) | Clears $504/33\to 0/0$ conflicts on `LDS.32` with -30% static `LOP3` (56 vs. 80; -15% vs. 66 comp. `CuTe`); 48 `LOP3` (`CuTe<3,2,7>`) suffices on `LDS.128`. *Limit:* 4.42–4.45 cyc parity; no E2E SIMT GEMM speedup (-22.2% at $N{=}8192$). |
| Hopper HW `TMA` Plan (Thm. 4.1) | `synthesize_-tma_-wgmma_-plan()`; *Exec:* emitted `SWIZZLE_128B`/`64B`/`32B`, `trans_b` driving templates | **`[Physical GPU]`** (`Exp 5a/5d, 6A, 6B`; H100, `ncu`) | 0 `ncu` conflicts (0 SW `LOP3`); **516.8 TF** 2-WG `TMA` (0.96–1.05× `CUTLASS 128x128` on 1–8 K); **260.9 TF** `Exp 6B`. *Limit:* lacks warp-spec. clusters (0.66–0.72× `cuBLAS`; `6B` 0.84× `FA-2`, 0.49× `cuDNN`); Blackwell `TMEM` unmeasured. |
| $\mathcal{L}_ {\mathrm{mod}}$ & Phase Rot. (Prop. 4.2, Eq. 7) | `synthesize_-mixed_-radix_-rotation()`, `decide_-cross_-stage_-rotation()`; *Exec:* host-checked `mix_*`, rotation flag | **`[Physical GPU]`** (`Exp 1C/6`) + **`[NPU / PIM Projection]`** ($B{\in}\lbrace 12..48\rbrace$) | `Exp 1C` 8-bank sub-beat 1.12–1.15×; $\mathcal{L}_ {\mathrm{mod}}$ 0% waste if $B{\mid}\mathrm{ld}$ ($5/6$), else 8.79% (24,128). *Limit:* full-warp rotation disabled in E2E GPU (hurts -2.7%—19.1%); **unmeasured on NPU silicon**. |
| Coupled Capsule (Section 5.3) | `synthesize_-dram_-row_-capsule()`; *Exec:* emitted `Capsule1KB-Config` into C++/trace templates | **`[Physical GPU]`** (`Exp 3`) + **`[DRAMsim3 HBM2 Model]`** (64b `16 B` HBM2) | SIMT **+6.0%–11.6%** vs. `Marlin-T` ($D{\ge}4\text{K}$; -12.2% L1 sec.); HBM2 +3.8–4.8 pp `FIFO` useful BW & -39%–44% misses vs. `Nat-1KB`. *Limit:* GPU DRAM co-residence unverified; 0.47× `int4pack`; stock `64 B` `FR-FCFS` converges; HBM3e/PIM unmeasured. |
| Calibrated $M_ {\mathrm{crit}}$ (Eqs. 3–4) | `NON_-AFFINE_-INDEX` guard + `predict_-m_-crit_-sm_-wave()`; *Exec:* emitted cutoff in MoE C++ gate | **`[Physical GPU]`** (`Exp 4/6C/8`) + `EP64` / NPU replay | **1.67%** `FP32` mean regret (90.0% acc. on 4 LLMs); `Exp 8` **1.86×** PyTorch, **0.98×** `Triton`, **0.90×** `CUTLASS Grp.` (A100/H100). *Limit:* A100 57.9% tail; T4 0.85× per-expert `cuBLAS`; 0 ms net in `EP64`. |

## 5. Architectural Case Studies and Evaluation

We evaluate across four distinct evidence tiers

 (Code and traces are packaged under `sim/`; [https://github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking) is currently private during review.)

: (1) physical NVIDIA silicon (`T4 sm_75`, 40 SMs; `A100 sm_80`, 108 SMs; `H100 HBM3 sm_90a`, 132 SMs) vs. `CUTLASS 3.x` (including `GemmGrouped`), autotuned `Triton`, `FlashAttention-2`, `cuDNN`, official `IST-DASLab/marlin`, `torch._weight_int4pack_mm`, `cuBLAS`, `cuobjdump`, and `ncu`; (2) cycle-accurate 1- and 8-channel HBM2 replay in `DRAMsim3` [40]; (3) deterministic compiler and host invariant checks (`hb_compiler.py –self-test`, 13 `HOST_SELF_TEST` checks); and (4) analytical mixed-radix NPU `SBUF` and HBM-PIM models.

### Timing Protocol, Clock Policy, and Cross-Rerun Provenance

All GPU runs begin with a ${\ge}250\text{ ms}$ `P0` boost warm-up. C++/CUDA kernels (`cuda_silicon_bench.cu`) execute 2–3 warmups and 15–20 CUDA-event repetitions (10 at $N{\ge}4096$ in `Exp 2`, 15 at $N{=}8192$ in `Exp 6A`, 20 cold-L2 flushes via a 96 MiB streaming buffer in `Exp 3`, and 64 in-kernel `clock64()` loops in `Exp 1A/1C/1D`); Python/`CUTLASS` baselines (`bench_production_baselines.py`) execute 5 warmups plus 20 warm repetitions (15 standalone `CUTLASS`, 25 `Exp 8`) and 3 warmups plus 12 cold-L2 flushes, reporting medians, sample standard deviations (`std_ms`), and 2,000-draw bootstrap 95% CIs. Modal containers disallow privileged `nvidia-smi -lgc` clock locking, so timings and `ncu` captures use unlocked boost clocks (`–clock-control none`). Modal's `A100-80GB` pool provisioned `A100 80GB PCIe` (1,343.0 GB/s stream peak) for `Exp 1`–`7` and `Exp 3/6A/6B` baselines, whereas our verification rerun (`–sec6-probe-only`: IEEE `FP64` checks on `Uniform[-1,1]`, standalone `CUTLASS` SDs, and expanded `Exp 8`) landed on `A100-SXM4-80GB` alongside fresh `T4` and `H100` instances. Unlocked boost/thermal variance explains cross-draft shifts in T4 `Exp 3` $D{=}8192$ ($76.2{\to}71.7\text{ GB/s}$, $1.053\pm 0.010\text{ ms}$, while `Separate` moved $68.4{\to}67.6\text{ GB/s}$, $1.116\pm 0.001\text{ ms}$), H100 `Exp 2` $N{=}8192$ (39.72 vs. 30.98 TF earlier shifting +0.5%–+0.7% to 40.01 vs. 31.14 TF, $\pm 0.027\text{ ms}$, -22.2%, plus 1%–3% A100 shifts), and H100 `CUTLASS 128x128` at $N{=}8192$ (502.1 TF initially vs. 492.9 TF, $2.231\pm 0.026\text{ ms}$ in the variance rerun). Standalone `Uniform[-1,1]` `FP64` checks bound max relative error at $1.25{\times}10^{-6}$ (`Exp 2`), $2.04{\times}10^{-7}$ (`Exp 3`), $1.54{\times}10^{-5}$ (`Exp 6A`; $1.12{\times}10^{-5}$ H100), and $2.52{\times}10^{-4}$ (`Exp 6B`; earlier `Exp 6A/6B` 0.0 printouts used bounded dyadic `fill_device_f16` inputs checked against `cuBLAS` `FP16-TC` with `setprecision(4)` truncating errors below $5{\times}10^{-5}$). Consistent with ACM's Policy on Authorship, AI-assisted development helped implement benchmark harnesses, plotting, and automated checks; the author inspected all scripts and outputs and assumes full responsibility.

### 5.1 GPU Shared Memory, Stage Rotation, and Hopper `TMA`

Consider a $128 \times 128 \times 32$ single-precision (`fp32`) contraction tile in 32-bank GPU `SMEM` ($B{=}32$, $V{=}4$ words per 16 B access). During the transposed store prologue (`A_stage`), groups of four warp lanes issue `STS.32` into `As[k+q][m]` along row stride $128 \equiv 0 \pmod{32}$, serializing all eight column groups onto banks 0..3 ($\kappa_ {\mathrm{st}}{=}8.0$, 504 `ncu` store conflicts). During fragment reads (`A_frag`), 128-bit and 32-bit loads behave differently across T4, A100, and H100: `LDS.128` (*Model Q*, used in `Exp 1A` and `Exp 2` SIMT GEMM) issues in four 8-lane quarter-warp phases with 0 unpadded load conflicts, where `hb_compiler.py` emits a 3-nonzero swizzle matching `CuTe Swizzle<3,2,7>` (48 static `LOP3`, 22.05 TF on H100). Under `LDS.32` (*Model S*, probed in `Exp 1D`), all 32 lanes issue in one phase and collide on address bit 5 ($\kappa_ {\mathrm{fr,S}}{=}2.0$, 33 `ld` conflicts), defeating any single contiguous `CuTe` functor. Solving Theorem 4.1 over split bits $\lbrace 5,9,10,11\rbrace$ yields 672 solutions and picks minimum $\mathrm{nnz}(F){=}4$:

$$
f(m,k) = ((k \gg 2) \mathbin{\mathrm{AND}} 7) \oplus ((m \gg 5) \mathbin{\mathrm{AND}} 1), \qquad \text{(8)}
$$

cutting static SIMT `LOP3` ops by 30% vs. median ($\mathrm{nnz}{=}7$) and dense ($\mathrm{nnz}{=}10$) $\mathbb{F}_ 2$ (56 vs. 80) and 15% vs. composed `CuTe` (66, $\mathrm{nnz}{=}6$). Table 4 shows that `ncu` and wavefront counts are identical across T4, A100, and H100 (`Exp 1C`: $128/130{\to}0/0$). All four `Model S/Q`-clean schemes tie at 4.42–4.45 cycles in single-warp `Exp 1A`; meanwhile `Odd-Pad` (`ld=129`) looks conflict-free in `Exp 1A` (4.41 cyc) but scalarizes 16 B SMEM transfers in $N{=}2048$ SIMT GEMM, dropping throughput on H100 ($35.70{\to}30.95\text{ TF}$ vs. 36.37 TF `Aligned Pad ld=132`) and T4 ($4.36{\to}3.60\text{ TF}$; A100 $11.67{\to}11.75\text{ TF}$). Crucially, Theorem 4.1 ($\mathrm{nnz}{=}4$) yields no end-to-end GPU speedup over realistic baselines: Hopper `Exp 6A` uses hardware `TMA` (0 software `LOP3`), `Exp 1A` ties `CuTe<3,2,7>` (4.42 vs. 4.46 cyc), and `Exp 2` SIMT `Pack+HB` helps only at $N{=}1088$ (+4.7% to +7.7%) while losing -14% to -23% at $N{\ge}2048$ on H100 due to inner-loop XOR overhead.

### Stage Rotation and Hopper `TMA` Synthesis

Because full-warp tiles violate $R w_ {\mathrm{slice}} \le B$, `decide_cross_stage_rotation()` disables per-stage rotation in *every end-to-end GPU kernel*; forcing it in `Exp 6A` GEMM (-2.7% to -19.1% H100; -3.0% to -8.6% A100) and `Exp 6B` FlashAttention (-11.6% to -15.3% H100; -5.7% to -11.1% A100) slows execution by raising static `LOP3` ops ($56{\to}66$ GEMM, $41{\to}95$ Attn). Rotation activates on silicon only on narrow 8-bank 3-stage sub-beats ($R{=}3, w_ {\mathrm{slice}}{=}8$, `Exp 1C`), where $\delta_ 0{=}44 \equiv 12 \pmod{32}$ separates stages onto $\lbrace 0..7\rbrace , \lbrace 12..19\rbrace , \lbrace 24..31\rbrace$ (1.12× A100, 1.15× H100). On Hopper `TMA+wgmma`, `Exp 5c` verifies `base_offset` semantics at +384 B (`TMA` producers require `bo=0` vs. software `bo=3`, $4.77{\times}10^{-7}$ vs. 3.37 error; matching at +512 B), and `Exp 5d` validates non-128B (64 B on `FP16` $K{=}32$ / `FP8` $K{=}64$), heterogeneous split ($64\text{B}+32\text{B}$ $K{=}48$, $128\text{B}+64\text{B}$ $K{=}96$, where single-box calls fail with `CUDA_ERROR_INVALID_VALUE`), and N-major (`trans_b=1`, 1024 B stride) descriptors at 0 `ncu` conflicts.

On `Exp 6A` and `Exp 6B` (Table 5, Fig. 2(b)), 2-warpgroup `TMA+wgmma` `SWIZZLE_128B` reaches 516.8 TF ($2.128\pm 0.011\text{ ms}$) at $N{=}8192$, preserving 0.96×–1.05× of equal-tile $128{\times}128$ `CUTLASS 3.x` across $N{\in}\lbrace 1024,4096,8192\rbrace$ (1.049× $[1.042, 1.055]$ vs. rerun 492.9 TF; 1.029× vs. initial 502.1 TF; diagnostic `NONE` 129.6 TF) while remaining at 0.90×–0.91× of $128{\times}256$ cooperative `CUTLASS` (566.5 TF) and 0.66×–0.72× of vendor `cuBLAS` (751.7 TF). In 1-WG `Exp 6B` FlashAttention ($L{=}4096$), `Swz128` (260.9 TF, $1.053\pm 0.004\text{ ms}$) beats `Unpad` (5.19×), `Pad72` (+26.4%), and `PyTorch MemEff` (1.98×) while trailing `FA-2` (0.84×), autotuned `Triton` (0.78×), and `cuDNN` (0.49×). Meanwhile, 1-WG SW `Exp 6A` `Swz128` beats `Pad72` at 1 K (+8.3%) and 4 K (+10.8%) before dropping -4.5% at 8 K on H100 ($286.7\pm 0.091\text{ ms}$ vs. $300.2\pm 0.192\text{ ms}$): `Pad72`'s 144 B-stride rows cause `cp.async.cg` 16 B writes to straddle 128 B sectors, inflating LSU global load sectors exactly $9/8 = 1.125\times$ on A100/H100 and L2 read sectors 1.50× (A100) and 2.31×/3.68× (H100) at identical DRAM reads and $0.00\text{e+}00$ numerical diff (counts in Appendix B).

![Figure 2](figures/fig2_gpu_stages.png)

**Figure 2:** **(a)** Exact SMEM wavefront serialization for $128\times 128\times 32$ `fp32` across single/composed `CuTe` and $\mathbb{F}_ 2$ solvers (Model S `LDS.32` vs. Model Q `LDS.128`, static SIMT `LOP3` counts). **(b)** *Measured H100 (`sm_90a`) silicon* `FP16` GEMM ($N{=}8192$): 2-WG `TMA+wgmma` `SWIZZLE_128B` (516.8 TF) vs. `CUTLASS 3.x` (502.1 initial / 492.9 rerun), `cuBLAS` (751.7 TF), and 1-WG `Swz128` vs. `Pad72`.

**Table 4: GPU 32-Bank SMEM Contention ($128\times 128\times 32$ `fp32`): Exact Wavefronts vs. 3-GPU `ncu` / H100 Static `LOP3`.**

| **Layout Scheme** | **WF (S)** | **WF (Q)** | $\boldsymbol{\kappa_ {\mathrm{st}} / \kappa_ {\mathrm{fr,S}}}$ | **H100 1A cyc** | **3-GPU `ncu` (`st` / 1D `ld`; H100 SASS)** | **Waste** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unpadded (`ld=128`) | 2,688 | 5,248 | 8.0 / 2.0 | 15.72 | 504 / 33 (11 `LOP3`) | 0.00% |
| Odd-Pad (`ld=129`, scalar) | 4,864 | 6,400 | 1.0 / 2.0 | 4.41 | vec. brk (11 `LOP3`) | 0.78% |
| Aligned Pad (`ld=132`) | 2,176 | 4,736 | 4.0 / 2.0 | 7.95 | 216 / 33 (10 `LOP3`) | 3.03% |
| `CuTe Swizzle<3,2,3>` | 2,176 | 5,248 | 8.0 / 1.0 | 15.72 | 504 / 0 (33 `LOP3`) | 0.00% |
| `CuTe Swizzle<3,2,7>` | 1,792 | 4,352 | 1.0 / 2.0 | 4.46 | 0 / 33 (48 `LOP3`) | 0.00% |
| `Comp. CuTe <3,2,3>o<3,2,7>` ($\mathrm{nnz}{=}6$) | 1,280 | 4,352 | 1.0 / 1.0 | 4.45 | 0 / 0 (66 `LOP3`) | 0.00% |
| `Median GF(2)` ($\mathrm{nnz}{=}7$) | 1,280 | 4,352 | 1.0 / 1.0 | 4.42 | 0 / 0 (80 `LOP3`) | 0.00% |
| `Dense GF(2)` ($\mathrm{nnz}{=}10$) | 1,280 | 4,352 | 1.0 / 1.0 | 4.42 | 0 / 0 (80 `LOP3`) | 0.00% |
| **`Min-nnz GF(2)` ($\mathrm{nnz}{=}4$)** | **1,280** | **4,352** | **1.0 / 1.0** | **4.42** | **0 / 0 (56 `LOP3`)** | **0.00%** |

**Table 5: Measured `FP16` Tensor-Core GEMM (`Exp 6A`) & FlashAttention (`Exp 6B`) vs. Production Baselines (TFLOPS; Per-Row Latency SD Bounds in `ms`).**

| **GPU / Workload** | **Size** | **Unp.** | **Pad72** | **Swz128** | **Swz+R** | **TMA 2W** | **CUTL.** | **Triton** | **cuBL./DNN** | **SD (±ms; Libs)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A100 `Exp 6A` | 4096 | 44.0 | 142.9 | **149.6** | 136.8 | – | 243.1 | 211.7 | 226.7 | ±.022; .001–.011 |
|  | 8192 | 47.1 | 127.8 | **138.5** | 134.2 | – | 209.2 | 219.6 | 225.4 | ±.071; .014–.261 |
| H100 `Exp 6A` | 1024 | 29.7 | 77.7 | 84.2 | 81.9 | 107.1 (1W **143.2**) | 112.0 | 45.3 | 149.3 | ±.0004; .0003–.006 |
|  | 4096 | 75.0 | 292.8 | 324.4 | 262.5 | **481.7** | 494.4 (555.7) | 650.2 | 726.1 | ±.003; .001–.019 |
|  | 8192 | 78.2 | 300.2 | 286.7 | 268.2 | **516.8** | 492.9 (566.5) | 694.7 | 751.7 | ±.011; .003–.036 |
| A100 `Exp 6B` | 4096 | 32.5 | 105.8 | **122.7** | 109.1 | – | 76.4 (MemE) | 135.1 | 165.1 (FA2) / 185.0 | ±.037; .030–.057 |
| H100 `Exp 6B` | 2048 | 45.9 | 177.2 | **233.5** | 202.5 | – | 127.8 (MemE) | 311.3 | 296.5 (FA2) / 484.9 | ±.002; .008–.013 |
|  | 4096 | 50.3 | 206.5 | **260.9** | 220.9 | – | 131.5 (MemE) | 333.6 | 312.0 (FA2) / 534.2 | ±.004; .008–.010 |

### 5.2 Strided Convolutions and Modeled Mixed-Radix Scratchpads

On dilated strided 1D convolution `Exp 7a` ($H{=}[4,6]$, $272{\to}134$ unique rows in a 136-row $\vec{q}$-box), the directly emitted `hnf_gf2` kernel cuts workspace 1.88× vs. `Im2Col` (17.0 vs. 32.0 MiB) and drops H100 contraction DRAM reads 31.6% (8.64 vs. 12.63 MB) and `st` conflicts 95.0% vs. `direct_unswizzled` (92,650 vs. 1,835,008), though inner-loop HNF indexing ALU puts execution at 0.89×–1.03× direct and 0.68×–0.95× `im2col_cublas`. On unit-dilation `Exp 7b` ($H{=}[2,1]$, $\mathrm{stride}{=}2, R{=}7$, $Q{=}H_ {\mathrm{phys}}{=}133$), HNF needs 0 ms packing and 16.62 vs. 56.00 MiB (3.37×), running at 34.67 TF on H100 (0.88× direct 39.38 TF; 0.70× `im2col_cublas` 49.20 TF). For modeled mixed-radix NPU scratchpads ($B \in \lbrace 12,24,36,48,31\rbrace$, Table 6, analytical only; no NPU silicon), pure $\mathbb{F}_ 2$ fails on sliding waves for $(12,4,96)$ and $(24,4,96)$ and even on wave 0 for $B\in\lbrace 36,48,31\rbrace$ ($\kappa_ {\mathrm{in}}{=}2.00$), clearing $(24,4,128)$ only because $\gcd(128,3){=}1$ while always leaving $\kappa_ {\mathrm{cr}}{=}3.00$; $\mathcal{L}_ {\mathrm{mod}}$ achieves $\kappa_ {\mathrm{in}}{=}\kappa_ {\mathrm{cr}}{=}1.00$ at 0.00% waste via barrel shifts when $B\mid\mathrm{ld}$ ($5/6$ configs), and pays 8.79% total waste (8.57% row skew + 16-word stage offset) on $(24,4,128)$ while cutting $\kappa_ {\mathrm{cr}}: 3.00{\to}1.00$ over coprime padding.

**Table 6: Modeled Mixed-Radix NPU Scratchpad Contention (Analytical Model; $\mathcal{L}_ {\mathrm{mod}}$ Has 0.00% Waste When $B{\mid}\mathrm{ld}$, and 8.79% Total Waste Otherwise).**

| **Banks ($B, V$, `ld`)** | **Unp. ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$)** | **Pad $\omega$** | **Pad ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$)** | **$\mathbb{F}_ 2$ ($w_ 0$/sl.)** | **$\mathcal{L}_ {\mathrm{mod}}$ ($\delta_ {\mathrm{r}}, \delta_ {\mathrm{s}}$)** | **$\mathcal{L}_ {\mathrm{mod}}$ $\omega$** | **$\mathcal{L}_ {\mathrm{mod}}$ ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $B=12, V=4, \mathtt{ld}=96$ | 3.00/3.00 | 4.00% | 1.00/3.00 | 1.00/2.00 | $(4,4)$ | 0.00% | **1.00/1.00** |
| $B=24, V=4, \mathtt{ld}=96$ | 6.00/3.00 | 4.00% | 1.00/3.00 | 1.00/2.00 | $(4,8)$ | 0.00% | **1.00/1.00** |
| $B=24, V=4, \mathtt{ld}=128$ | 2.00/3.00 | 8.57% | 1.00/3.00 | 1.00/1.00 | $(12,16)$ | 8.79% | **1.00/1.00** |
| $B=36, V=4, \mathtt{ld}=144$ | 9.00/3.00 | 2.70% | 1.00/3.00 | 2.00/2.00 | $(4,8)$ | 0.00% | **1.00/1.00** |
| $B=48, V=4, \mathtt{ld}=96$ | 12.00/3.00 | 4.00% | 1.00/3.00 | 2.00/2.00 | $(4,8)$ | 0.00% | **1.00/1.00** |
| $B=31, V=1, \mathtt{ld}=62$ | 31.00/3.00 | 1.59% | 1.00/3.00 | 2.00/2.00 | $(1,8)$ | 0.00% | **1.00/1.00** |

### 5.3 Coupled Row Capsules in HBM2 Simulation and Cold-L2 W4A16 Silicon

Every HBM bank exposes a single 1024 B open row buffer acting as a direct-mapped stateful cache. For group-quantized `INT4` GEMV ($G{=}32$, `FP16` scales), `synthesize_dram_row_capsule()` packs 56 groups (896 B weights +112 B scales $= 1{,}008\text{ B}$ useful +16 B slack) per 1024 B row (98.44% density). Against our `100%`-dense `Natural 1 KB Row-BDL` baseline (`Nat-1KB`: 64 weight groups $= 1024\text{ B}$ per `W` row with striped 128 B `S` octets over 229,376 groups), capsules pay +1.59% alignment slack ($16/1008$) instead of the 11.27% allocation waste of 56-group separate `Row-Aligned Wave-BDL` (1,136 B/capsule, yet skipping its 128 B `W`-pad on the bus for the same 98.44% bus payload efficiency).

### Cycle-Accurate `DRAMsim3` HBM2 Evaluation

Table 7 (Fig. 3) evaluates `INT4` GEMV ($D{\in}\lbrace 2,4,8\rbrace \text{K}$) and Paged KV decode ($L{=}4096$) under a custom 64-bit `16 B`-burst JEDEC HBM2/FIMDRAM setup (`bus_width=64`, `device_width=64`, `BL=2`, 64 dual-cmd columns $= 1{,}024\text{ B}$ row, `tCK=1.0 ns`, `tCCD_S=1`, `tCCD_L=2` $\Rightarrow 16\text{ GB/s}$/ch, 128 GB/s 8-ch, `PER_BANK` $1/1$ `FIFO` vs. $8/32$ `FR-FCFS`; not stock HBM2 or physical HBM3e/PIM). Against `Nat-1KB`, `Coupled HT (64b)` achieves `FR-FCFS` raw parity-to-+1.25 pp (90.61%–91.15% vs. 89.36%–89.93%, or useful BW within -0.17 to -0.29 pp at 64 bursts [89.19%–89.73%] and +0.87–1.02 pp skipping the unused 16 B slack burst [90.23%–90.88%]), cuts row-buffer misses 39%–44% (1.73%–1.95% vs. 3.10%–3.20%; 45%–52% vs. `Row-Aligned Wave-BDL`, while plain `Wave-Striped BDL` already sees 1.95% vs. 1.73%), and lifts in-order `FIFO` useful BW +3.77–4.77 pp (+5.00–5.20 pp raw, 78.63%–78.73% vs. 73.43%–73.73%). Under stock `64 B`-burst HBM2 (`HBM2_8Gb_x128`, `BL=4`, 128-bit, 2 KB row, 32 GB/s/ch) at $D{=}4096$, `FR-FCFS` converges across layouts (88.79%–90.36% on 1 KB rows; 91.92%–92.30% on stock 2 KB rows) and 1 KB `FIFO` narrows to 78.77% (`Nat-1KB`, 9.38% miss) vs. 79.03% raw / 77.80% useful (`Coupled HT`, 6.25% miss); thus the `FIFO` throughput gain is specific to narrow `16 B` PIM/pseudo-channel bursts. In Appendix C, a 1-channel queue sweep $Q{\in}\lbrace 1..32\rbrace$ shows capsule `INT4` advantages peaking at $Q{=}1$ and converging by $Q{\ge}8$ (88.47% vs. 88.70% at $Q{=}8$), and isolating 16-bank wave issue ($75.67{\to}88.88$% `FR-FCFS`) on GEMV. On PagedAttention [33], partitioning $K$ and $V$ onto banks $\lbrace 0..7\rbrace$ and $\lbrace 8..15\rbrace$ yields two distinct effects: 8+8-bank pipelined scheduling drives the jump over sequential issue ($39.41{\to}81.88$% `FIFO`; $49.32{\to}91.06$% `FR-FCFS`), while the bank-half layout lifts 1-ch `FIFO` +6.26 pp and holds 90.54% under coarse 8-ch `rochr` sharding where an unadapted `rorab`-tuned `Bank-XOR 1 KB` collapses to 45.27% (whereas mapping-aware `Bank-XOR (rochr)` recovers 91.92% under `FR-FCFS` while falling to 13.21% under `8ch F`).

### Cold-L2 `INT4` W4A16 on GPU Silicon (`Exp 3`)

Across $D{\in}\lbrace 2,4,8\rbrace \text{K}$, the 2D $8\text{-row}\times 7\text{-group}$ capsule kernel predicates tails via `gg < groups_per_row` ($64/70$, $128/133$, and $256/259$ active slots $= 90.0$%, 94.7%, and 97.3% effective density). Reaching 25.6%–29.9% of measured stream peak ($279.6 / 1{,}343.0 / 1{,}998.0\text{ GB/s}$), capsules beat `Marlin-T` by +6.0%–+11.6% for $D{\in}\lbrace 4096,8192\rbrace$ (+2.3%–+11.6% across 1 K–8 K) and cut L1 global load sectors -12.23% across all three GPUs via cacheline/L1-sector co-locality (since physical GPU DRAM mappings are hardware-hashed and opaque [42]), while trailing autotuned `Triton` at T4 $D{=}8192$ ($89.6 \gt 71.7\text{ GB/s}$), A100 4 K `int4pack` (418.9) and official `Marlin` ($352.0 \gt 347.8\text{ GB/s}$), and Tensor-Core `int4pack` (1,275.3 GB/s on H100; official `Marlin` traps with `Xid 13` via `sm_80` PTX; full numbers in Table 11).

![Figure 3](figures/fig3_hbm_pim_llm.png)

**Figure 3:** Custom 64-bit `16 B`-burst JEDEC HBM2 `DRAMsim3` replay (1 KB row, $D{\in}\lbrace 2,4,8\rbrace \text{K}$, $L{=}4096$; raw DRAM bus BW; see Table 7 for useful BW and `rochr`-aware `Bank-XOR`; not physical HBM3e/PIM). Against `100%`-dense `Nat-1KB`, `Coupled HT` cuts row misses 39%–44% and raises `FIFO` BW +5.0–5.2 pp raw (+3.8–4.8 pp useful), while `HT-KV` holds 90.5% under 8-ch `rochr` where unadapted `rorab` `1KBXOR` drops to 45.3%.

**Table 7: Cycle-Accurate 64-Bit `16 B`-Burst HBM2 `DRAMsim3` Replay (1-Ch 16 GB/s, 8-Ch 128 GB/s; `FR-FCFS` [O] vs. `FIFO` [F]). GEMV bandwidth cells show Raw / Useful (% peak); Paged KV, `Nat-1KB`, and `63b` fetches are 100% bus-useful. Misses report 1-ch `FIFO` ($\text{Miss}_ {1\mathrm{F}}$) and 8-ch `FIFO` / `rochr` ($\text{Miss}_ {8\mathrm{F}/\mathrm{rc}}$).**

| **Workload** | **Layout** | **1ch O** | **1ch F** | **$\mathrm{Miss}_ {1\mathrm{F}}$** | **8ch O (`rorab`)** | **8ch O (`rochr`)** | **8ch F** | **$\mathrm{Miss}_ {8\mathrm{F}/\mathrm{rc}}$** | **Alloc./Imb.** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| INT4 GEMV | Separate $W+S$ | 52.4 / 51.6 | 9.0 / 8.9 | 43.76% | 28.8 / 28.3 | 12.9 / 12.7 | 6.4 / 6.3 | 5.53 / 2.30% | 100% / 1.00 |
| ($D=2..8\text{K}$) | Single-Array BDL | 75.7 / 74.5 | 39.6 / 39.0 | 1.93% | 13.3 / 13.0 | 12.6 / 12.4 | 5.6 / 5.5 | 1.70 / 1.67% | 100% / 1.00 |
|  | Wave-Striped BDL | 88.9 / 87.5 | 69.2 / 68.1 | 1.95% | 88.9 / 87.5 | 45.8 / 45.1 | 29.3 / 28.8 | 2.06 / 1.99% | 100% / 1.00 |
|  | Row-Aligned Wave-BDL | 89.6 / 88.2 | 71.9 / 70.8 | 3.58% | 89.8 / 88.4 | 89.4 / 88.0 | 72.4 / 71.3 | 3.53 / 3.50% | 88.7% / 1.00 |
|  | Nat-1KB Row-BDL | 89.9 / **89.9** | 73.7 / 73.7 | 3.10% | 89.9 / **89.9** | 89.4 / **89.4** | 73.4 / 73.4 | 3.20 / 3.20% | 100% / 1.00 |
|  | **Coupled HT (64b)** | **91.0** / 89.6 | **78.7** / 77.5 | **1.73%** | **91.2** / 89.7 | **90.6** / 89.2 | **78.6** / 77.4 | **1.95 / 1.94%** | 98.4% / 1.00 |
|  | Coupled HT (63b use.) | 90.9 / **90.9** | 77.6 / **77.6** | 2.11% | 90.9 / **90.9** | 90.2 / **90.2** | 78.2 / **78.2** | 2.08 / 2.03% | 98.4% / 1.00 |
| Paged KV | Contiguous KV | 63.34 | 2.05 | 100.0% | 20.14 | 8.64 | 0.26 | 100 / 12.5% | 100% / 2.00 |
| ($L=4096$) | Naive PagedAttn | 49.26 | 6.41 | 28.46% | 14.69 | 16.35 | 3.97 | 4.90 / 1.83% | 100% / 1.13 |
|  | Bank-Colored 4 KB | 47.27 | 7.72 | 100.0% | 22.98 | 50.16 | 19.68 | 1.90 / 1.74% | 100% / 1.00 |
|  | Bank-XOR 1 KB (`rorab`) | **91.93** | 75.62 | 1.81% | **91.92** | 45.27 | 76.42 | 1.81 / 1.96% | 100% / 1.00 |
|  | Bank-XOR 1 KB (`rochr`) | – | – | – | 89.81 | **91.92** | 13.21 | 3.11 / 1.79% | 100% / 1.00 |
|  | **Bank-Part. HT** | 91.06 | **81.88** | 2.03% | 91.18 | 90.54 | **82.09** | 2.02 / 1.95% | **100% / 1.00** |

### 5.4 Ragged MoE Cutoff Calibration, Collective Replay, and End-to-End Dispatch

For ragged MoE routing, `NON_AFFINE_INDEX` selects Eq. (3): run `Always-Unpacked` ($16{\times}64$ micro-tiles) when $M_ e \lt \hat{M}_ {\mathrm{crit}}$, and conflict-free swizzled `Always-HB` ($64{\times}64$ packed) when $M_ e \ge \hat{M}_ {\mathrm{crit}}$. In Figure 4(a), small- $M_ e$ gains of `Unpacked 16x64` (0.062–0.063 ms at $M_ e{\le}128$) over all four $64{\times}64$ policies (0.086–0.103 ms) stem from avoiding $64{\times}64$ wave underfill plus 0.006 ms pack overhead rather than swizzle omission. At fixed $64{\times}64$ tile size, `Always-HB` strictly beats unswizzled `Pack-Unsw` on $48/48$ A100/H100 shapes (medians 1.18×/1.12×, range 1.06×–1.22× `FP32` `Exp 4`; medians 3.27×/3.11×, range 2.18×–4.12× `FP16` `Exp 6C`) and $21/24$ T4 `FP32` shapes (median 1.13×, range 0.98×–1.27×), beats `Pad64` on $24/24$ A100, $24/24$ H100, and $22/24$ T4 `FP32` shapes ($24/24$ A100 and $20/24$ H100 in `FP16`), and beats `Unpacked 64x64` on $24/24$ per GPU in `FP32` while trailing pack-free `Unpacked 64x64` in `FP16` ($0/24$ A100, $8/24$ H100; medians 0.92×/0.96×).

### Cutoff Regret Against Static, Hindsight, and Library Baselines

For each $(E, K, N, M_ e)$ point with latency $T_ {\mathrm{chosen}}$, we define the *2-tile oracle* $T_ {\mathrm{oracle}}^{(2)} = \min(T_ {\mathrm{unp},16\times 64}, T_ {\mathrm{hb},64\times 64})$ (and in `Exp 4` also the *3-tile* and *5-variant oracles* adding $128{\times}128$ full padding, packed $16{\times}64$, and unpacked $64{\times}64$), *percentage regret* $r = (T_ {\mathrm{chosen}} - T_ {\mathrm{oracle}}) / T_ {\mathrm{oracle}} \times 100$%, *2-tile accuracy*, and *empirical crossover* $M_ {\mathrm{emp}}$ (smallest $M_ e$ where $T_ {\mathrm{hb},64\times 64} \lt T_ {\mathrm{unp},16\times 64}$). Because the 15 $M_ e$ points per `(model, GPU)` curve share one crossover, the effective cross-shape sample is 12 `FP32` curves (20 with `FP16`) rather than 180 independent trials. Table 8 compares against `Always-HB` ($M_ {\mathrm{crit}}{=}0$), `Always-Unpacked` ($M_ {\mathrm{crit}}{=}\infty$), `Leave-One-GPU-Out` (`LOO`), `Unscaled` $\hat{M}_ {\mathrm{tr}}$, and the hindsight best single constant $M_ {\mathrm{const}}$. The `vs. cuBLAS` column benchmarks uniform- $M_ e$ `cublasGemmStridedBatchedEx` (0.73× on T4/H100 `FP32`, 1.04× on A100 `FP32`); skewed routing precludes uniform strided-batched `cuBLAS` without max-token padding. On `Exp 4`, $128{\times}128$ full padding wins $0/24$ shapes on A100/H100 (3.17×–4.46× slower) and $2/24$ on T4, while 2-tile switching holds 3-tile oracle regret at 1.86% (T4), 0.52% (A100), and 0.01% (H100). On the 180-point `FP32` cross-shape suite, 3-anchor calibration cuts mean regret from 20.3%–29.8% (static) and 2.48% ($M_ {\mathrm{const}}{=}64$) to 1.46% (unscaled) and 1.67% (debiased Eq. (4), lowering H100 regret $1.77{\to}0.70$% while A100's secondary wave dip at $M_ e\in\lbrace 64,128\rbrace$ favors 202 over 120). Sweeping all $\binom{6}{3}{=}20$ interior anchor triples from $\lbrace 16..256\rbrace$ holds 300-point regret at 1.32% (85.7% `FP32` accuracy); perturbations $\gamma \in [0.75, 0.90]$ stay within 1.00%–1.39% (1.67%–2.31% `FP32`), whereas $\gamma \ge 1.10$ without `FP16` clamping flips $M_ e{=}8$ off Tensor-Core MMA (383.8% cliff; Table 12).

**Table 8: MoE Cutoff Regret and Decision Accuracy Against Static, Leave-One-Out, Unscaled, and Hindsight-Constant Baselines (2-Tile Oracle Unless Noted; $\gamma$-Sweep and Multi-Tile Oracles in Table 12).**

| **Protocol / Policy** | $\boldsymbol{\hat{M}_ {\mathrm{crit}}}$ | **Emp. $M_ {\mathrm{emp}}$** | **Mean Reg.** | **p95 / Max Reg.** | **2-Tile Acc.** | **vs. cuBLAS** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Within-shape 3-anchor fit ($M_ e \in \lbrace 8, 16, 1024\rbrace$ on 16-tile $E{=}8,N{=}128$; 21 held-out $M_ e$/GPU = 63 pts): |  |  |  |  |  |  |
| T4 `sm_75` (40 SMs; 3-tile reg.: 1.86%) | 69 | 56 | 0.51% | – / 25.4% | 18/21 (85.7%) | – |
| A100 `sm_80` (108 SMs; 3-tile reg.: 0.52%) | 661 | 384 | 0.62% | – / 11.6% | 20/21 (95.2%) | – |
| H100 `sm_90a` (132 SMs; 3-tile reg.: 0.01%) | 291 | 320 | 0.02% | – / 0.2% | 20/21 (95.2%) | – |
| **3-Anchor Fit (3-GPU Combined, 63 pts)** | per-GPU | – | **0.38%** | – / 25.4% | **58/63 (92.1%)** | – |
| Baseline: Hindsight Best Constant ($M_ {\mathrm{const}}{=}256$) | 256 | – | 3.03% | – | 48/63 (76.2%) | – |
| Baseline: Leave-One-GPU-Out Mean (`LOO`) | 476/180/365 | – | 7.89% | – | 42/63 (66.7%) | – |
| Baseline: `Always-HB` ($64{\times}64$ swizzled) | 0 | – | 17.88% | – | 25/63 (39.7%) | – |
| Baseline: `Always-Unpacked` ($16{\times}64$) | $\infty$ | – | 18.95% | – | 38/63 (60.3%) | – |
| Cross-shape transfer (`Train_E8_K1024_N512` $\lbrace 16,64,256\rbrace \to$ 4 full-wave LLMs $\times 15\enspace M_ e$; 12 `FP32` + 8 `FP16` curves): |  |  |  |  |  |  |
| T4 `FP32` ($\hat{M}_ {\mathrm{tr}}{=}47, u_ {\mathrm{tr}}{=}1.00$) | 47 | 48 | **0.00%** | 0.00 / 0.0% | 60/60 (100%) | 0.731× |
| A100 `FP32` ($\hat{M}_ {\mathrm{tr}}{=}202, u_ {\mathrm{tr}}{=}1.69$) | 120 | 64–128 | 4.32% | 27.3 / 57.9% | 48/60 (80.0%) | $\mathbf{1.042\times}$ |
| H100 `FP32` ($\hat{M}_ {\mathrm{tr}}{=}114, u_ {\mathrm{tr}}{=}2.06$) | 55–57 | 64–96 | **0.70%** | 2.28 / 18.9% | 54/60 (90.0%) | 0.732× |
| **Debiased Eq. (4) (`FP32`, 180 pts)** | per-GPU | – | **1.67%** | **10.8** / 57.9% | **162/180 (90.0%)** | – |
| Baseline: Unscaled $\hat{M}_ {\mathrm{tr}}$ (`FP32`, 180 pts) | 47/202/114 | – | **1.46%** | 13.2 / **30.9%** | 156/180 (86.7%) | – |
| Baseline: Hindsight Best Constant ($M_ {\mathrm{const}}{=}64$, `FP32`) | 64 | – | 2.48% | 18.3 / 57.9% | 154/180 (85.6%) | – |
| Baseline: `Always-HB` ($64{\times}64$, `FP32`) | 0 | – | 20.33% | 104.1 / 155.7% | 102/180 (56.7%) | – |
| Baseline: `Always-Unpacked` ($16{\times}64$, `FP32`) | $\infty$ | – | 29.77% | 134.7 / 161.3% | 78/180 (43.3%) | – |
| A100 & H100 `FP16` TC (120 pts; Always-Unp reg.: 210.4%) | 8 | $\le 8$ | **0.00%** | 0.00 / 0.0% | 120/120 (100%) | 0.75–0.86× |

### 64-Rank `EP64` Collective Replay and End-to-End Zipf Dispatch (`Exp 8`)

Driving 25-seed (5,000-step) `EP64` compute-only replays ($\bar{M}_ e{=}24$ Decode vs. $\bar{M}_ e\in\lbrace 200,384\rbrace$ Prefill, zero network latency) from measured curves (Table 9) shows $M_ {\mathrm{crit}}$-Guided matching the better fixed policy on A100 and H100—`Always-Unpacked` on `Decode` (avoiding 1.76× and 1.39× `Always-HB` penalties) and `Always-HB` on `Prefill` (0.369 vs. 0.405 ms A100; 0.143 vs. 0.168 ms H100)—without beating both inside one static regime; only on T4 `Decode` (not a realistic multi-node EP target) does mixed expert assignment beat all fixed policies (0.629 vs. 0.690 / 0.739 / 1.859 ms), while an analytical 64-bank NPU `SBUF` projection ($M_ {\mathrm{crit}}{=}40$) drops modeled decode barrier latency 1.331× (3.859 vs. 5.136 ms). End-to-end inside a Decoder+Top-2 Zipf MoE layer (`Exp 8`, Fig. 4(b)), $M_ {\mathrm{crit}}$-Guided on A100-SXM4 and H100 `FP16` ($\hat{M}_ {\mathrm{crit}}{=}8$, $B_ {\mathrm{tok}}{\in}\lbrace 64..1024\rbrace$, $n{=}10$) beats PyTorch eager 1.862× (95% CI $[1.852, 1.872]$; 1.39×–2.15×) and `Always-Unpacked` 1.152× ($[1.145, 1.159]$), runs at 0.978× ($[0.968, 0.987]$; 0.84×–1.05×; 0.956× $[0.949, 0.963]$ over $[16,1024]$) of grouped `Triton` and 0.900× ($[0.893, 0.907]$; 0.78×–0.97×) of `CUTLASS GemmGrouped`; at $B_ {\mathrm{tok}}{\le}64$, experts straddle $\hat{M}_ {\mathrm{crit}}{=}8$ and incur a dual-launch split plus device-to-host count sync, whereas at $B_ {\mathrm{tok}}{\ge}128$ all experts use the single `Always-HB` path (1.06×–1.54× over `Always-Unpacked`). On T4 `FP32` ($\hat{M}_ {\mathrm{crit}}{=}48$, where grouped `Triton` falls back to gather+per-expert `cuBLAS`), `Guided` beats both fixed policies (1.167×/1.062×) and `CUTLASS GemmGrouped` (1.079× on $B_ {\mathrm{tok}}{\ge}64$; 1.285× on $[16,1024]$), wins 1.203× vs. per-expert `cuBLAS` at $B_ {\mathrm{tok}}{=}16$, and trails per-expert `cuBLAS` at 0.849× ($[0.844, 0.857]$) for $B_ {\mathrm{tok}}{\ge}64$.

**Table 9: Silicon-Driven 64-Rank EP64 MoE Collective Replay (25 Seeds × 200 Steps; 95% CIs; Zero Network All-to-All Latency).**

| **GPU / Regime** | **Strategy** | **Mean (ms)** | **Max/Bar. (ms)** | **Wait** | **p99 (ms)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| T4 Decode ($\bar{M}_ e{=}24$, $\hat{M}{=}69$, 4/rk) | `Always-Unp` / `Always-HB` | 0.414 / 0.584 | 0.690 / 0.739 | 0.276 / 0.155 | 1.164 / 0.996 |
|  | Pad-128 / **$M_ {\mathrm{crit}}$-Guided** | 1.787 / **0.412±0.000** | 1.859 / **0.629±0.002** | 0.071 / 0.217 | 1.938 / **0.898±0.019** |
| A100 Decode ($\bar{M}_ e{=}24$, $\hat{M}{=}661$, 4/rk) | **Unpacked** / **Guided** | **0.293** / **0.293±0.000** | **0.328** / **0.328±0.000** | 0.034 / 0.034 | **0.396** / **0.396±0.008** |
|  | Pad-128 / `Always-HB` | 1.860 / 0.561 | 1.862 / 0.576 | 0.003 / 0.015 | 1.866 / 0.608 |
| A100 Prefill ($\bar{M}_ e{=}384$, $\hat{M}{=}661$, 1/rk) | Unpacked / **Always-HB** | 0.190 / 0.204 | 0.405 / **0.369** | 0.215 / 0.165 | 0.406 / **0.370** |
|  | **$M_ {\mathrm{crit}}$-Guided** | **0.185±0.000** | **0.369±0.000** | 0.184 | **0.370±0.000** |
| H100 Decode ($\bar{M}_ e{=}24$, $\hat{M}{=}291$, 4/rk) | **Unpacked** / **Guided** | 0.250 / **0.250±0.000** | 0.261 / **0.261±0.000** | 0.011 / 0.011 | 0.296 / **0.283±0.001** |
|  | Pad-128 / `Always-HB` | 0.972 / 0.352 | 0.973 / 0.362 | 0.001 / 0.010 | 0.977 / 0.368 |
| H100 Prefill ($\bar{M}_ e{=}200$, $\hat{M}{=}291$, 1/rk) | Unpacked / Pad-128 | 0.081 / 0.244 | 0.168 / 0.250 | 0.087 / 0.006 | 0.223 / 0.256 |
|  | `Always-HB` / **Guided** | 0.095 / **0.079±0.000** | **0.143±0.000** | 0.048 / 0.064 | **0.158±0.000** |

![Figure 4](figures/fig4_npu_moe_ragged.png)

**Figure 4:** **(a)** Measured H100 (`sm_90a`) 24-point MoE kernel latency across $M_ e{\in}[8,1024]$, separating $16{\times}64$ tile sizing from fixed- $64{\times}64$ swizzle gains ($\hat{M}_ {\mathrm{crit}}{=}291$ classifies $20/21$ held-out shapes at 0.02% regret). **(b)** End-to-End Decoder+Top-2 Zipf MoE (`Exp 8`, `H100 FP16`): $M_ {\mathrm{crit}}$-Guided beats `Always-Unpacked` for $B_ {\mathrm{tok}}{\ge}128$ (up to 1.21×), runs 2.03× over PyTorch eager (off-scale ${\approx}0.88\text{ ms}$; 1.71× A100-SXM4), and tracks `Triton Grouped` (0.99× H100 / 0.97× A100) and `CUTLASS Grouped` (0.91× H100 / 0.89× A100).

### 5.5 Production Baseline Summary, Scope Boundaries, and Threats to Validity

To separate pure layout synthesis efficiency from orthogonal schedule optimizations (persistent cluster CTAs, warp specialization), Table 10 consolidates *(a) isolated layout gain* under identical tiles/schedules alongside *(b) ratios against the strongest production libraries* across all physical GPU workloads detailed in Sections 5.1–5.4.

**Table 10: Dual Evaluation Across Physical GPU Workloads: (a) Isolated Layout Gain Under Identical Tile/Schedule vs. (b) Ratio Against Strongest Production Baselines.**

| **Workload (Physical GPU)** | **Metric** | **(a) Isolated Layout Benefit (Matched Tile/Schedule)** | **(b) Ratio vs. Best Production Baselines** | **Verification / Scope Note** |
| :--- | :--- | :--- | :--- | :--- |
| **`Exp 6A` FP16 GEMM** (H100 $N{=}8192$) | **516.8 TF**; ($2.128{\pm}0.011\text{ ms}$) | **3.99×** vs. 2-WG `TMA_NONE` (129.6 TF); 1-WG `Swz128` vs. `Pad72`: +10.8% (4 K), $\mathbf{-4.5}$% (8 K H100) | **1.03–1.05×** matched `CUTLASS 128x128` (502.1; 492.9 $[1.04, 1.06]$; 0.96–1.05× on 1–8 K); 0.90–0.91× `128x256`; **0.69×** `cuBLAS` | `FP64` rel. $\le 1.12{\times}10^{-5}$ ($1.54{\times}10^{-5}$ A100); 0.0 `Pad72`/`Swz128` diff |
| **`Exp 6B` FlashAttn** (H100 $L{=}4096$) | **260.9 TF**; ($1.053{\pm}0.004\text{ ms}$) | **5.19×** vs. `Unpad` (50.3 TF); +26.4% vs. `Pad72` (3.68× L2 sec.) | **1.98×** `PyTorch MemEff` (131.5); 0.84× `FA-2` (312.0); 0.78× `Triton`; **0.49×** `cuDNN` | `FP64` rel. $\le 2.52{\times}10^{-4}$ ($\le 4.8{\times}10^{-6}$ PyTorch); 0.0 `Pad72`/`Swz128` diff |
| **`Exp 3` Cold W4A16** ($D{=}8192, M{=}1$) | **596.8 GB/s**; (H100) | **+6.0%–11.6%** vs. `Marlin-T` ($D{\ge}4\text{K}$; +2.3–11.6% 1..8 K; -12.2% L1 sec.) | 25.6%–29.9% stream peak; **2.10–2.15×** `Triton` A100/H100 (0.80× T4 8 K); 0.41× `Marlin` A100; 0.47× `int4pack` | `FP64` rel. $\le 2.04{\times}10^{-7}$; SIMT cache/L1-sector co-locality only |
| **`Exp 7` HNF Conv** ($H{=}[4,6], [2,1]$) | **17.0 / 16.6 MiB**,; 0–0.017 ms | **1.88×** (`7a`) & **3.37×** (`7b`) less mem vs. `Im2Col`; `7a` pack 2.10×, `7b` 0 ms | `7a`: $1.03 / 0.93 / 0.89\times$ dir. & $0.95 / 0.82 / 0.68\times$ `im2col_cuBLAS`; `7b` (H100): 34.67 TF (0.88× dir., 0.70× `cuBLAS`) | `7a` cuts DRAM rd 31.6% (8.64 vs. 12.63 MB) at ALU cost |
| **`Exp 8` E2E MoE** (Top-2 Zipf) | **0.408–0.464 ms**; (H100) | Beats `Always-Unp` 1.15× ($[1.14, 1.16]$); matches `Always-HB` at $B{\ge}128$ (0.97× ovr.) | A100/H100 ($B{\ge}64$): **1.86×** PyTorch, **0.98×** `Triton` ($[0.97, 0.99]$), **0.90×** `CUTLASS Grp.` ($[0.89, 0.91]$) | `err` $\le 1.95{\times}10^{-3}$; T4 `FP32` 1.08× `CUTLASS`, 0.85× `cuBLAS` |

### Technical Scope Boundaries

Four boundaries delimit our claims:

1. *Warp-specialized clusters and Blackwell `TMEM`:* Closing the remaining gap to vendor `cuBLAS` (516.8 vs. 751.7 TF), `cuDNN SDPA` (260.9 vs. 534.2 TF), `CUTLASS GemmGrouped`, and `int4pack` (596.8 vs. 1,275.3 GB/s) requires fusing capsule/HNF layouts into warp-specialized cluster pipelines, and Blackwell `sm_100` `TMEM` remains unmeasured.
2. *Opaque GPU DRAM mapping and unmeasured NPU/PIM:* `DRAMsim3` assumes a fixed, known mapping under custom 64-bit `16 B`-burst HBM2 and converges under stock `64 B`-burst `FR-FCFS`. Physical GPU DRAM mappings are undocumented and hardware-hashed [42], so `Exp 3` GPU gains reflect cacheline/L1-sector co-locality rather than DRAM row co-residence, and NPU/HBM-PIM silicon is unmeasured.
3. *HBM `FR-FCFS` parity and alignment slack:* Relative to `100%`-dense `Nat-1KB`, capsules pay +1.59% slack and converge by $Q{\ge}8$, focusing gains on row misses (-39%–44%), in-order `16 B` `FIFO` (+3.8–4.8 pp useful), and unadapted `rochr` sharding.
4. *Nonlinear wave inflections:* A100 shows a secondary wave boundary around $M_ e{=}64$–128 (57.9% tail regret), and over-estimating $\hat{M}_ {\mathrm{crit}}$ by $\ge 10$% on `FP16` without clamping triggers a 383.8% cliff at $M_ e{=}8$.

### Threats to Validity

Four methodological threats qualify interpretation: *(a) Unlocked cloud clocks and Modal pool heterogeneity:* Disallowed `nvidia-smi -lgc` clock locking causes 1%–3% drift across unlocked instances, and Modal's `A100-80GB` pool mixed `PCIe` (`Exp 1`–`7`) with `SXM4` (verification rerun `–sec6-probe-only` & `Exp 8`). *(b) Template vs. generated code:* Only `Exp 7a` invokes a compiler-emitted kernel directly, whereas remaining GPU experiments use hand-written CUDA templates parameterized by compiler outputs (Section 4.4). *(c) Simulator parameterization:* Only our custom 64-bit `16 B`-burst `DRAMsim3` config shows large `FIFO` gains over `Nat-1KB`, while stock `64 B`-burst HBM2 compresses that margin; unmodeled `BANK` vs. `PER_BANK` controller differences remain possible. *(d) Zero-network EP64 replay:* Table 9 isolates compute stragglers with 0 ms collective communication, so end-to-end barrier gains in distributed deployments shrink in proportion to network all-to-all latency.

## 6. Conclusion

Framing hyperblocking around a declarative synthesizer (`sim/hb_compiler.py`) yields parity and capacity results—not speedups over tuned libraries—while closing algebraic gaps from 1998. Joint $\mathbb{F}_ 2$ synthesis eliminates the measured `SMEM` bank conflicts on T4, A100, and H100 (`504/33` to `0/0` `ncu`) and clears split-bit `LDS.32` loads with 30% fewer static SIMT-only `LOP3` ops than our median/dense $\mathbb{F}_ 2$ baselines (56 vs. 80; 15% vs. composed `CuTe` at 66), while matching `CuTe<3,2,7>` on microbenchmarks (4.42 vs. 4.46 cycles, where a 3-nonzero `48`-`LOP3` swizzle suffices for `LDS.128`). Lowering to Hopper's hardware `SWIZZLE_128B` descriptor mode (used by `CUTLASS` and extended to non-128B, non-power-of-two, and N-major operands) preserves equal-tile `CUTLASS 3.x` throughput (0.96×–1.05× across $N{\in}\lbrace 1024,4096,8192\rbrace$). Column HNF shrinks 1D strided-conv workspaces 1.88× (`Exp 7a`) and 3.37× (`Exp 7b`); 3-anchor MoE calibration reaches 90.0% ($162/180$) `FP32` accuracy at 1.67% regret (vs. 20.3% `Always-HB`, 29.8% `Always-Unpacked`, and 2.48% hindsight constant) and reaches 0.98× ($[0.97,0.99]$) of grouped `Triton` and 0.90× ($[0.89,0.91]$) of `CUTLASS GemmGrouped` on `FP16` `Exp 8` ($B_ {\mathrm{tok}}{\ge}64$); and $\mathcal{L}_ {\mathrm{mod}}$ avoids modeled mixed-radix conflicts at 0% row-padding via barrel shifts when $B{\mid}\mathrm{ld}$ ($5/6$ configs) and 8.79% total overhead on $(24,4,128)$ when $B{\nmid}\mathrm{ld}$.

In custom 64-bit `16 B`-burst HBM2 simulation, coupled 1 KB capsules lower row misses 39%–44% and lift `FIFO` useful BW +3.8–4.8 pp over `100%`-dense `Nat-1KB` at +1.59% slack (holding 90.54% on 8-ch `rochr` Paged KV vs. 45.27% unadapted or 91.92% `rochr`-aware `Bank-XOR`), while `Row-Aligned Wave-BDL` reuses our 896 B weight tile, plain `Wave-Striped BDL` sees 1.95% vs. 1.73% misses, and `FR-FCFS` converges under stock `64 B`-burst HBM2. Silicon negatives delimit deployment: `Pack+HB` trails `Pack-Unsw` -22% at $N{=}8192$ H100, Hopper `TMA+wgmma` sits at 0.66×–0.72× `cuBLAS`, full-warp stage rotation drops -2.7% to -19.1%, 1-WG FlashAttention trails `FA-2` (0.84×) and `cuDNN` (0.49×), T4 `FP32` MoE trails per-expert `cuBLAS` (0.85×), and `Exp 3` `INT4` trails `int4pack` (0.47×). Across Section 5.5's four boundaries—absent warp-specialized/cluster schedules and `TMEM`, opaque hashed GPU DRAM mappings (making row co-residence simulation-only) and unmeasured NPU/HBM-PIM, HBM `FR-FCFS` convergence ($Q{\ge}8$), and SM-wave inflections—future work targets `wgmma`/Blackwell `TMEM` with sub-tile rotation, implicit-GEMM and fused-MoE lowering, and physical non-power-of-two scratchpad and PIM validation.

---

## Appendix A: Archival Corrections to Original Hyperblocking (1998)

To maintain self-contained archival clarity without detracting from the primary GPU compiler contribution in the main text, this appendix documents four specific algebraic and algorithmic corrections to Moon and Saavedra (`USC-CS-98-671` [44]); items (1)–(2) underlie Sections 4.2–4.3, whereas items (3)–(4) (`LU` and `SOR`) are analytical archival notes neither implemented in `hb_compiler.py` nor evaluated in Section 5:

### A.1 Failure of Rational Column-Subset Inversion

Section 4.2 of [44] mapped an affine reference $H = [[0, 0, 2;\enspace 1, 0, 1]]$ by inverting an independent column subset $\tilde{H} = [[0, 2;\enspace 1, 1]]$ into $D_ {\mathrm{sub}} = \tilde{H}^{-1} = [[-1/2, 1;\enspace 1/2, 0]]$. This breaks in two cases: (a) ambient scans visiting coordinates $(2k{+}1, y_ 2)^T \notin \mathrm{im}(\tilde{H})$ yield half-integers under $D_ {\mathrm{sub}}$, and (b) when $H$ has nonzero dependent columns ($r \lt d$), e.g. $A[2i + 3j]$ ($H{=}[2,3], r{=}1$) or $A[4i+6k,\enspace 2j+2k]$ ($H{=}[[4, 0, 6;\enspace 0, 2, 2]], r{=}2, d{=}3$), subset $\tilde{H}{=}\mathrm{diag}(4,2)$ misses 268 of 332 distinct accessed elements over $i,j,k \in [0,8)$ ($\tilde{H}^{-1}\mathbf{h}_ 2 = [3/2, 1]^T$). Right-unimodular column-HNF Eq. (5) produces $U = [[-1, 0, -3;\enspace -1, 1, -2;\enspace 1, 0, 2]]$ ($\mid \det U\mid {=}1$), $\Lambda = \mathrm{diag}(2,2)$, and $Q = [[2, 0, 3;\enspace 0, 1, 1]]$, mapping all 512 iterations bijectively onto all 332 unique image keys with zero mismatches inside the minimal $36{\times}15 = 540$ Cartesian $\vec{q}$-box over $GL_ 2(\mathbb{Z})$.

### A.2 Swapped Blocked Nest Bounds (Figs. 4 and 5(d) of [44])

Applying canonical HNF ($U{=}[[-1, 1;\enspace 1, 0]]$, $\Lambda{=}\mathrm{diag}(2,1)$, $Q{=}[[0, 1;\enspace 1, 1]]$) yields $\vec{q}{=}[k,\enspace i{+}k]^T$ and the corrected 0-based blocked nest:

$$
\begin{aligned}
 H[ii, kk, i', k'] &\leftarrow A[2(kk T_ k + k'),\enspace ii T_ i + i' + kk T_ k + k'], \cr 
 \text{compute}&\quad f(H[ii, kk, i', k']),
 \end{aligned}
$$

for $0 \le ii \lt \lceil N/T_ i \rceil$, $0 \le kk \lt \lceil N/T_ k \rceil$, $0 \le i' \lt \min(T_ i, N - ii T_ i)$, and $0 \le k' \lt \min(T_ k, N - kk T_ k)$, fixing the swapped $T_ k/T_ i$ loop limits and mixed tile/point subscripts in [44].

### A.3 LU 4-Way Self-Aliasing (Section 5.2 of [44])

*(Analytical archival note only; not implemented in `hb_compiler.py` or evaluated in Section 5.)* Assigning all four concurrently live blocks ($A_ {kk}, A_ {ik}, A_ {kj}, A_ {ij}$) of in-place LU to a shared role ID caused 4-way self-aliasing; assigning distinct role indices $r \in \lbrace 0,1,2,3\rbrace$ under circular Eq. (7) eliminates interference without halving usable local capacity.

### A.4 SOR Skew Interference

*(Analytical archival note only; not implemented in `hb_compiler.py` or evaluated in Section 5.)* Skewing SOR wavefronts induces cross-diagonal collisions; pairing diamond/overlapped halo tiling [1] with per-stage bank rotation preserves unit-stride inner loads within each tile.

## Appendix B: Extended Physical GPU Counter, W4A16, and MoE Sensitivity Data

This appendix provides granular counter breakdowns, `std_ms` noise bounds, `Uniform[-1,1]` error data, and sensitivity sweeps underlying Section 3.4 and Sections 5.1–5.4.

### SIMT Bank Probes and GEMM (`Exp 1A/1C/1D`, `2`)

On `Exp 1A`, minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ reduces transposed `A_stage` cycles 3.42×–3.59× ($16.11{\to}4.49$ T4, $16.06{\to}4.70$ A100, $15.72{\to}4.42$ H100); Eq. (2) predicts `Aligned Pad` ($\kappa{=}4$) at 2.11× vs. 1.80× measured H100 ($7.95/4.42$), 2.05× vs. 1.76× A100, and 2.12× vs. 1.83× T4. On H100 `FP32` SIMT GEMM without pre-packing, `Odd-Pad` (`ld=129`) scalarizes SMEM transfers (`STS.128` $4{\to}0$, `STS` $20{\to}32$, `LDS.128` $128{\to}108$, `LDS` $128{\to}185$), dropping $N{=}2048$ throughput on T4 (3.60 vs. 4.36 TF) and H100 (30.95 vs. 35.70 TF; A100 11.75 vs. 11.67 TF). Static `LOP3` counts scale across `CuTe<3,2,3>` (33), `CuTe<3,2,7>` (48), `Min-nnz GF(2)` (56), composed `CuTe` (66), and `Median`/`Dense GF(2)` (80). All four `Model S/Q`-clean swizzles tie within 4.42–4.45 cycles on `Exp 1A`, while `Min-nnz` trails denser swizzles on E2E $N{=}2048/4096$ SIMT GEMM ($20.33/20.83\text{ TF}$ vs. $21.96/22.58$ median, $21.99/22.60$ dense, and $22.30/22.89\text{ TF}$ composed `CuTe`) due to shift/hoist scheduling. On `Exp 1C` 128 B 3-stage sub-beats, $(3s)\bmod 8$ lifts A100 ($15.74{\to}14.11$ cyc, 1.12×) and H100 ($16.52{\to}14.41$ cyc, 1.15×). On `Exp 2` (`LDS.128` `Model Q`), equal-tiling `Pack+HB` wins at $N{=}1088$ (9.42 vs. $8.98/8.64\text{ TF}$ A100; 16.59 vs. $15.41/15.98\text{ TF}$ H100), whereas at $N{=}8192$ `Pack-Unsw` leads (40.01 e2e vs. 31.14 TF H100, $\pm 0.027\text{ ms}$, -22.2%; shifted +0.5%–+0.7% from 39.72 vs. 30.98 TF in an earlier Modal run under unlocked boost clocks) as inner-loop XOR plus panel-stage indexing raises static `LOP3` ops from 12 to 58.

### Cold-L2 `INT4` W4A16 Sector Counters (`Exp 3`)

At the stream peaks in Section 5.3 (`M=16,384` T4 / `32,768` A100, H100), `ncu` confirms an identical -12.23% L1 sector drop ($136{,}839{,}168{\to}120{,}098{,}816$) across all three GPUs; $D{\in}\lbrace 1024..8192\rbrace$ capsule gains over `Marlin-T` span +2.3% (1 K H100) to +11.6% (4 K T4; Table 11).

### Tensor-Core and HNF Raw Counters (`Exp 5a`, `6A/6B`, `7a/7b`)

On Hopper `Exp 5a`, `UTMALDG` `SWIZZLE_128B` preserves producer latency (609.0 cyc) while clearing $119{\to}0$ `ncu` gather conflicts. Under `Pad72` in `Exp 6A` ($N{=}4096$) and `Exp 6B` ($L{=}4096$), 128 B sector straddling raises LSU global load sectors 1.125× (1,179,648 vs. 1,048,576 GEMM; 626,688 vs. 557,056 Attn) and L2 read sectors on A100 (1,572,864 vs. 1,048,576; 835,584 vs. 557,056) and H100 (1,513,384 vs. 655,112; 771,188 vs. 209,528) at equal DRAM bytes (4.21 / 2.11 MB) and $0.00\text{e+}00$ diff vs. `Swz128`. On `Exp 7a` ($H{=}[4,6]$), `hnf_gf2` shows $0.2819 / 0.0025 / 0.0023\text{ ms}$ SDs (T4/A100/H100), 8.64 vs. 12.63 MB contraction DRAM reads (`im2col_gf2`), and 92,650 vs. 1,835,008 `st` conflicts (`direct_unswizzled`); on `Exp 7b` ($Q{=}133$), HNF runs 34.67 TF ($1.734\pm 0.002\text{ ms}$ warm, $1.732\pm 0.005\text{ ms}$ cold) vs. 39.38 TF ($1.527\pm 0.008\text{ ms}$) direct, 41.51 TF ($1.449\pm 0.002\text{ ms}$) `im2col_gf2`, and 49.20 TF ($1.222\pm 0.001\text{ ms}$) `im2col_cublas`.

### MoE Per-Batch Latencies and Sensitivity (`Exp 4`, `6C`, `8`)

Table 12 details $\gamma$ perturbations and multi-tile oracles (`Exp 4/6C` strict-win counts in Section 5.4). On `Exp 8` ($B_ {\mathrm{tok}}{\in}[64,1024]$ warm medians): `A100-SXM4` ($\hat{M}_ {\mathrm{crit}}{=}8$) `Guided` runs $0.474\pm 0.021, 0.416\pm 0.023, 0.404\pm 0.027, 0.460\pm 0.014, 0.703\pm 0.004\text{ ms}$ vs. `Triton` 0.399–0.705, `CUTLASS Grp.` 0.368–0.659, and `Always-Unp` 0.453–1.065 ms; `H100` ($\hat{M}_ {\mathrm{crit}}{=}8$) `Guided` runs $0.444\pm 0.008, 0.408\pm 0.007, 0.423\pm 0.007, 0.433\pm 0.010, 0.464\pm 0.019\text{ ms}$ vs. `Triton` 0.423–0.436 and `CUTLASS Grp.` 0.388–0.397 ms; and `T4 FP32` ($\hat{M}_ {\mathrm{crit}}{=}48$, 16..1024) `Guided` (1.425,1.683,2.216,3.487,6.242,10.895,22.696 ms) beats `Always-Unp` (1.168×), `Always-HB` (1.201×), and `CUTLASS Grp.` (1.285×), trailing per-expert `cuBLAS` at 0.849× ($B_ {\mathrm{tok}}{\ge}64$).

**Table 11: Measured Cold-L2 Quantized `INT4` W4A16 GEMV/GEMM ($D \in \lbrace 4096, 8192\rbrace$, $M \in \lbrace 1, 16\rbrace$; Bandwidth in GB/s, plus `Capsule` Latency ± SD in ms and % Measured Stream Peak).**

| **GPU** | **$D$ / $M$** | **Sep. SIMT** | **Marlin-T** | **Capsule** | **Cap. ms ± SD (% Pk)** | **Iso. Gain** | **Triton** | **`int4pack`** | **Off. Marlin** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| T4 | $4096 / M{=}1$ | 67.1 | 67.2 | **75.0** | $0.504\pm 0.007$ (26.8%) | +11.6% | 61.6 | – | – |
|  | $8192 / M{=}1$ | 67.6 | 67.6 | **71.7** | $1.053\pm 0.010$ (25.6%) | +6.0% | 89.6 (16: 74.6) | – | – |
| A100 | $4096 / M{=}1$ | 313.7 | 315.1 | **347.8** | $0.217\pm 0.001$ (25.9%) | +10.4% | 91.2 (16: 79.4) | 418.9 (188.1) | 352.0 (337.9) |
|  | $8192 / M{=}1$ | 320.6 | 321.3 | **357.9** | $0.422\pm 0.001$ (26.7%) | +11.4% | 170.7 (16: 141.8) | 837.8 (273.1) | **866.5** (866.5) |
| H100 | $4096 / M{=}1$ | 519.4 | 523.1 | **574.3** | $0.132\pm 0.000$ (28.7%) | +9.8% | 141.7 (16: 105.9) | 624.8 (323.7) | `Xid 13` (`sm_80`) |
|  | $8192 / M{=}1$ | 532.7 | 535.5 | **596.8** | $0.253\pm 0.000$ (29.9%) | +11.4% | 277.4 (16: 225.6) | **1275.3** (433.7) | `Xid 13` (`sm_80`) |

**Table 12: Measured $M_ {\mathrm{crit}}$ Threshold Perturbation Sensitivity ($\gamma \cdot \hat{M}_ {\mathrm{crit}}$, 2-Tile Oracle Across 300 Unseen Points and 180 `FP32` Points) and `Exp 4` Multi-Tile Evaluation (3-Tile and 5-Variant Oracles Across All 24 Shapes/GPU).**

| $\boldsymbol{\gamma}$ | **All-300 Acc.** | **Mean Reg.** | **p95 Reg.** | **Max Reg.** | **FP32-180 Acc.** | **FP32 Mean** | **FP32 p95** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.50 | 262/300 (87.3%) | 2.58% | 21.41% | 58.61% | 142/180 (78.9%) | 4.30% | 27.15% |
| 0.75 | 274/300 (91.3%) | 1.39% | 10.68% | 57.94% | 154/180 (85.6%) | 2.31% | 15.64% |
| 0.90 | **282/300 (94.0%)** | **1.00%** | **1.79%** | 57.94% | **162/180 (90.0%)** | **1.67%** | **10.77%** |
| **1.00** | **282/300 (94.0%)** | **1.00%** | **1.79%** | 57.94% | **162/180 (90.0%)** | **1.67%** | **10.77%** |
| 1.10 | 266/300 (88.7%) | 7.13% | 18.85% | 383.78% | 154/180 (85.6%) | 2.30% | 17.72% |
| 1.25 | 264/300 (88.0%) | 7.22% | 18.85% | 383.78% | 152/180 (84.4%) | 2.46% | 17.72% |
| 1.50 | 260/300 (86.7%) | 7.89% | 28.40% | 383.78% | 148/180 (82.2%) | 3.57% | 21.54% |
| 2.00 | 260/300 (86.7%) | 7.50% | 19.95% | 383.78% | 148/180 (82.2%) | 2.93% | 18.34% |
| Exp 4 Multi-Tile Choice (24 shapes/GPU across $\lbrace 16{\times}64, 64{\times}64, 128{\times}128\rbrace$; 3-tile & 5-variant oracles): |  |  |  |  |  |  |  |
| **Device** |  | **16x64 Wins** | **64x64 Wins** | **128x128 Wins** | **Pad-128 Slowdown** | **3-Tile Oracle Reg.** | **5-Var. Reg.** |
| T4 (`sm_75`) |  | 7 / 24 | 15 / 24 | 2 / 24 | 2.43× | 1.86% | 1.86% |
| A100 (`sm_80`) |  | 20 / 24 | 4 / 24 | 0 / 24 | 4.46× | 0.52% | 0.63% |
| H100 (`sm_90a`) |  | 17 / 24 | 7 / 24 | 0 / 24 | 3.17× | **0.01%** | **0.01%** |

## Appendix C: JEDEC HBM2 `DRAMsim3` Schedule, Layout, and Queue-Depth Ablations

Table 13 isolates DRAM wave interleaving from capsule layout ($D{=}4096$ `INT4`, $L{=}4096$ KV) and sweeps reorder queue depth $Q{\in}\lbrace 1..32\rbrace$ ($Q{=}1$ equals `FIFO`). Under sequential issue, capsules cut `ACT`/`PRE` 17.0% (`FIFO`: 4,222 vs. 5,086) and 14.9% (`FR-FCFS`: 4,259 vs. 5,006), lifting BW $75.67{\to}79.63$% raw ($74.49{\to}78.39$% useful at 98.44% bus efficiency). 16-bank wave interleaving recovers separate-BDL `FR-FCFS` ($75.67{\to}88.88$% raw; $74.49{\to}87.49$% useful), after which capsules add +2.11 pp raw (+2.08 pp useful) under `FR-FCFS` and +9.58 pp (+9.43 pp useful) under `FIFO`. Conversely, enabling 16-bank interleaving for `Capsule HT` under `FR-FCFS` raises misses $1.61{\to}1.95$% ($4{,}259{\to}5{,}176$ `ACT`s, slightly above `Wave-Striped BDL+16-Bank`'s 1.88%, 4,969 `ACT`s) because periodic all-bank refreshes (73 `REF` at `tREFI=3900`) close all 16 open rows while `FR-FCFS` already reorders within `BDL` bursts. On KV, $\lbrace 0..7\rbrace /\lbrace 8..15\rbrace$ interleaving jumps $39.41{\to}81.88$% (`FIFO`) and $49.32{\to}91.06$% (`FR-FCFS`). Capsule `INT4` leads peak at $Q{=}1$ (78.73%/77.59% vs. 73.73% `Nat-1KB`) and converge by $Q{\ge}8$ (and under stock 64 B-burst HBM2 in Section 5.3: 4,096 vs. 6,048 `ACT`s under 1 KB `FIFO`).

**Table 13: Simulated Schedule-vs.-Layout Ablations ($D{=}4096$ `INT4` GEMV, $L{=}4096$ Paged KV) and Queue-Depth Sweep ($Q{\in}\lbrace 1..32\rbrace$, 1-Ch 64-Bit `16 B`-Burst HBM2). All 64-burst GEMV fetches carry 98.44% useful payload efficiency.**

| **Layout × Schedule** | **Policy** | **Cycles** | **Miss (%)** | **ACT Cmds** | **Raw BW (%)** | **Alloc./Bus (%)** | **Use. BW (%)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Separate BDL + Sequential | `FIFO` / `FR-FCFS` | 661,357 / 346,441 | 1.93 / 1.91 | 5,086 / 5,006 | 39.64 / 75.67 | 100.0 / 98.44 | 39.02 / 74.49 |
| Capsule HT + Sequential | `FIFO` / `FR-FCFS` | 645,275 / 329,186 | 1.61 / 1.61 | 4,222 / 4,259 | 40.63 / 79.63 | 98.44 / 98.44 | 40.00 / 78.39 |
| Wave-Striped BDL + 16-Bank | `FIFO` / `FR-FCFS` | 379,073 / 294,952 | 1.95 / 1.88 | 5,125 / 4,969 | 69.15 / 88.88 | 100.0 / 98.44 | 68.07 / 87.49 |
| **Capsule HT + 16-Bank** | `FIFO` / `FR-FCFS` | **332,984** / **288,104** | **1.73** / 1.95 | **4,682** / 5,176 | **78.73** / **90.99** | 98.44 / 98.44 | **77.50** / **89.57** |
| KV: Bank-Part. Seq. | `FIFO` / `FR-FCFS` | 1,330,358 / 1,062,947 | 1.60 / 1.65 | 8,528 / 8,700 | 39.41 / 49.32 | 100.0 / 100.0 | 39.41 / 49.32 |
| **KV: Bank-Part. Pipe.** | `FIFO` / `FR-FCFS` | **640,345** / **575,782** | 2.03 / 1.97 | 10,656 / 10,415 | **81.88** / **91.06** | **100.0 / 100.0** | **81.88** / **91.06** |

1-Ch `FR-FCFS` Reorder Queue-Depth Sweep $Q$ (% Raw Peak BW; $Q{=}1$ corresponds to `FIFO`):

| **$Q$** | **Wave-BDL** | **Nat-1KB BDL** | **Coupled HT (64b)** | **Coupled (63b use.)** | **KV Bank-XOR 1 KB** | **KV Bank-Part. HT** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 69.15 | 73.73 | **78.73** | 77.59 | 75.62 | **81.88** |
| 2 | 78.77 | 75.95 | 79.86 | **79.87** | 83.63 | **84.06** |
| 4 | 83.43 | 82.36 | **85.38** | 85.00 | **86.86** | 86.51 |
| 8 | 88.13 | **88.70** | 88.47 | 88.63 | **91.17** | 88.98 |
| 16 | 88.69 | 89.15 | 89.67 | **89.76** | **91.75** | 89.87 |
| 32 | 88.88 | 89.86 | **90.99** | 90.88 | **91.93** | 91.06 |

## Appendix D: Artifact and Script-to-Table Reproducibility Map

Table 14 maps quantitative tables and figures to scripts, JSON artifacts, and flags under `sim/` ([https://github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking) is private during review).

**Table 14: Script-to-Table and Figure Reproducibility Map (`sim/`).**

| **Paper Target** | **Primary Generator Script** | **Output Artifact(s)** | **Key Flags / Command Notes** |
| :--- | :--- | :--- | :--- |
| Codegen | `sim/hb_compiler.py` | `sim/generated_hb_kernels.cuh` | `python3 sim/hb_compiler.py –self-test` |
| Tables 4, 6, 8, 9, 12 | `sim/hyperblocking_sim.py` | `sim/results_summary.json` | Replays `EP64` & fits $\hat{M}_ {\mathrm{crit}}$, $\gamma$-sweep, $\mathcal{L}_ {\mathrm{mod}}$ |
| Tables 4, 5, 10, 11 | `sim/cuda_silicon_bench.cu`, `sim/run_modal_gpu.py` | `sim/silicon_results_\t4,a100,h100\.json` | `–sec6-probe-only` (`FP64` checks, `CUTLASS` SD, `Exp 8`); `-DHOST_SELF_TEST` (13 checks) |
| Prod. baselines (`Exp 6/8`) | `sim/bench_production_baselines.py` | Embedded in `silicon_results_*.json` | `–sec6-only` for standalone `CUTLASS` & `Exp 8`; `ncu –clock-control none` |
| Tables 7, 13 | `sim/run_dramsim3_validation.py` | `sim/dramsim3_results.json` | Clones `DRAMsim3` with `hbm2_pim_*.ini`; sweeps $Q{\in}\lbrace 1..32\rbrace$ & 64 B-burst check |
| Figures 1–4 | `sim/plot_figures.py` | `figures/fig\1..4\_*.\eps,pdf,png\` | Reads all JSON artifacts; renders EPS + Ghostscript PDF/PNG |

## Acknowledgments

Consistent with ACM's Policy on Authorship, Antigravity (Google DeepMind) assisted with algebraic derivations, CUDA/`DRAMsim3` benchmarks, compiler automation, plotting, verification scripts, and manuscript drafting. The author reviewed all generated code and analytical claims, executed all experiments, and takes full responsibility for this paper. Quantitative table and figure metrics are checked by `sim/` (Python self-tests `hb_compiler.py –self-test`, 13 `HOST_SELF_TEST` checks, `DRAMsim3` traces, `FP64` parity, plus `cuBLAS`, PyTorch, `CUTLASS`, `Triton`, `FA-2`, `IST-DASLab/marlin`, `cuobjdump`, and `ncu` checks); those scripts do not independently validate unmeasured NPU/`HBM-PIM`/HBM3e projections, GPU DRAM row co-residence, zero-network `EP64` bounds, unimplemented `LU`/`SOR` notes in Appendix A(3)–(4), or manual prose transcription across drafts.

---

## References

[1] Vinay Bandishti, Irshad Pananilath, and Uday Bondhugula. 2012. Tiling Stencil Computations to Maximize Parallelism. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*. 40:1–40:11. [doi:10.1109/SC.2012.107](https://doi.org/10.1109/SC.2012.107)

[2] Muthu Manikandan Baskaran, Uday Bondhugula, Sriram Krishnamoorthy, J. Ramanujam, Atanas Rountev, and Ponnuswamy Sadayappan. 2008. A Compiler Framework for Optimization of Affine Loop Nests for GPGPUs. In *Proceedings of the 22nd Annual International Conference on Supercomputing (ICS)*. 225–234. [doi:10.1145/1375527.1375562](https://doi.org/10.1145/1375527.1375562)

[3] Jeff Bilmes, Krste Asanović, Chee-Whye Chin, and Jim Demmel. 1997. Optimizing Matrix Multiply Using PHiPAC: A Portable, High-Performance, ANSI C Coding Methodology. In *Proceedings of the 11th International Conference on Supercomputing (ICS)*. 340–347. [doi:10.1145/263580.263662](https://doi.org/10.1145/263580.263662)

[4] Uday Bondhugula. 2020. High Performance Code Generation in MLIR: An Early Case Study with GEMM. *arXiv preprint arXiv:2003.00532* (2020). [doi:10.48550/arXiv.2003.00532](https://doi.org/10.48550/arXiv.2003.00532)

[5] Uday Bondhugula, Albert Hartono, J. Ramanujam, and P. Sadayappan. 2008. A Practical Automatic Polyhedral Parallelizer and Locality Optimizer. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*. 101–113. [doi:10.1145/1375581.1375595](https://doi.org/10.1145/1375581.1375595)

[6] Christin David Bose, Cesar Avalos Baddouh, Junrui Pan, and Timothy G. Rogers. 2026. When and Why to Use TMA: A Workload-Grounded Characterization of Tensor Memory Acceleration on NVIDIA Hopper GPUs. *arXiv preprint arXiv:2610.34907* (2026). [doi:10.48550/arXiv.2610.34907](https://doi.org/10.48550/arXiv.2610.34907)

[7] Paul Budnik and David J. Kuck. 1971. The Organization and Use of Parallel Memories. *IEEE Trans. Comput.* C-20, 12 (1971), 1566–1569. [doi:10.1109/T-C.1971.223171](https://doi.org/10.1109/T-C.1971.223171)

[8] Steve Carr, Kathryn S. McKinley, and Chau-Wen Tseng. 1994. Compiler Optimizations for Improving Data Locality. In *Proceedings of the Sixth International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*. 252–262. [doi:10.1145/195473.195557](https://doi.org/10.1145/195473.195557)

[9] Siddhartha Chatterjee, Vibhor V. Jain, Alvin R. Lebeck, Shyam Mundhra, and Mithuna Thottethodi. 1999. Nonlinear Array Layouts for Hierarchical Memory Systems. In *Proceedings of the 13th International Conference on Supercomputing (ICS)*. 444–453. [doi:10.1145/305138.305231](https://doi.org/10.1145/305138.305231)

[10] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Meghan Cowan, Haichen Shen, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. 2018. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. In *Proceedings of the 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*. 578–594. [doi:10.48550/arXiv.1802.04799](https://doi.org/10.48550/arXiv.1802.04799) arXiv:1802.04799.

[11] Stephanie Coleman and Kathryn S. McKinley. 1995. Tile Size Selection Using Cache Organization and Data Layout. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*. 279–290. [doi:10.1145/207110.207162](https://doi.org/10.1145/207110.207162)

[12] Minyu Cui, Anna Wingkvist, and Morgan Ericsson. 2026. Fine-grained Computation-Communication Overlap via Tile-level Signaling and Scheduling for Mixture-of-Experts. In *Proceedings of the 55th International Conference on Parallel Processing (ICPP)*. [doi:10.1145/3832810.3832907](https://doi.org/10.1145/3832810.3832907)

[13] Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Y. Wu, Zhenda Xie, Y. K. Li, Panpan Huang, Fuli Luo, Chong Ruan, and Zhifang Sui. 2024. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. In *Proceedings of the Association for Computational Linguistics (ACL)*. [doi:10.48550/arXiv.2401.06066](https://doi.org/10.48550/arXiv.2401.06066) arXiv:2401.06066.

[14] Tri Dao. 2024. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. In *International Conference on Learning Representations (ICLR)*. [doi:10.48550/arXiv.2307.08691](https://doi.org/10.48550/arXiv.2307.08691) arXiv:2307.08691.

[15] Alain Darte, Robert Schreiber, and Gilles Villard. 2005. Lattice-Based Memory Allocation. *IEEE Trans. Comput.* 54, 10 (2005), 1242–1257. [doi:10.1109/TC.2005.195](https://doi.org/10.1109/TC.2005.195)

[16] Karim Esseghir. 1993. *Improving Data Locality for Caches*. Master's thesis. Department of Computer Science, Rice University. <https://hdl.handle.net/1911/17049>

[17] Jean-Marc Frailong, William Jalby, and Jacques Lenfant. 1985. XOR-Schemes: A Flexible Data Organization in Parallel Memories. In *Proceedings of the International Conference on Parallel Processing (ICPP)*. 276–283.

[18] Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. 2025. MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models. In *Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)*. 239–251. [doi:10.1145/3710848.3710871](https://doi.org/10.1145/3710848.3710871)

[19] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia. 2023. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. In *Proceedings of Machine Learning and Systems (MLSys)*. [doi:10.48550/arXiv.2211.15841](https://doi.org/10.48550/arXiv.2211.15841) arXiv:2211.15841.

[20] Roman Gareev, Tobias Grosser, and Michael Kruse. 2018. High-Performance Generalized Tensor Operations: A Polyhedral Approach. *ACM Transactions on Architecture and Code Optimization* 15, 3 (2018), 34:1–34:27. [doi:10.1145/3235029](https://doi.org/10.1145/3235029)

[21] Georgi Gerganov. 2023. llama.cpp: LLM Inference in C/C++. <https://github.com/ggml-org/llama.cpp>.

[22] Kazushige Goto and Robert A. van de Geijn. 2008. Anatomy of High-Performance Matrix Multiplication. *ACM Trans. Math. Software* 34, 3 (2008), 12:1–12:25. [doi:10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053)

[23] David T. Harper, III and J. R. Jump. 1987. Vector Access Performance in Parallel Memories Using a Skewed Storage Scheme. *IEEE Trans. Comput.* C-36, 12 (1987), 1440–1449. [doi:10.1109/TC.1987.5009496](https://doi.org/10.1109/TC.1987.5009496)

[24] Mark D. Hill and Alan Jay Smith. 1989. Evaluating Associativity in CPU Caches. *IEEE Trans. Comput.* 38, 12 (1989), 1612–1630. [doi:10.1109/12.40842](https://doi.org/10.1109/12.40842)

[25] Adrian Horga, Ahmed Rezine, Sudipta Chattopadhyay, Petru Eles, and Zebo Peng. 2022. Symbolic identification of shared memory based bank conflicts for GPUs. *Journal of Systems Architecture* 127 (2022), 102518. [doi:10.1016/j.sysarc.2022.102518](https://doi.org/10.1016/j.sysarc.2022.102518)

[26] Changho Hwang, Wei Cui, Yifan Xiong, Ziyue Yang, Ze Liu, Han Hu, Zilong Wang, Rafael Salas, Jithin Jose, Prabhat Ram, Joe Chau, Peng Cheng, Fan Yang, Mao Yang, and Yongqiang Xiong. 2023. Tutel: Adaptive Mixture-of-Experts at Scale. In *Proceedings of Machine Learning and Systems (MLSys)*, Vol. 5. 269–287. [doi:10.48550/arXiv.2206.03382](https://doi.org/10.48550/arXiv.2206.03382)

[27] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. 2024. Mixtral of Experts. *arXiv preprint arXiv:2401.04088* (2024). [doi:10.48550/arXiv.2401.04088](https://doi.org/10.48550/arXiv.2401.04088)

[28] Yongchan Jung, Shafayat Mowla Anik, Byeong Kil Lee, and Jeeho Ryoo. 2026. RH+: Row-Hit-Optimized Scheduling for PIM-based LLM Inference. *arXiv preprint arXiv:2606.05511* (2026). [doi:10.48550/arXiv.2606.05511](https://doi.org/10.48550/arXiv.2606.05511)

[29] Ravindran Kannan and Achim Bachem. 1979. Polynomial Algorithms for Computing the Smith and Hermite Normal Forms of an Integer Matrix. *SIAM J. Comput.* 8, 4 (1979), 499–507. [doi:10.1137/0208040](https://doi.org/10.1137/0208040)

[30] Hangyeol Kim, Sanghyun Lee, Teokkyu Suh, and Joo-Young Kim. 2026. PATTON: Enabling Commodity PIM for Production LLM Serving. *arXiv preprint arXiv:2609.11392* (2026). [doi:10.48550/arXiv.2609.11392](https://doi.org/10.48550/arXiv.2609.11392)

[31] David J. Kuck and Richard A. Stokes. 1982. The Burroughs Scientific Processor (BSP). *IEEE Trans. Comput.* C-31, 5 (1982), 363–376. [doi:10.1109/TC.1982.1676014](https://doi.org/10.1109/TC.1982.1676014)

[32] Hyoukjun Kwon, Prasanth Chatarasi, Michael Pellauer, Angshuman Parashar, Vivek Sarkar, and Tushar Krishna. 2019. Understanding Reuse, Performance, and Hardware Cost of DNN Dataflows: A Data-Centric Approach. In *Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO)*. 754–768. [doi:10.1145/3352460.3358252](https://doi.org/10.1145/3352460.3358252)

[33] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*. 611–626. [doi:10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165)

[34] Young-Cheon Kwon, Suk Han Lee, Jaehoon Lee, Sang-Hyuk Kwon, Je Min Ryu, Jong-Pil Son, O Seongil, Hak-Soo Yu, Haesuk Lee, Soo Young Kim, Youngmin Cho, Jin Guk Kim, Jongyoon Choi, Hyun-Sung Shin, Jin Kim, BengSeng Phuah, HyoungMin Kim, Myeong Jun Song, Ahn Choi, Daeyoung Kim, SooYoung Kim, Eun-Bong Kim, David Wang, Shinhaeng Kang, Yuhwan Ro, Seungwoo Seo, Jinsu Song, Jaeyoun Youn, Kyomin Sohn, and Nam Sung Kim. 2021. A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications. In *IEEE International Solid-State Circuits Conference (ISSCC)*. 350–352. [doi:10.1109/ISSCC42613.2021.9365862](https://doi.org/10.1109/ISSCC42613.2021.9365862)

[35] Monica S. Lam, Edward E. Rothberg, and Michael E. Wolf. 1991. The Cache Performance and Optimizations of Blocked Algorithms. In *Proceedings of the Fourth International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*. 63–74. [doi:10.1145/106972.106981](https://doi.org/10.1145/106972.106981)

[36] Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques A. Pienaar, River Riddle, Tatiana Shpeisman, Nicolas Vasilache, and Oleksandr Zinenko. 2021. MLIR: Scaling Compiler Infrastructure for Domain Specific Computation. In *Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization (CGO)*. 2–14. [doi:10.1109/CGO51591.2021.9370308](https://doi.org/10.1109/CGO51591.2021.9370308)

[37] Duncan H. Lawrie. 1975. Access and Alignment of Data in an Array Processor. *IEEE Trans. Comput.* C-24, 12 (1975), 1145–1155. [doi:10.1109/T-C.1975.224157](https://doi.org/10.1109/T-C.1975.224157)

[38] Duncan H. Lawrie and Chandra R. Vora. 1982. The Prime Memory System for Array Access. *IEEE Trans. Comput.* C-31, 5 (1982), 435–442. [doi:10.1109/TC.1982.1676020](https://doi.org/10.1109/TC.1982.1676020)

[39] Vincent Lefebvre and Paul Feautrier. 1998. Automatic Storage Management for Parallel Programs. *Parallel Comput.* 24, 3–4 (1998), 649–671. [doi:10.1016/S0167-8191(98)00029-5](https://doi.org/10.1016/S0167-8191(98)00029-5)

[40] Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. 2020. DRAMsim3: A Cycle-Accurate, Thermal-Capable DRAM Simulator. *IEEE Computer Architecture Letters* 19, 2 (2020), 106–109. [doi:10.1109/LCA.2020.2973991](https://doi.org/10.1109/LCA.2020.2973991)

[41] Wei Li and Keshav Pingali. 1993. Access Normalization: Loop Restructuring for NUMA Computers. *ACM Transactions on Computer Systems* 11, 4 (1993), 353–375. [doi:10.1145/161568.161599](https://doi.org/10.1145/161568.161599)

[42] Yuxi Liu, Xia Zhao, Magnus Jahre, Zhenlin Wang, Xiaolin Wang, Yingwei Luo, and Lieven Eeckhout. 2018. Get Out of the Valley: Power-Efficient Address Mapping for GPUs. In *Proceedings of the 45th Annual International Symposium on Computer Architecture (ISCA)*. 166–179. [doi:10.1109/ISCA.2018.00024](https://doi.org/10.1109/ISCA.2018.00024)

[43] Zhiwen Mo, Yu Cheng, Lei Wang, Zhengju Tang, Lei Xu, Guoyu Li, Yuqi Dong, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, Luo Mai, Zhi Yang, Wayne Luk, and Hongxiang Fan. 2026. TileSight: A First-Principles Tile-Centric Analytical GPU Performance Model from Cores to Clusters. *arXiv preprint arXiv:2607.22432* (2026). [doi:10.48550/arXiv.2607.22432](https://doi.org/10.48550/arXiv.2607.22432)

[44] Sungdo Moon and Rafael H. Saavedra. 1998. *Hyperblocking: A Data Reorganization Method to Eliminate Cache Conflicts in Tiled Loop Nests*. Technical Report USC–CS–98–671. Computer Science Department, University of Southern California, Los Angeles, CA.

[45] Lenore M. Mullin. 2026. Machine Shape and Hierarchical Blocking: A Mathematics of Arrays Formalization, with an Open Problem in Hierarchical Shape Occupancy. *arXiv preprint arXiv:2608.10119* (2026). [doi:10.48550/arXiv.2608.10119](https://doi.org/10.48550/arXiv.2608.10119)

[46] Angshuman Parashar, Priyanka Raina, Yakun Sophia Shao, Yu-Hsin Chen, Victor A. Ying, Anurag Mukkara, Rangharajan Venkatesan, Brucek Khailany, Stephen W. Keckler, and Joel S. Emer. 2019. Timeloop: A Systematic Approach to DNN Accelerator Evaluation. In *IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*. 304–315. [doi:10.1109/ISPASS.2019.00042](https://doi.org/10.1109/ISPASS.2019.00042)

[47] Jaehyun Park, Jaewan Choi, Kwanhee Kyung, Michael Jaemin Kim, Yongsuk Kwon, Nam Sung Kim, and Jung Ho Ahn. 2024. AttAcc! Unleashing the Power of PIM for Batched Transformer-Based Generative Model Inference. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*. 103–119. [doi:10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422)

[48] Neungsoo Park, Bo Hong, and Viktor K. Prasanna. 2003. Tiling, Block Data Layout, and Memory Hierarchy Performance. *IEEE Transactions on Parallel and Distributed Systems* 14, 7 (2003), 640–654. [doi:10.1109/TPDS.2003.1214317](https://doi.org/10.1109/TPDS.2003.1214317)

[49] B. Ramakrishna Rau. 1991. Pseudo-Randomly Interleaved Memory. In *Proceedings of the 18th Annual International Symposium on Computer Architecture (ISCA)*. 74–83. [doi:10.1145/115953.115961](https://doi.org/10.1145/115953.115961)

[50] Gabriel Rivera and Chau-Wen Tseng. 1998. Data Transformations for Eliminating Conflict Misses. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*. 38–49. [doi:10.1145/277650.277661](https://doi.org/10.1145/277650.277661)

[51] Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger, Kristof Denolf, et al. 2023. Microscaling Data Formats for Deep Learning. *arXiv preprint arXiv:2310.10537* (2023). [doi:10.48550/arXiv.2310.10537](https://doi.org/10.48550/arXiv.2310.10537)

[52] Amjad Saab. 2026. Every Expert Counts: ExactMoE for Memory-Efficient W4A16 Inference. *arXiv preprint arXiv:2608.15383* (2026). [doi:10.48550/arXiv.2608.15383](https://doi.org/10.48550/arXiv.2608.15383)

[53] Alexander Schrijver. 1986. *Theory of Linear and Integer Programming*. John Wiley & Sons, Chichester, UK. ISBN 978-0-471-90854-8

[54] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. In *Advances in Neural Information Processing Systems (NeurIPS)*. [doi:10.48550/arXiv.2407.08608](https://doi.org/10.48550/arXiv.2407.08608) arXiv:2407.08608.

[55] Vyom Sharma and Debajyoti Datta. 2026. RaMP: Runtime-Aware Megakernel Polymorphism for Mixture-of-Experts. *arXiv preprint arXiv:2604.26039* (2026). [doi:10.48550/arXiv.2604.26039](https://doi.org/10.48550/arXiv.2604.26039)

[56] Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu, and Christopher Ré. 2025. ThunderKittens: Simple, Fast, and Adorable AI Kernels. In *International Conference on Learning Representations (ICLR)*. [doi:10.48550/arXiv.2410.20399](https://doi.org/10.48550/arXiv.2410.20399) arXiv:2410.20399.

[57] Olivier Temam, Elana D. Granston, and William Jalby. 1993. To Copy or Not to Copy: A Compile-Time Technique for Assessing When Data Copying Should Be Used to Eliminate Cache Conflicts. In *Proceedings of Supercomputing*. 410–419. [doi:10.1145/169627.169762](https://doi.org/10.1145/169627.169762)

[58] Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Jack Kosaian, Mark Hoemmen, Haicheng Wu, Andrew Kerr, Matt Nicely, Duane Merrill, Dustyn Blasig, Fengqi Qiao, Piotr Majcher, Paul Springer, Markus Hohnerbach, Jin Wang, and Manish Gupta. 2023. CUTLASS 3.x and CuTe: Hierarchical Layouts for High-Performance Tensor Linear Algebra. <https://github.com/NVIDIA/cutlass>.

[59] Philippe Tillet, H. T. Kung, and David Cox. 2019. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)*. [doi:10.1145/3315326.3318025](https://doi.org/10.1145/3315326.3318025)

[60] Sven Verdoolaege, Juan Carlos Juega, Albert Cohen, José Ignacio Gómez, Christian Tenllado, and Francky Catthoor. 2013. Polyhedral Parallel Code Generation for CUDA. *ACM Transactions on Architecture and Code Optimization* 9, 4 (2013), 54:1–54:23. [doi:10.1145/2400682.2400713](https://doi.org/10.1145/2400682.2400713)

[61] Vasily Volkov and James W. Demmel. 2008. Benchmarking GPUs to Tune Dense Linear Algebra. In *Proceedings of the ACM/IEEE Conference on Supercomputing (SC)*. 31:1–31:11. [doi:10.1145/1413370.1413402](https://doi.org/10.1145/1413370.1413402)

[62] Yuxin Wang, Peng Li, and Jason Cong. 2014. Theory and Algorithm for Generalized Memory Partitioning in High-Level Synthesis. In *Proceedings of the ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (FPGA)*. 199–208. [doi:10.1145/2554688.2554780](https://doi.org/10.1145/2554688.2554780)

[63] Yun Wang, Lingyun Yang, Senhao Yu, Yixiao Wang, Ruixing Li, Zhixiang Wei, James Yen, and Zhengwei Qi. 2025. BuddyMoE: Exploiting Expert Redundancy to Accelerate Memory-Constrained Mixture-of-Experts Inference. *arXiv preprint arXiv:2511.10054* (2025). [doi:10.48550/arXiv.2511.10054](https://doi.org/10.48550/arXiv.2511.10054)

[64] R. Clint Whaley and Jack J. Dongarra. 1998. Automatically Tuned Linear Algebra Software. In *Proceedings of Supercomputing (SC)*. 1–27. [doi:10.1109/SC.1998.10004](https://doi.org/10.1109/SC.1998.10004)

[65] Michael E. Wolf and Monica S. Lam. 1991. A Data Locality Optimizing Algorithm. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*. 30–44. [doi:10.1145/113445.113449](https://doi.org/10.1145/113445.113449)

[66] Shihan Yuan, Zuoyan Zhang, Guanghui Song, Junhui Peng, Feng Wang, Zhuo Tang, Kenli Li, and Jie Zhao. 2026. A Decoupled Analytical Model for Tile Size Selection in Affine Programs. *ACM Transactions on Architecture and Code Optimization* 23, 2 (2026), 20:1–20:25. [doi:10.1145/3806056](https://doi.org/10.1145/3806056)

[67] Field G. Van Zee and Robert A. van de Geijn. 2015. BLIS: A Framework for Rapidly Instantiating BLAS Functionality. *ACM Trans. Math. Software* 41, 3 (2015), 14:1–14:33. [doi:10.1145/2764454](https://doi.org/10.1145/2764454)

[68] Xiao Zhang, Yaoyao Ding, Bolin Sun, Yang Hu, Tatiana Shpeisman, and Gennady Pekhimenko. 2026. Hexcute: A Compiler Framework for Automating Layout Synthesis in GPU Programs. In *Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization (CGO)*. [doi:10.1109/CGO68049.2026.11395194](https://doi.org/10.1109/CGO68049.2026.11395194)

[69] Zhao Zhang, Zhichun Zhu, and Xiaodong Zhang. 2000. A Permutation-Based Page Interleaving Scheme to Reduce Row-Buffer Conflicts and Exploit Data Locality. In *Proceedings of the 33rd Annual ACM/IEEE International Symposium on Microarchitecture (MICRO)*. 32–41. [doi:10.1145/360128.360134](https://doi.org/10.1145/360128.360134)

[70] Keren Zhou, Mario Lezcano-Casado, Adam P. Goucher, Akhmed Rakhmati, Jeff Niu, Justin Lebar, Pawel Szczerbuk, Peter Bell, Phil Tillet, Thomas Raoux, and Zahi Moudallal. 2026. Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_ 2$. In *Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS)*. 132–146. [doi:10.1145/3760250.3762221](https://doi.org/10.1145/3760250.3762221)
