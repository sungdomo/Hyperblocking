# Hyperblocking Revisited: Conflict-Free Layouts for Partitioned Memories

**Sungdo Moon** (`sungdo.moon@gmail.com`)  
*Independent Researcher • Author of `USC-CS-98-671`*  
*Based on and extending USC Technical Report USC–CS–98–671 (1998) with Rafael H. Saavedra • Artifact: [github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking)*  
November 2026

---

## Abstract

Explicitly partitioned, non-associative memories—including 32-bank GPU shared memory (`SMEM`), single-row-buffer HBM/HBM-PIM banks, and DMA-managed NPU scratchpads—suffer the same conflict pathologies studied in 1998 for direct-mapped CPU caches (`USC-CS-98-671` [27]). We revisit *hyperblocking* for these partitioned memory hierarchies. First, we repair the 1998 formulation via full-matrix integer column Hermite Normal Form (HNF) compression with deduplicated write-back and zero-waste bank-phase rotation. Second, we pair minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ XOR swizzles (and modular rotation $\mathcal{L}_ {\mathrm{mod}}$ for mixed-radix banks) with coupled DRAM row capsules and an affine calibrated packing heuristic ($\mathcal{J}^{\ast}, M_ {\mathrm{crit}}$). Across **NVIDIA T4 (`sm_75`), A100 (`sm_80`), and H100 (`sm_90a`)** GPUs with `cuobjdump` and Nsight Compute (`ncu`) counters, joint $\mathbb{F}_ 2$ swizzling removes `SMEM` bank conflicts ($504 \to 0$ stores vs. `CuTe<3,2,3>`; $33 \to 0$ `LDS.32` loads vs. `CuTe<3,2,7>`), accelerates `FP16` Tensor-Core GEMM and FlashAttention $2.67\times$ to $5.19\times$ over unpadded `SMEM` (+6.1%–30.7% over padded `SMEM`, up to $3.6\times$ lower L2 read traffic; bit-exact vs. `cuBLAS`), and lifts cold-L2 `INT4` GEMV +3.2%–11.9% (+2.5%–11.3% vs. Marlin-style aligned tiles), while 3-anchor $M_ {\mathrm{crit}}$ classifies 48/51 (94.1%) held-out MoE shapes (0.83% mean regret). In 1-/8-channel `DRAMsim3` replay under `FR-FCFS`, coupled capsules sustain 90.6%–91.2% raw HBM peak, halving row misses and saving 11% footprint vs. `Row-Aligned Wave-BDL`. Cross-stage GPU rotation hurts full-warp pipelines (-3.3% to -18.7%) and is dropped; HBM-PIM, Blackwell `TMEM`, and NPU scratchpads remain simulation-evaluated.

---

## 1. Introduction

Many contemporary ML and HPC kernels remain bottlenecked by on-chip SRAM bank conflicts, off-chip DRAM row-buffer thrashing, and the runtime trade-off between panel packing and direct execution on irregular shapes. Three workloads illustrate the bottleneck: (i) multi-stage GPU contractions overlapping asynchronous global fills, tensor-core reads, and epilogues inside 32-bank shared memory (`SMEM`), where intra-tile XOR swizzles alone still collide across pipeline stages; (ii) low-batch quantized LLM decode (`INT4` GEMV with group scales and PagedAttention KV caches) streaming through single-row-buffer HBM and `HBM-PIM` banks [20, 21]; and (iii) ragged Mixture-of-Experts (MoE) layers whose dynamic token counts $M_ e$ force a choice between small unpacked micro-tiles and padded/repacked buffers.

In 1998, Moon and Saavedra [27] analyzed an isomorphic conflict structure in direct-mapped CPU caches: non-unit strides across power-of-two array dimensions aliased tiled loop nests unless working sets were blocked into contiguous hyperblocked layouts guided by an analytical cost ratio ($CCM^{\ast}$). Although CPU hierarchies subsequently adopted high associativity and on-the-fly panel packing (GotoBLAS [15], BLIS [43]), hardware-managed caches are bypassed or absent inside explicitly addressed accelerator memories.

**Table 1: Comparison between Original Hyperblocking (`USC-CS-98-671`, 1998) and the Extended Formulation.**

| Dimension | Original Hyperblocking (1998) | Extended Formulation |
| :--- | :--- | :--- |
| **Target memory** | Direct-mapped ($k=1$) L1 CPU data cache | Zero-Associativity Partitioned Memories (ZAPM): GPU 32-bank `SMEM`/`TMEM`, `HBM-PIM` 1-way row buffers, NPU `SBUF` |
| **Cost model** | $CCM^{\ast}(\varepsilon, \rho)$ on capacity + cross misses | Affine heuristic $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ + fitted cutoff $M_ {\mathrm{crit}}$ |
| **Lattice compression** | Rational subset inversion ($D = \tilde{H}^{-1}$, fails outside $\mathrm{im}(H){}$ and drops dependent columns) | Full-matrix integer column HNF, $H U = [\Lambda \enspace \mathbf{0}]$ with $U \in \mathrm{GL}_ d(\mathbb{Z})$, + deduplicated write-back |
| **Cross-array isolation** | Whole-matrix copy + dummy blocks (25–50% waste) | Zero-waste ($x=0$) circular bank-window phase rotation ($\Delta_ r$), streaming panels, or offline coupled DRAM capsules |
| **Multi-ref / skewed loops** | 4-way self-aliasing in LU; skew slowdown in SOR | Role-colored sub-tiles in LU; diamond halo packing; joint $\mathbb{F}_ 2$ XOR swizzles; modular rotation $\mathcal{L}_ {\mathrm{mod}}$ |
| **Temporal staging** | Serial CPU prologue $\to$ main $\to$ epilogue | Async `cp.async`/`TMA` GPU pipelines; narrow sub-beat / mixed-radix DMA rotation; zero-copy offline weights |

### 1.1 Updating the 1998 Formulation for Partitioned Accelerators

To make hyperblocking practical for modern compilers and accelerators, we address five gaps from `USC-CS-98-671` (Table 1): (1) removing the 25%–50% dummy-array memory waste via circular bank-window phase rotation and bounded panel buffers; (2) resolving 4-way self-aliasing on multi-reference nests (e.g., LU) via distinct per-role phase offsets; (3) replacing rational subset inversion $\tilde{H}^{-1}$ (and swapped loop/point indices in Figures 4 and 5(d) of [27]) with exact integer column Hermite Normal Form (HNF) compression plus deduplicated write-back; (4) incorporating dynamic copy-vs.-bypass breakeven decisions against modern selective copy baselines [15, 36]; and (5) extending intra-tile conflict removal from minimal $\mathrm{nnz}$ $\mathbb{F}_ 2$ bit swizzles to mixed-radix bank counts $\mathcal{L}_ {\mathrm{mod}}$ and coupled DRAM row capsules (while testing—and candidly bounding—where cross-stage phase rotation helps or hurts on physical GPUs). Throughout the paper, we illustrate constructions on a running $128 \times 128 \times 32$ `fp32` contraction tile on 32 banks ($V_ {\max}=4$). Hardware measurements span three NVIDIA GPU generations (T4, A100, H100, including `FP16` Tensor Cores and Hopper `TMA`+`wgmma`), whereas HBM/HBM-PIM is evaluated in `DRAMsim3` and mixed-radix NPU scratchpads remain simulation-modeled. Section 2 reviews related work; Section 3 presents the heuristic $\mathcal{J}^{\ast}$, Proposition 1, and calibration; Section 4 develops column-HNF compression, $\mathbb{F}_ 2$ swizzle synthesis, $\mathcal{L}_ {\mathrm{mod}}$, and phase rotation; Section 5 details GPU, HBM-PIM, and MoE designs; Section 6 evaluates trace models, `DRAMsim3` replays, and GPU silicon benchmarks; and Section 7 concludes.

---

## 2. Related Work

Several lines of compiler, architectural, and systems work address subsets of the conflict, tiling, and packing problem.

**Padding, Block Data Layouts, and Panel Packing.** Rivera and Tseng [31] eliminated cache conflicts via intra- and inter-array padding at the cost of capacity inflation ($\omega \gt 0$) and vector misalignment when pad strides are odd. Chatterjee et al. [6] studied 4D recursive Morton layouts, and Park, Hong, and Prasanna [30] showed that Block Data Layouts (BDL) remove self-interference and TLB misses on single arrays. Meanwhile, PHiPAC [2], ATLAS [40], GotoBLAS [15], and BLIS [43] replaced full-matrix copy bloat with $O(k_ c(m_ c+n_ c))$ panel packing buffers. Unlike single-array BDL, hyperblocking coordinates multiple coupled operands (e.g., quantized weights and scales inside a single DRAM row capsule) into shared containers or disjoint bank windows.

**Polyhedral Compilation, Storage Compression, and Analytical Tile Models.** Classic polyhedral storage and loop compression frameworks (Li and Pingali [25], Lefebvre and Feautrier [23], and Darte, Schreiber, and Villard [10]) formalized integer lattice/HNF transformations, non-unimodular loop normalization, and lifetime-minimal array contraction. Subsequent polyhedral compilers automated affine locality optimization [4, 41], added diamond/overlapped tiling [1, 19] to fix skewed stencil conflicts, and lowered packed tiles via MLIR `linalg.pack`/`unpack` [3, 14], complemented by empirical autotuners like TVM [7]. Our HNF section aligns `USC-CS-98-671` with this standard lattice compression formalism and repairs its rank-deficient write-back omission. For analytical tile selection, Coleman and McKinley [8], Lam et al. [22], and Esseghir [11] modeled CPU cache footprints; TileMind [42] decouples tile-size selection via binary-product linearization over compiler metadata, Mullin [28] formalizes hierarchical blocking in the Mathematics of Arrays framework, and TileSight [26] models GPU core-to-cluster execution DAGs. Our staging heuristic $\mathcal{J}^{\ast}$ and $M_ {\mathrm{crit}}$ operate one tier lower: summarizing sub-bank serialization $\kappa$, padding shrinkage $\omega$, and dynamic runtime repack breakeven beneath tile-shape selectors.

**GPU Swizzles, Tensor-Core Pipelines, and Hardware Data Movement.** Volkov and Demmel [38] analyzed SMEM padding and banked register/shared transfers in dense GPU linear algebra, while NVIDIA's `CuTe` [37] provides composable `Swizzle<B,M,S>` functors and `TMA`/`TMEM` descriptors, and FlashAttention-3 [33] overlaps asynchronous Hopper `TMA` and `wgmma` stages via swizzled shared-memory buffers. Triton Linear Layouts [45] unify thread, register, and SMEM maps over $\mathbb{F}_ 2$, ThunderKittens [35] automates swizzled $16 \times 16$ tile layouts in warp-level DSLs, Hexcute [44] synthesizes mixed-precision SMEM/register layouts via type-inference constraints, and Horga et al. [16] apply symbolic execution to detect shared-memory conflicts. We extend $\mathbb{F}_ 2$ synthesis with explicit bit-sparsity ($\mathrm{nnz}(F){}$) minimization against dense $\mathbb{F}_ 2$ and contiguous-slice `CuTe` functors, probe physical Hopper `TMA`+`wgmma` descriptor swizzling [5] (`Exp 5c`, `Exp 6A`), and introduce modular rotation $\mathcal{L}_ {\mathrm{mod}}$ for mixed-radix scratchpad banks.

**HBM-PIM, Quantized GEMV, and Mixture-of-Experts Layouts.** In `HBM-PIM` [21, 29] and PagedAttention [20], PATTON [18] manages hierarchical PIM granules during LLM decode, while RH+ [17] schedules strides to amortize row cycle time $t_ {\mathrm{RC}}$. In GPU W4A16 inference, Marlin [12] and ExactMoE [32] pack quantized weights into async warp-tile formats while still keeping weight and scale arrays in separate buffers. Coupled 1 KB capsules and bank-partitioned KV pages co-locate both operands directly at DRAM row granularity. For ragged MoE layers, MegaBlocks [13] executes dropless block-sparse GEMMs via padded tiles, BuddyMoE [39] trades expert redundancy against CPU–GPU transfer stalls, RaMP [34] selects polymorphic megakernels from routing distributions, and Cui et al. [9] overlap compute tiles with `All-to-All` collectives. Proposition 1 adds a calibrated $O(1)$ per-expert repack cutoff balancing pack cost against bank/padding penalties.

---

## 3. Cost Model for Partitioned Memories

### 3.1 The 1998 $CCM^{\ast}$ Model

Consider an $N \times N$ tiled matrix multiplication $C[i,j] \mathrel{+}= A[i,k] \cdot B[k,j]$ on a direct-mapped cache of $C$ words with $b$-word lines. Assuming self-interference is avoided, capacity misses per iteration for $A$, $B$, and $C$ (with tile sizes $T_ j, T_ k$) plus cross-interference on $B$ yield [27]:

$$
CCM = \frac{1}{b}\left(\frac{1}{T_ j} + \frac{1}{T_ k} + \frac{T_ j + T_ k}{C}\right) = \frac{(\varepsilon + 1)(\rho + 1)}{b\sqrt{C \varepsilon \rho}} \qquad \text{(1)}
$$

where $\varepsilon \equiv \max(T_ j, T_ k)/\min(T_ j, T_ k) \ge 1$ is *tile eccentricity* and $\rho \equiv C/(T_ j T_ k) \ge 1$ is the *inverse relative working set*. Minimized at $T_ j = T_ k = \sqrt{C}$ ($CCM_ {\mathrm{ideal}} = 4/(b\sqrt{C}){}$), the normalized miss ratio is

$$
CCM^{\ast}(\varepsilon, \rho) \equiv \frac{CCM}{CCM_ {\mathrm{ideal}}} = \frac{(\varepsilon+1)(\rho+1)}{4\sqrt{\varepsilon\rho}} \ge 1 \qquad \text{(2)}
$$

Figure 1(a) plots Eq. (2) across $C=1024, b=4, N \in [128, 512]$: `ESS` keeps $\rho \approx 1$ at the cost of skewed tiles ($\text{mean } CCM^{\ast} = 5.47 \pm 1.88$), `LRW` enforces $\varepsilon = 1$ while suffering working-set collapse at power-of-two strides ($\text{mean } 1.40 \pm 0.82$, max $8.03$), `TSS` alternates between them ($\text{mean } 1.30 \pm 0.74$, max $8.03$), and 1998 hyperblocking maintains a fixed $CCM^{\ast} = 1.250$ across all $N$.

### 3.2 Zero-Associativity Partitioned Memory (ZAPM)

**Definition 1 (Zero-Associativity Partitioned Memory).** A *Zero-Associativity Partitioned Memory* $\mathrm{ZAPM}(B, w, g, S_ {\mathrm{cap}})$ is a local memory tier of total capacity $S_ {\mathrm{cap}}$ partitioned into $B$ independent, non-associative ($k=1$) physical containers (cache sets, SRAM banks, or DRAM row buffers), each of port/word width $w$ bytes and backed by a slower store of transaction width $g$ words. Under a concurrent service group issuing $d$ distinct container-slot requests (distinct word addresses within an SRAM warp or pipeline sub-beat port cycle, or distinct open-row tags across DRAM banks) across $B$ containers, execution incurs $W = \max_ {0 \le b \lt B} D_ b$ serialized wavefronts, where $D_ b$ counts distinct non-broadcast addresses (or row misses) mapped to container $b$, and $W^{\ast} = \lceil d / B \rceil$ is the conflict-free lower bound.

The container serialization penalty is $\kappa \equiv W / W^{\ast} \ge 1$, with $\kappa = 1$ denoting conflict-free execution (or broadcast-merged accesses). When layout padding or dummy blocks reserve a fraction $\omega \in [0, 1)$ of container capacity, the usable working set shrinks to $(1 - \omega)$, increasing the effective inverse working set to $\rho_ {\mathrm{eff}} = \rho / (1 - \omega)$. Importantly, physical ZAPMs split into two distinct regimes with respect to *state retention*: **stateless intra-cycle crossbar arbitration** (GPU `SMEM` and NPU `SBUF`, where bank conflicts depend only on simultaneous addresses within an issue beat or sub-beat), and **stateful temporal tag retention** (direct-mapped CPU caches and DRAM row buffers, where an open line or row persists across time until evicted). Layout permutations eliminate conflicts within both regimes, whereas eviction policies (`FR-FCFS` vs. `FIFO`) modulate only stateful DRAM stores.

![Figure 1: Analytical 1998 CCM* Surface and Extended Heuristic Cost Surface J*](figures/fig1_unified_contour.png)

**Figure 1:** Analytical model surfaces (diagnostic curves, not silicon measurements): **(a)** 1998 $CCM^{\ast}(\varepsilon, \rho)$ contours (vertical axis, log scale) vs. tile eccentricity $\varepsilon$ ($C=1024, b=4, N \in [128, 512]$), where `ESS`, `LRW`, and `TSS` fluctuate while 1998 hyperblocking sits at 1.25 by construction ($x=1, l=3$). **(b)** Extended heuristic cost surface $\mathcal{J}^{\ast}(\varepsilon, \kappa)$ vs. serialization $\kappa$ and eccentricity $\varepsilon$ ($\rho=1$, reference weights $\alpha_ {\mathrm{mem}}=\alpha_ {\mathrm{sram}}=1$): on $128 \times 128 \times 32$, `Unpadded PoT` sits at $\kappa=8$ ($\mathcal{J}^{\ast}=4.50$; $3.54$ under calibrated H100 $\alpha_ {\mathrm{sram}}=0.57$); `Aligned Pad` sits at $\kappa=4$ ($\mathcal{J}^{\ast}=2.51$; $2.10$ GPU); `1998 Dummy HT` reaches $\kappa=1$ with 25% waste ($\mathcal{J}^{\ast}=1.09$; $1.12$ GPU); and `Generalized HT` reaches $\mathcal{J}^{\ast}=1.00$.

### 3.3 Affine Heuristic Cost Model $\mathcal{J}^{\ast}$ and Dynamic Cutoff

For a tiled $K$-reduction or tensor contraction $C[M,N] \mathrel{+}= \sum_ K A[M,K] \cdot B[K,N]$ on $\mathrm{ZAPM}(B,w,g,S_ {\mathrm{cap}})$ with tile dimensions $(T_ m, T_ n, T_ k)$, eccentricity $\varepsilon = \max(T_ m,T_ n)/\min(T_ m,T_ n)$, and effective inverse working set $\rho_ {\mathrm{eff}} = \rho/(1-\omega)$, backing-store traffic per output element over the $K$-loop scales with tile perimeter-to-area $(1/T_ n + 1/T_ m)$. Under an area constraint ($T_ m T_ n \propto S_ {\mathrm{cap}}/\rho_ {\mathrm{eff}}$), $1/T_ m + 1/T_ n = \frac{\varepsilon+1}{\sqrt{\varepsilon T_ m T_ n}}$ normalizes relative to $\varepsilon = \rho_ {\mathrm{eff}} = 1$ to $\Phi_ {\mathrm{area}}(\varepsilon, \rho_ {\mathrm{eff}}) = \frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}} \ge 1$. Conversely, when $S$ circular SRAM stage buffers satisfy $S \cdot T_ k(T_ m+T_ n)w \le S_ {\mathrm{cap}}(1-\omega)/\rho$ ($T_ m + T_ n \propto 1/\rho_ {\mathrm{eff}}$), rewriting $1/T_ m + 1/T_ n = \frac{(\varepsilon+1)^2}{\varepsilon(T_ m+T_ n)}$ normalizes to the steeper perimeter factor $\Phi_ {\mathrm{perim}}(\varepsilon, \rho_ {\mathrm{eff}}) = \frac{(\varepsilon+1)^2}{4\varepsilon}\rho_ {\mathrm{eff}} \ge 1$.

Because asynchronous transfers overlap backing-store traffic ($\propto \Phi$) and local container accesses ($\propto \kappa = W/W^{\ast}$) while runtime panel packing adds amortized overhead $\eta_ {\mathrm{copy}} \ge 0$, we summarize steady-state staging cost with a compact, scale-invariant *affine heuristic*:

$$
\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}}) = \frac{\alpha_ {\mathrm{mem}}\Phi(\varepsilon, \rho_ {\mathrm{eff}}) + \alpha_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}}{\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}}} \ge 1 \qquad \text{(3)}
$$

where effective weights $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}})$ absorb partial compute/memory overlap. Eq. (3) is explicitly a fitted engineering heuristic rather than a microarchitectural lower bound: unlike decoupled affine tile-size optimizers such as TileMind [42] or hierarchical Mathematics-of-Arrays occupancy models [28], $\mathcal{J}^{\ast}$ fixes tile capacity via $\Phi$ and isolates layout effects $(\omega, \kappa, \eta_ {\mathrm{copy}})$. When $\alpha_ {\mathrm{sram}} \to 0$ and $\eta_ {\mathrm{copy}} = 0$ under $\Phi_ {\mathrm{area}}$, Eq. (3) recovers $CCM^{\ast}$'s square-tile optimum; when bank conflicts dominate (Figure 1(b)), removing conflicts without dummy blocks drops modeled $\mathcal{J}^{\ast}$ from $4.50$ ($3.54$ GPU-calibrated) to $1.00$.

**Proposition 1 (Affine Dynamic Packing Cutoff $M_ {\mathrm{crit}}$).** When a tensor dimension $M_ e$ varies dynamically (e.g., tokens routed to an MoE expert) and runtime layout packing incurs amortized overhead $\eta_ {\mathrm{copy}}(M_ e) = c_ {\mathrm{pack},0}/M_ e + \eta_ {\mathrm{pack},\infty}$ (fixed launch/metadata cost $c_ {\mathrm{pack},0}$ plus $O(M_ e)$ pack-buffer ratio $\eta_ {\mathrm{pack},\infty}$), let $\Delta\kappa = \kappa_ {\mathrm{unp}} - \kappa_ {\mathrm{HT}}$, $\Delta\Phi = \Phi_ {\mathrm{unp}} - \Phi_ {\mathrm{HT}}$, and $D_ {\mathrm{net}} \equiv \alpha_ {\mathrm{sram}}\Delta\kappa + \alpha_ {\mathrm{mem}}\Delta\Phi - \eta_ {\mathrm{pack},\infty}$. Provided $D_ {\mathrm{net}} \gt 0$ (otherwise $M_ {\mathrm{crit}} = +\infty$), hyperblocking strictly reduces the $\mathcal{J}^{\ast}$ heuristic ($\mathcal{J}^{\ast}_ {\mathrm{HT}} \lt \mathcal{J}^{\ast}_ {\mathrm{unp}}$) for constant local $(\Delta\kappa, \Delta\Phi)$ iff the positive integer $M_ e$ satisfies

$$
M_ e \ge M_ {\mathrm{crit}} \equiv \left\lfloor \frac{c_ {\mathrm{pack},0}}{D_ {\mathrm{net}}} \right\rfloor + 1 \qquad \text{(4)}
$$

equivalently reversing the sign of the affine total-latency difference $\Delta T(M_ e) \equiv T_ {\mathrm{HB}}(M_ e) - T_ {\mathrm{unp}}(M_ e) \approx \tau_ {\mathrm{ref}}(c_ {\mathrm{pack},0} - D_ {\mathrm{net}} M_ e)$.

### 3.4 Device Calibration, Homoskedastic Fitting, and Fixed-Threshold Baselines

Both Eq. (3) and Eq. (4) are homogeneous of degree zero in $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}}, c_ {\mathrm{pack},0}, \eta_ {\mathrm{pack},\infty})$, so normalizing $\alpha_ {\mathrm{mem}} \equiv 1.0$ simply chooses dimensionless units without loss of generality (with $\alpha_ {\mathrm{mem}} = 0.0$ for offline pre-packed weights):

1. **Reference normalization ($\alpha_ {\mathrm{mem}}$):** Set $\alpha_ {\mathrm{mem}} \equiv 1.0$ for dynamic global transfers (or 0.0 when static weights never change layout at runtime).
2. **Isolated bank weight ($\alpha_ {\mathrm{sram}}$):** Measure single-tile compute cycles at $\kappa=1$ vs. forced $\kappa=8$ serialization *holding an unpadded square tile fixed* ($\varepsilon = 1, \omega = 0 \implies \Phi(1,1) \equiv 1{}$). On that fixed-geometry probe, setting Eq. (3) at $\kappa=8$ equal to $r_ 8 = t_ {\kappa=8}/t_ {\kappa=1}$ solves cleanly for $\alpha_ {\mathrm{sram}} = (r_ 8 - 1)/(8 - r_ 8)$ without varying $\Phi$. Across physical `Exp 1A` `A_stage` probes ($r_ 8 \in [3.51, 3.60]$), this yields $\alpha_ {\mathrm{sram}} = 0.59$ on T4 (`sm_75`), 0.56 on A100 (`sm_80`), and 0.57 on H100 (`sm_90a`), vs. 1.00 modeled on NPU `SBUF`.
3. **Homoskedastic 3-anchor boundary fit ($\hat{c}_ {\mathrm{pack},0}, \hat{M}_ {\mathrm{crit}}$):** Directly regressing per-token differences $\Delta T(M_ e)/M_ e$ amplifies small $M_ e$ timing noise by $M_ {\max}^2 / 8^2 = 16{,}384\times$ at $M_ {\max}=1024$. Instead, Proposition 1's equivalent total-latency form $\Delta T(M_ e) = T_ {\mathrm{HB}}(M_ e) - T_ {\mathrm{unp}}(M_ e) \approx \tau_ {\mathrm{ref}}(\hat{c}_ {\mathrm{pack},0} - \hat{D}_ {\mathrm{net}} M_ e)$ ($\tau_ {\mathrm{ref}} = T_ {\mathrm{HB}}(M_ {\max})/M_ {\max}{}$) has homoskedastic timing error across $M_ e$, fitting strictly on the three boundary anchors $M_ e \in \lbrace 8, 16, M_ {\max} \rbrace$.

**Table 2: Three-Anchor Calibration Profiles and Out-of-Sample $M_ {\mathrm{crit}}$ Validation Across 59 Total (51 Held-Out) MoE Shapes vs. Trivial Thresholds.**

| Device / Baseline | $\alpha_ {\mathrm{sram}}$ | $\hat{c}_ {\mathrm{pack},0}$ | $\hat{D}_ {\mathrm{net}}$ | $\hat{M}_ {\mathrm{crit}}$ | Emp. | Held-Out | Regret | Scope / Context |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| NPU `SBUF` (Model) | 1.00 | 14.00 | 0.350 | 40 | 32 | -- | $\le 1.01$% | Parameterized model |
| GPU `sm_75` (T4) | 0.59 | 47.34 | 0.461 | 103 | 96 | **8/9** | 1.64% | Meas. (88.9%, 40 SMs) |
| GPU `sm_80` (A100) | 0.56 | 186.42 | 0.279 | 669 | 384/768 | **20/21** | 0.60% | Meas. (95.2%, 108 SMs) |
| GPU `sm_90a` (H100) | 0.57 | 160.57 | 0.569 | 283 | 320 | **20/21** | 0.26% | Meas. (95.2%, 132 SMs) |
| **3-GPU Combined** | -- | -- | -- | -- | -- | **48/51** | **0.83%** | **94.1%** (3 anc./GPU) |
| Fixed $M_ {\mathrm{fix}} \in \lbrace 0, 64, 128 \rbrace$ | -- | -- | -- | 0–128 | -- | 13–35/51 | 5.9–19.9% | Always-HB to 128 |
| Best Fixed ($M_ {\mathrm{fix}}=256/384$) | -- | -- | -- | 256/384 | -- | 41/42/51 | 5.51/7.56% | Fails $8\times$ GPU shift |
| Always Unp. / LOO-Mean | -- | -- | -- | $\infty$/LOO | -- | 38/51 | 9.70/8.27% | 74.5% cross-GPU |

Across dense 24-point measured MoE grids on A100 and H100 ($M_ e \in [8, 1024]$) plus 11 points on T4 ($M_ e \in [8, 512]$), SM wave quantization drives a large empirical shift in crossover: with $E=8, N=128, B_ N=64$, $64 \times 64$ tiling launches $16\lceil M_ e/64\rceil$ CTAs. At $M_ e \in \lbrace 448, 512 \rbrace$ (112, 128 CTAs), H100 (132 SMs) finishes in **one wave** whereas A100 (108 SMs) spills into **two waves**, delaying A100's sustained crossover until $M_ e=768$ (after a brief 1-wave tie/dip at $M_ e=384, 96\le 108$ CTAs). Strictly out-of-sample 3-anchor fitting on $\lbrace 8, 16, M_ {\max} \rbrace$ tracks this shift without interior tuning (Table 2): $\hat{M}_ {\mathrm{crit}} = 103$ on T4 (**8/9 = 88.9%**, 1.64% mean interior regret), $\hat{M}_ {\mathrm{crit}} = 669$ on A100 (**20/21 = 95.2%**, 0.60% regret), and $\hat{M}_ {\mathrm{crit}} = 283$ on H100 (**20/21 = 95.2%**, 0.26% regret)—combining to **48/51 = 94.1%** (0.83% mean GPU regret). By contrast, any hardware-agnostic fixed threshold fails to generalize across T4/A100/H100: over the same 51 held-out shapes, the highest-accuracy fixed threshold ($M=384$) reaches only 42/51 (82.4%, 7.56% mean regret), the lowest-regret fixed threshold ($M=256$) reaches 41/51 (80.4%, 5.51% regret), and leave-one-GPU-out transfer reaches 38/51 (74.5%, 8.27% regret). Note that in `Exp 4`, fixed $64 \times 64$ `Always-HB` beats `Unpacked 64x64` even at $M_ e=8$ (24/24 shapes on A100/H100), confirming that $\hat{M}_ {\mathrm{crit}}$ arbitrates tile-shape/wave-quantization tradeoffs rather than swizzle overhead.

---

## 4. Index Compression and Conflict-Free Layout Synthesis

### 4.1 Column-HNF Compression for Non-Unimodular References

In Section 4.2 of `USC-CS-98-671` [27], an affine reference $\vec{f}(\vec{p}) = H\vec{p} + \vec{c}$ was mapped to a packed block by inverting two independent nonzero columns $\tilde{H}$ into $D = \tilde{H}^{-1}$:

$$
H = \begin{bmatrix} 0 & 0 & 2 \cr 1 & 0 & 1 \end{bmatrix}, \qquad
\tilde{H} = \begin{bmatrix} 0 & 2 \cr 1 & 1 \end{bmatrix}, \qquad
D = \tilde{H}^{-1} = \begin{bmatrix} -1/2 & 1 \cr 1/2 & 0 \end{bmatrix}
$$

Because points $(y_ 1, y_ 2)^T = [2k,\enspace i+k]^T$ inside $\mathrm{im}(\tilde{H})$ happen to have even $y_ 1$, $D\vec{y}$ evaluates to integers on image points themselves; however, indexing breaks in two critical ways. First, ambient shared-array scans visiting odd coordinates $(2k+1, y_ 2)^T \notin \mathrm{im}(\tilde{H})$ produce half-integers under $D$. Second, whenever $H \in \mathbb{Z}^{m \times d}$ ($d \gt r = \mathrm{rank}(H){}$) has nonzero linearly dependent columns, selecting only an $r$-column independent subset $\tilde{H}$ fails to preserve the image lattice $\mathrm{im}(H)$: e.g., on 1D $A[2i + 3j]$ ($H = [2, 3]$, $r=1$), keeping $\tilde{H} = [2]$ compresses only $2\mathbb{Z}$ and misses all odd indices ($\tilde{H}^{-1}H = [1, 3/2] \notin \mathbb{Z}^{1 \times 2}$).

We replace column-subset inversion with *full-matrix right-unimodular column Hermite Normal Form* (HNF) compression [4, 10, 23, 25]. Every integer access matrix $H \in \mathbb{Z}^{m \times d}$ of rank $r \le \min(m,d)$ admits a $d \times d$ unimodular matrix $U \in \mathrm{GL}_ d(\mathbb{Z})$ ($\det U = \pm 1$, $U^{-1} \in \mathbb{Z}^{d \times d}$) reducing $H$ to canonical column-HNF with zero-padded kernel columns:

$$
H U = \bigl[\Lambda \quad \mathbf{0}_ {m \times (d-r)}\bigr], \qquad U \in \mathrm{GL}_ d(\mathbb{Z}),\quad \Lambda \in \mathbb{Z}^{m \times r},\quad Q \equiv (U^{-1})_ {0..r-1,:} \in \mathbb{Z}^{r \times d} \qquad \text{(5)}
$$

Defining integer packed coordinates $\vec{q} = Q\vec{p} \in \mathbb{Z}^r$ for every iteration vector $\vec{p} \in \mathbb{Z}^d$, the identity $H\vec{p} = (H U)(U^{-1}\vec{p}) = \Lambda\vec{q}$ absorbs the entire non-unit lattice dilation $\Lambda$ into the prologue/epilogue map $\vec{q} \mapsto \Lambda\vec{q}$ while preserving the full accessed lattice $\mathrm{im}(H) = \Lambda\mathbb{Z}^r$ surjectively with strictly integer indexing. On the 1998 active slice $\tilde{H}$ ($\vec{p}_ {\mathrm{ind}}=[i,k]^T$),

$$
U = \begin{bmatrix} -1 & 1 \cr 1 & 0 \end{bmatrix} \in \mathrm{SL}_ 2(\mathbb{Z}), \quad
\Lambda = \begin{bmatrix} 2 & 0 \cr 0 & 1 \end{bmatrix}, \quad
U^{-1} = Q = \begin{bmatrix} 0 & 1 \cr 1 & 1 \end{bmatrix}, \quad
\tilde{H} U = \Lambda \qquad \text{(6)}
$$

yielding $\vec{q} = [k,\enspace i+k]^T \in \mathbb{Z}^2$ and the 0-based blocked nest

$$
\begin{aligned}
H[ii, kk, i', k'] &\leftarrow A\bigl[2(kk T_ k + k'),\enspace ii T_ i + i' + kk T_ k + k'\bigr], \cr
\text{compute:}&\quad f\bigl(H[ii, kk, i', k']\bigr)
\end{aligned} \qquad \text{(7)}
$$

for $0 \le ii \lt \lceil N/T_ i \rceil$, $0 \le kk \lt \lceil N/T_ k \rceil$, $0 \le i' \lt \min(T_ i, N - ii\cdot T_ i)$, and $0 \le k' \lt \min(T_ k, N - kk\cdot T_ k)$, which also corrects the swapped $T_ k/T_ i$ bounds and mixed tile/point indices in Figures 4 and 5(d) of [27]. On a genuinely rank-deficient reference with nonzero dependent columns, $A[4i+6k,\enspace 2j+2k]$ ($r=2 \lt d=3$), column subset $\tilde{H}=\mathrm{diag}(4,2)$ misses 268 of the 332 distinct accessed elements on $i,j,k \in [0,8)$ ($\tilde{H}^{-1}\mathbf{h}_ 2 = [3/2, 1]^T$), whereas full-matrix HNF maps all 512 loop iterations surjectively onto 332 compressed keys $\mathrm{im}(Q)$ in exact bijection with all 332 accessed elements of $\Lambda\mathbb{Z}^2$ (0 mismatches):

$$
H = \begin{bmatrix} 4 & 0 & 6 \cr 0 & 2 & 2 \end{bmatrix}, \quad
U = \begin{bmatrix} -1 & 0 & -3 \cr -1 & 1 & -2 \cr 1 & 0 & 2 \end{bmatrix} \in \mathrm{SL}_ 3(\mathbb{Z}), \quad
\Lambda = \mathrm{diag}(2,2), \quad
Q = \begin{bmatrix} 2 & 0 & 3 \cr 0 & 1 & 1 \end{bmatrix}
$$

**Deduplicated Prologue/Epilogue Write-Back ($r \lt d$).** When a rank-deficient loop reads and updates $A[H\vec{p}]$ across $(d-r)$-dimensional reuse fibers $\ker(H)$, multiple loop vectors $\vec{p}$ map to the same packed coordinate $\vec{q} = Q\vec{p}$. To prevent stale or duplicate memory writes, the prologue initializes each distinct active key $\vec{q} \in \mathrm{im}(Q)$ once from $A[\Lambda\vec{q}]$, inner compute accumulates into $H_ {\mathrm{blk}}[\vec{q}]$ (for associative reductions), and the epilogue issues a single deduplicated write-back per unique $\vec{q} \in \mathrm{im}(Q)$ back to $A[\Lambda\vec{q}]$ (verified exact against unblocked reference memory in `sim/hyperblocking_sim.py` and `sim/cuda_silicon_bench.cu`).

### 4.2 Intra-Tile $\mathbb{F}_ 2$ Swizzle Synthesis

Within a contiguous tile of power-of-two extents, padding a leading dimension by $p$ words wastes a fraction $\omega = p/(T+p)$ of local memory and breaks $V$-word vector alignment unless $V \mid p$. Following shared-memory banking techniques [38], symbolic bank-conflict verification [16], CuTe swizzles [37], warp-tile DSLs [35], and Triton Linear Layouts [45], we represent intra-tile address permutations as involutions over $\mathbb{F}_ 2$. Notice how existing frameworks differ: standard contiguous-bit functors like CuTe `Swizzle<B,M,S>` restrict source bits $s(a)$ to a contiguous $\beta-v$-bit slice $[M+S..\enspace M+S+B-1]$ (either leaving $[9..11]$ untouched under `Swizzle<3,2,3>`, or leaving bit 5 untouched under `Swizzle<3,2,7>`; Section 5.1), whereas general $\mathbb{F}_ 2$ frameworks (Triton Linear Layouts and Hexcute [44]) match our intra-tile conflict-free synthesis on power-of-two $B$ once joint constraints are supplied. Our solver adds two elements: minimizing $\mathrm{nnz}(F)$ over arbitrary source bits (-30% `LOP3` ops vs. dense $\mathbb{F}_ 2$), and extending conflict-free layout synthesis via $\mathcal{L}_ {\mathrm{mod}}$ to mixed-radix scratchpad banks.

Let $B = 2^\beta$ banks have word bank field $[0..\beta-1]$ (e.g., $\beta=5$ for 32-bank GPU `SMEM`), and let $v = \log_ 2 V_ {\max}$ preserve $V_ {\max}$-word vector alignment across low bits $[0..v-1]$. Write a word address $a$ as $(a_ {\mathrm{low}}, a_ {\mathrm{high}})$, where $a_ {\mathrm{low}}$ holds bits $[v..\beta-1]$ and $s(a)$ extracts source bits at positions $\ge \beta$. Any $(\beta - v) \times n_ s$ binary matrix $F$ over $\mathbb{F}_ 2$ defines the bijective swizzle:

$$
\mathcal{L}_ F(a) = a \oplus \bigl((F \cdot s(a)) \ll v\bigr) \qquad \text{(8)}
$$

Because $s(a)$ depends strictly on bits $\ge \beta$ and $\mathcal{L}_ F$ modifies only bits $[v..\beta-1]$, $\mathcal{L}_ F(\mathcal{L}_ F(a)) = a$ for every $F$, so $\mathcal{L}_ F$ is a zero-waste permutation ($\omega = 0$).

**Theorem 1 (Intra-Tile Conflict-Free Synthesis over $\mathbb{F}_ 2$).** Let an access pattern $X$ have lane-bit-to-address map $A_ X$ over $\mathbb{F}_ 2$ with column space $U_ X$ ($d = 2^{\dim U_ X}$ distinct word addresses), aligned subspace $U_ X^{(0)} = \lbrace u \in U_ X : u_ {[0..v-1]} = 0 \rbrace$ of dimension $r_ 0$, sub-chunk bit-rank $v_ X \equiv \dim U_ X - r_ 0 \in [0, v]$ (the rank of $\mathrm{proj}_ {[0..v-1]}(U_ X){}$), and decomposed differences $L_ X$ (chunk bits $[v..\beta-1]$) and $H_ X$ (source bits $\ge \beta$) on $U_ X^{(0)}$. Assume full sub-chunk bank coverage $v_ X = v$ (if $v_ X \lt v$, no $\mathcal{L}_ F$ fixing bits $[0..v-1]$ can populate all $B$ banks unless alignment width is relaxed to $v \gets v_ X$). Then pattern $X$ is conflict-free ($\kappa_ X = W/W^{\ast} = 1$ against $W^{\ast} = \lceil d/B \rceil$) under $\mathcal{L}_ F$ iff the linear chunk map $M_ F \equiv L_ X \oplus F H_ X$ on $U_ X^{(0)}$ satisfies:

1. **(Injective regime, $r_ 0 \le \beta - v$):** $M_ F u \neq 0$ for all nonzero $u \in U_ X^{(0)}$ ($\mathrm{rank}(M_ F) = r_ 0{}$);
2. **(Surjective regime, $r_ 0 \gt \beta - v$):** $\mathrm{rank}(M_ F) = \beta - v$.

Across multiple patterns $\lbrace X_ 1, \dots, X_ P \rbrace$, $F$ is synthesized by enforcing pairwise nonzero-difference avoidance $F (H_ {X_ p} u) \neq L_ {X_ p} u$ ($\forall u \in U_ {X_ p}^{(0)} \setminus \lbrace 0 \rbrace{}$) on injective patterns and linear full-row-rank constraints $\mathrm{rank}(L_ {X_ p} \oplus F H_ {X_ p}) = \beta - v$ on surjective patterns (avoiding unsatisfiable all $u$ inequalities when $r_ 0 \gt \beta - v$), while minimizing $\mathrm{nnz}(F)$. For non-power-of-two container counts $B = 2^\beta q$ ($q \gt 1$ odd, e.g., mixed-radix NPUs), pure $\mathbb{F}_ 2$ XOR permutations cannot wrap evenly across $q$ and leave $q$-way residual conflicts whenever $\gcd(\mathrm{ld}, q) \gt 1$. Instead, $\mathcal{L}$ switches to modular base-rotation $\mathcal{L}_ {\mathrm{mod}}(r, c; s) = \bigl(r(\mathrm{ld} + \delta_ {\mathrm{row}}) + c + s\delta_ {\mathrm{stage}}\bigr) \bmod S_ {\mathrm{cap}}$ inside a circular buffer of size $S_ {\mathrm{cap}}$ divisible by $B$, selecting $V$-aligned shifts with $\gcd(\mathrm{ld}+\delta_ {\mathrm{row}}, B) = \gcd(B, V)$ and disjoint stage windows ($\delta_ {\mathrm{stage}}$) to eliminate both intra-tile and cross-stage conflicts at $\omega = 0$%.

*Proof.* The $d = 2^{r_ 0 + v_ X}$ distinct word addresses partition across $2^{v_ X}$ cosets of $U_ X^{(0)}$ indexed by bits $[0..v-1]$. Because $\mathcal{L}_ F$ leaves bits $[0..v-1]$ unchanged, addresses in distinct cosets map to disjoint sub-chunk residues modulo $2^v$ and never collide, leaving only $2^{\beta - v + v_ X}$ total banks reachable. Within any single coset, two addresses $a, a'$ collide on bits $[0..\beta-1]$ iff their difference $u = a \oplus a' \in U_ X^{(0)}$ satisfies $\mathcal{L}_ F(u)_ {[v..\beta-1]} = (L_ X \oplus F H_ X)u = M_ F(u) = 0$. Since $M_ F : U_ X^{(0)} \to \mathbb{F}_ 2^{\beta - v}$ is linear, $|\mathrm{im}(M_ F)| = 2^{\mathrm{rank}(M_ F)}$ and every reachable chunk has uniform multiplicity $|\ker(M_ F)| = 2^{r_ 0 - \mathrm{rank}(M_ F)}$, giving worst-case wavefront count $W = 2^{r_ 0 - \mathrm{rank}(M_ F)}$. By contrast, the Definition 1 lower bound is $W^{\ast} = \lceil 2^{r_ 0 + v_ X} / 2^\beta \rceil = 2^{\max(0,\enspace r_ 0 + v_ X - \beta)}$. Under full sub-chunk coverage ($v_ X = v$), $W^{\ast} = 2^{\max(0,\enspace r_ 0 - (\beta - v))}$, so $\kappa_ X = W/W^{\ast} = 1$ iff $r_ 0 - \mathrm{rank}(M_ F) = \max(0, r_ 0 - (\beta - v))$, i.e., $\mathrm{rank}(M_ F) = \min(r_ 0, \beta - v)$, yielding regimes (1) and (2). Conversely, if $v_ X \lt v$ and $r_ 0 \gt \beta - v$ (e.g., $d=32$ scalar accesses at stride $4\lambda$ where $r_ 0=5, v_ X=0 \lt v=2$), $W \ge 2^{r_ 0 - (\beta - v)} = 4 \gt W^{\ast} = 1$ unless $v$ is reduced to $v_ X$. Finding minimum $\mathrm{nnz}(F)$ over bounded source bits ($n_ s \le 5$) checks at most $2^{(\beta-v)n_ s}$ masks (4,096 in Section 5.1, taking under 2 ms) or a small rank-constrained SAT/ILP instance. $\square$

### 4.3 Eliminating Dummy Arrays via Bank-Phase Rotation

The 1998 formulation required dummy arrays because it concatenated tiles of $l$ arrays into a single hyperarray stride $E_ {\mathrm{slice}} = (l+x)E$ and forced $(l+x)E = C$ so columns stayed aligned across outer iterations, conflating cross-array bank disjointness with power-of-two capacity divisibility.

Separating these two concerns eliminates dummy padding altogether. First, when backing-store size $N^2 \gg S_ {\mathrm{cap}}$, only the active $O(S_ {\mathrm{cap}})$ tiles or panels are packed in a bounded circular buffer (matching the workspace structure of BLIS and MLIR), avoiding $O(N^2)$ DRAM duplication. Second, each concurrently active logical role $r \in \lbrace 0, \dots, R-1 \rbrace$ (an operand $A/B/C$, a circular pipeline stage $s$, or the four active blocks of in-place LU) receives a bank-phase offset $\Delta_ r$ ensuring pairwise circular window separation:

$$
\mathrm{base}(r) = (r \cdot \delta_ 0) \bmod B,\qquad \min_ {0 \le r \lt r' \lt R} \mathrm{dist}_ B\bigl(\mathrm{base}(r),\enspace \mathrm{base}(r')\bigr) \ge w_ {\mathrm{slice}} \qquad \text{(9)}
$$

where $\mathrm{dist}_ B(a,b) \equiv \min\bigl((a-b)\bmod B,\enspace (b-a)\bmod B\bigr)$ is circular distance on $\mathbb{Z}_ B$ and $V_ {\max} \mid \delta_ 0$ ($\delta_ 0 = V_ {\max}\cdot q$). Across $R$ concurrent streams each touching $w_ {\mathrm{slice}}$ contiguous banks ($R \cdot w_ {\mathrm{slice}} \le B$), Eq. (9) guarantees strictly disjoint windows with zero dummy blocks ($\omega = 0$). Note that checking only $\delta_ 0 \ge w_ {\mathrm{slice}}$ and $\gcd(\delta_ 0, B_ {\mathrm{chunks}}) = 1$ is neither sufficient nor necessary because of modular wraparound: for $B=32, R=3, w_ {\mathrm{slice}}=8$, both $\delta_ 0 = 13$ ($\gcd=1$, bases $\lbrace 0, 13, 26 \rbrace$, $\mathrm{dist}_ {32}(26,0)=6 \lt 8$) and $\delta_ 0 = 31$ ($\gcd=1$, bases $\lbrace 0, 31, 30 \rbrace$, $\mathrm{dist}_ {32}(30,31)=1 \lt 8$) wrap and collide, whereas $\delta_ 0 = 44 \equiv 12 \pmod{32}$ ($\gcd(44,32)=4$, bases $\lbrace 0, 12, 24 \rbrace$, $\min\mathrm{dist}_ {32}=8$) produces exact disjoint windows $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace$.

This resolves both multi-reference cases that degraded in Section 5.2 of [27]: in LU, the four live sub-tiles of $A$ are assigned distinct role indices $r \in \lbrace 0, 1, 2, 3 \rbrace$ instead of sharing `id=1`, avoiding 4-way self-aliasing without halving cache capacity; in SOR, pairing diamond/overlapped halo tiling [1] with stage rotation preserves unit stride within each time tile without skew-induced collisions.

---

## 5. Architectural Case Studies

![Figure 2: Intra-Tile SMEM Serialization and Measured H100 FP16 Tensor-Core GEMM](figures/fig2_gpu_stages.png)

**Figure 2:** **(a)** Exact intra-tile SMEM wavefront serialization ($A_ {\text{stage}}$, $A_ {\text{frag}}$ Model S, Total Intra WF / Ideal) for $128 \times 128 \times 32$ `fp32`: `CuTe<3,2,3>` retains $8\times$ stage conflicts, `CuTe<3,2,7>` retains $2\times$ Model S `LDS.32` conflicts, and `MinGF2` ($\mathrm{nnz}=4$) matches `DenseF2` ($\mathrm{nnz}=10$) at $1.0\times$ with 30% fewer `LOP3` ops. **(b)** *Measured NVIDIA H100 (`sm_90a`) silicon* `FP16` Tensor-Core GEMM (`Exp 6A`, bit-exact vs. `cuBLAS`): `Swizzle 128B` reaches 319.1 TFLOPS ($4.22\times$ `Unpadded`, +10.8% `Pad72`, 0% SMEM waste), while single-warpgroup `TMA+wgmma` reaches 145.4 TFLOPS (98.4% of `cuBLAS`) at $N=1024$ with only 6 `LOP3` ops.

### 5.1 GPU Shared Memory and Multi-Stage Pipelines

Consider a $T_ m \times T_ n \times T_ k = 128 \times 128 \times 32$ `fp32` contraction on a 32-bank GPU shared memory ($B=32, w=4\text{ B}, V_ {\max}=4$ for 128-bit `float4` accesses) using $64 \times 32$ warp tiles ($P=8$ warps) and $S=3$ circular pipeline stages.

During the transposed prologue store (`A_stage`), row-major global $A[m,k]$ is loaded via `float4` and stored transposed into $A_ s[k,m]$ (`ld=128`). Lane $\lambda$ writes $(4 k_ 4 + q)\cdot 128 + m_ {\mathrm{loc}}$ where `k_4 = lambda & 7` and `m_loc = lambda >> 3` in $\lbrace 0..3 \rbrace$. Because $128 \equiv 0 \pmod{32}$, all 8 values of $k_ 4$ collide on banks $0..3$ ($\kappa = 8.0$). On the subsequent fragment load (`A_frag`), warp lanes $(l_ m, l_ n)$ read $8 l_ m + 4j + (0..3)$ broadcast across $l_ n$. Why does arbitration differ between `A_stage` and `A_frag`? On NVIDIA GPUs (`sm_70` through `sm_90a`), 128-bit `LDS.128` executes across four 128 B quarter-warp phases (**Model Q**, isolating $l_ m$ from $l_ m+4$), whereas 32-bit `LDS.32` executes all 32 lanes in one phase (**Model S**, colliding $l_ m$ and $l_ m+4$ at $\kappa=2.0$). Both regimes are directly verified by H100 `ncu` counters: `Exp 1A` `LDS.128` incurs 0 `ld` conflicts (64 WF) across all schemes, whereas `Exp 1D` `LDS.32` triggers **33 `ld` conflicts (66 vs. 33 WF)** on unpadded and `CuTe Swizzle<3,2,7>` ($a \oplus ((a \gg 9 \mathbin{\mathrm{AND}} 7) \ll 2){}$, which covers $[9..11]$ for `A_stage` but misses bit 5). Conversely, `CuTe Swizzle<3,2,3>` ($a \oplus ((a \gg 5 \mathbin{\mathrm{AND}} 7) \ll 2){}$) clears `A_frag` but retains all **504 `st` bank conflicts (704 vs. 200 WF)** on `A_stage`. Applying Theorem 1 jointly across `A_stage` and `A_frag` over split source bits $\lbrace 5, 9, 10, 11 \rbrace$ ($m_ 5$ and $k_ {2..4}$) with $v=2$ yields 672 conflict-free matrices, with minimum-ALU sparsity $\mathrm{nnz}(F) = 4$:

$$
f(m,k) = \bigl((k \gg 2) \mathbin{\mathrm{AND}} 7\bigr) \oplus \bigl((m \gg 5) \mathbin{\mathrm{AND}} 1\bigr) \qquad \text{(10)}
$$

clearing *both* `A_stage` ($504 \to 0$ `st`) and Model S/Q `A_frag` ($33 \to 0$ `ld`) at 0% capacity waste while reducing SIMT GEMM `LOP3` SASS ops by 30% (56 vs. 80 for `Dense GF(2)` with $\mathrm{nnz}=10$).

**Sub-Beat Stage Rotation, Hopper `TMA`+`wgmma` `base_offset` Probe, and Where Rotation Stops.** When three logical actors issue narrow *8-bank (32 B) sub-beats* ($w_ {\mathrm{slice}}=8, d_ {\mathrm{tot}}=24 \le 32$), Eq. (9) with $\delta_ 0=44$ ($44 \bmod 32 = 12$) shifts windows onto $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace$, cutting H100 `Exp 1C` sub-beat `ncu` conflicts $128/130 \to 0/0$ ($1.12\times$ A100, $1.15\times$ H100). For 128 B-aligned Hopper `TMA` and `wgmma` descriptors [5, 33], static enumeration checks $1{,}536/1{,}536$ disjoint states under $\Delta\varphi_ s = (3s)\bmod 8$, and hardware `UTMALDG SWIZZLE_128B` (`Exp 5a`) adds zero producer ALU/latency (614.0 cyc) while dropping gather conflicts $119 \to 0$. Directly probing `SWIZZLE_128B` + `wgmma_m64n64k16` on H100 (`Exp 5c`) confirms why 128 B alignment must hold: shifting SMEM stage bases by +384 B succeeds without alignment faults and matches `cuBLAS` to `max_err` $= 1.19\times 10^{-7}$ when `GmmaDescriptor.base_offset=0` (since both `UTMALDG` and `HGMMA` XOR physical SMEM address bits $[7..9]$), whereas setting `base_offset=3` double-counts the phase shift (`max_err = 1.30`). Crucially, full-warp Tensor-Core GEMM (`Exp 6A`) and FlashAttention (`Exp 6B`) experiments (Section 6.4) prove that **dynamic per-stage phase rotation hurts end-to-end full-warp GPU pipelines** (-3.3% to -4.1% on A100 and -3.2% to -18.7% on H100 due to extra SMEM offset/swizzle ALU on every fragment load/store; 66 vs. 56 `LOP3` ops in GEMM, 95 vs. 41 in FlashAttention). We therefore **drop cross-stage GPU phase rotation as a full-warp speedup optimization** and apply it only to narrow NPU/sub-beat buffers and Eq. (9) dummy-array removal.

![Figure 3: Cycle-Accurate DRAMsim3 HBM Replay Across INT4 GEMV and Paged KV Decode](figures/fig3_hbm_pim_llm.png)

**Figure 3:** Cycle-accurate JEDEC `DRAMsim3` HBM replay across `INT4` GEMV ($D\in \lbrace 2048, 4096, 8192 \rbrace$) and Paged KV-Cache decode ($L=4096$): **(a)** 1-channel (16 GB/s) bandwidth comparing primary out-of-order `FR-FCFS` vs. in-order `FIFO` bounds; **(b)** 8-channel (128 GB/s) `FR-FCFS` bandwidth comparing host-interleaved `rorababgchco` vs. coarse PIM channel-sharded `rochrababgco`. Stronger `Row-Aligned Wave-BDL` closes raw `FR-FCFS` throughput to 89.4%–89.8%, while `Coupled Hyperblocking` halves row misses (3.50% $\to$ 1.94%), improves `FIFO` by +6.2–6.8 pp, and saves 10.9% memory footprint.

### 5.2 HBM and HBM-PIM Row Buffers in LLM Decode

Each bank in `HBM3e` or Samsung `FIM-DRAM`/`HBM-PIM` [21, 29] holds one open row buffer ($R_ {\mathrm{bytes}} = 1024\text{ B}$ or $2048\text{ B}$), behaving as a $k=1$ direct-mapped stateful cache where misses incur $t_ {\mathrm{RP}}+t_ {\mathrm{RCD}}+t_ {\mathrm{CAS}} \approx 42\text{ ns}$ vs. $14\text{ ns}$ hits. Two dual-array kernels in low-batch LLM decode suffer row conflicts.

**Group-Quantized GEMV (`INT4`/`MXFP4`, $G=32$).** Evaluating $y = Wx$ reads packed 4-bit weights $W$ (0.5 B/elt) alongside `FP16` group scales $S$ (2 B per 32 weights). Even when static weights and scales are aligned separately to 1 KB boundaries—`Row-Aligned Wave-BDL` placing 896 B weight tiles with 128 B slack ($1008\text{ B}/1136\text{ B} = 88.73$% density) and balanced 1 KB scale rows, matching W4A16 formats like Marlin [12] and ExactMoE [32]—issuing across $W$ and $S$ doubles active rows per tile (3.48%–3.58% row miss rate). Extending co-location to physical DRAM row boundaries, *Offline Coupled Row-Aligned Hyperblocking* packs 56 groups (896 B weights + 112 B `FP16` scales = 1,008 B useful payload at 98.44% density + 16 B row slack, saving 10.9% DRAM footprint vs. separate 1 KB-aligned $W+S$ tiles) into a single 1024 B DRAM row capsule:

$$
H_ {\mathrm{static}}\bigl[\mathrm{tileId},\enspace \lbrace W_ {\mathrm{subtile}}\enspace (896\text{ B}),\enspace S_ {\mathrm{subtile}}\enspace (112\text{ B}),\enspace \mathrm{pad}\enspace (16\text{ B}) \rbrace\bigr] \qquad \text{(11)}
$$

striped symmetrically across all banks. Because inference weights are static ($\eta_ {\mathrm{copy}} = 0$), row misses drop to $1/64 = 1.56$% regardless of $D$, and useful-payload bandwidth equals $0.9844\times$ raw bus bandwidth.

**Bank-Partitioned Paged KV-Cache.** In PagedAttention [20], independent 4 KB allocations collide across shared banks; even *bank-colored 4 KB pages* map every sub-row 0 to multiples of 4 banks ($\lbrace 0, 4, 8, 12 \rbrace$), causing bank-group hot spots. *Bank-Partitioned KV Hyperblocking* maps $K$ chunks onto banks $\lbrace 0..7 \rbrace$ and $V$ onto $\lbrace 8..15 \rbrace$, overlapping tile $t+1$'s $QK^T$ reads with tile $t$'s $PV$ accumulation across disjoint bank halves.

### 5.3 NPU Scratchpads and Ragged MoE Routing

Cloud TPUs, AWS Trainium, and NPU scratchpads use DMA-fed multi-bank SRAMs executing hyperblocking's prologue/compute/epilogue pipeline (and MLIR `linalg.pack`). In Mixture-of-Experts (MoE) layers, dynamic token routing varies $M_ e$ every step: MegaBlocks [13] executes dropless block-sparse GEMMs over padded tiles, BuddyMoE [39] mitigates CPU–GPU expert offloading stalls via functional substitution, while Cui et al. [9] overlap compute tiles with `All-to-All` collectives via persistent signaling. Inside each expert execution, Proposition 1 gives an $O(1)$ per-expert dispatch switch: run an unpacked micro-tile when $M_ e \lt M_ {\mathrm{crit}}$, and hyperblock when $M_ e \ge M_ {\mathrm{crit}}$ — composing cleanly with polymorphic kernel selectors such as RaMP [34] that adapt tile dimensions $(T_ m, T_ n)$ to routing load.

![Figure 4: Measured H100 24-Point MoE Latency and Cross-GPU M_crit Validation](figures/fig4_npu_moe_ragged.png)

**Figure 4:** **(a)** *Measured NVIDIA H100 (`sm_90a`) silicon* 24-point MoE kernel latency (ms) vs. $M_ e \in [8, 1024]$ (log scale): holding the $64 \times 64$ shape fixed, `Always-HB` beats `Unpacked 64x64`, `Pack-Unsw 64x64`, and `Pad64 64x64` across 24/24 shapes; 3-anchor boundary fit $\hat{M}_ {\mathrm{crit}} = 283$ classifies 20/21 held-out shapes (0.26% mean regret). **(b)** Cross-architecture `Always-HB` vs. `Unpacked (16x64)` speedup across **Tesla T4, H100, and A100** (48/51 = 94.1% held-out accuracy and 0.83% mean regret across 59 total shapes and $\hat{M}_ {\mathrm{crit}} \in \lbrace 103, 283, 669 \rbrace$).

---

## 6. Evaluation

We evaluate the proposed layouts across four verification tiers ([github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking)): (i) exact collision and descriptor checks (`sim/hyperblocking_sim.py`, seed 42), (ii) cycle-accurate 1-channel (16 GB/s) and 8-channel (128 GB/s) JEDEC HBM simulation in `DRAMsim3` [24] (`sim/run_dramsim3_validation.py`), (iii) **three physical NVIDIA GPU generations** (`sim/cuda_silicon_bench.cu`)—Tesla T4 (`sm_75`, 40 SMs, 4 MB L2, 215.7 GB/s stream peak), A100-SXM4-80GB (`sm_80`, 108 SMs, 40 MB L2, 1,365.3 GB/s), and H100 80GB HBM3 (`sm_90a`, 132 SMs, 50 MB L2, 1,969.8 GB/s) with `FP16` Tensor Cores, `cuBLAS`, `cuobjdump` SASS, and Nsight Compute (`ncu --clock-control none`) hardware counters, and (iv) T4/A100/H100 silicon-driven 64-rank EP64 MoE collective replays alongside parameterized NPU sensitivity sweeps.

### 6.1 GPU SMEM Contention and Mixed-Radix Scratchpad Traces

Table 3 and Figure 2(a) compare exact intra-tile wavefront counts, serialization ratios ($\kappa_ {\mathrm{st}}$ on transposed stores and $\kappa_ {\mathrm{fr,S}}$ on Model S fragment loads), and measured H100 `Exp 1A`/`1D` silicon counters across seven SMEM layouts on the running $128 \times 128 \times 32$ `fp32` tile. Unpadded `ld=128` suffers an $8\times$ transposed store collision and $2\times$ Model S load collision (2,688 Model S / 5,248 Model Q wavefronts), while odd padding (`ld=129`) breaks 16 B vectorization (4,864 Model S). Standard `CuTe Swizzle<3,2,3>` clears `A_frag` ($\kappa_ {\mathrm{fr,S}}=1.0$) but retains all 504 `A_stage` store conflicts ($8.0\times$, 2,176 WF), whereas expert `CuTe Swizzle<3,2,7>` (bits $[9..11] \to [2..4]$) clears `A_stage` (0 `st` conflicts) and Model Q `LDS.128` (4,352 WF) yet leaves bit 5 unswizzled—incurring $\kappa_ {\mathrm{fr,S}}=2.0$ (1,792 Model S WF and 33 `ncu` `LDS.32` conflicts). Both `Dense GF(2)` ($\mathrm{nnz}=10$) and `Min-nnz GF(2)` ($\mathrm{nnz}=4$) reach the exact intra-tile bound (1,280 Model S / 4,352 Model Q WF, 0 `st` and 0 `ld` conflicts, 0.00% waste), while `min-nnz` saves 30% bitwise `LOP3` instructions (56 vs. 80) in SIMT GEMM SASS.

**Table 3: GPU 32-Bank SMEM Contention ($128 \times 128 \times 32$ `fp32`): Model Wavefronts vs. Measured H100 `Exp 1A`/`1D` Silicon.**

| Layout Scheme | WF (S) | WF (Q) | $\kappa_ {\mathrm{st}} / \kappa_ {\mathrm{fr,S}}$ | H100 1A cyc | H100 `ncu` (`st` / 1D `ld`) | Waste |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| Unpadded (`ld=128`) | 2,688 | 5,248 | 8.0 / 2.0 | 20.30 | 504 / 33 confl. | 0.00% |
| Odd-Pad (`ld=129`, scalar) | 4,864 | 6,400 | 1.0 / 2.0 | 8.88 | scalar break | 0.78% |
| Aligned Pad (`ld=132`) | 2,176 | 4,736 | 4.0 / 2.0 | 12.41 | 216 / 33 confl. | 3.03% |
| `CuTe Swizzle<3,2,3>` | 2,176 | 5,248 | 8.0 / 1.0 | 20.30 | 504 / 0 confl. | 0.00% |
| `CuTe Swizzle<3,2,7>` | 1,792 | 4,352 | 1.0 / 2.0 | 8.82 | 0 / 33 confl. | 0.00% |
| `Dense GF(2)` ($\mathrm{nnz}=10$) | 1,280 | 4,352 | 1.0 / 1.0 | 8.80 | 0 / 0 (80 `LOP3`) | 0.00% |
| **`Min-nnz GF(2)` ($\mathrm{nnz}=4$)** | **1,280** | **4,352** | **1.0 / 1.0** | **8.80** | **0 / 0 (56 `LOP3`)** | **0.00%** |

On non-power-of-two NPU scratchpad banks ($B \in \lbrace 12, 24, 36, 48 \rbrace$ at $V=4$ and prime $B=31$ at $V=1$; Table 4), unpadded DMA transfers incur $2\times$ to $31\times$ intra-tile conflicts and $3\times$ cross-stage collisions. Because `CuTe` and `Triton` linear layouts operate strictly via bitwise XOR over $\mathbb{F}_ 2$, an exhaustive search confirms they leave a $2.00\times$ odd-factor conflict whenever $q \gt 1$ ($B \in \lbrace 36, 48, 31 \rbrace$), while coprime padding wastes 1.59%–8.57% capacity and leaves $\kappa_ {\mathrm{cross}}=3.00$. Modular rotation $\mathcal{L}_ {\mathrm{mod}}$ eliminates both intra-tile and cross-stage conflicts ($\kappa_ {\mathrm{intra}} = \kappa_ {\mathrm{cross}} = 1.00$) at 0.00% waste across every radix.

**Table 4: Mixed-Radix Scratchpad Contention Across Non-Power-of-Two Banks ($\mathcal{L}_ {\mathrm{mod}}$ Achieves 0.00% Waste).**

| Banks ($B, V$, `ld`) | Unp. ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) | Pad $\omega$ | Pad ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) | $\mathbb{F}_ 2$ ($\kappa_ {\mathrm{in}}$) | $\mathcal{L}_ {\mathrm{mod}}$ ($\delta_ {\mathrm{r}}, \delta_ {\mathrm{s}}$) | $\mathcal{L}_ {\mathrm{mod}}$ ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $B=12, V=4, \texttt{ld}=96$ | 3.00/3.00 | 4.00% | 1.00/3.00 | 1.00 | $(4,4)$ | **1.00/1.00** |
| $B=24, V=4, \texttt{ld}=96$ | 6.00/3.00 | 4.00% | 1.00/3.00 | 1.00 | $(4,8)$ | **1.00/1.00** |
| $B=24, V=4, \texttt{ld}=128$ | 2.00/3.00 | 8.57% | 1.00/3.00 | 1.00 | $(12,8)$ | **1.00/1.00** |
| $B=36, V=4, \texttt{ld}=144$ | 9.00/3.00 | 2.70% | 1.00/3.00 | 2.00 | $(4,8)$ | **1.00/1.00** |
| $B=48, V=4, \texttt{ld}=96$ | 12.00/3.00 | 4.00% | 1.00/3.00 | 2.00 | $(4,8)$ | **1.00/1.00** |
| $B=31, V=1, \texttt{ld}=62$ | 31.00/3.00 | 1.59% | 1.00/3.00 | 2.00 | $(1,8)$ | **1.00/1.00** |

### 6.2 HBM and HBM-PIM Quantized LLM Decode

We evaluate HBM decode first via direct-mapped 16-bank row-buffer traces (Table 5) and then via cycle-accurate JEDEC `DRAMsim3` replay against both unoptimized layouts and strong practitioner baselines (Tables 6–8, Figure 3). To reflect commodity HBM controllers cleanly, **`FR-FCFS` (out-of-order) is reported as our primary metric**, while `FIFO` is included strictly as an in-order PIM-sequencer sensitivity bound. All GEMV traces emit an identical 262,144 unique 16 B bursts across $D \in \lbrace 2048, 4096, 8192 \rbrace$, and all KV traces emit 524,288 unique 16 B bursts at $L=4096$.

In addition to single-array BDL, we add four practitioner baselines: (i) **Wave-Striped BDL**, which interleaves 16 (1-ch) or 128 (8-ch) separate BDL tiles per wave across all banks; (ii) **Row-Aligned Wave-BDL**, which aligns each 896 B weight block to 1 KB (128 B slack, 88.73% density) and stripes 1 KB-aligned scale rows separately across all banks; (iii) **Bank-Colored 4 KB PagedAttn**, which colors 4 KB contiguous physical pages across bank groups and streams heads in lockstep; and (iv) **Bank-XOR 1 KB Sub-Paged KV**, a bank-balanced sub-page allocator striping 1 KB rows across all banks during $QK^T$ then $PV$.

**Table 5: HBM-PIM 16-Bank Row-Buffer Trace Model (1 KB Row, $\alpha_ {\mathrm{rc}}=3.0$).**

| Workload | Layout Scheme | Miss (%) | Eff. BW (%) |
| :--- | :--- | ---: | ---: |
| INT4 GEMV ($D=1024..8192$) | Separate $W + S$ (Mean) | 41.78 (max 60.9) | 56.27 |
|  | Tiled Unpacked | 41.83 | 56.35 |
|  | Single-Array BDL | 7.65 | 86.80 |
|  | **Coupled Hyperblocking** | **1.56** | **96.97** |
| Paged KV ($524{,}288\times 16\text{ B}$) | Contiguous Strided KV | 100.00 | 33.33 |
|  | Naive PagedAttention | 28.38 | 63.79 |
|  | Bank-Colored 4 KB PagedAttn | 100.00 | 33.33 |
|  | Bank-XOR 1 KB Sub-Paged KV | 1.56 | 96.97 |
|  | **Bank-Part. KV HT** | **1.56** | **96.97** |

**Table 6: 1-Channel `DRAMsim3` HBM Replay (16 Banks, 1 KB Row; Primary = `FR-FCFS` (O), In-Order Bound = `FIFO` (F)).**

| Workload | Layout | BW_O (%) | Speedup_O | BW_F (%) | Miss_F (%) | Energy (O / F) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=2..8\text{K}$) | Separate $W+S$ | 52.40 | $1.00\times$ | 9.00 | 43.76 | 39.9 / 113.5 |
|  | Tiled Unpacked | 60.15 | $1.14\times$ | 28.84 | 6.44 | 37.4 / 47.2 |
|  | Single-Array BDL | 75.67 | $1.55\times$ | 39.64 | 1.93 | 32.7 / 38.8 |
|  | Wave-Striped BDL | 88.88 | $1.82\times$ | 69.15 | 1.95 | 31.8 / 33.4 |
|  | Row-Aligned Wave-BDL | 89.64 | $1.83\times$ | 71.91 | 3.58 | 32.5 / 34.0 |
|  | **Coupled HT** | **90.99** | **$1.86\times$** | **78.73** | **1.73** | **31.6 / 32.4** |
| Paged KV ($L=4096$) | Contiguous KV | 63.34 | $1.00\times$ | 2.05 | 100.00 | 39.6 / 318.4 |
|  | Naive PagedAttn | 49.26 | $0.78\times$ | 6.41 | 28.46 | 37.0 / 115.3 |
|  | Bank-Colored 4 KB | 47.27 | $0.75\times$ | 7.72 | 100.00 | 43.2 / 142.1 |
|  | Bank-XOR 1 KB | **91.93** | **$1.45\times$** | 75.62 | 1.81 | **31.5** / 32.7 |
|  | **Bank-Part. HT** | 91.06 | $1.44\times$ | **81.88** | **2.03** | 31.7 / **32.3** |

**1-Channel and 8-Channel Findings.** Three structural findings emerge in Tables 6 and 8. First, **4 KB contiguous page coloring fails even with careful head placement**: because a 4 KB block spans four consecutive 1 KB rows (4 $\cdot$ `page_id`), sub-row $r=0$ across heads lands solely on banks $\lbrace 0, 4, 8, 12 \rbrace$, causing `t_RRD_L` / `t_FAW` bank-group stalls that cap `FR-FCFS` bandwidth at 47.27% (1-ch) and 22.98% (8-ch). Second, **aligning separate BDL tiles (`Row-Aligned Wave-BDL`) closes raw `FR-FCFS` bandwidth**: by aligning weight tiles to 1 KB rows, `Row-Aligned Wave-BDL` reaches 89.64% (1-ch), 89.79% (`rorababgchco`), and 89.37% (`rochrababgco`), within 1.24–1.36 pp of `Coupled HT` (90.61%–91.15%), whereas unaligned `Wave-Striped BDL` (45.79%) and non-partitioned `Bank-XOR 1 KB` (45.27%) collapse under coarse channel sharding (`rochrababgco`). Third, **row co-location still provides three concrete advantages over `Row-Aligned Wave-BDL`**: `Coupled HT` nearly halves DRAM row misses (3.50% $\to$ 1.94% under `rochrababgco`, 3.58% $\to$ 1.73% under 1-ch `FIFO`), boosts in-order `FIFO` bandwidth by +6.22–6.82 pp (78.63%–78.73% vs. 71.91%–72.41%), and eliminates the 128 B weight-tile padding overhead—saving **10.9% DRAM footprint** (98.44% vs. 88.73% useful payload density) while sustaining 91.18% (116.7 GB/s) / 90.54% (115.9 GB/s) alongside `Bank-Part. HT`.

**$2 \times 2$ Layout vs. Schedule Ablation.** Table 7 cross-evaluates layout vs. issuing order at $D=4096$ and $L=4096$. On `INT4` GEMV, 16-bank wave interleaving provides most of the `FR-FCFS` recovery (75.67% $\to$ 88.88%), while 1 KB capsule alignment cuts `ACT` commands (5,086 $\to$ 4,222 sequentially) and adds the final +2.11 pp raw (+9.58 pp `FIFO`) to reach 90.99% raw / 89.57% useful payload. On `Paged KV`, $8+8$-bank $QK^T+PV$ overlap provides the primary gain over sequential execution (49.32% $\to$ 91.06%). Because every open row serves 64 contiguous 16 B bursts, the layout also satisfies the physical granularity assumptions of online PIM runtimes such as PATTON [18] and RH+ [17].

**Table 7: $2 \times 2$ Layout vs. Schedule Ablation in 1-Channel `DRAMsim3` ($D=4096$ GEMV, $L=4096$ KV; O = FR-FCFS, F = FIFO; Useful GEMV = 98.44% Density).**

| Workload | Layout + Schedule | Raw BW_O (%) | Raw BW_F (%) | Miss_F (%) | Useful BW (O / F %) | Energy (O / F pJ/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=4096$) | `BDL_Sequential` | 75.67 | 39.64 | 1.93 | 75.67 / 39.64 | 32.74 / 38.79 |
|  | `BDL_16BankWave` | 88.88 | 69.15 | 1.95 | 88.88 / 69.15 | 31.75 / 33.39 |
|  | `Capsule_Sequential` | 79.63 | 40.63 | 1.61 | 78.39 / 40.00 | 32.27 / 38.31 |
|  | **`Capsule_16BankWave`** | **90.99** | **78.73** | **1.73** | **89.57 / 77.50** | **31.65 / 32.42** |
| Paged KV ($L=4096$) | `BankPart_Sequential` | 49.32 | 39.41 | 1.60 | 49.32 / 39.41 | 36.16 / 38.71 |
|  | **`BankPart_Pipelined`** | **91.06** | **81.88** | **2.03** | **91.06 / 81.88** | **31.66 / 32.31** |

**Table 8: Cycle-Accurate 8-Channel `DRAMsim3` Stack Replay (128 Banks, 128.0 GB/s Raw Peak; Imb. = Max/Mean Channel Reads).**

| Workload | Layout | FR-FCFS (%) | `rochr.` (%) | FIFO (%) | Peak (GB/s) | Imb. (`rochr.`) | Energy (O pJ/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=2..8\text{K}$) | Separate $W+S$ | 28.79 | 12.91 | 6.44 | 36.85 | 1.000 | 46.55 |
|  | Single-Array BDL | 13.25 | 12.55 | 5.56 | 16.96 | 1.000 | 63.55 |
|  | Wave-Striped BDL | 88.89 | 45.79 | 29.29 | 113.78 | 1.000 | 31.71 |
|  | Row-Aligned Wave-BDL | 89.79 | 89.37 | 72.41 | 114.93 | 1.000 | 32.47 |
|  | **Coupled HT** | **91.15** | **90.61** | **78.63** | **116.67** | **1.000** | **31.64** |
| Paged KV ($L=4096$) | Contiguous KV | 20.14 | 8.64 | 0.26 | 25.78 | 2.000 | 53.95 |
|  | Naive PagedAttn | 14.69 | 16.35 | 3.97 | 18.80 | 1.125 | 59.64 |
|  | Bank-Colored 4 KB | 22.98 | 50.16 | 19.68 | 29.41 | 1.000 | 45.66 |
|  | Bank-XOR 1 KB | **91.92** | 45.27 | 76.42 | **117.66** | 1.000 | **31.50** |
|  | **Bank-Part. HT** | 91.18 | **90.54** | **82.09** | 116.71 | **1.000** | 31.63 |

### 6.3 Ragged MoE Routing: Multi-GPU EP64 Replay and NPU Model

To evaluate 64-rank EP64 MoE collectives without synthetic penalty constants, we drive 25-seed (5,000-step) collective replays directly from measured T4, A100, and H100 kernel curves (`sim/silicon_results_{t4,a100,h100}.json`) using each GPU's strictly out-of-sample 3-anchor threshold $\hat{M}_ {\mathrm{crit}} \in \lbrace 103, 669, 283 \rbrace$ (Section 3.4). Table 9 reports Mean Rank ($\bar{T}_ r$), Barrier Max Rank ($\max_ r T_ r$), Pure Wait ($\max_ r T_ r - \bar{T}_ r$), and p99 straggler latency, including `Unpacked (16x64)` in every regime:

- **256-Expert Decode ($\bar{M}_ e = 24$, 4 experts/rank):** On T4 ($\hat{M}=103$), routing straddles the cutoff, so $\mathcal{J}^{\ast}$-Guided beats all fixed policies: Mean Rank 0.411 ms ($4.31\times$ vs. `Full-Pad-128`), Max-Rank Barrier $0.599 \pm 0.002\text{ ms}$ (**$1.122\times$** vs. `Unpacked`, **$2.993\times$** vs. `Full-Pad-128`, **$1.165\times$** vs. `Always-HB`), and p99 $0.879 \pm 0.023\text{ ms}$ (**$1.237\times$** vs. `Unpacked`; holding $1.000\times$ to $1.132\times$ under token-conserving 6,144-token sweeps). Conversely, on A100 ($\hat{M}=669$) and H100 ($\hat{M}=283$), compact $16 \times 64$ micro-tiles remain faster throughout decode, so $\mathcal{J}^{\ast}$-Guided selects `Unpacked` on 100% of decode batches — matching `Unpacked`'s latency with 0% oracle regret while avoiding `Always-HB`'s $1.38\times$ to $1.76\times$ and `Pad-128`'s $3.71\times$ to $5.64\times$ barrier slowdowns (0.259 vs. 0.358 / 0.962 ms on H100; 0.331 vs. 0.582 / 1.867 ms on A100).
- **Large-Batch Prefill (1 expert/rank, up to $M_ e=1024$):** When load straddles $\hat{M}=283$ (H100) and 669 (A100), selective switching beats both single-strategy baselines: on **H100 Prefill ($\bar{M}_ e=200$)**, $\mathcal{J}^{\ast}$-Guided cuts Mean Rank (0.078 ms vs. 0.081 `Unp` / 0.094 `HB`), cuts Max-Rank by **$1.156\times$** vs. `Unpacked` (0.144 vs. 0.167 ms) and **$1.699\times$** vs. `Pad-128` (0.245 ms), and cuts p99 from 0.221 to **0.157 ms** ($1.412\times$; exact oracle match at 0.078 / 0.144 / 0.157 ms); at $\bar{M}_ e=384$ it cuts Max-Rank to 0.156 ms ($1.410\times$ vs. 0.220 ms `Unp`, $1.609\times$ vs. 0.251 ms `Pad-128`). On **A100 Prefill ($\bar{M}_ e=384$)**, $\mathcal{J}^{\ast}$-Guided achieves lowest Mean Rank (0.185 ms vs. 0.190 `Unp` / 0.205 `HB`) and matches `Always-HB`/oracle Max-Rank at **0.369 ms** ($1.095\times$ vs. 0.404 ms `Unp`, $1.369\times$ vs. 0.505 ms `Pad-128`). On T4 ($\bar{M}_ e=200, M_ e \le 512$), $\mathcal{J}^{\ast}$-Guided beats `Unpacked` Max-Rank by $1.368\times$ (0.707 vs. 0.967 ms), while $128 \times 128$ `Pad-128` wins T4 $M_ e=512$ (0.570 ms), motivating composition with polymorphic tile selectors like RaMP [34].

**Parameterized 64-Bank NPU & All-to-All Sensitivity.** On an uncached 64-bank NPU SRAM model without a GPU L2 cushion ($c_ {\mathrm{pack},0}=14.0, M_ {\mathrm{crit}}=40$, assumed bank-conflict penalty $0.14 \to 0.92$, padding factor 0.45, 12 µs/tok), decode Max-Rank improves by $1.337\times$ (3.893 vs. 5.204 ms) across 50–400 GB/s `All-to-All` fabrics ($1.321\times$ to $1.327\times$). We emphasize that these NPU-specific numbers reflect model assumptions rather than physical NPU silicon, whereas Table 9 uses measured GPU curves.

**Table 9: Multi-GPU Silicon-Driven 64-Rank EP64 MoE Collective Replay (25 Seeds $\times$ 200 Steps; 95% CIs).**

| GPU / Regime | Strategy | Mean (ms) | Max/Bar. (ms) | Wait | p99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| T4 Decode ($\bar{M}_ e=24$, $\hat{M}=103$, 4/rk) | Unpacked (`16x64`) | 0.416 $\pm$ 0.000 | 0.672 $\pm$ 0.003 | 0.256 | 1.087 $\pm$ 0.031 |
|  | Always-HB (`64x64`) | 0.584 $\pm$ 0.000 | 0.698 $\pm$ 0.002 | 0.114 | 0.992 $\pm$ 0.024 |
|  | **$\mathcal{J}^{\ast}$-Guided** | **0.411 $\pm$ 0.000** | **0.599 $\pm$ 0.002** | 0.188 | **0.879 $\pm$ 0.023** |
| A100 Prefill ($\bar{M}_ e=384$, $\hat{M}=669$, 1/rk) | Unpacked (`16x64`) | 0.190 $\pm$ 0.000 | 0.404 $\pm$ 0.000 | 0.213 | 0.406 $\pm$ 0.000 |
|  | Always-HB (`64x64`) | 0.205 $\pm$ 0.000 | **0.369 $\pm$ 0.000** | 0.164 | **0.370 $\pm$ 0.000** |
|  | **$\mathcal{J}^{\ast}$-Guided** | **0.185 $\pm$ 0.000** | **0.369 $\pm$ 0.000** | 0.184 | **0.370 $\pm$ 0.000** |
| H100 Decode ($\bar{M}_ e=24$, $\hat{M}=283$, 4/rk) | Unpacked (`16x64`) | **0.249 $\pm$ 0.000** | 0.260 $\pm$ 0.000 | 0.011 | 0.294 $\pm$ 0.004 |
|  | Always Full-Pad-128 | 0.961 $\pm$ 0.000 | 0.962 $\pm$ 0.000 | 0.001 | 0.963 $\pm$ 0.000 |
|  | Always-HB (`64x64`) | 0.348 $\pm$ 0.000 | 0.358 $\pm$ 0.000 | 0.010 | 0.363 $\pm$ 0.000 |
|  | **$\mathcal{J}^{\ast}$-Guided** | **0.249 $\pm$ 0.000** | **0.259 $\pm$ 0.000** | 0.011 | **0.281 $\pm$ 0.000** |
| H100 Prefill ($\bar{M}_ e=200$, $\hat{M}=283$, 1/rk) | Unpacked (`16x64`) | 0.081 $\pm$ 0.000 | 0.167 $\pm$ 0.001 | 0.086 | 0.221 $\pm$ 0.000 |
|  | Always Full-Pad-128 | 0.241 $\pm$ 0.000 | 0.245 $\pm$ 0.000 | 0.004 | 0.251 $\pm$ 0.000 |
|  | Always-HB (`64x64`) | 0.094 $\pm$ 0.000 | **0.144 $\pm$ 0.000** | 0.050 | **0.157 $\pm$ 0.000** |
|  | **$\mathcal{J}^{\ast}$-Guided** | **0.078 $\pm$ 0.000** | **0.144 $\pm$ 0.000** | 0.066 | **0.157 $\pm$ 0.000** |

### 6.4 Multi-Generation GPU Silicon Validation (T4, A100, and H100)

We benchmark six standalone CUDA experiment groups (`sim/cuda_silicon_bench.cu`; results in `sim/silicon_results_{t4,a100,h100}.json`) across **Tesla T4 (`sm_75`)**, **A100-SXM4-80GB (`sm_80`)**, and **H100 80GB HBM3 (`sm_90a`)**, plus `cuobjdump --dump-sass` disassembly and H100/A100 Nsight Compute (`ncu --clock-control none`) hardware bank-conflict counters (bit-exact or $\lt 10^{-3}$ FP32 parity verified on all kernels; Tables 10–11):

- **Single-warp `SMEM`, `CuTe` comparison, and H100 `ncu` (pure layout, `Exp 1A`/`1D`):** Min-nnz $\mathbb{F}_ 2$ swizzling cuts transposed `A_stage` cycles from $16.10 \to 4.47$ ($3.60\times$, T4), $15.89 \to 4.53$ ($3.51\times$, A100), and $15.72 \to 4.42$ ($3.56\times$, H100) at 0% waste, cutting total stage+fragment cycles by $2.30\times$ to $2.33\times$. Vectorized `A_frag` runs conflict-free even unpadded (4.46 vs. 4.34 T4, 4.54 vs. 4.37 A100, 4.57 vs. 4.37 H100), confirming **Model Q** quarter-warp `LDS.128` arbitration across all three GPUs: H100 `ncu` measures **0 `ld` bank conflicts / 64 `ld` wavefronts** on all tested schemes in `Exp 1A`, while `Unpadded` and `CuTe Swizzle<3,2,3>` both incur **504 `st` bank conflicts (704 `st` wavefronts)** vs. **0 `st` conflicts (200 wavefronts, $3.52\times$ reduction)** under Min-nnz $\mathbb{F}_ 2$, Dense $\mathbb{F}_ 2$, and `CuTe Swizzle<3,2,7>`. Under narrow `LDS.32` loads (`Exp 1D`, Table 3), however, H100 `ncu` measures **33 `ld` conflicts / 66 `ld` wavefronts** on `CuTe Swizzle<3,2,7>` vs. **0 `ld` conflicts / 33 `ld` wavefronts** on Min-nnz and Dense $\mathbb{F}_ 2$. Breaking 16 B alignment via `Odd-Pad` (`ld=129`) slows $N=2048$ SIMT GEMM on T4 ($4.66 \to 3.50\text{ TFLOPS}$) and H100 ($35.67 \to 31.11\text{ TFLOPS}$).
- **128 B Sub-Beat Phase Rotation (`Exp 1C`) & Hopper `TMA` (`Exp 5`):** Testing 3-stage concurrent `Swizzle<3,4,3>` sub-beats directly on A100 and H100, $(3s)\bmod 8$ rotation speeds up pipeline cycles from $15.57 \to 13.94\text{ cyc}$ ($1.12\times$, A100) and $16.53 \to 14.42\text{ cyc}$ ($1.15\times$, H100), matching $\delta_ 0=44$; H100 `ncu` confirms **128 `ld` + 130 `st` conflicts (192 `ld` / 579 `st` WF) drop to 0 `ld` + 0 `st` (64 `ld` / 449 `st` WF, exact $3.00\times$ load WF drop)**. On Hopper `UTMALDG` hardware `TMA` (`Exp 5a`, `cuobjdump` confirms 1 `UTMALDG` per kernel, `max_err = 0.0`), `CU_TENSOR_MAP_SWIZZLE_128B` matches `SWIZZLE_NONE` load latency (614.0 cyc), incurs zero producer ALU instructions, and cuts consumer `LDS` gather bank conflicts from **119 $\to$ 0** (200 $\to$ 81 WF, $4.51 \to 4.33\text{ cyc}$). At 264-CTA 3-stage pipeline scale (`Exp 5b`), `SWIZZLE_NONE` (0.0761 ms), `SWIZZLE_128B` ($\Delta\varphi=0$, 0.0761 ms), and `SWIZZLE_128B + (3s)%8` (0.0777 ms) are throughput-neutral because 614-cycle global `TMA` fetch latency dominates SMEM sub-beat arbitration without `wgmma` consumers; additionally, `Exp 5c` verifies that leaving descriptor `base_offset=3` on a 384 B-misaligned pointer causes silent corruption (`max_err = 1.30`) vs. exact $1.19\times 10^{-7}$ accuracy at `base_offset=0`.
- **Equal-Tiling `FP32` SIMT GEMM Deconfounding (`Exp 2`):** Adding the exact equal-tiling `Packed-Unswizzled` control on A100 and H100 ($N \in [512, 8192]$) separates panel packing from SIMT XOR instruction cost. At small/mid $N \le 1088$, `Packed+HB` beats both `Packed-Unswizzled` and `Unpadded` end-to-end (e.g., $N=1088$: 9.39 vs. 8.98 and 8.67 TFLOPS on A100; 16.86 vs. 15.62 and 15.80 TFLOPS, +7.9% e2e / +8.5% kernel vs. `Pack-Unsw` on H100). At large $N \in [3072, 8192]$, equal-tiling `Packed-Unswizzled` beats `Unpadded` up to $N=8192$ on H100 (40.03 e2e / 40.60 kernel vs. 36.63 TFLOPS, **+9.3% e2e / +10.8% kernel**; +9.1% at $N=3072$) and $N=6144$ on A100 (16.06 vs. 15.98), proving global panel packing (removing L2/TLB stride misses) drives large $N$ SIMT GEMM gains. Meanwhile, `cuobjdump` shows software `GF(2)` address math inside the unrolled $8 \times 8$ SIMT inner loop expands `LOP3` counts from **12 (`Pack-Unswizzled`) to 58 (`Packed+HB`)** (both 2,048 `FFMA`s), capping large $N$ SIMT `Packed+HB` at 31.16 (H100) and 14.97 TFLOPS (A100).
- **`FP16` Tensor-Core GEMM (`Exp 6A`) & FlashAttention (`Exp 6B`, Figure 2(b), Table 10):** Evaluating `ldmatrix`+`mma.sync` Tensor-Core kernels on A100 and H100 (`rel_err = 0.0` vs. `cuBLAS`), `Swizzle 128B` (0% SMEM waste) beats both `Unpadded` and `Pad+72B` across every tested matrix size ($N \in [1024, 8192]$): reaching **166.7 TFLOPS** ($3.53\times$ `Unpadded`, +8.6% `Pad72`) in A100 GEMM ($N=8192$), **136.1 TFLOPS** ($4.14\times$ `Unpadded`, +25.1% `Pad72`) in A100 FlashAttention ($N=4096$), **319.1 TFLOPS** ($4.22\times$ `Unpadded`, +10.8% `Pad72`) in H100 GEMM ($N=4096$), and **262.8 TFLOPS** ($5.19\times$ `Unpadded`, +23.2% `Pad72`) in H100 FlashAttention ($N=4096$). H100 `ncu` confirms **5,505,024 $\to$ 0** SMEM `ld` bank conflicts in GEMM (6.29M $\to$ 786K WF) and **4,128,768 $\to$ 0** in FlashAttention alongside $2.36\times$ and $3.61\times$ fewer L2 read sectors vs. `Pad72`. Single-warpgroup `TMA+wgmma` reaches **145.4 TFLOPS** (98.4% of `cuBLAS`) at $N=1024$ with only **6 `LOP3`** ops, though our single-CTA educational kernels trail multi-stage CTA-clustered `cuBLAS` (769.5 TFLOPS) at large $N \ge 2048$. Rotating `BK`-row stage offsets (`Rot`) inside Tensor-Core loops degrades throughput by 3.3%–18.7% (GEMM) and 9.2%–16.6% (FlashAttention) due to per-stage modulo arithmetic, falsifying full-warp stage rotation there.
- **Cold-L2 `INT4` ($G=32$) GEMV vs. `Marlin` (pure layout, `Exp 3`):** Co-locating 896 B weights and 112 B `FP16` scales inside 1024 B rows (`max_err = 0.0`) accelerates L2-flushed execution across all three GPUs ($M=16{,}384$ on T4; $M=32{,}768$, 151 MB $\gt$ 40–50 MB L2 on A100/H100): +6.6%–11.7% vs. Separate on T4 ($66.5 \to 74.3\text{ GB/s}$ at $D=4096$; $68.4 \to 76.2\text{ GB/s}$ at $D=8192$), +4.8%–11.4% vs. Separate (+3.2%–11.2% vs. `Marlin`) on A100 (279.3–322.0 Sep / 283.6–322.7 Marlin $\to$ 292.6–358.8 GB/s), and +3.2%–11.9% vs. Separate (+2.5%–11.3% vs. `Marlin`) on H100 (458.5–536.7 Sep / 461.5–539.6 Marlin $\to$ 473.0–600.8 GB/s). H100 `ncu` reveals +4.87% higher DRAM traffic (79.20 vs. 75.52 MB) from scale alignment padding paired with -12.23% fewer L1 global load sectors (120.10M vs. 136.84M), isolating coalesced single-stream fetching as the speedup mechanism.
- **Ragged MoE Equal-Shape Controls & Multi-GPU $M_ {\mathrm{crit}}$ (`Exp 4`, `Exp 6C`, Figure 4):** Holding tile geometry fixed at $64 \times 64$ in `Exp 4` (24 shapes, $M_ e \in [8, 1024]$), `Always-HB` (including runtime pack time) beats `Unpacked 64x64` (24/24 on A100 $1.09\times$ to $1.20\times$, 24/24 on H100 $1.01\times$ to $1.13\times$), `Pack-Unsw 64x64` (24/24 on A100 $1.11\times$ to $1.22\times$, 24/24 on H100 $1.07\times$ to $1.15\times$), and `Pad64 64x64` ($1.007\times$ to $1.079\times$ A100, $1.00\times$ to $1.05\times$ H100). Under Tensor-Core FP16 MoE (`Exp 6C`), $64 \times 64$ `Always-HB` beats `Pack-Unpad` on 24/24 shapes ($2.76\times$ to $3.60\times$ A100; $2.20\times$ to $4.12\times$ H100) and `Pack-Pad` on 23/24 A100 / 21/24 H100 shapes, while unpacked $16 \times 64$ wins 23/24 A100 / 22/24 H100 shapes against fixed $64 \times 64$ and `cuBLAS` grouped GEMM (0.092 ms vs. 0.168 ms at $M_ e=1024$ on H100) leads at high token density. Comparing adaptive $16 \times 64$ vs. $64 \times 64$ in `Exp 4`, empirical crossovers sit at 96 (T4), 320 (H100), and 384 (A100), while 3-anchor fits $\hat{M}_ {\mathrm{crit}} \in \lbrace 103, 283, 669 \rbrace$ classify 48/51 (94.1%) held-out shapes at 0.83% mean regret.

**Table 10: Measured `FP16` Tensor-Core GEMM (`Exp 6A`) and FlashAttention (`Exp 6B`) on NVIDIA A100 & H100 (TFLOPS; `rel_err = 0.0`).**

| GPU / Workload | Size | Unpad | Pad72 | Swiz128 | Swiz+Rot | TMA | cuBLAS / Gain |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| A100 `Exp 6A` GEMM | $N=1024$ | 23.8 | 59.9 | **63.6** | 63.6 | -- | 80.7 / **+6.1%** ($2.67\times$) |
|  | $N=4096$ | 44.0 | 143.7 | **160.4** | 153.7 | -- | 257.6 / **+11.6%** ($3.64\times$) |
|  | $N=8192$ | 47.2 | 153.5 | **166.7** | 161.0 | -- | 267.5 / **+8.6%** ($3.53\times$) |
| H100 `Exp 6A` GEMM | $N=1024$ | 30.2 | 80.3 | 86.6 | 83.8 | **145.4** | 147.8 / **98.4%** (+7.9%) |
|  | $N=4096$ | 75.6 | 288.1 | **319.1** | 259.4 | 272.1 | 736.2 / **+10.8%** ($4.22\times$) |
|  | $N=8192$ | 79.4 | 276.7 | **298.3** | 252.4 | 201.0 | 769.5 / **+7.8%** ($3.76\times$) |
| A100 `Exp 6B` Attn ($BH=64, D=64$) | $L=2048$ | 30.6 | 99.3 | **128.1** | 114.9 | -- | -- / **+29.0%** ($4.18\times$) |
|  | $L=4096$ | 32.9 | 108.8 | **136.1** | 121.1 | -- | -- / **+25.1%** ($4.14\times$) |
| H100 `Exp 6B` Attn | $L=1024$ | 44.5 | 153.4 | **200.5** | 177.9 | -- | -- / **+30.7%** ($4.51\times$) |
|  | $L=4096$ | 50.7 | 213.3 | **262.8** | 219.2 | -- | -- / **+23.2%** (**$5.19\times$**) |

**Table 11: Summary of Multi-Generation GPU Silicon Validation (`T4 sm_75`, `A100 sm_80`, `H100 sm_90a`, SASS & `ncu`).**

| Experiment (GPU / Scope) | Baseline / Control | Hyperblocking / Counter | Measured Result |
| :--- | :--- | :--- | :--- |
| SMEM `1A`/`1D` (3 GPUs, `ncu`) | `Unp`: 504 `st`; `CuTe327`: 33 `ld` | **0 / 0 confl.** (`Min-nnz GF(2)`) | **2.30x–2.33x** cyc; **-30%** `LOP3` vs. dense |
| `Exp 6A/6B` TC (A100/H100) | `Unp` & `Pad72` (0 SMEM confl.) | **Swizzle 128B** (bit-exact `cuBLAS`) | **2.67x–5.19x** Unp; **+6.1–30.7%** Pad72 (Rot hurts) |
| H100 `TMA Exp 5a/5c/6A` | `SWIZZLE_NONE` (119 `ld` confl.) | **SWIZZLE_128B** (`bo=0` at +384 B) | **119 $\to$ 0** confl.; **145.4 TF** (**98.4%** `cuBLAS`, $N=1\text{K}$) |
| `INT4` GEMV (T4/A100/H100) | `Sep` & `Marlin-Style` (539.6 GB/s) | **1 KB Capsule** (**600.8 GB/s** H100) | **+3.2–11.9%** Sep; **+2.5–11.3%** Marlin (**-12.2%** L1 sec.) |
| A100/H100 MoE (fixed $64 \times 64$) | `Unp64`, `PackUnsw64`, `Pad64` | **Always-HB** (**24/24** shapes each) | **1.01x–1.22x** (SIMT); **2.20x–4.12x** TC `Unpad64` |
| Multi-GPU $M_ {\mathrm{crit}}$ (51 held-out) | Fixed $M \in [0, \infty]$ ($\le 82.4$%) | Homosk. 3-anchor $\lbrace 103, 669, 283 \rbrace$ | **48/51 (94.1%)**, **0.83%** mean reg. (vs. $\ge 5.5$%) |

### 6.5 Scope, Limitations, and Hardware Targets

With `FP16` Tensor-Core GEMM/Attention (`mma.sync` and single-warpgroup Hopper `TMA`+`wgmma`), equal-tiling controls, `Row-Aligned Wave-BDL`, `Marlin`-aligned W4A16, `ncu` DRAM/L2/SMEM counters, and 24-point multi-GPU calibration measured across T4, A100, and H100, four scope boundaries remain: **First (multi-warpgroup `wgmma` and Blackwell `tcgen05`/`TMEM`):** our Hopper `TMA`+`wgmma` kernel (`Exp 6A`) runs one warpgroup per CTA (98.4% of `cuBLAS` at $N=1024$ vs. 37% at $N=4096$); persistent warp-specialized `TMA`+`wgmma` schedules [33] at large $N$ and Blackwell `sm_100` `tcgen05`/`TMEM` remain future hardware targets. **Second (physical HBM-PIM and NPU `SBUF` silicon):** `DRAMsim3` captures JEDEC HBM timing across 1 and 8 channels and Section 6.1 models mixed-radix NPU scratchpads analytically, leaving physical PIM prototypes (with PATTON [18] / RH+ [17]) and TPU/NPU silicon unmeasured. **Third (HBM `FR-FCFS` parity vs. aligned separate BDL):** once `Row-Aligned Wave-BDL` aligns weight blocks to 1 KB, `FR-FCFS` closes to 89.4%–89.8% vs. 90.6%–91.2% for `Coupled HT`, so row co-location's main DRAM advantages are halving misses (`3.50% -> 1.94%`), +6.2–6.8 pp in-order `FIFO` gains, and 10.9% smaller DRAM footprint. **Fourth (L2-resident MoE pack fusion):** direct `Unpacked 64x64` Tensor-Core kernels outrun two-kernel `Pack+HB 64x64` inside 40–50 MB L2 (`Exp 6C`), motivating fused epilogue/TMA packing [3].

---

## 7. Conclusion

The zero-associativity conflict pathology analyzed in 1998 for direct-mapped CPU caches recurs across GPU shared memory, single-row-buffer HBM/HBM-PIM banks, and DMA-managed NPU scratchpads. Repairing `USC-CS-98-671` via full-matrix column-HNF compression with deduplicated write-back and zero-waste bank-phase rotation, pairing minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ swizzles and mixed-radix $\mathcal{L}_ {\mathrm{mod}}$ with coupled DRAM capsules, and gating runtime packing behind calibrated $M_ {\mathrm{crit}}$ cutoffs yields concrete gains validated across three NVIDIA GPU generations (`T4`, `A100`, `H100`) and `DRAMsim3`. Joint $\mathbb{F}_ 2$ swizzling clears `SMEM` bank conflicts ($504 \to 0$ `st` vs. `CuTe<3,2,3>`; $33 \to 0$ `LDS.32` `ld` vs. `CuTe<3,2,7>`; -30% `LOP3` ops vs. dense $\mathbb{F}_ 2$), accelerates `FP16` Tensor-Core GEMM and FlashAttention $2.67\times$ to $5.19\times$ over unpadded `SMEM` (+6.1%–30.7% and up to $3.6\times$ lower L2 read traffic vs. `Pad72`), accelerates cold-L2 `INT4` GEMV +3.2%–11.9% (+2.5%–11.3% vs. Marlin-aligned, -12.2% L1 global sectors), and classifies 48/51 (94.1%) held-out MoE shapes (0.83% regret). In `DRAMsim3`, coupled capsules sustain 90.6%–91.2% `FR-FCFS`, halving row misses and saving 10.9% DRAM footprint vs. `Row-Aligned Wave-BDL`, while cross-stage GPU phase rotation is dropped for full-warp kernels and physical HBM-PIM/Blackwell `TMEM`/NPU validation remains future work.

---

## Acknowledgments

This work revisits and extends `USC-CS-98-671`, co-authored with Rafael H. Saavedra at the University of Southern California in 1998. Research development, algebraic modeling, `DRAMsim3` and CUDA benchmark implementation, literature curation, and manuscript writing were heavily assisted by Antigravity, an agentic AI assistant developed by Google DeepMind. To provide independent verification beyond qualitative review, the author validated all quantitative claims through deterministic test suites checked in the artifact repository: exhaustive C++17 host unit tests (`HOST_SELF_TEST` checking 10 algebraic, HNF, `Swizzle<3,4,3>`, `CuTe<3,2,3>`/`<3,2,7>`, dense $\mathbb{F}_ 2$, and capsule invariants), zero-duplicate/zero-coalescing burst assertions inside `DRAMsim3`, bit-exact/`FP16`/`FP32` parity checks against `cuBLAS` and CPU references on T4, A100, and H100, `cuobjdump` SASS instruction counts, A100/H100 Nsight Compute hardware counters, and reproducible JSON trace scripts. The author takes full responsibility for all contents of this paper.

---

## References

[1] Vinay Bandishti, Irshad Pananilath, and Uday Bondhugula. Tiling stencil computations to maximize parallelism. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*, pages 40:1–40:11, 2012. DOI: [10.1109/SC.2012.107](https://doi.org/10.1109/SC.2012.107).

[2] Jeff Bilmes, Krste Asanović, Chee-Whye Chin, and Jim Demmel. Optimizing matrix multiply using PHiPAC: A portable, high-performance, ANSI C coding methodology. In *Proceedings of the 11th International Conference on Supercomputing (ICS)*, pages 340–347, 1997. DOI: [10.1145/263580.263662](https://doi.org/10.1145/263580.263662).

[3] Uday Bondhugula. High performance code generation in MLIR: An early case study with GEMM. *arXiv preprint arXiv:2003.00532*, 2020. DOI: [10.48550/arXiv.2003.00532](https://doi.org/10.48550/arXiv.2003.00532).

[4] Uday Bondhugula, Albert Hartono, J. Ramanujam, and P. Sadayappan. A practical automatic polyhedral parallelizer and locality optimizer. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 101–113, 2008. DOI: [10.1145/1375581.1375595](https://doi.org/10.1145/1375581.1375595).

[5] Christin David Bose, Cesar Avalos Baddouh, Junrui Pan, and Timothy G. Rogers. When and why to use TMA: A workload-grounded characterization of tensor memory acceleration on NVIDIA Hopper GPUs. *arXiv preprint arXiv:2610.34907*, 2026. DOI: [10.48550/arXiv.2610.34907](https://doi.org/10.48550/arXiv.2610.34907).

[6] Siddhartha Chatterjee, Vibhor V. Jain, Alvin R. Lebeck, Shyam Mundhra, and Mithuna Thottethodi. Nonlinear array layouts for hierarchical memory systems. In *Proceedings of the 13th International Conference on Supercomputing (ICS)*, pages 444–453, 1999. DOI: [10.1145/305138.305231](https://doi.org/10.1145/305138.305231).

[7] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Meghan Cowan, Haichen Shen, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. TVM: An automated end-to-end optimizing compiler for deep learning. In *Proceedings of the 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, pages 578–594, 2018. URL: https://www.usenix.org/conference/osdi18/presentation/chen; preprint DOI: [10.48550/arXiv.1802.04799](https://doi.org/10.48550/arXiv.1802.04799).

[8] Stephanie Coleman and Kathryn S. McKinley. Tile size selection using cache organization and data layout. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 279–290, 1995. DOI: [10.1145/207110.207162](https://doi.org/10.1145/207110.207162).

[9] Minyu Cui, Anna Wingkvist, and Morgan Ericsson. Fine-grained computation-communication overlap via tile-level signaling and scheduling for mixture-of-experts. In *Proceedings of the 55th International Conference on Parallel Processing (ICPP)*, 2026. DOI: [10.1145/3832810.3832907](https://doi.org/10.1145/3832810.3832907).

[10] Alain Darte, Robert Schreiber, and Gilles Villard. Lattice-based memory allocation. *IEEE Transactions on Computers*, 54(10):1242–1257, 2005. DOI: [10.1109/TC.2005.195](https://doi.org/10.1109/TC.2005.195).

[11] Karim Esseghir. Improving data locality for caches. Master's thesis, Department of Computer Science, Rice University, 1993. Handle: https://hdl.handle.net/1911/17049.

[12] Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In *Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)*, pages 239–251, 2025. DOI: [10.1145/3710848.3710871](https://doi.org/10.1145/3710848.3710871).

[13] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia. MegaBlocks: Efficient sparse training with mixture-of-experts. In *Proceedings of Machine Learning and Systems (MLSys)*, 2023. arXiv:2211.15841; DOI: [10.48550/arXiv.2211.15841](https://doi.org/10.48550/arXiv.2211.15841).

[14] Roman Gareev, Tobias Grosser, and Michael Kruse. High-performance generalized tensor operations: A polyhedral approach. *ACM Transactions on Architecture and Code Optimization*, 15(3):34:1–34:27, 2018. DOI: [10.1145/3235029](https://doi.org/10.1145/3235029).

[15] Kazushige Goto and Robert A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM Transactions on Mathematical Software*, 34(3):12:1–12:25, 2008. DOI: [10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053).

[16] Adrian Horga, Ahmed Rezine, Sudipta Chattopadhyay, Petru Eles, and Zebo Peng. Symbolic identification of shared memory based bank conflicts for GPUs. *Journal of Systems Architecture*, 127:102518, 2022. DOI: [10.1016/j.sysarc.2022.102518](https://doi.org/10.1016/j.sysarc.2022.102518).

[17] Yongchan Jung, Shafayat Mowla Anik, Byeong Kil Lee, and Jeeho Ryoo. RH+: Row-hit-optimized scheduling for PIM-based LLM inference. *arXiv preprint arXiv:2606.05511*, 2026. DOI: [10.48550/arXiv.2606.05511](https://doi.org/10.48550/arXiv.2606.05511).

[18] Hangyeol Kim, Sanghyun Lee, Teokkyu Suh, and Joo-Young Kim. PATTON: Enabling commodity PIM for production LLM serving. *arXiv preprint arXiv:2609.11392*, 2026. DOI: [10.48550/arXiv.2609.11392](https://doi.org/10.48550/arXiv.2609.11392).

[19] Sriram Krishnamoorthy, Muthu Baskaran, Uday Bondhugula, J. Ramanujam, Atanas Rountev, and P. Sadayappan. Effective automatic parallelization of stencil computations. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 235–244, 2007. DOI: [10.1145/1250734.1250761](https://doi.org/10.1145/1250734.1250761).

[20] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, pages 611–626, 2023. DOI: [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165).

[21] Young-Cheon Kwon, Suk Han Lee, Jaehoon Lee, Sang-Hyuk Kwon, Je Min Ryu, Jong-Pil Son, O Seongil, Hak-Soo Yu, Haesuk Lee, Soo Young Kim, Youngmin Cho, Jin Guk Kim, Jongyoon Choi, Hyun-Sung Shin, Jin Kim, BengSeng Phuah, HyoungMin Kim, Myeong Jun Song, Ahn Choi, Daeyoung Kim, SooYoung Kim, Eun-Bong Kim, David Wang, Shinhaeng Kang, Yuhwan Ro, Seungwoo Seo, Jinsu Song, Jaeyoun Youn, Kyomin Sohn, and Nam Sung Kim. A 20nm 6GB function-in-memory DRAM, based on HBM2 with a 1.2TFLOPS programmable computing unit using bank-level parallelism, for machine learning applications. In *IEEE International Solid-State Circuits Conference (ISSCC)*, pages 350–352, 2021. DOI: [10.1109/ISSCC42613.2021.9365862](https://doi.org/10.1109/ISSCC42613.2021.9365862).

[22] Monica S. Lam, Edward E. Rothberg, and Michael E. Wolf. The cache performance and optimizations of blocked algorithms. In *Proceedings of the Fourth International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, pages 63–74, 1991. DOI: [10.1145/106972.106981](https://doi.org/10.1145/106972.106981).

[23] Vincent Lefebvre and Paul Feautrier. Automatic storage management for parallel programs. *Parallel Computing*, 24(3–4):649–671, 1998. DOI: [10.1016/S0167-8191(98)00029-5](https://doi.org/10.1016/S0167-8191(98)00029-5).

[24] Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. DRAMsim3: A cycle-accurate, thermal-capable DRAM simulator. *IEEE Computer Architecture Letters*, 19(2):106–109, 2020. DOI: [10.1109/LCA.2020.2973991](https://doi.org/10.1109/LCA.2020.2973991).

[25] Wei Li and Keshav Pingali. Access normalization: Loop restructuring for NUMA computers. *ACM Transactions on Computer Systems*, 11(4):353–375, 1993. DOI: [10.1145/161568.161599](https://doi.org/10.1145/161568.161599).

[26] Zhiwen Mo, Yu Cheng, Lei Wang, Zhengju Tang, Lei Xu, Guoyu Li, Yuqi Dong, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, Luo Mai, Zhi Yang, Wayne Luk, and Hongxiang Fan. TileSight: A first-principles tile-centric analytical GPU performance model from cores to clusters. *arXiv preprint arXiv:2607.22432*, 2026. DOI: [10.48550/arXiv.2607.22432](https://doi.org/10.48550/arXiv.2607.22432).

[27] Sungdo Moon and Rafael H. Saavedra. Hyperblocking: A data reorganization method to eliminate cache conflicts in tiled loop nests. Technical Report USC–CS–98–671, Computer Science Department, University of Southern California, Los Angeles, CA, 1998.

[28] Lenore M. Mullin. Machine shape and hierarchical blocking: A mathematics of arrays formalization, with an open problem in hierarchical shape occupancy. *arXiv preprint arXiv:2608.10119*, 2026. DOI: [10.48550/arXiv.2608.10119](https://doi.org/10.48550/arXiv.2608.10119).

[29] Jaehyun Park, Jaewan Choi, Kwanhee Kyung, Michael Jaemin Kim, Yongsuk Kwon, Nam Sung Kim, and Jung Ho Ahn. AttAcc! unleashing the power of PIM for batched transformer-based generative model inference. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, pages 103–119, 2024. DOI: [10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422).

[30] Neungsoo Park, Bo Hong, and Viktor K. Prasanna. Tiling, block data layout, and memory hierarchy performance. *IEEE Transactions on Parallel and Distributed Systems*, 14(7):640–654, 2003. DOI: [10.1109/TPDS.2003.1214317](https://doi.org/10.1109/TPDS.2003.1214317).

[31] Gabriel Rivera and Chau-Wen Tseng. Data transformations for eliminating conflict misses. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 38–49, 1998. DOI: [10.1145/277650.277661](https://doi.org/10.1145/277650.277661).

[32] Amjad Saab. Every expert counts: ExactMoE for memory-efficient W4A16 inference. *arXiv preprint arXiv:2608.15383*, 2026. DOI: [10.48550/arXiv.2608.15383](https://doi.org/10.48550/arXiv.2608.15383).

[33] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:2407.08608; DOI: [10.48550/arXiv.2407.08608](https://doi.org/10.48550/arXiv.2407.08608).

[34] Vyom Sharma and Debajyoti Datta. RaMP: Runtime-aware megakernel polymorphism for mixture-of-experts. *arXiv preprint arXiv:2604.26039*, 2026. DOI: [10.48550/arXiv.2604.26039](https://doi.org/10.48550/arXiv.2604.26039).

[35] Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu, and Christopher Ré. ThunderKittens: Simple, fast, and adorable AI kernels. In *International Conference on Learning Representations (ICLR)*, 2025. arXiv:2410.20399; DOI: [10.48550/arXiv.2410.20399](https://doi.org/10.48550/arXiv.2410.20399).

[36] Olivier Temam, Elana D. Granston, and William Jalby. To copy or not to copy: A compile-time technique for assessing when data copying should be used to eliminate cache conflicts. In *Proceedings of Supercomputing*, pages 410–419, 1993. DOI: [10.1145/169627.169762](https://doi.org/10.1145/169627.169762).

[37] Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Jack Kosaian, Mark Hoemmen, Haicheng Wu, Andrew Kerr, Matt Nicely, Duane Merrill, Dustyn Blasig, Fengqi Qiao, Piotr Majcher, Paul Springer, Markus Hohnerbach, Jin Wang, and Manish Gupta. CUTLASS 3.x and CuTe: Hierarchical layouts for high-performance tensor linear algebra. https://github.com/NVIDIA/cutlass, 2023.

[38] Vasily Volkov and James W. Demmel. Benchmarking GPUs to tune dense linear algebra. In *Proceedings of the ACM/IEEE Conference on Supercomputing (SC)*, pages 31:1–31:11, 2008. DOI: [10.1145/1413370.1413402](https://doi.org/10.1145/1413370.1413402).

[39] Yun Wang, Lingyun Yang, Senhao Yu, Yixiao Wang, Ruixing Li, Zhixiang Wei, James Yen, and Zhengwei Qi. BuddyMoE: Exploiting expert redundancy to accelerate memory-constrained mixture-of-experts inference. In *Proceedings of the ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP)*, 2026. arXiv:2511.10054; DOI: [10.48550/arXiv.2511.10054](https://doi.org/10.48550/arXiv.2511.10054).

[40] R. Clint Whaley and Jack J. Dongarra. Automatically tuned linear algebra software. In *Proceedings of Supercomputing (SC)*, pages 1–27, 1998. DOI: [10.1109/SC.1998.10004](https://doi.org/10.1109/SC.1998.10004).

[41] Michael E. Wolf and Monica S. Lam. A data locality optimizing algorithm. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 30–44, 1991. DOI: [10.1145/113445.113449](https://doi.org/10.1145/113445.113449).

[42] Shihan Yuan, Zuoyan Zhang, Guanghui Song, Jun Peng, Fang Wang, Zhuo Tang, Kenli Li, and Jie Zhao. A decoupled analytical model for tile size selection in affine programs. *ACM Transactions on Architecture and Code Optimization*, 23(2):20:1–20:25, 2026. DOI: [10.1145/3806056](https://doi.org/10.1145/3806056).

[43] Field G. Van Zee and Robert A. van de Geijn. BLIS: A framework for rapidly instantiating BLAS functionality. *ACM Transactions on Mathematical Software*, 41(3):14:1–14:33, 2015. DOI: [10.1145/2764454](https://doi.org/10.1145/2764454).

[44] Xiao Zhang, Yaoyao Ding, Bolin Sun, Yang Hu, Tatiana Shpeisman, and Gennady Pekhimenko. Hexcute: A compiler framework for automating layout synthesis in GPU programs. In *Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization (CGO)*, 2026. DOI: [10.1109/CGO68049.2026.11395194](https://doi.org/10.1109/CGO68049.2026.11395194).

[45] Keren Zhou, Mario Lezcano-Casado, Adam P. Goucher, Akhmed Rakhmati, Jeff Niu, Justin Lebar, Pawel Szczerbuk, Peter Bell, Phil Tillet, Thomas Raoux, and Zahi Moudallal. Linear layouts: Robust code generation of efficient tensor computation using $\mathbb{F}_ 2$. In *Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS)*, pages 132–146, 2026. DOI: [10.1145/3760250.3762221](https://doi.org/10.1145/3760250.3762221).
