# Hyperblocking Revisited: Conflict-Free Tiled Layouts and Staging Cost Models for Partitioned Accelerator Memories

**Sungdo Moon** (`sungdo.moon@gmail.com`)  
*Independent Researcher • Author of `USC-CS-98-671`*  
*Based on and extending USC Technical Report USC–CS–98–671 (1998) with Rafael H. Saavedra • Artifact: [github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking)*  
November 2026

---

## Abstract

In 1998, Moon and Saavedra [23] introduced *hyperblocking* to eliminate conflict misses in direct-mapped caches by interleaving concurrently accessed tiles so footprint spacing scales linearly with array dimension. Although general-purpose CPUs moved toward high-associativity caches, contemporary accelerators rely on explicitly partitioned, non-associative memories—GPU shared memory (`SMEM`) and Hopper/Blackwell `TMEM`, single-row-buffer `HBM-PIM` banks, and DMA-managed NPU scratchpads—where power-of-two strides and concurrent transfers cause analogous bank and row conflicts.

We revisit and adapt hyperblocking for zero-associativity partitioned memories. First, we repair five defects in the 1998 formulation by replacing rational sub-matrix inversion with full-matrix integer column Hermite Normal Form (HNF) plus deduplicated write-back, fixing loop bounds, and eliminating the 25–50% dummy-array space waste via circular bank-phase rotation. Second, we generalize the 1998 $CCM^{\ast}$ heuristic to a staging cost envelope $\mathcal{J}^{\ast}$ calibrated by a three-probe protocol and derive a closed-form dynamic packing threshold $M_ {\mathrm{crit}}$. Third, we combine minimal-gate $\mathbb{F}_ 2$ XOR swizzles (and modular rotation for mixed-radix banks) with cross-stage phase rotation, evaluating against practitioner layouts (`CuTe Swizzle<3,2,3>`, `Triton` $\mathbb{F}_ 2$ layouts, `Wave-Striped BDL`, `Bank-Colored 4 KB PagedAttn`, and `Bank-XOR 1 KB Sub-Paged KV`) using trace models, 1- and 8-channel `DRAMsim3` replay, T4-driven 64-rank MoE simulation, and NVIDIA Tesla T4 (`sm_75`) CUDA kernels.

On T4 silicon, $\mathbb{F}_ 2$ swizzling eliminates intra-warp `SMEM` staging conflicts (`16.10` to `4.48` cycles, zero waste), packed hyperblocking beats unpadded `FP32` GEMM above the 4 MB L2 threshold (+4.3%–5.9% end-to-end), offline `INT4` capsules improve cold-cache GEMV by +6.6%–11.7%, and prospective calibration ($M_ {\mathrm{crit}}=116$) cuts T4-driven EP64 MoE decode p99 latency by $1.23\times$ over unpacked micro-tiles ($2.11\times$ over full padding). In `DRAMsim3`, coupled weight/scale capsules and bank-partitioned KV pages sustain 91.0%–91.2% raw HBM bandwidth under `FR-FCFS` (116.7 GB/s at 8 channels; $1.44\times$ to $1.86\times$ over contiguous baselines and $1.98\times$ to $2.00\times$ over wave/XOR baselines under coarse channel placement) and 78.6%–82.1% under in-order `FIFO`. Cross-stage rotation (`TMEM`/`TMA`) and NPU `SBUF` behaviors remain modeled trace targets reserved for physical validation alongside equal-tiling GPU controls.

---

## 1. Introduction

In `USC-CS-98-671`, Moon and Saavedra [23] examined why loop tiling often failed to achieve predictable performance on direct-mapped CPU caches. Although tiling [19, 35] shrinks the active working set and reduces capacity misses, non-unit strides across row-major arrays cause concurrently accessed tiles to collide in the cache sets. Tile-size selection heuristics [8, 10, 19] could optimize either tile aspect ratio or working-set capacity, but not both consistently across matrix sizes. Conversely, naive copy optimization [31] recopied blocks inside outer loops, incurring $O(N^3/T)$ copy overhead and risking coherence errors when arrays were modified in place.

Hyperblocking addressed both problems in two steps. First, an analytic diagnostic model ($CCM^{\ast}$) quantified how aspect ratio and working-set pressure interact in direct-mapped caches. Second, a prologue transformation packed accessed tiles into a $(2m+1)$-dimensional *hyperblocked array* $H$, interleaving tiles from concurrently referenced arrays so their footprints partitioned the cache without self- or cross-interference. With conflict misses removed, long-distance software prefetching could advance without polluting the cache, dropping simulated L1 miss rates in matrix multiplication from 4.39%–17.18% to 1.93% without prefetching and 0.006% with prefetching, while keeping execution time nearly flat across input sizes $N$ ($\pm 0.52\text{ ns/iter}$ on DEC Alpha 4000/710 vs. $\pm 72.35\text{ ns/iter}$ for LRW) [23].

**Table 1: Comparison between Original Hyperblocking (`USC-CS-98-671`, 1998) and the Extended Formulation.**

| Dimension | Original Hyperblocking (1998) | Extended Formulation |
| :--- | :--- | :--- |
| **Target memory** | Direct-mapped ($k=1$) L1 CPU data cache | Zero-Associativity Partitioned Memories (ZAPM): GPU 32-bank `SMEM`/`TMEM`, `HBM-PIM` 1-way row buffers, NPU `SBUF` |
| **Diagnostic model** | $CCM^{\ast}(\varepsilon, \rho)$ on capacity + cross misses | Analytical envelope $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ + discrete threshold $M_ {\mathrm{crit}}$ |
| **Lattice compression** | Naive matrix inversion ($D = \tilde{H}^{-1}$, breaks outside $\mathrm{im}(H){}$ and drops nonzero dependent columns) | Exact integer full-matrix column HNF, $H U = [\Lambda \enspace \mathbf{0}]$ with $U \in \mathrm{GL}_ d(\mathbb{Z})$, + deduplicated write-back |
| **Cross-array isolation** | Whole-matrix copy + physical dummy blocks (25–50% memory/cache waste) | Zero-waste ($x=0$) circular bank-window phase rotation ($\Delta_ r$), streaming panels, or offline coupled DRAM capsules |
| **Multi-ref / skewed loops** | 4-way self-aliasing in LU; compiler code-gen slowdown in skewed SOR | Role-colored sub-tiles in LU; diamond/overlapped halo packing for stencils; $\mathbb{F}_ 2$ XOR swizzles |
| **Temporal staging** | Prologue $\to$ Main $\to$ Epilogue (serial CPU prefetch) | Async circular pipelines (`TMA` / `cp.async` / `DMA`) with cross-stage bank arbitration; zero-copy offline weights |

### 1.1 Limitations of the 1998 Formulation and Motivation

Despite those results, `USC-CS-98-671` left five technical issues unresolved (summarized in Table 1):

1. **Dummy-array capacity overhead:** Satisfying $C = (l+x)E$ across an interleaved global array left 25% of cache and DRAM unused in matrix multiplication ($x=1, l=3$) and 50% unused in LU on SPARCstation, penalizing set-associative caches.
2. **Self-aliasing under multiple references:** In-place LU decomposition accessed four distinct tiles of the same matrix $A$; assigning them one array ID produced modulo $C$ set collisions among all four blocks.
3. **Non-unimodular lattice inversion and indexing typos:** Section 4.2 inverted $\tilde{H} = [0, 2;\enspace 1, 1]$ into $D = [-1/2, 1;\enspace 1/2, 0]$ (which evaluates to integers only on points inside $\mathrm{im}(\tilde{H})$, yields half-integers on odd ambient coordinates outside $\mathrm{im}(\tilde{H})$, and omits nonzero dependent columns in rank-deficient loops), and Figures 4 and 5(d) swapped $T_ k/T_ i$ bounds and tile/point indices.
4. **Omitted copy baselines:** Selective copy optimization [31] and bounded panel buffers were not included in the 1998 comparison.
5. **CPU cache evolution:** General-purpose x86 and ARM processors soon adopted 8- to 16-way L1/L2 caches and hardware prefetchers, diminishing the urgency of conflict elimination on CPU L1.

In contrast, current AI and HPC accelerators avoid tag-searched associative caches in local memory tiers in favor of explicitly banked SRAMs and direct-mapped DRAM buffers. On Hopper and Blackwell GPUs, each Streaming Multiprocessor divides shared memory (`SMEM`) into 32 independent 4-byte banks; warp-specialized kernels overlap asynchronous `TMA` fills, `wgmma`/`tcgen05` tensor-core reads, and `TMEM`-to-`SMEM` epilogues across circular pipeline stages, creating cross-stream bank collisions even when each stage is swizzled on its own.

The same structural constraint appears in DRAM and neural accelerators. Each bank in `HBM3e` or Samsung `HBM-PIM` [18] holds a single open row buffer ($k=1$), so quantized LLM decode thrashes row buffers whenever weights and scales (or $K$ and $V$ cache pages) map to the same bank without co-location. Likewise, TPUs, AWS Trainium, and NPU scratchpads rely on DMA-fed multi-bank SRAMs whose transfers mirror hyperblocking's prologue and epilogue; during ragged Mixture-of-Experts (MoE) routing, bank conflicts at power-of-two token counts amplify collective barrier tails across ranks.

This paper repairs the lattice and memory-waste defects of `USC-CS-98-671` and extends hyperblocking to these three non-associative memory hierarchies. To keep exposition concrete, we thread a $128 \times 128 \times 32$ `fp32` contraction tile on a 32-bank memory ($V_ {\max}=4$) as a running example across sections. Section 2 reviews related layout and compiler techniques. Section 3 develops the staging cost envelope $\mathcal{J}^{\ast}$, packing threshold $M_ {\mathrm{crit}}$, and three-probe calibration. Section 4 presents full-matrix column-HNF compression, $\mathbb{F}_ 2$ swizzle synthesis, mixed-radix modular rotation, and circular bank-window stage rotation. Section 5 details the GPU, HBM-PIM, and NPU constructions, Section 6 evaluates them against practitioner baselines (`CuTe`, `Triton`, `Wave-Striped BDL`, `Bank-Colored 4 KB`, `Bank-XOR 1 KB`) via trace models, 1- and 8-channel `DRAMsim3` replay (with $2 \times 2$ ablation), T4-driven 64-rank MoE replay, and CUDA measurements on Tesla T4 silicon, and Section 7 concludes.

---

## 2. Related Work

Several lines of compiler and systems work developed after 1998 address subsets of the conflict and packing problem.

**Padding, Block Data Layouts, and Array Algebra.** Soon after `USC-CS-98-671`, Rivera and Tseng [27] used compile-time intra- and inter-array padding to remove conflict misses without copying. Chatterjee et al. [6] studied 4D blocked layouts and space-filling Morton orders for cache-oblivious execution, Park, Hong, and Prasanna [26] showed that Block Data Layouts (BDL) avoid self-interference and TLB thrashing on dense linear algebra, and Meister et al. [21] surveyed GPU bank-conflict avoidance primitives including swizzling and stride padding. Mullin [24] formalizes hierarchical blocking and shape occupancy in Mathematics of Arrays, linking abstract array shapes cleanly to machine blocking hierarchies. Whereas BDL and array-shape formalisms organize single arrays into contiguous tiles, hyperblocking coordinates multiple arrays concurrently to maintain bank/row disjointness across paired streams (§5.2).

**Panel Packing in Dense Linear Algebra.** PHiPAC [2], ATLAS [34], GotoBLAS [12], and BLIS [37] eliminated whole-matrix copy bloat by packing bounded $m_ c \times k_ c$ and $k_ c \times n_ c$ panels on the fly into L1/L2-sized buffers. Goto and van de Geijn [12] showed that amortizing this copy across inner micro-kernel loops keeps workspace to $O(k_ c(m_ c+n_ c))$ instead of $O(N^2)$. Our cost envelope $\mathcal{J}^{\ast}$ adopts the same separation between amortized packing cost and full-tensor duplication.

**Polyhedral Compilation, Analytical Modeling, and MoE Layouts.** Polyhedral compilers automated affine loop and data transformations in PLUTO [4], introduced overlapped and diamond tiling [1, 16] to eliminate the skew-induced slowdown observed in the 1998 SOR benchmark [23], and lowered packed tiles inside LLVM/MLIR [3, 11]. MLIR's `linalg.pack` and `linalg.unpack` operations correspond directly to hyperblocking's prologue and epilogue, while autotuners such as TVM [7] rely on empirical search to pick tile shapes. Analytical performance models such as TileSight [22] (tile execution DAGs and cache reuse across GPU clusters) and TileMind [36] (decoupled cache-residency modeling across arbitrary rectangular and non-rectangular tiles) predict tile shapes without exhaustive profiling, yet abstract away sub-bank serialization $\kappa$ and dynamic runtime repack breakeven $M_ {\mathrm{crit}}$; Eq. (3) and Eq. (4) complement both frameworks at the local container boundary. In Mixture-of-Experts execution, RaMP [29] selects polymorphic megakernel shapes per expert load, Cui et al. [9] overlap computation and communication via tile-level signaling, ExactMoE [28] packs W4A16 expert weights to curb memory bloat, and BuddyMoE [33] exploits expert redundancy under memory constraints; Eq. (4) provides an $O(1)$ dynamic guard deciding when runtime input-panel packing pays off beneath such execution engines.

**GPU Layout Algebras and Processing-in-Memory.** NVIDIA's `CuTe` layout algebra in `CUTLASS` [32] composes hierarchical `(Shape, Stride)` maps with bitwise XOR `Swizzle<B,M,S>` functors and `TMA`/`TMEM` descriptors, while ThunderKittens [30] automates swizzled shared-memory tile abstractions inside declarative GPU primitives and Bose et al. [5] characterize Hopper `TMA` swizzle efficiency and async descriptor overheads on real workloads. Horga et al. [13] detect GPU shared-memory bank conflicts symbolically across arbitrary indexing expressions. Triton Linear Layouts [39] model thread, register, and shared-memory mappings as linear maps over $\mathbb{F}_ 2$, verifying conflict freedom via submatrix rank tests, and Hexcute [38] automates single-stage layout synthesis via constraint solving. Building on those single-tile algebraic solvers, we isolate the exact injective/surjective rank conditions in Theorem 1, minimize gate sparsity $\mathrm{nnz}(F)$, add circular cross-stage phase rotation for overlapping multi-stage pipelines (left as descriptor trace targets relative to [5]), handle non-power-of-two bank radices, and evaluate against both `CuTe Swizzle<3,2,3>` and `Triton` $\mathbb{F}_ 2$ layouts (§6.1). In `HBM-PIM` [18, 25], PATTON [15] manages online hierarchical PIM granules during LLM attention decode, and RH+ [14] adjusts controller scheduling stride to curb row `ACT`/`PRE` thrashing. Offline coupled weight/scale capsules and bank-partitioned KV pages operate cleanly below both schedulers by ensuring 64 contiguous intra-row bursts per open page.

---

## 3. Cost Model for Partitioned Memories

### 3.1 The 1998 $CCM^{\ast}$ Model

Consider an $N \times N$ tiled matrix multiplication $C[i,j] += A[i,k]\cdot B[k,j]$ on a direct-mapped cache of $C$ words with $b$-word lines. Assuming self-interference is avoided, capacity misses per iteration for $A$, $B$, and $C$ (with tile sizes $T_ j, T_ k$) plus cross-interference on $B$ yield [23]:

$$
CCM = \frac{1}{b}\left(\frac{1}{T_ j} + \frac{1}{T_ k} + \frac{T_ j + T_ k}{C}\right) = \frac{(\varepsilon + 1)(\rho + 1)}{b\sqrt{C \varepsilon \rho}} \qquad \text{(1)}
$$

where $\varepsilon \equiv \max(T_ j,T_ k)/\min(T_ j,T_ k) \ge 1$ is *tile eccentricity* and $\rho \equiv C/(T_ j T_ k) \ge 1$ is the *inverse relative working set*. Minimized at $T_ j = T_ k = \sqrt{C}$ ($CCM_ {\mathrm{ideal}} = 4/(b\sqrt{C}){}$), the normalized miss ratio is:

$$
CCM^{\ast}(\varepsilon,\rho) \equiv \frac{CCM}{CCM_ {\mathrm{ideal}}} = \frac{(\varepsilon+1)(\rho+1)}{4\sqrt{\varepsilon\rho}} \ge 1. \qquad \text{(2)}
$$

Figure 1(a) evaluates Eq. (2) analytically across $C=1024, b=4, N \in [128,512]$: `ESS` keeps $\rho \approx 1$ at the cost of skewed tiles ($\text{mean } CCM^{\ast} = 5.47 \pm 1.88$), `LRW` enforces $\varepsilon = 1$ while suffering working-set collapse at power-of-two strides ($\text{mean } 1.40 \pm 0.82$, max $8.03$), `TSS` alternates between them ($\text{mean } 1.30 \pm 0.74$, max $8.03$), and 1998 hyperblocking ($x=1, l=3$) fixes $CCM^{\ast} = 1.250$ across all $N$.

### 3.2 Zero-Associativity Partitioned Memory (ZAPM)

**Definition 1 (Zero-Associativity Partitioned Memory).** A *Zero-Associativity Partitioned Memory* $\mathrm{ZAPM}(B, w, g, S_ {\mathrm{cap}})$ is a local memory tier of total capacity $S_ {\mathrm{cap}}$ partitioned into $B$ independent, non-associative ($k=1$) physical containers (cache sets, SRAM banks, or DRAM row buffers), each of port/word width $w$ bytes and backed by a slower store of transaction width $g$ words. Under a concurrent service group issuing $d$ distinct container-slot requests (distinct word addresses within an SRAM warp or pipeline sub-beat port cycle, or distinct open-row tags across DRAM banks) across $B$ containers, execution incurs $W = \max_ {0 \le b \lt B} D_ b$ serialized wavefronts, where $D_ b$ counts distinct non-broadcast addresses (or row misses) mapped to container $b$, and $W^{\ast} = \lceil d / B \rceil$ is the conflict-free lower bound.

The container serialization penalty is $\kappa \equiv W / W^{\ast} \ge 1$, with $\kappa = 1$ denoting conflict-free execution (or broadcast-merged accesses). When layout padding or dummy blocks reserve a fraction $\omega \in [0, 1)$ of container capacity, the usable working set shrinks to $(1 - \omega)$, increasing the effective inverse working set to $\rho_ {\mathrm{eff}} = \rho / (1 - \omega)$.

![Figure 1: Analytical CCM* Diagnostic Map and J* Staging Cost Surface](figures/fig1_unified_contour.png)
**Figure 1.** Analytical cost models across zero-associativity parameters: **(a)** normalized cache-miss ratio $CCM^{\ast}(\varepsilon,\rho)$ (vertical axis, log scale) vs. working-set capacity inflation $\rho$ and tile eccentricity $\varepsilon$ ($C=1024, b=4, N \in [128,512]$); **(b)** analytical staging cost surface $\mathcal{J}^{\ast}(\varepsilon,\kappa)$ vs. bank/row serialization $\kappa$ and eccentricity $\varepsilon$ ($\rho=1$): in the running $128 \times 128 \times 32$ example, `Unpadded PoT` sits at $\kappa=8$ ($\mathcal{J}^{\ast}=4.50$), `Aligned Pad` trades 3.03% waste for $\kappa=4$ ($\mathcal{J}^{\ast}=2.51$), `1998 Dummy HT` reaches $\kappa=1$ with 25% waste ($\mathcal{J}^{\ast}=1.09$), and `Generalized HT` reaches $\mathcal{J}^{\ast}=1.00$.

**Analytical Staging Cost Envelope ($\mathcal{J}^{\ast}$).** For a tiled $K$-reduction or tensor contraction $C[M,N] += \sum_ K A[M,K]\cdot B[K,N]$ on $\mathrm{ZAPM}(B,w,g,S_ {\mathrm{cap}})$ with tile dimensions $(T_ m, T_ n, T_ k)$, eccentricity $\varepsilon = \max(T_ m,T_ n)/\min(T_ m,T_ n)$, effective inverse working set $\rho_ {\mathrm{eff}} = \rho/(1-\omega)$, container serialization $\kappa$, and amortized reorganization ratio $\eta_ {\mathrm{copy}}$, let $\Phi(\varepsilon,\rho_ {\mathrm{eff}})$ denote the backing-store shape/capacity factor. Total backing-store traffic per output tile over the $K$-loop scales as $\frac{MNK}{g}(1/T_ n + 1/T_ m)$. In an area-constrained cache ($T_ m T_ n \propto S_ {\mathrm{cap}}/\rho_ {\mathrm{eff}}$), $1/T_ m + 1/T_ n = \frac{\varepsilon+1}{\sqrt{\varepsilon T_ m T_ n}}$ normalizes relative to $\varepsilon=\rho_ {\mathrm{eff}}=1$ as $\Phi_ {\mathrm{area}} = \frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}} \ge 1$. In a circular local SRAM holding double- or multi-buffered panels $A_ s[T_ k, T_ m]$ and $B_ s[T_ k, T_ n]$ across $S$ stages ($S \cdot T_ k (T_ m + T_ n) w \le S_ {\mathrm{cap}}(1-\omega)/\rho$, perimeter-bound), rewriting $1/T_ m + 1/T_ n = \frac{(T_ m+T_ n)^2}{T_ m T_ n(T_ m+T_ n)} = \frac{(\varepsilon+1)^2}{\varepsilon(T_ m+T_ n)}$ normalizes to $\Phi_ {\mathrm{perim}} = \frac{(\varepsilon+1)^2}{4\varepsilon}\rho_ {\mathrm{eff}} \ge 1$. Local container stalls scale linearly with $\kappa = W/W^{\ast} \ge 1$, and reorganization adds $\eta_ {\mathrm{copy}} \ge 0$. Since steady-state latency under asynchronous stage overlap satisfies $\max(\tilde{\alpha}_ {\mathrm{mem}}\Phi, \tilde{\alpha}_ {\mathrm{sram}}\kappa) + \eta_ {\mathrm{copy}} \le \tilde{\alpha}_ {\mathrm{mem}}\Phi + \tilde{\alpha}_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}$, normalizing relative to an ideal square, zero-waste, conflict-free tile ($\varepsilon = \rho_ {\mathrm{eff}} = \kappa = 1, \eta_ {\mathrm{copy}} = 0$) yields the additive analytical staging envelope:

$$
\mathcal{J}^{\ast}(\varepsilon,\rho_ {\mathrm{eff}},\kappa,\eta_ {\mathrm{copy}}) = \frac{\alpha_ {\mathrm{mem}}\Phi(\varepsilon,\rho_ {\mathrm{eff}}) + \alpha_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}}{\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}}} \ge 1, \qquad \text{(3)}
$$

where $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}})$ are calibrated effective weights absorbing steady-state backing-store/SRAM stall overlap. Equation (3) reduces to the square-tile minimum of $CCM^{\ast}$ under $\Phi_ {\mathrm{area}}$ when $\alpha_ {\mathrm{sram}} \to 0$ and $\eta_ {\mathrm{copy}} = 0$. On GPUs and NPUs where both $\alpha_ {\mathrm{mem}}$ and $\alpha_ {\mathrm{sram}}$ matter, Figure 1(b) illustrates how eliminating conflicts without dummy padding shifts $\mathcal{J}^{\ast}$ from $\kappa=8$ ($4.50$) to $1.00$.

**Proposition 1 (Closed-Form Dynamic Packing Threshold $M_ {\mathrm{crit}}$).** When a tensor dimension $M_ e$ varies dynamically (e.g., tokens routed to an MoE expert) and runtime layout packing incurs amortized overhead $\eta_ {\mathrm{copy}}(M_ e) = c_ {\mathrm{pack},0} / M_ e + \eta_ {\mathrm{pack},\infty}$ (combining fixed kernel launch/metadata overhead $c_ {\mathrm{pack},0}$ with $O(M_ e)$ pack-buffer copy ratio $\eta_ {\mathrm{pack},\infty}$ relative to inner compute), let $\Delta\kappa = \kappa_ {\mathrm{unp}} - \kappa_ {\mathrm{HT}}$, $\Delta\Phi = \Phi_ {\mathrm{unp}} - \Phi_ {\mathrm{HT}}$, and $D_ {\mathrm{net}} \equiv \alpha_ {\mathrm{sram}}\Delta\kappa + \alpha_ {\mathrm{mem}}\Delta\Phi - \eta_ {\mathrm{pack},\infty}$. Provided $D_ {\mathrm{net}} \gt 0$ (otherwise packing never breaks even and $M_ {\mathrm{crit}} = +\infty$), hyperblocking strictly reduces the $\mathcal{J}^{\ast}$ envelope ($\mathcal{J}^{\ast}_ {\mathrm{HT}} \lt \mathcal{J}^{\ast}_ {\mathrm{unp}}$) for constant local ($\Delta\kappa, \Delta\Phi$) iff the positive integer $M_ e$ satisfies:

$$
M_ e \ge M_ {\mathrm{crit}} \equiv \left\lfloor \frac{c_ {\mathrm{pack},0}}{D_ {\mathrm{net}}} \right\rfloor + 1, \qquad \text{(4)}
$$

where $\Phi \in \lbrace \Phi_ {\mathrm{area}}, \Phi_ {\mathrm{perim}} \rbrace$ captures tile-shape and padding inflation. When $\kappa_ {\mathrm{unp}}(M_ e)$ varies with $M_ e$ (e.g., peaking at power-of-two multiples on banked scratchpads), evaluating Eq. (4) with the envelope mean $\overline{\Delta\kappa}$ sets the global cutoff.

### 3.3 Device Calibration and Threshold Sensitivity

To parameterize Eq. (3) and Eq. (4) without an exhaustive tuning sweep, $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}}, c_ {\mathrm{pack},0})$ are obtained from three one-time microbenchmark probes per device class (Table 2):

1. **Backing-store weight $\alpha_ {\mathrm{mem}}$:** Set $\alpha_ {\mathrm{mem}} = 1.0$ as the dimensionless reference scale when global DRAM/L2 traffic dominates cold-tile stall cycles (and $\alpha_ {\mathrm{mem}} = 0.0$ for offline pre-packed weights whose global layout never changes at runtime).
2. **Local-container weight $\alpha_ {\mathrm{sram}}$:** Measure single-tile compute latency on a resident, ideal square, zero-waste fixture ($\varepsilon = 1, \omega = 0, \rho = 1$, so $\Phi(1, 1) \equiv 1$ and $\eta_ {\mathrm{copy}} = 0$) at $\kappa=1$ vs. forced $\kappa=8$ power-of-two bank serialization ($r_ 8 = t_ {\kappa=8}/t_ {\kappa=1}$). Because $\Phi(1, 1) = 1$ holds identically by construction of the calibration fixture (avoiding any circular dependence on general $\Phi$), setting Eq. (3) at $\kappa=8$ equal to $r_ 8$ yields $\alpha_ {\mathrm{sram}} = \frac{r_ 8 - 1}{8 - r_ 8}\alpha_ {\mathrm{mem}}$ directly ($0.55$ on Turing `sm_75` SIMT, $0.85$ projected on Hopper `sm_90` Tensor Cores, and $1.00$ modeled on `HBM-PIM` and `NPU SBUF`).
3. **Pack overhead $c_ {\mathrm{pack},0}$ and $\eta_ {\mathrm{pack},\infty}$:** Time one standalone gather/swizzle kernel at reference tile height $M_ {\mathrm{ref}}$ divided by ideal single-token inner MAC time ($c_ {\mathrm{pack},0} = t_ {\mathrm{pack}}(M_ {\mathrm{ref}}) / t_ {\mathrm{ideal,1}}{}$): $26.0$ token-rows on `sm_75`, $18.0$ projected on `sm_90`, $14.0$ modeled on NPU `DMA`, and $0.0$ for offline `HBM-PIM`, or fit the boundary law $c_ {\mathrm{pack},0}/M_ e - D_ {\mathrm{net}}$ across extreme anchor sizes.

On NVIDIA Tesla T4 (`sm_75`, [`sim/silicon_results_t4.json`](sim/silicon_results_t4.json)), three-probe analytical $M_ {\mathrm{crit}}=73$ sits cleanly inside the observed $[64, 96]$ crossover. To test out-of-sample boundary fitting on that GPU, we also fit the 1D affine law $(T_ {\mathrm{HB}}/M_ e - T_ {\mathrm{unp}}/M_ e)/\tau_ {\mathrm{ref}} \approx \hat{c}_ {\mathrm{pack},0}/M_ e - \hat{D}_ {\mathrm{net}}$ ($\tau_ {\mathrm{ref}} = T_ {\mathrm{HB}}(512)/512{}$) strictly to the three boundary anchors $M_ e \in \lbrace 8, 16, 512 \rbrace$, recovering $\hat{c}_ {\mathrm{pack},0} = 45.86$, $\hat{D}_ {\mathrm{net}} = 0.397$, and $\hat{M}_ {\mathrm{crit}} = 116$ (fixed CUDA kernel-launch latency at $M_ e=8$ raises the asymptote above the repack-only probe of 73). Evaluated across the 9 held-out interior T4 shapes $M_ e \in \lbrace 24, 32, 40, 48, 64, 96, 128, 192, 256 \rbrace$, $\hat{M}_ {\mathrm{crit}}=116$ matches the silicon oracle choice on **8/9 (88.9%)** shapes (0.00% regret on 8 shapes; 15.11% at the $M_ e=96$ transition) with 0.91% rank-latency regret in T4-driven EP64 decode (§6.3). Because this validation fits a single 1D affine curve on one physical GPU, cross-GPU generality (including `sm_90`) remains unverified on silicon; in NPU `SBUF` simulation (`M_crit = 40`), $\pm 30$% threshold perturbations ($\hat{M} \in [28, 60]$) keep modeled regret $\le 1.01$%.

**Table 2: Three-Probe Calibration Profiles and $M_ {\mathrm{crit}}$ Validation (Measured T4 Curve vs. Modeled Targets).**

| Device Class | $\alpha_ {\mathrm{mem}}$ | $\alpha_ {\mathrm{sram}}$ | $c_ {\mathrm{pack},0}$ | $M_ {\mathrm{crit}}$ | Emp. | Validation / Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| NPU `SBUF` (Model) | 1.00 | 1.00 | 14.0 | 40 | 32 | Modeled ($\le 1.01$% regret, $\hat{M} \in [28, 60]$) |
| GPU `sm_75` SIMT (T4) | 1.00 | 0.55 | 26.0 | 73 | 96 | Measured T4 curve (8/9 held-out; $\hat{M}=116$) |
| GPU `sm_90` (Hopper) | 1.00 | 0.85 | 18.0 | 32 | — | Unmeasured projection (`TMA`+`wgmma`) |
| `HBM-PIM` (Offline) | 0.00 | 1.00 | 0.0 | 0 | 0 | Pre-packed static capsules (`DRAMsim3`) |

---

## 4. Index Compression and Conflict-Free Layout Synthesis

### 4.1 Column-HNF Compression for Non-Unimodular References

In Section 4.2 of `USC-CS-98-671` [23], an affine array reference $\vec{f}(\vec{p}) = H\vec{p} + \vec{c}$ with $H = [0, 0, 2;\enspace 1, 0, 1]$ was mapped to a packed block by inverting two independent nonzero columns $\tilde{H} = [0, 2;\enspace 1, 1]$ directly, yielding $D = \tilde{H}^{-1} = [-1/2, 1;\enspace 1/2, 0]$. Because points $(y_ 1, y_ 2)^T = [2k,\enspace i+k]^T$ inside $\mathrm{im}(\tilde{H})$ happen to have even $y_ 1$, $D\vec{y}$ evaluates to integers on image points themselves; however, indexing breaks in two critical ways. First, ambient shared-array scans visiting odd coordinates $(2k+1, y_ 2)^T \notin \mathrm{im}(\tilde{H})$ produce half-integers under $D$. Second, whenever $H \in \mathbb{Z}^{m \times d}$ ($d \gt r = \mathrm{rank}(H){}$) has nonzero linearly dependent columns, selecting only an $r$-column independent subset $\tilde{H}$ fails to preserve the image lattice $\mathrm{im}(H)$: e.g., on 1D $A[2i + 3j]$ ($H = [2, 3]$, $r=1$), keeping $\tilde{H} = [2]$ compresses only $2\mathbb{Z}$ and misses all odd indices ($\tilde{H}^{-1}H = [1, 3/2] \notin \mathbb{Z}^{1 \times 2}$).

We replace column-subset inversion with *full-matrix right-unimodular column Hermite Normal Form* (HNF) compression [4]. Every integer access matrix $H \in \mathbb{Z}^{m \times d}$ of rank $r \le \min(m,d)$ admits a $d \times d$ unimodular matrix $U \in \mathrm{GL}_ d(\mathbb{Z})$ ($\lvert \det U \rvert = 1$, $U^{-1} \in \mathbb{Z}^{d \times d}$) reducing $H$ to canonical column-HNF with zero-padded kernel columns:

$$
H U = \left[\Lambda \quad \mathbf{0}_ {m \times (d-r)}\right], \qquad U \in \mathrm{GL}_ d(\mathbb{Z}), \quad \Lambda \in \mathbb{Z}^{m \times r}, \quad Q \equiv (U^{-1})_ {0..r-1,:} \in \mathbb{Z}^{r \times d}. \qquad \text{(5)}
$$

Defining integer packed coordinates $\vec{q} = Q\vec{p} \in \mathbb{Z}^r$ for every iteration vector $\vec{p} \in \mathbb{Z}^d$, the identity $H\vec{p} = (H U)(U^{-1}\vec{p}) = \Lambda\vec{q}$ absorbs the entire non-unit lattice dilation $\Lambda$ into the prologue/epilogue map $\vec{q} \mapsto \Lambda\vec{q}$ while preserving the full accessed lattice $\mathrm{im}(H) = \Lambda\mathbb{Z}^r$ surjectively with strictly integer indexing. On the 1998 active slice $\tilde{H} = [0, 2;\enspace 1, 1]$ ($\vec{p}_ {\mathrm{ind}}=[i,k]^T$),

$$
U = \begin{bmatrix} -1 & 1 \cr 1 & 0 \end{bmatrix} \in \mathrm{SL}_ 2(\mathbb{Z}), \qquad \Lambda = \begin{bmatrix} 2 & 0 \cr 0 & 1 \end{bmatrix}, \qquad U^{-1} = Q = \begin{bmatrix} 0 & 1 \cr 1 & 1 \end{bmatrix}, \qquad \tilde{H} U = \Lambda, \qquad \text{(6)}
$$

yielding $\vec{q} = [k,\enspace i+k]^T \in \mathbb{Z}^2$ and the 0-based blocked nest

$$
H[ii, kk, i', k'] \leftarrow A\left[2(kk T_ k + k'),\enspace ii T_ i + i' + kk T_ k + k'\right], \qquad \text{compute: } f\left(H[ii, kk, i', k']\right), \qquad \text{(7)}
$$

for $0 \le ii \lt \lceil N/T_ i \rceil$, $0 \le kk \lt \lceil N/T_ k \rceil$, $0 \le i' \lt \min(T_ i, N - ii\cdot T_ i)$, and $0 \le k' \lt \min(T_ k, N - kk\cdot T_ k)$, which also corrects the swapped $T_ k/T_ i$ bounds and mixed tile/point indices in Figures 4 and 5(d) of [23]. On a genuinely rank-deficient reference with nonzero dependent columns, $A[4i+6k,\enspace 2j+2k]$ ($H = [4, 0, 6;\enspace 0, 2, 2]$, $r=2 \lt d=3$), column subset $\tilde{H}=\mathrm{diag}(4,2)$ misses 268 of the 332 distinct accessed elements on $i,j,k \in [0,8)$ ($\tilde{H}^{-1}\mathbf{h}_ 2 = [3/2, 1]^T$), whereas full-matrix HNF gives $U = [-1,0,-3;\enspace -1,1,-2;\enspace 1,0,2] \in \mathrm{SL}_ 3(\mathbb{Z})$, $\Lambda = \mathrm{diag}(2,2)$, and $Q = [2,0,3;\enspace 0,1,1]$, mapping all 512 loop iterations into exact bijection with all 332 $\Lambda\mathbb{Z}^2$ elements (0 mismatches).

**Deduplicated Prologue/Epilogue Write-Back ($r \lt d$).** When a rank-deficient loop reads and updates $A[H\vec{p}]$ across $(d-r)$-dimensional reuse fibers $\ker(H)$, multiple loop vectors $\vec{p}$ map to the same packed coordinate $\vec{q} = Q\vec{p}$. To prevent stale or duplicate memory writes, the prologue initializes each distinct active key $\vec{q} \in \mathrm{im}(Q)$ once from $A[\Lambda\vec{q}]$, inner compute accumulates into $H_ {\mathrm{blk}}[\vec{q}]$ (for associative reductions), and the epilogue issues a single deduplicated write-back per unique $\vec{q} \in \mathrm{im}(Q)$ back to $A[\Lambda\vec{q}]$ (verified exact against unblocked reference memory in [`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py) and [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu)).

### 4.2 Intra-Tile $\mathbb{F}_ 2$ Swizzle Synthesis

Within a contiguous tile of power-of-two extents, padding a leading dimension by $p$ words wastes a fraction $\omega = p/(T+p)$ of local memory and breaks $V$-word vector alignment unless $V \mid p$. Building on symbolic bank-conflict detectors [13], GPU bank-conflict primitives [21], declarative swizzled tile abstractions in ThunderKittens [30], CuTe swizzles [32], Triton Linear Layouts [39], and Hexcute constraint synthesis [38], we represent intra-tile address permutations as involutions over $\mathbb{F}_ 2$ paired with minimal gate synthesis.

Let $B = 2^\beta$ banks have word bank field $0..\beta-1$ (e.g., $\beta=5$ for 32-bank GPU `SMEM`), and let $v = \log_ 2 V_ {\max}$ preserve $V_ {\max}$-word vector alignment across low bits $0..v-1$. Write a word address $a$ as $(a_ {\mathrm{low}}, a_ {\mathrm{high}})$, where $a_ {\mathrm{low}}$ holds bits $v..\beta-1$ and $s(a)$ extracts source bits at positions $\ge \beta$. Any $(\beta - v) \times n_ s$ binary matrix $F$ over $\mathbb{F}_ 2$ defines the bijective swizzle:

$$
\mathcal{L}_ F(a) = a \oplus \left((F \cdot s(a)) \ll v\right). \qquad \text{(8)}
$$

Because $s(a)$ depends strictly on bits $\ge \beta$ and $\mathcal{L}_ F$ modifies only bits $v..\beta-1$, $\mathcal{L}_ F(\mathcal{L}_ F(a)) = a$ for every $F$, so $\mathcal{L}_ F$ is a zero-waste permutation ($\omega = 0$).

**Theorem 1 (Intra-Tile Conflict-Free Synthesis over $\mathbb{F}_ 2$).** Let an access pattern $X$ have lane-bit-to-address map $A_ X$ over $\mathbb{F}_ 2$ with column space $U_ X$ ($d = 2^{\dim U_ X}$ distinct word addresses), aligned subspace $U_ X^{(0)} = \lbrace u \in U_ X : u_ {0..v-1} = 0 \rbrace$ of dimension $r_ 0$, sub-chunk bit-rank $v_ X \equiv \dim U_ X - r_ 0 \in [0, v]$ (the rank of $U_ X$ projected onto bits $0..v-1$), and decomposed differences $L_ X$ (chunk bits $v..\beta-1$) and $H_ X$ (source bits $\ge \beta$) on $U_ X^{(0)}$. Assume full sub-chunk bank coverage $v_ X = v$ (if $v_ X \lt v$, no $\mathcal{L}_ F$ fixing bits $0..v-1$ can populate all $B$ banks unless alignment width is relaxed to $v \gets v_ X$). Then pattern $X$ is conflict-free ($\kappa_ X = W/W^{\ast} = 1$ against $W^{\ast} = \lceil d/B \rceil$) under $\mathcal{L}_ F$ iff the linear chunk map $M_ F \equiv L_ X \oplus F H_ X$ on $U_ X^{(0)}$ satisfies:
1. (Injective regime, $r_ 0 \le \beta - v$): $M_ F u \neq 0$ for all nonzero $u \in U_ X^{(0)}$ ($\mathrm{rank}(M_ F) = r_ 0{}$);
2. (Surjective regime, $r_ 0 \gt \beta - v$): $\mathrm{rank}(M_ F) = \beta - v$.

Across multiple patterns $\lbrace X_ 1, \dots, X_ P \rbrace$, $F$ is synthesized by enforcing pairwise nonzero-difference avoidance $F (H_ {X_ p} u) \neq L_ {X_ p} u$ ($\forall u \in U_ {X_ p}^{(0)} \setminus \lbrace 0 \rbrace{}$) on injective patterns and linear full-row-rank constraints $\mathrm{rank}(L_ {X_ p} \oplus F H_ {X_ p}) = \beta - v$ on surjective patterns (avoiding unsatisfiable nonzero-for-every $u$ inequalities when $r_ 0 \gt \beta - v$), while minimizing $\mathrm{nnz}(F)$. For non-power-of-two container counts $B = 2^\beta q$ ($q \gt 1$ odd, e.g., mixed-radix NPUs), pure $\mathbb{F}_ 2$ XOR permutations cannot wrap evenly across $q$ and leave $q$-way residual conflicts whenever $\gcd(\mathrm{ld}, q) \gt 1$. Instead, $\mathcal{L}$ switches to modular base-rotation $\mathcal{L}_ {\mathrm{mod}}(r, c; s) = (r(\mathrm{ld} + \delta_ {\mathrm{row}}) + c + s\delta_ {\mathrm{stage}}) \bmod S_ {\mathrm{cap}}$ inside a circular buffer of size $S_ {\mathrm{cap}}$ divisible by $B$, selecting $V$-aligned shifts with $\gcd(\mathrm{ld}+\delta_ {\mathrm{row}}, B) = \gcd(B, V)$ and disjoint stage windows ($\delta_ {\mathrm{stage}}$) to eliminate both intra-tile and cross-stage conflicts at $\omega = 0$%.

*Proof.* The $d = 2^{r_ 0 + v_ X}$ distinct word addresses partition across $2^{v_ X}$ cosets of $U_ X^{(0)}$ indexed by bits $0..v-1$. Because $\mathcal{L}_ F$ leaves bits $0..v-1$ unchanged, addresses in distinct cosets map to disjoint sub-chunk residues modulo $2^v$ and never collide, leaving only $2^{\beta - v + v_ X}$ total banks reachable. Within any single coset, two addresses $a, a'$ collide on bits $0..\beta-1$ iff their difference $u = a \oplus a' \in U_ X^{(0)}$ satisfies $\mathcal{L}_ F(u)_ {v..\beta-1} = (L_ X \oplus F H_ X)u = M_ F(u) = 0$. Since $M_ F : U_ X^{(0)} \to \mathbb{F}_ 2^{\beta - v}$ is linear, $\lvert \mathrm{im}(M_ F) \rvert = 2^{\mathrm{rank}(M_ F)}$ and every reachable chunk has uniform multiplicity $\lvert \ker(M_ F) \rvert = 2^{r_ 0 - \mathrm{rank}(M_ F)}$, giving worst-case wavefront count $W = 2^{r_ 0 - \mathrm{rank}(M_ F)}$. By contrast, the Definition 1 lower bound is $W^{\ast} = \lceil 2^{r_ 0 + v_ X} / 2^\beta \rceil = 2^{\max(0,\enspace r_ 0 + v_ X - \beta)}$. Under full sub-chunk coverage ($v_ X = v$), $W^{\ast} = 2^{\max(0,\enspace r_ 0 - (\beta - v))}$, so $\kappa_ X = W/W^{\ast} = 1$ iff $r_ 0 - \mathrm{rank}(M_ F) = \max(0, r_ 0 - (\beta - v))$, i.e., $\mathrm{rank}(M_ F) = \min(r_ 0, \beta - v)$, yielding regimes (1) and (2). Conversely, if $v_ X \lt v$ and $r_ 0 \gt \beta - v$ (e.g., $d=32$ scalar accesses at stride $4\lambda$ where $r_ 0=5, v_ X=0 \lt v=2$), $W \ge 2^{r_ 0 - (\beta - v)} = 4 \gt W^{\ast} = 1$ unless $v$ is reduced to $v_ X$. Finding minimum $\mathrm{nnz}(F)$ over bounded source bits ($n_ s \le 5$) checks at most $2^{(\beta-v)n_ s}$ masks (4,096 in §5.1, taking under 2 ms) or a small rank-constrained SAT/ILP instance.

### 4.3 Eliminating Dummy Arrays via Bank-Phase Rotation

The 1998 formulation required dummy arrays because it concatenated tiles of $l$ arrays into a single hyperarray stride $E_ {\mathrm{slice}} = (l+x)E$ and forced $(l+x)E = C$ so columns stayed aligned across outer iterations, conflating cross-array bank disjointness with power-of-two capacity divisibility.

Separating these two concerns eliminates dummy padding altogether. First, when backing-store size $N^2 \gg S_ {\mathrm{cap}}$, only the active $O(S_ {\mathrm{cap}})$ tiles or panels are packed in a bounded circular buffer (matching the workspace structure of BLIS and MLIR), avoiding $O(N^2)$ DRAM duplication. Second, each concurrently active logical role $r \in \lbrace 0, \dots, R-1 \rbrace$ (an operand $A/B/C$, a circular pipeline stage $s$, or the four active blocks of in-place LU) receives a bank-phase offset $\Delta_ r$ ensuring pairwise circular window separation:

$$
\mathrm{base}(r) = (r \cdot \delta_ 0) \bmod B, \qquad \min_ {0 \le r \lt r' \lt R} \mathrm{dist}_ B\left(\mathrm{base}(r),\enspace \mathrm{base}(r')\right) \ge w_ {\mathrm{slice}}, \qquad \text{(9)}
$$

where $\mathrm{dist}_ B(a,b) \equiv \min((a-b)\bmod B,\enspace (b-a)\bmod B)$ is circular distance on $\mathbb{Z}_ B$ and $V_ {\max} \mid \delta_ 0$ ($\delta_ 0 = V_ {\max}\cdot q$). Across $R$ concurrent streams each touching $w_ {\mathrm{slice}}$ contiguous banks ($R \cdot w_ {\mathrm{slice}} \le B$), Eq. (9) guarantees strictly disjoint windows with zero dummy blocks ($\omega = 0$). Note that checking only $\delta_ 0 \ge w_ {\mathrm{slice}}$ and $\gcd(\delta_ 0, B_ {\mathrm{chunks}}) = 1$ is neither sufficient nor necessary because of modular wraparound: for $B=32, R=3, w_ {\mathrm{slice}}=8$, both $\delta_ 0 = 13$ ($\gcd=1$, bases $\lbrace 0,13,26 \rbrace$, $\mathrm{dist}_ {32}(26,0)=6 \lt 8$) and $\delta_ 0 = 31$ ($\gcd=1$, bases $\lbrace 0,31,30 \rbrace$, $\mathrm{dist}_ {32}(30,31)=1 \lt 8$) wrap and collide, whereas $\delta_ 0 = 44 \equiv 12 \pmod{32}$ ($\gcd(44,32)=4$, bases $\lbrace 0,12,24 \rbrace$, $\min\mathrm{dist}_ {32}=8$) produces exact disjoint windows $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace$.

This resolves both multi-reference cases that degraded in Section 5.2 of [23]: in LU, the four live sub-tiles of $A$ are assigned distinct role indices $r \in \lbrace 0,1,2,3 \rbrace$ instead of sharing `id=1`, avoiding 4-way self-aliasing without halving cache capacity; in SOR, pairing diamond/overlapped halo tiling [1] with stage rotation preserves unit stride within each time tile without skew-induced collisions.

---

## 5. Architectural Case Studies

![Figure 2: GPU Shared Memory Contention and Measured Tesla T4 GEMM](figures/fig2_gpu_stages.png)
**Figure 2.** **(a)** Normalized 32-bank SMEM wavefront serialization $\kappa_ {\mathrm{eff}}$ (vertical axis, dimensionless ratio) across six layout schemes including `CuTe Swizzle<3,2,3>` and `Triton / Joint F2` for the $128\times 128\times 32$ `fp32` tile, separating intra-tile serialization (Model S) from 3-stage concurrent port contention. **(b)** Measured NVIDIA Tesla T4 (`sm_75`) `FP32` GEMM throughput (TFLOPS) vs. matrix size $N \in [512, 4096]$ across unpadded, $\mathbb{F}_ 2$-swizzled, and packed-panel hyperblocking (`FR` kernel and end-to-end with pack overhead), showing packed hyperblocking exceeding unpadded GEMM once operand footprints exceed the 4 MB L2 cache ($N \ge 3072$).

### 5.1 GPU Shared Memory and Multi-Stage Pipelines

Consider a $T_ m \times T_ n \times T_ k = 128 \times 128 \times 32$ `fp32` contraction on a 32-bank GPU shared memory ($B=32, w=4\text{ B}, V_ {\max}=4$ for 128-bit `float4` accesses) using $64 \times 32$ warp tiles ($P=8$ warps) and $S=3$ circular pipeline stages.

During the transposed prologue store (`A_stage`), row-major global $A[m,k]$ is loaded via `float4` and stored transposed into $A_ s[k,m]$ (`ld=128`). Lane $\lambda$ writes $(4 k_ 4 + q)\cdot 128 + m_ {\mathrm{loc}}$ where $k_ 4 = \lambda \bmod 8$ (`lane & 7`) and $m_ {\mathrm{loc}} = \lambda \gg 3 \in \lbrace 0..3 \rbrace$. Because $128 \equiv 0 \pmod{32}$, all 8 values of $k_ 4$ collide on banks $0..3$ ($\kappa = 8.0$). On the subsequent fragment load (`A_frag`), warp lanes $(l_ m, l_ n)$ read $8 l_ m + 4j + (0..3)$ broadcast across $l_ n$. Why does arbitration differ between `A_stage` and `A_frag`? On NVIDIA GPUs (`sm_70` through `sm_90`), `LDS.128` (`ld.shared.v4.f32`) executes across four quarter-warp phases of 8 threads $\times$ 16 B = 128 B = 32 banks each (**Model Q**), so quarter-warps map $l_ m$ modulo 4 to separate phases ($\kappa = 1.0$) rather than colliding with $l_ m+4$ under single-phase 32-lane crossbar arbitration (**Model S**, $\kappa = 2.0$)—a distinction directly verified on Tesla T4 silicon via inline PTX timing (§6.4, `4.46 cyc` unpadded vs. `4.34 cyc` swizzled `A_frag`), whereas transposed 8-row `STS.128` stores trigger $\kappa = 8.0$ under both models. Applying Theorem 1 across `A_stage` and `A_frag` with source bits $\lbrace 5, 9, 10, 11 \rbrace$ ($m_ 5$ and $k_ {2..4}$) and $v=2$ yields 672 conflict-free matrices, with minimum-ALU sparsity $\mathrm{nnz}(F) = 4$:

$$
f(m,k) = \left((k \gg 2) \bmod 8\right) \oplus \left((m \gg 5) \bmod 2\right), \qquad \text{(10)}
$$

which reduces intra-instruction serialization to $\kappa = 1.0$ with 0% capacity waste.

When stage $s$ is read by tensor/SIMT units concurrently with asynchronous fills into stage $(s+1)\bmod 3$ and epilogue writes into stage $(s+2)\bmod 3$, concurrency granularity determines whether contention is capacity- or alignment-bound. Issuing three full 32-bank warp instructions ($d_ {\mathrm{tot}}=3\times 32=96$) saturates port bandwidth at the Definition 1 lower bound $W^{\ast} = \lceil 96/32 \rceil = 3$ beats ($W=3, \kappa_ {\mathrm{cross}}=1.0$). Conversely, warp-specialized pipeline micro-phases issue concurrent *8-bank (32 B) sub-beats* ($w_ {\mathrm{slice}}=8$ banks per stream: two 128-bit `float4` `cp.async` transfers, one quarter-warp `ld.shared.v4` slice, or one 32 B `TMA`/`wgmma` quad pair $\lbrace 2q,2q+1 \rbrace$), yielding $d_ {\mathrm{tot}} = 3\times 8 = 24 \le 32$ and $W^{\ast} = \lceil 24/32 \rceil = 1$. Intra-tile swizzling alone aligns every stage's initial chunk at bank $0 \bmod 32$, forcing $W=3$ and $\kappa_ {\mathrm{cross}}=3.0$ across those 8-bank sub-beats. Applying Eq. (9) with $V_ {\max}=4$ alignment and $\delta_ 0 = 44\text{ words}$ (176 B; $44 \bmod 32 = 12$, $\min\mathrm{dist}_ {32}=8 \ge w_ {\mathrm{slice}}$) shifts stages $0,1,2$ onto disjoint bank windows $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace \pmod{32}$, reducing modeled sub-beat serialization $W$ from $3 \to 1$ ($\kappa_ {\mathrm{cross}} = 1.0$) with zero dummy padding.

**128 B Hardware Descriptor Model (Unmeasured Target).** On Hopper/Blackwell `TMA` and `wgmma`/`tcgen05` descriptors [5] requiring 128 B (32-word) base alignment ($32 \equiv 0 \pmod{32}$), each stage's initial $k$-subtile phase offset $\Delta\varphi_ s = (3s)\bmod 8 \in \lbrace 0, 3, 6 \rbrace$ inside `Swizzle<3,4,3>` shifts the 16 B quad atom $q_ {\mathrm{phys}} = q \oplus ((r + \Delta\varphi_ s) \bmod 8)$. Every 32 B quad pair $\lbrace 2q, 2q+1 \rbrace$ (8 contiguous banks) shifts its upper 2-bit bank-pair index by $\Delta\varphi_ s \gg 1 \in \lbrace 0, 1, 3 \rbrace \subset \mathbb{F}_ 2^2$. Exhausting our analytical descriptor model over all 3 cyclic stage schedules $\times$ 128 rows $\times$ 4 quad pairs (1,536 states) yields 1,536/1,536 conflict-free sub-beat states ($\kappa_ {\mathrm{cross}} = 1.00$ vs. 0/1,536 when $\Delta\varphi_ s=0$) with strict 128 B alignment. Under Hopper's hardware `TMA`/`SMEM` descriptor model [5], encoding `Swizzle<3,4,3>` and $\Delta\varphi_ s$ in descriptors is projected to incur 0 inner-loop GPRs/SASS ALU ops, whereas on measured Turing SIMT (`sm_75`) hoisting `pre_swizzle_m` outside the $K$-loop uses 1 GPR and 3 staging ops (`SHR`/`AND`/`LOP3`) with 0 inner-loop fragment ALU ops; physical `sm_90`/`sm_100` measurement of `TMA`/`TMEM` cross-stage arbitration remains future work (§6.5).

![Figure 3: Cycle-Accurate 1-Channel and 8-Channel DRAMsim3 HBM Replay](figures/fig3_hbm_pim_llm.png)
**Figure 3.** Cycle-accurate `DRAMsim3` JEDEC HBM evaluation across practitioner and baseline layouts: **(a)** 1-channel (16 banks, 16.0 GB/s raw peak) `FR-FCFS` bandwidth (%) for `INT4` GEMV and Paged KV-Cache decode ($L=4096$, 524,288 16 B bursts), comparing `Wave-Striped BDL`, `Bank-Colored 4 KB PagedAttn`, and `Bank-XOR 1 KB Sub-Paged KV` alongside Coupled and Bank-Partitioned Hyperblocking; **(b)** 8-channel (128 banks, 128.0 GB/s) scaling under interleaved (`rorababgchco`), coarse PIM-sharded (`rochrababgco`), and in-order `FIFO` scheduling.

### 5.2 HBM and HBM-PIM Row Buffers in LLM Decode

Each bank in `HBM3e` or Samsung `FIM-DRAM`/`HBM-PIM` [18, 25] holds a single open row buffer ($R_ {\mathrm{bytes}} = 1024\text{ B}$ or $2048\text{ B}$), operating as a $k=1$ direct-mapped cache. A row-buffer hit costs $t_ {\mathrm{CAS}} \approx 14\text{ ns}$, whereas a row conflict requires precharge, activate, and column read ($t_ {\mathrm{RP}}+t_ {\mathrm{RCD}}+t_ {\mathrm{CAS}} \approx 42\text{ ns}$, $\alpha_ {\mathrm{rc}} = 3.0\times$). Two dual-array kernels in low-batch LLM decode suffer from row-buffer conflicts.

**Group-Quantized GEMV (`INT4`/`MXFP4`, $G=32$).** Evaluating $y = Wx$ reads packed 4-bit weights $W$ ($0.5\text{ B/elt}$) alongside 16-bit group scales $S$ ($2\text{ B}$ per 32 weights). Unpacked row-major layouts suffer both power-of-two stride aliasing across hidden dimensions $D \in \lbrace 2048, 4096, 8192 \rbrace$ and $W \leftrightarrow S$ bank flips. Even wave-striped single-array BDL (`Wave-Striped BDL`) leaves $W$ (896 B/group-block) and $S$ (112 B) in separate unaligned buffers that split across 1 KB rows under coarse channel mapping. Because inference weights are static, *Offline Coupled Row-Aligned Hyperblocking* packs 56 quantization groups (1,792 weights = 896 B plus 56 `FP16` scales = 112 B, i.e., 1,008 B useful payload at 98.44% density alongside 16 B or 1.56% row-alignment slack/header) into a single 1024 B DRAM row capsule:

$$
H_ {\mathrm{static}}\left[\text{tile-id},\enspace \lbrace W_ {\mathrm{subtile}}\text{ (896 B)},\enspace S_ {\mathrm{subtile}}\text{ (112 B)},\enspace \mathrm{pad}\text{ (16 B)}\rbrace\right], \qquad \text{(11)}
$$

interleaved symmetrically across all $B_ {\mathrm{dram}} = 16$ banks per channel (matching all-bank and even/odd-bank `FIM-DRAM`/`AttAcc` PIM issue). Runtime copy overhead is zero ($\eta_ {\mathrm{copy}} = 0$), cross-array row conflicts are avoided, and the miss rate reaches the compulsory floor of one row open per 64 internal 16 B PIM bursts ($1/64$, or 1.56%), with useful-payload bandwidth equaling $0.9844\times$ raw DRAM bus utilization (reported separately alongside raw bus numbers in §6.2).

**Bank-Partitioned Paged KV-Cache.** In PagedAttention [17], $K$ and $V$ physical pages allocated independently across serving requests collide in shared DRAM banks during long-context decode ($L = 4096$). Moreover, naive 4 KB OS/allocator page coloring places consecutive 1 KB sub-rows starting at $4\cdot p_ {\mathrm{id}}$, locking row $r=0$ across heads onto bank multiples of four ($\lbrace 0, 4, 8, 12 \rbrace$) and triggering `tRRD_L`/`tFAW` bank-group contention. Even XOR-permuted 1 KB sub-pages (`Bank-XOR 1 KB Sub-Paged KV`) share bank pools across $K$ and $V$ under coarse channel placement. *Bank-Partitioned KV Hyperblocking* maps $K$ pages to banks $\lbrace 0..7 \rbrace$ and $V$ pages to banks $\lbrace 8..15 \rbrace$ inside channel-striped 1 KB chunks, overlapping tile $t+1$'s $QK^T$ reads across $\lbrace 0..7 \rbrace$ with tile $t$'s $PV$ accumulation across $\lbrace 8..15 \rbrace$.

### 5.3 NPU Scratchpads and Ragged MoE Routing

Cloud TPUs, AWS Trainium, and edge NPUs use software-managed multi-bank SRAMs (`SBUF`/`VMEM`) fed by DMA engines, implementing hyperblocking's prologue/compute/epilogue pipeline directly in hardware (and via MLIR `linalg.pack`). In Mixture-of-Experts (MoE) layers, dynamic token routing assigns a different token count $M_ e$ to each expert rank on every step. Unpacked DMA transfers incur stride conflicts at power-of-two and multiple-of-16 values of $M_ e$, while padding every expert to a full $128 \times 128$ systolic tile wastes DMA and MAC cycles when $M_ e$ is small.

Proposition 1 gives an $O(1)$ dispatch rule: execute a compact unpacked micro-tile when $M_ e \le M_ {\mathrm{crit}}$, and apply zero-dummy hyperblocking when $M_ e \gt M_ {\mathrm{crit}}$. Bounding conflict-induced variance across expert ranks limits tail skew at the `All-to-All` collective barrier. When integrated with polymorphic MoE kernels such as RaMP [29], tile-level communication schedulers [9], W4A16 weight packers such as ExactMoE [28], or redundancy-aware systems such as BuddyMoE [33], those frameworks select the active kernel or expert weight layout while Eq. (4) evaluates $M_ e \gt M_ {\mathrm{crit}}(T_ m, T_ n)$ in $O(1)$ time to decide whether dynamic input-panel packing breaks even.

---

## 6. Evaluation

![Figure 4: Measured Tesla T4 MoE Latency and T4-Driven EP64 Decode](figures/fig4_npu_moe_ragged.png)
**Figure 4.** **(a)** Measured NVIDIA Tesla T4 (`sm_75`) MoE per-expert kernel latency (ms, vertical axis) vs. token count $M_ e \in [8, 512]$ across Unpacked $16\times 64$, Always-Pad-128, and Packed $64\times 64$ Hyperblocked kernels with three-probe ($73$), prospective out-of-sample ($\hat{M}_ {\mathrm{crit}} = 116$), and empirical (`96`) crossovers. **(b)** T4-Silicon-Driven 64-rank EP64 decode collective latency (25 seeds $\times$ 200 steps, $\hat{M}_ {\mathrm{crit}}=116$; 95% CIs) across scheduling policies: $\mathcal{J}^{\ast}$-Guided Hyperblocking lowers Max-Rank Barrier ($1.10\times$ vs. Unpacked, $2.94\times$ vs. Pad-128, $1.14\times$ vs. Always-HB) and p99 straggler tail ($1.23\times$ vs. Unpacked).

We evaluate the proposed layouts in an open-source artifact ([github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking)) spanning four tiers: (i) deterministic Python address-trace models ([`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py), seed `42`, [`sim/results_summary.json`](sim/results_summary.json)) including `CuTe Swizzle<3,2,3>`, `Triton` $\mathbb{F}_ 2$, mixed-radix NPU `SBUF`, and 128 B descriptor checks; (ii) 1-channel (16 GB/s) and 8-channel (128 GB/s) JEDEC HBM simulation in `DRAMsim3` [20] ([`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), [`sim/dramsim3_results.json`](sim/dramsim3_results.json)), reporting out-of-order **`FR-FCFS`** controllers as primary alongside in-order **`FIFO`** as an in-order PIM-sequencer lower bound; (iii) T4-silicon-driven 25-seed (5,000-step) and strictly token-conserving EP64 MoE replay plus parameterized NPU threshold sensitivity; and (iv) CUDA hardware experiments on NVIDIA Tesla T4 (`sm_75`, 40 SMs, 4 MB L2, 215.7 GB/s peak; [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu)).

### 6.1 GPU SMEM Contention and Mixed-Radix Scratchpad Traces

Table 3 and Figure 2(a) compare six layouts on the running $128 \times 128 \times 32$ `fp32` contraction tile. Unpadded `ld=128` suffers `2,688` Model S wavefronts and $3.00\times$ cross-stage collisions ($\kappa_ {\mathrm{eff}} = 4.20$); odd padding (`ld=129`) breaks 16 B vectorization (`4,864` Model S, $\kappa_ {\mathrm{eff}}=7.60$); aligned padding (`ld=132`) wastes 3.03% capacity while leaving $\kappa_ {\mathrm{eff}}=2.55$. Among zero-waste practitioner layouts, `CuTe Swizzle<3,2,3>` leaves residual alignment conflicts under transposed `A_stage` (`2,176` Model S / `5,248` Model Q, $\kappa_ {\mathrm{eff}}=3.40$), and `Triton` / joint $\mathbb{F}_ 2$ linear layout synthesis reaches the intra-instruction lower bound (`1,280` Model S / `4,352` Model Q) yet remains unrotated across circular pipeline stages ($\kappa_ {\mathrm{cross}}=3.00, \kappa_ {\mathrm{eff}}=2.00$). Adding circular bank-phase rotation achieves $\kappa_ {\mathrm{intra}} = 1.00$ and $\kappa_ {\mathrm{cross}} = 1.00$ ($\kappa_ {\mathrm{eff}}=1.00$, zero capacity waste); Figure 2(b) complements this trace breakdown with measured Tesla T4 `FP32` GEMM throughput across $N \in [512, 4096]$ (§6.4).

**Table 3: GPU 32-Bank SMEM Contention ($128 \times 128 \times 32$ `fp32`, 3 Stages, Trace Model).**

| Layout Scheme | WF (Model S) | WF (Model Q) | $\kappa_ {\mathrm{cross}}$ | $\kappa_ {\mathrm{eff}}$ | Waste |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unpadded (`ld=128`) | 2,688 | 5,248 | 3.00 | 4.20 | 0.00% |
| Odd-Pad (`ld=129`, scalar) | 4,864 | 6,400 | 3.00 | 7.60 | 0.78% |
| Aligned Pad (`ld=132`) | 2,176 | 4,736 | 2.00 | 2.55 | 3.03% |
| `CuTe Swizzle<3,2,3>` | 2,176 | 5,248 | 3.00 | 3.40 | 0.00% |
| `Triton` / Joint $\mathbb{F}_ 2$ (unrot.) | 1,280 | 4,352 | 3.00 | 2.00 | 0.00% |
| **Full Hyperblocking ($\mathbb{F}_ 2$+Rot)** | **1,280** | **4,352** | **1.00** | **1.00** | **0.00%** |

Table 4 evaluates mixed-radix scratchpad bank organizations ($B \in \lbrace 12, 24, 36, 48 \rbrace$ at $V=4$ and prime $B=31$ at $V=1$) under concurrent transposed DMA writes and 3-stage overlap ([`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py)). Exhaustive 4-bit $\mathbb{F}_ 2$ XOR swizzles still leave a $2.00\times$ odd-factor conflict on $B \in \lbrace 36, 48, 31 \rbrace$, and coprime padding wastes 1.59%–8.57% capacity without fixing cross-stage collisions ($\kappa_ {\mathrm{cross}}=3.00$). Modular base-rotation $\mathcal{L}_ {\mathrm{mod}}$ achieves exact $\kappa_ {\mathrm{intra}} = 1.00$ and $\kappa_ {\mathrm{cross}} = 1.00$ with 0.00% waste across all tested radices.

**Table 4: Mixed-Radix Scratchpad Contention Across Non-Power-of-Two Banks ($\mathcal{L}_ {\mathrm{mod}}$ Achieves 0.00% Waste).**

| Banks ($B, V$, `ld`) | Unpadded ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) | Pad $\omega$ (%) | Pad ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) | $\mathbb{F}_ 2$ Only ($\kappa_ {\mathrm{in}}$) | $\mathcal{L}_ {\mathrm{mod}}$ ($\delta_ {\mathrm{row}}, \delta_ {\mathrm{st}}$) | $\mathcal{L}_ {\mathrm{mod}}$ ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $B=12, V=4, \texttt{ld}=96$ | 3.00 / 3.00 | 4.00% | 1.00 / 3.00 | 1.00 | $(4, 4)$ | **1.00 / 1.00** |
| $B=24, V=4, \texttt{ld}=96$ | 6.00 / 3.00 | 4.00% | 1.00 / 3.00 | 1.00 | $(4, 8)$ | **1.00 / 1.00** |
| $B=24, V=4, \texttt{ld}=128$ | 2.00 / 3.00 | 8.57% | 1.00 / 3.00 | 1.00 | $(12, 8)$ | **1.00 / 1.00** |
| $B=36, V=4, \texttt{ld}=144$ | 9.00 / 3.00 | 2.70% | 1.00 / 3.00 | 2.00 | $(4, 8)$ | **1.00 / 1.00** |
| $B=48, V=4, \texttt{ld}=96$ | 12.00 / 3.00 | 4.00% | 1.00 / 3.00 | 2.00 | $(4, 8)$ | **1.00 / 1.00** |
| $B=31, V=1, \texttt{ld}=62$ | 31.00 / 3.00 | 1.59% | 1.00 / 3.00 | 2.00 | $(1, 8)$ | **1.00 / 1.00** |

### 6.2 HBM-PIM Quantized LLM Decode

Table 5 summarizes 16-bank analytical row-buffer traces across 113 LLM hidden dimensions $D \in [1024, 8192]$ (`INT4` GEMV, counterpart to Figure 6(a) in [23]) and Paged KV decode ($L=4096$, 524,288 16 B bursts). Coupled Hyperblocking, `Bank-XOR 1 KB Sub-Paged KV`, and `Bank-Partitioned KV HT` all reach the compulsory 1.56% ($1/64$) miss floor in the analytical model, whereas `Bank-Colored 4 KB PagedAttn` locks every sub-row `r=0` across heads onto bank multiples of 4 ($\lbrace 0,4,8,12 \rbrace$), matching `Contiguous Strided KV` at 100.00% misses (33.33% peak).

**Table 5: HBM-PIM 16-Bank Analytical Trace Results (1 KB Row Buffer, $\alpha_ {\mathrm{rc}} = 3.0$).**

| Workload | Layout Scheme | Row Miss Rate (%) | Effective BW (%) |
| :--- | :--- | ---: | ---: |
| INT4 GEMV ($D=1024..8192$) | Separate $W + S$ (Mean) | 41.78 (max 60.91) | 56.27 |
| INT4 GEMV ($D=1024..8192$) | Tiled Unpacked | 41.83 | 56.35 |
| INT4 GEMV ($D=1024..8192$) | Single-Array BDL | 7.65 | 86.80 |
| INT4 GEMV ($D=1024..8192$) | **Coupled Hyperblocking** | **1.56** | **96.97** |
| Paged KV ($524{,}288\times 16\text{ B}$) | Contiguous Strided KV | 100.00 | 33.33 |
| Paged KV ($524{,}288\times 16\text{ B}$) | Naive PagedAttention | 28.38 | 63.79 |
| Paged KV ($524{,}288\times 16\text{ B}$) | `Bank-Colored 4 KB PagedAttn` | 100.00 | 33.33 |
| Paged KV ($524{,}288\times 16\text{ B}$) | `Bank-XOR 1 KB Sub-Paged KV` | **1.56** | **96.97** |
| Paged KV ($524{,}288\times 16\text{ B}$) | **Bank-Partitioned KV HT** | **1.56** | **96.97** |

To evaluate real JEDEC HBM timing, bank-group contention (`tFAW`, `tRRD_L`, `tCCD_L`), and periodic `tREFI` refresh without coalescing distortion (`num_read_cmds == completed`), Figure 3 and Table 6 replay equal-payload 16 B burst traces in `DRAMsim3` [20] (1 GHz, 16 banks/ch, 16.0 GB/s raw ch peak; burst-coalesced tiles lower baseline within-tile misses before scheduling). Under primary **`FR-FCFS`** scheduling on 1 channel, `Coupled Hyperblocking` sustains **90.99%** raw bandwidth (**89.57%** useful GEMV payload after the 98.44% capsule factor, $1.86\times$ mean speedup over Separate $W+S$ and $1.14\times$ to $1.55\times$ over Tiled/1D BDL), while `Bank-Partitioned KV HT` reaches **91.06%** ($1.44\times$ over Contiguous KV, $1.85\times$ over Naive PagedAttention). Practitioner `Wave-Striped BDL` (`88.88%`) and `Bank-XOR 1 KB Sub-Paged KV` (`91.93%`) nearly match Hyperblocking on a single out-of-order channel, whereas `Bank-Colored 4 KB PagedAttn` falls to **47.27%** due to `tRRD_L`/`tFAW` contention on banks $\lbrace 0,4,8,12 \rbrace$. Under strict in-order **`FIFO`** (modeling lightweight in-order PIM sequencers), Hyperblocking leads all layouts at **78.73%** raw / 77.50% useful (`10.29x`) and **81.88%** (`39.91x`) with 31.7 pJ/B energy.

**Table 6: Cycle-Accurate `DRAMsim3` 1-Channel HBM Replay (16 Banks, 1 KB Row; O = Primary FR-FCFS, F = In-Order FIFO Bound).**

| Workload | Layout Scheme | FR-FCFS BW (%) | Spd (O) | FIFO BW (%) | FIFO Miss (%) | Spd (F) | Energy (O / F pJ/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=2048..8192$) | Separate $W + S$ | 52.40 | $1.00\times$ | 9.00 | 43.8 | $1.00\times$ | 39.9 / 113.5 |
| INT4 GEMV ($D=2048..8192$) | Tiled Unpacked | 60.15 | $1.14\times$ | 28.84 | 6.4 | $3.50\times$ | 37.4 / 47.2 |
| INT4 GEMV ($D=2048..8192$) | Single-Array 1D BDL | 75.67 | $1.55\times$ | 39.64 | 1.9 | $5.18\times$ | 32.7 / 38.8 |
| INT4 GEMV ($D=2048..8192$) | `Wave-Striped BDL` | 88.88 | $1.82\times$ | 69.15 | 2.0 | $9.04\times$ | 31.8 / 33.4 |
| INT4 GEMV ($D=2048..8192$) | **Coupled Hyperblocking** | **90.99** | **$1.86\times$** | **78.73** | **1.7** | **$10.29\times$** | **31.7 / 32.4** |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | Contiguous Strided KV | 63.34 | $1.00\times$ | 2.05 | 100.0 | $1.00\times$ | 39.6 / 318.4 |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | Naive PagedAttention | 49.26 | $0.78\times$ | 6.41 | 28.5 | $3.13\times$ | 37.0 / 115.3 |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | `Bank-Colored 4 KB PagedAttn` | 47.27 | $0.75\times$ | 7.72 | 100.0 | $3.77\times$ | 43.2 / 142.1 |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | `Bank-XOR 1 KB Sub-Paged KV` | **91.93** | **$1.45\times$** | 75.62 | 1.8 | $36.86\times$ | **31.5** / 32.7 |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | **Bank-Partitioned KV HT** | **91.06** | **$1.44\times$** | **81.88** | **2.0** | **$39.91\times$** | **31.7 / 32.3** |

**$2\times 2$ Layout vs. Issuing-Schedule Ablation.** Table 7 cross-evaluates physical layout vs. wave issuing at $D=4096$ and $L=4096$. Switching from `BDL_Sequential` to `BDL_16BankWave` captures bank parallelism (+29.51 pp `FIFO`, +13.21 pp `FR-FCFS`), while co-locating $W+S$ inside aligned 1 KB capsules eliminates cross-row splits (cutting `ACT`s `5,086` to `4,222`), adding +9.58 pp raw (+8.35 pp useful) `FIFO` gain and lifting `FR-FCFS` to 90.99% (89.57% useful). On Paged KV, bank partitioning holds misses near 1.6%–2.0% while $8+8$ lockstep pipelining removes single-bank `tRAS`/`tRCD` stalls (`49.32%` to `91.06%` `FR-FCFS`).

**Table 7: $2 \times 2$ Layout vs. Schedule Ablation in 1-Channel `DRAMsim3` ($D=4096$ GEMV, $L=4096$ KV; F = FIFO, O = FR-FCFS; Useful GEMV = 98.44% Capsule Density).**

| Workload | Layout + Schedule | FIFO Miss (%) | Raw BW F (%) | Raw BW O (%) | Useful BW (F / O %) | Energy (F / O pJ/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=4096$) | `BDL_Sequential` | 1.93 | 39.64 | 75.67 | 39.64 / 75.67 | 38.79 / 32.74 |
| INT4 GEMV ($D=4096$) | `BDL_16BankWave` | 1.95 | 69.15 | 88.88 | 69.15 / 88.88 | 33.39 / 31.75 |
| INT4 GEMV ($D=4096$) | `Capsule_Sequential` | 1.61 | 40.63 | 79.63 | 40.00 / 78.39 | 38.31 / 32.27 |
| INT4 GEMV ($D=4096$) | **`Capsule_16BankWave`** | **1.73** | **78.73** | **90.99** | **77.50 / 89.57** | **32.42 / 31.65** |
| Paged KV ($L=4096$) | `BankPart_Sequential` | 1.60 | 39.41 | 49.32 | 39.41 / 49.32 | 38.71 / 36.16 |
| Paged KV ($L=4096$) | **`BankPart_Pipelined`** | **2.03** | **81.88** | **91.06** | **81.88 / 91.06** | **32.31 / 31.66** |

**8-Channel HBM Stack Scaling (128.0 GB/s, 128 Banks).** Table 8 compares interleaved addressing (`rorababgchco`) against coarse PIM-sharded addressing (`rochrababgco`). Under fine-grained interleaved `FR-FCFS`, `Wave-Striped BDL` (`88.89%`) and `Bank-XOR 1 KB` (`91.92%`) already match Hyperblocking (`91.15%` / `91.18%`, **116.7 GB/s**), showing that fine address striping suffices for out-of-order host GPUs. However, when PIM channels shard rows coherently (`rochrababgco`), unaligned 896 B `Wave-Striped BDL` blocks and unpartitioned `Bank-XOR 1 KB` KV chunks drop to **45.79%** and **45.27%**, whereas coupled capsules and bank-partitioned KV pages sustain **90.61%** ($1.98\times$) and **90.54%** ($2.00\times$) with exact 1.000 channel balance and **78.63%–82.09%** in-order `FIFO` throughput, naturally satisfying PATTON [15] and RH+ [14] contiguous-burst assumptions.

**Table 8: Cycle-Accurate 8-Channel `DRAMsim3` Stack Replay (128 Banks, 128.0 GB/s Raw Peak; Imb. = Max/Mean Channel Reads).**

| Workload | Layout Scheme | `FR-FCFS ror.` (%) | `rochrababgco` (%) | `FIFO` (%) | Peak BW (GB/s) | Imb. (`rochr.`) | Energy (O pJ/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=2048..8192$) | Separate $W + S$ | 28.79 | 12.91 | 6.44 | 36.85 | 1.000 | 46.55 |
| INT4 GEMV ($D=2048..8192$) | Single-Array 1D BDL | 13.25 | 12.55 | 5.56 | 16.96 | 1.000 | 63.55 |
| INT4 GEMV ($D=2048..8192$) | `Wave-Striped BDL` | 88.89 | 45.79 | 29.29 | 113.78 | 1.000 | 31.71 |
| INT4 GEMV ($D=2048..8192$) | **Coupled Hyperblocking** | **91.15** | **90.61** | **78.63** | **116.67** | **1.000** | **31.64** |
| Paged KV ($L=4096$) | Contiguous Strided KV | 20.14 | 8.64 | 0.26 | 25.78 | 2.000 | 53.95 |
| Paged KV ($L=4096$) | Naive PagedAttention | 14.69 | 16.35 | 3.97 | 18.80 | 1.125 | 59.64 |
| Paged KV ($L=4096$) | `Bank-Colored 4 KB PagedAttn` | 22.98 | 50.16 | 19.68 | 29.41 | 1.000 | 45.66 |
| Paged KV ($L=4096$) | `Bank-XOR 1 KB Sub-Paged KV` | **91.92** | 45.27 | 76.42 | **117.66** | 1.000 | **31.50** |
| Paged KV ($L=4096$) | **Bank-Partitioned KV HT** | **91.18** | **90.54** | **82.09** | **116.71** | **1.000** | **31.63** |

### 6.3 T4-Silicon-Driven EP64 MoE Collective Replay and NPU Model

To remove assumed penalty constants from our distributed MoE evaluation, Table 9 and Figure 4(b) drive a 64-rank EP64 MoE collective replay (25 independent seeds $\times$ 200 steps = 5,000 steps per regime; 95% CIs) directly from measured Tesla T4 (`sm_75`) per-expert kernel curves ([`sim/silicon_results_t4.json`](sim/silicon_results_t4.json)) using the prospective out-of-sample boundary threshold $\hat{M}_ {\mathrm{crit}} = 116$ (§3.3). On rank latencies $\lbrace T_ r \rbrace_ {r=0}^{63}$, **Mean Rank** is $\bar{T}_ r$, **Max/Barrier** is $\max_ r T_ r$, and **Pure Wait** is $\max_ r T_ r - \bar{T}_ r$. In 256-expert decode ($\bar{M}_ e = 24$, 4 local experts/rank), where experts straddle $M_ {\mathrm{crit}}$, $\mathcal{J}^{\ast}$-Guided Hyperblocking tracks the lower envelope: lowering Max-Rank Barrier from `0.672 ms` (`Unpacked`), `1.793 ms` (`Pad-128`), and `0.698 ms` (`Always-HB`) down to **`0.610 ms`** ($1.102\times$, $2.941\times$, and $1.144\times$ faster) and cutting p99 straggler latency from `1.087 ms` (`Unpacked`) and `1.866 ms` (`Pad-128`) to **`0.883 ms`** ($1.231\times$ and $2.113\times$ faster). Under strictly token-conserving T4 decode sweeps across skew $\sigma \in \lbrace 0.35, 0.70, 1.05 \rbrace$, Max-Rank speedups hold at $1.000\times$, $1.027\times$, and $1.132\times$ over Unpacked ($4.108\times$, $3.550\times$, $2.962\times$ over Pad-128; $1.342\times$, $1.215\times$, $1.196\times$ over Always-HB). In T4-driven prefill (64 experts, $M_ e$ capped at `512` to match the measured silicon table), $\mathcal{J}^{\ast}$-Guided Hyperblocking cuts Mean Rank (`0.428` to `0.328 ms`, $1.46\times$ below `Pad-128`'s `0.480 ms`) and beats Unpacked Max-Rank (`0.967` to `0.707 ms`, $1.37\times$), whereas `Always Full-Pad-128` achieves lower Max-Rank (`0.570 ms`) at capped high $M_ e$ because $128\times 128$ CTA occupancy dominates T4 prefill tail latency.

**Table 9: T4-Silicon-Driven 64-Rank EP64 MoE Collective Replay (25 Seeds $\times$ 200 Steps, $\hat{M}_ {\mathrm{crit}} = 116$; 95% CIs).**

| Regime (T4-Driven) | Strategy | Mean Rank (ms) | Max / Barrier (ms) | Pure Wait (ms) | p99 Straggler (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | Unpacked Tiled ($16\times 64$) | $0.416 \pm 0.000$ | $0.672 \pm 0.003$ | $0.256 \pm 0.003$ | $1.087 \pm 0.031$ |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | Always Full-Pad-128 | $1.771 \pm 0.000$ | $1.793 \pm 0.000$ | $0.022 \pm 0.000$ | $1.866 \pm 0.005$ |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | Always Hyperblock ($64\times 64$) | $0.584 \pm 0.000$ | $0.698 \pm 0.002$ | $0.114 \pm 0.002$ | $0.992 \pm 0.024$ |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | **$\mathcal{J}^{\ast}$-Guided HT ($\hat{M}=116$)** | **$0.413 \pm 0.000$** | **$0.610 \pm 0.002$** | $0.197 \pm 0.002$ | **$0.883 \pm 0.023$** |
| 64-Exp. Prefill (cap 512, 1/rk) | Unpacked Tiled ($16\times 64$) | $0.428 \pm 0.001$ | $0.967 \pm 0.001$ | $0.540 \pm 0.001$ | $0.971 \pm 0.000$ |
| 64-Exp. Prefill (cap 512, 1/rk) | Always Full-Pad-128 | $0.480 \pm 0.000$ | **$0.570 \pm 0.000$** | $0.090 \pm 0.000$ | **$0.571 \pm 0.000$** |
| 64-Exp. Prefill (cap 512, 1/rk) | Always Hyperblock ($64\times 64$) | **$0.324 \pm 0.000$** | $0.707 \pm 0.000$ | $0.383 \pm 0.000$ | $0.710 \pm 0.000$ |
| 64-Exp. Prefill (cap 512, 1/rk) | **$\mathcal{J}^{\ast}$-Guided HT ($\hat{M}=116$)** | $0.328 \pm 0.000$ | $0.707 \pm 0.000$ | $0.379 \pm 0.000$ | $0.710 \pm 0.000$ |

**Separate Parameterized NPU `SBUF` Sensitivity Model.** For unmeasured 64-bank NPU scratchpads (`Table 2`, $M_ {\mathrm{crit}} = 40$), a parameterized latency model (encoding synthetic systolic padding and bank penalties across 25 seeds) shows that $\mathcal{J}^{\ast}$ threshold perturbations within $\pm 30$% ($\hat{M} \in [28, 60]$) keep modeled rank regret $\le 1.01$%, and adding two `All-to-All` barriers (50–400 GB/s fabrics) preserves selective threshold behavior across PCIe through NVLink interconnects. Because those constants encode assumed NPU penalties rather than physical measurements, all headline empirical MoE claims rely solely on Table 9's T4-silicon-driven replay and §6.4's hardware measurements.

### 6.4 GPU Silicon Validation on Tesla T4

To test these models on physical hardware, we run four standalone CUDA experiments ([`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), [`sim/silicon_results_t4.json`](sim/silicon_results_t4.json)) on an NVIDIA Tesla T4 (`sm_75`) after a 250 ms P0 boost-clock warm-up, checking bit-exact or $\lt 10^{-3}$ FP32 numerical parity across all kernels. We separate *fixed-shape pure layout isolations* (`SMEM` warp microbenchmarks and cold-L2 `INT4` capsules) from *joint layout+tiling comparisons* (`FP32` GEMM panel packing and ragged MoE tile shapes).

First, in fixed-shape single-warp inline PTX `.shared` timing over 64 unrolled repetitions of 16 transposed `A_stage` stores and 32 `A_frag` 4-float loads (Table 10), toggling only $\mathbb{F}_ 2$ swizzling cuts `A_stage` latency from 16.10 cyc/op (`ld=128`) and 8.19 cyc/op (`ld=132`) to 4.47 cyc/op ($3.60\times$ stage speedup, 0% waste). On `A_frag`, `ld.shared.v4.f32` takes 4.46 cyc/op unpadded and 4.34 cyc/op swizzled, confirming directly on silicon that `sm_75` executes `LDS.128` in four quarter-warp phases (Model Q, §5.1) and cutting combined stage+fragment cycles by $2.33\times$ ($20.56 \to 8.82\text{ cyc}$). Breaking 16 B alignment via `Odd-Pad` (`ld=129`) forces scalar accesses in the 8-warp CTA, dropping $N=2048$ GEMM throughput by 24.9% (`4.66` to `3.50 TFLOPS`). Because `sm_75` lacks asynchronous `TMA`/`wgmma` pipelines and funnels warps through one SIMT LSU queue, 3-stage swizzling speeds up the microbenchmark pipeline (`0.260` to `0.235 ms`) while stage rotation ($\delta_ 0 = 44$) is neutral (`0.240 ms`). Second, in joint `FP32` GEMM comparisons (Figure 2(b)), register pressure reduces $\mathbb{F}_ 2$-only throughput below L2 (`3.44`–`3.88 TFLOPS` for $N \le 2112$), whereas pairing $\mathbb{F}_ 2$ swizzling with packed global panels beats unpadded GEMM end-to-end once operands exceed the 4 MB L2 ($N \ge 3072$: `4.40 vs. 4.37` at $N=3072$; +5.9% at $N=4032$; +4.3% at $N=4096$).

Third, on fixed cold-L2 `INT4` ($G=32$) GEMV ($M=16{,}384$, L2 flushed before each kernel), co-locating 8 rows $\times$ 7 groups of weights (896 B) and `FP16` scales (112 B) inside 1024 B rows improves bandwidth by +6.6% to +11.7% across $D \in [1024, 8192]$ (`66.5` to `74.3 GB/s` at $D=4096$; `68.4` to `76.2 GB/s` at $D=8192$, max error 0.0) at zero copy cost. Fourth, on joint ragged MoE dispatch ($K=2048, N=1024, M_ e \in [8, 512]$, Figure 4(a)), unpacked $16\times 64$ micro-tiles avoid $128\times 128$ padding bloat by $4.58\times$ to $5.20\times$ below $M_ {\mathrm{crit}}$ (`0.085–0.096 vs. 0.441 ms`), tie packed $64\times 64$ hyperblocked tiles at $M_ e=64$ (`0.148 vs. 0.150 ms`), cross at $M_ e=96$ (`0.200 vs. 0.174 ms`), and yield up to $1.50\times$ speedup for hyperblocking above the threshold (`0.178 vs. 0.268 ms` at $M_ e=128$; `0.356 vs. 0.483 ms` at $M_ e=256$).

**Table 10: NVIDIA Tesla T4 (`sm_75`) Silicon Validation Summary.**

| Experiment (Control Scope) | Baseline | Hyperblocked | Gain |
| :--- | :--- | :--- | ---: |
| SMEM `A_stage` (pure layout) | 16.10 / 8.19 cyc | **4.48 cyc** | **$3.60\times$ / $1.83\times$** |
| SMEM Stage+Frag Total (pure layout) | 20.56 cyc (`ld=128`) | **8.82 cyc (0% waste)** | **$2.33\times$** |
| FP32 GEMM $N=4032$ (joint pack+tile) | 3.98 TFLOPS | **4.22 (4.40 kernel)** | **+5.9% (+10.4%)** |
| FP32 GEMM $N=4096$ (joint pack+tile) | 4.12 TFLOPS | **4.30 (4.48 kernel)** | **+4.3% (+8.6%)** |
| INT4 GEMV $D=4096$ (pure layout) | 66.5 GB/s (0.568 ms) | **74.3 GB/s** | **$1.12\times$** |
| INT4 GEMV $D=8192$ (pure layout) | 68.4 GB/s (1.103 ms) | **76.2 GB/s** | **$1.11\times$** |
| MoE $M_ e=24$ (joint tile regime) | 0.441 ms (Pad-128) | **0.096 ms ($\mathcal{J}^{\ast}$)** | **$4.58\times$** |
| MoE $M_ e=128$ (joint $64\times 64$ vs. $16\times 64$) | 0.268 ms (Unpacked) | **0.178 ms ($\mathcal{J}^{\ast}$)** | **$1.50\times$** |
| MoE $M_ e=256$ (joint $64\times 64$ vs. $16\times 64$) | 0.483 ms (Unpacked) | **0.356 ms ($\mathcal{J}^{\ast}$)** | **$1.36\times$** |

### 6.5 Limitations and Unvalidated Targets

Four empirical gaps remain open for future hardware evaluation:

1. **Equal-tiling GPU ablation controls:** On Tesla T4 silicon, `SMEM` swizzling and `INT4` GEMV capsules isolate pure layout changes over identical arithmetic, whereas the `FP32` GEMM and MoE kernels bundle panel packing/tiling with layout selection. Isolating `Packed-Unswizzled` GEMM and `Unpacked` $64\times 64$ MoE hardware controls is deferred to future kernel work.
2. **Physical Hopper/Blackwell (`sm_90`/`sm_100`) async pipelines:** Concurrent `TMA` + `wgmma`/`tcgen05` + `TMEM` stage rotation ($\Delta\varphi_ s$, §5.1) and its 0-GPR/0-ALU descriptor mapping are unmeasured trace/descriptor projections. On Turing `sm_75`, lacking async DMA engines, stage rotation is neutral (`0.240` vs. `0.235 ms`); validating sub-beat cross-stage arbitration on Hopper/Blackwell requires Nsight Compute counters (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld`, `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld`) toggling bit-5 swizzle terms.
3. **Physical HBM-PIM and TPU/NPU `SBUF` silicon:** While `DRAMsim3` captures JEDEC HBM timing across 1 and 8 channels, executing coupled capsules and partitioned KV pages on physical PIM prototypes (with PATTON [15] / RH+ [14]) and benchmarking mixed-radix $\mathcal{L}_ {\mathrm{mod}}$ on real TPU/NPU scratchpads remain unmeasured.
4. **Multi-GPU $\mathcal{J}^{\ast}$ calibration scope:** Prospective $M_ {\mathrm{crit}}$ validation is restricted to a 1D boundary fit on a single physical GPU architecture (Tesla T4, where three-probe `73` and prospective `116` bracket the empirical `96` crossover); `sm_90` probe entries in Table 2 are projected, and compiler integration via MLIR `linalg.pack` / `nvgpu` remains future work.

---

## 7. Conclusion

The zero-associativity conflict pathologies studied on direct-mapped CPU caches in 1998 [23] reappear in modern GPU shared memory, HBM-PIM row buffers, and NPU scratchpads. Repairing `USC-CS-98-671` with full-matrix column-HNF compression and deduplicated write-back, minimal-gate $\mathbb{F}_ 2$ swizzles, mixed-radix modular rotation, circular bank-window rotation, and the calibrated $\mathcal{J}^{\ast}$ / $M_ {\mathrm{crit}}$ staging envelope removes dummy-array waste at zero capacity penalty. On NVIDIA Tesla T4 (`sm_75`) silicon, swizzling eliminates intra-warp `SMEM` staging conflicts (`16.10` to `4.48` cycles), packed hyperblocking outperforms unpadded `FP32` GEMM beyond L2 (+4.3%–5.9%), cold-cache `INT4` capsules accelerate GEMV by +6.6%–11.7%, and T4-driven EP64 MoE replay with prospective calibration ($\hat{M}_ {\mathrm{crit}}=116$) lowers decode p99 latency by $1.23\times$ over unpacked micro-tiles ($2.11\times$ over full padding). In cycle-accurate `DRAMsim3`, coupled capsules and bank-partitioned KV pages sustain 91.0%–91.2% raw bandwidth under `FR-FCFS` (116.7 GB/s across 8 channels; $1.98\times$ to $2.00\times$ above practitioner `Wave-Striped BDL` and `Bank-XOR 1 KB` under coarse channel sharding) and 78.6%–82.1% under in-order `FIFO`. Equal-tiling GPU controls and physical Hopper/Blackwell `TMA`, HBM-PIM, and NPU `SBUF` hardware validation remain explicit targets for future work.

---

## Acknowledgments

This paper revisits and extends `USC-CS-98-671`, co-authored with Rafael H. Saavedra at the University of Southern California in 1998. Research development, algebraic and trace modeling, `DRAMsim3` and CUDA benchmark implementation, literature curation, and manuscript writing for this 2026 revisit were assisted by Antigravity, an agentic AI assistant developed by Google DeepMind. All derivations, simulator invariants (`HOST_SELF_TEST` algebraic/bounds checks, `DRAMsim3` zero-coalescing `num_read_cmds == completed` guards, and CUDA bit-exact/FP32 parity checks), external DOI/arXiv citations, and experimental results were programmatically verified and reviewed by the author, who takes full responsibility for the contents of this paper.

---

## References

1. Vinay Bandishti, Irshad Pananilath, and Uday Bondhugula. Tiling stencil computations to maximize parallelism. In *SC*, pp. 40:1–40:11, 2012. DOI: [10.1109/SC.2012.107](https://doi.org/10.1109/SC.2012.107).
2. Jeff Bilmes, Krste Asanović, Chee-Whye Chin, and Jim Demmel. Optimizing matrix multiply using PHiPAC: A portable, high-performance, ANSI C coding methodology. In *ICS*, pp. 340–347, 1997. DOI: [10.1145/263580.263662](https://doi.org/10.1145/263580.263662).
3. Uday Bondhugula. High performance code generation in MLIR: An early case study with GEMM. *arXiv preprint arXiv:2003.00532*, 2020. DOI: [10.48550/arXiv.2003.00532](https://doi.org/10.48550/arXiv.2003.00532).
4. Uday Bondhugula, Albert Hartono, J. Ramanujam, and P. Sadayappan. A practical automatic polyhedral parallelizer and locality optimizer. In *PLDI*, pp. 101–113, 2008. DOI: [10.1145/1375581.1375595](https://doi.org/10.1145/1375581.1375595).
5. Christin David Bose, Cesar Avalos Baddouh, Junrui Pan, and Timothy G. Rogers. When and why to use TMA: A workload-grounded characterization of tensor memory acceleration on NVIDIA Hopper GPUs. *arXiv preprint arXiv:2610.34907*, 2026. DOI: [10.48550/arXiv.2610.34907](https://doi.org/10.48550/arXiv.2610.34907).
6. Siddhartha Chatterjee, Vibhor V. Jain, Alvin R. Lebeck, Shyam Mundhra, and Mithuna Thottethodi. Nonlinear array layouts for hierarchical memory systems. In *ICS*, pp. 444–453, 1999. DOI: [10.1145/305138.305231](https://doi.org/10.1145/305138.305231).
7. Tianqi Chen, Thierry Moreau, Ziheng Jiang, et al. TVM: An automated end-to-end optimizing compiler for deep learning. In *OSDI*, pp. 578–594, 2018. [https://www.usenix.org/conference/osdi18/presentation/chen](https://www.usenix.org/conference/osdi18/presentation/chen); preprint DOI: [10.48550/arXiv.1802.04799](https://doi.org/10.48550/arXiv.1802.04799).
8. Stephanie Coleman and Kathryn S. McKinley. Tile size selection using cache organization and data layout. In *PLDI*, pp. 279–290, 1995. DOI: [10.1145/207110.207162](https://doi.org/10.1145/207110.207162).
9. Minyu Cui, Anna Wingkvist, and Morgan Ericsson. Fine-grained computation-communication overlap via tile-level signaling and scheduling for mixture-of-experts. In *ICPP*, 2026. DOI: [10.1145/3832810.3832907](https://doi.org/10.1145/3832810.3832907).
10. Karim Esseghir. *Improving Data Locality for Caches*. Master's thesis, Rice University, 1993. Handle: [https://hdl.handle.net/1911/17049](https://hdl.handle.net/1911/17049).
11. Roman Gareev, Tobias Grosser, and Michael Kruse. High-performance generalized tensor operations: A polyhedral approach. *ACM TACO*, 15(3):34:1–34:27, 2018. DOI: [10.1145/3235029](https://doi.org/10.1145/3235029).
12. Kazushige Goto and Robert A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM TOMS*, 34(3):12:1–12:25, 2008. DOI: [10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053).
13. Adrian Horga, Ahmed Rezine, Sudipta Chattopadhyay, Petru Eles, and Zebo Peng. Symbolic identification of shared memory based bank conflicts for GPUs. *Journal of Systems Architecture*, 127:102518, 2022. DOI: [10.1016/j.sysarc.2022.102518](https://doi.org/10.1016/j.sysarc.2022.102518).
14. Yongchan Jung, Shafayat Mowla Anik, Byeong Kil Lee, and Jeeho Ryoo. RH+: Row-hit-optimized scheduling for PIM-based LLM inference. *arXiv preprint arXiv:2606.05511*, 2026. DOI: [10.48550/arXiv.2606.05511](https://doi.org/10.48550/arXiv.2606.05511).
15. Hangyeol Kim, Sanghyun Lee, Teokkyu Suh, and Joo-Young Kim. PATTON: Enabling commodity PIM for production LLM serving. *arXiv preprint arXiv:2609.11392*, 2026. DOI: [10.48550/arXiv.2609.11392](https://doi.org/10.48550/arXiv.2609.11392).
16. Sriram Krishnamoorthy, Muthu Baskaran, Uday Bondhugula, J. Ramanujam, Atanas Rountev, and P. Sadayappan. Effective automatic parallelization of stencil computations. In *PLDI*, pp. 235–244, 2007. DOI: [10.1145/1250734.1250761](https://doi.org/10.1145/1250734.1250761).
17. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. Efficient memory management for large language model serving with PagedAttention. In *SOSP*, pp. 611–626, 2023. DOI: [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165).
18. Young-Cheon Kwon, Suk Han Lee, Jaehoon Lee, et al. A 20nm 6GB Function-In-Memory DRAM, based on HBM2 with a 1.2TFLOPS programmable computing unit using bank-level parallelism, for machine learning applications. In *ISSCC*, pp. 350–352, 2021. DOI: [10.1109/ISSCC42613.2021.9365862](https://doi.org/10.1109/ISSCC42613.2021.9365862).
19. Monica S. Lam, Edward E. Rothberg, and Michael E. Wolf. The cache performance and optimizations of blocked algorithms. In *ASPLOS*, pp. 63–74, 1991. DOI: [10.1145/106972.106981](https://doi.org/10.1145/106972.106981).
20. Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. DRAMsim3: A cycle-accurate, thermal-capable DRAM simulator. *IEEE Computer Architecture Letters*, 19(2):106–109, 2020. DOI: [10.1109/LCA.2020.2973991](https://doi.org/10.1109/LCA.2020.2973991).
21. Daniel Meister, Atsushi Yoshimura, and Chih-Chen Kao. GPU programming primitives for computer graphics. In *SIGGRAPH Asia 2023 Courses*, 2023. DOI: [10.1145/3610538.3614632](https://doi.org/10.1145/3610538.3614632).
22. Zhiwen Mo, Yu Cheng, Lei Wang, et al. TileSight: A first-principles tile-centric analytical GPU performance model from cores to clusters. *arXiv preprint arXiv:2607.22432*, 2026. DOI: [10.48550/arXiv.2607.22432](https://doi.org/10.48550/arXiv.2607.22432).
23. Sungdo Moon and Rafael H. Saavedra. Hyperblocking: A data reorganization method to eliminate cache conflicts in tiled loop nests. Technical Report *USC–CS–98–671*, University of Southern California, 1998.
24. Lenore M. Mullin. Machine shape and hierarchical blocking: A mathematics of arrays formalization, with an open problem in hierarchical shape occupancy. *arXiv preprint arXiv:2608.10119*, 2026. DOI: [10.48550/arXiv.2608.10119](https://doi.org/10.48550/arXiv.2608.10119).
25. Jaehyun Park, Jaewan Choi, Kwanhee Kyung, Michael Jaemin Kim, Yongsuk Kwon, Nam Sung Kim, and Jung Ho Ahn. AttAcc! Unleashing the power of PIM for batched transformer-based generative model inference. In *ASPLOS*, pp. 103–119, 2024. DOI: [10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422).
26. Neungsoo Park, Bo Hong, and Viktor K. Prasanna. Tiling, block data layout, and memory hierarchy performance. *IEEE TPDS*, 14(7):640–654, 2003. DOI: [10.1109/TPDS.2003.1214317](https://doi.org/10.1109/TPDS.2003.1214317).
27. Gabriel Rivera and Chau-Wen Tseng. Data transformations for eliminating conflict misses. In *PLDI*, pp. 38–49, 1998. DOI: [10.1145/277650.277661](https://doi.org/10.1145/277650.277661).
28. Amjad Saab. Every expert counts: ExactMoE for memory-efficient W4A16 inference. *arXiv preprint arXiv:2608.15383*, 2026. DOI: [10.48550/arXiv.2608.15383](https://doi.org/10.48550/arXiv.2608.15383).
29. Vyom Sharma and Debajyoti Datta. RaMP: Runtime-aware megakernel polymorphism for Mixture-of-Experts. *arXiv preprint arXiv:2604.26039*, 2026. DOI: [10.48550/arXiv.2604.26039](https://doi.org/10.48550/arXiv.2604.26039).
30. Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu, and Christopher Ré. ThunderKittens: Simple, fast, and adorable AI kernels. In *ICLR*, 2025. DOI: [10.48550/arXiv.2410.20399](https://doi.org/10.48550/arXiv.2410.20399).
31. Olivier Temam, Elana D. Granston, and William Jalby. To copy or not to copy: A compile-time technique for assessing when data copying should be used to eliminate cache conflicts. In *Supercomputing*, pp. 410–419, 1993. DOI: [10.1145/169627.169762](https://doi.org/10.1145/169627.169762).
32. Vijay Thakkar, Pradeep Ramani, Cris Cecka, et al. CUTLASS 3.x and CuTe: Hierarchical layouts for high-performance tensor linear algebra. [https://github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass), 2023.
33. Yun Wang, Lingyun Yang, Senhao Yu, et al. BuddyMoE: Exploiting expert redundancy to accelerate memory-constrained mixture-of-experts inference. In *PPoPP*, 2026. DOI: [10.48550/arXiv.2511.10054](https://doi.org/10.48550/arXiv.2511.10054).
34. R. Clint Whaley and Jack J. Dongarra. Automatically tuned linear algebra software. In *SC*, pp. 1–27, 1998. DOI: [10.1109/SC.1998.10004](https://doi.org/10.1109/SC.1998.10004).
35. Michael E. Wolf and Monica S. Lam. A data locality optimizing algorithm. In *PLDI*, pp. 30–44, 1991. DOI: [10.1145/113445.113449](https://doi.org/10.1145/113445.113449).
36. Shihan Yuan, Zuoyan Zhang, Guanghui Song, et al. A decoupled analytical model for tile size selection in affine programs. *ACM TACO*, 23(2):20:1–20:25, 2026. DOI: [10.1145/3806056](https://doi.org/10.1145/3806056).
37. Field G. Van Zee and Robert A. van de Geijn. BLIS: A framework for rapidly instantiating BLAS functionality. *ACM TOMS*, 41(3):14:1–14:33, 2015. DOI: [10.1145/2764454](https://doi.org/10.1145/2764454).
38. Xiao Zhang, Yaoyao Ding, Bolin Sun, Yang Hu, Tatiana Shpeisman, and Gennady Pekhimenko. Hexcute: A compiler framework for automating layout synthesis in GPU programs. In *CGO*, 2026. DOI: [10.1109/CGO68049.2026.11395194](https://doi.org/10.1109/CGO68049.2026.11395194).
39. Keren Zhou, Mario Lezcano-Casado, Adam P. Goucher, et al. Linear layouts: Robust code generation of efficient tensor computation using $\mathbb{F}_ 2$. In *ASPLOS*, Vol. 1, pp. 132–146, 2026. DOI: [10.1145/3760250.3762221](https://doi.org/10.1145/3760250.3762221).
