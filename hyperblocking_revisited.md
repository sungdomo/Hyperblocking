# Hyperblocking Revisited: A Unified Theory of Conflict-Free Tiled Layouts and Deterministic Staging Across Zero-Associativity Memory Hierarchies

**Sungdo Moon** (`sungdo.moon@gmail.com`)  
*Independent Researcher • Author of `USC-CS-98-671`*  
*Based on and extending USC Technical Report USC–CS–98–671 (1998) with Rafael H. Saavedra*  
November 2026

---

## Abstract

In 1998, Moon and Saavedra [16] introduced *hyperblocking* (*hypertiling*) in `USC-CS-98-671` to reorganize arrays in tiled loop nests so concurrently referenced blocks map into disjoint regions of a direct-mapped cache, keeping copy overhead linear in the array dimension rather than the loop depth. While general-purpose CPUs subsequently moved to high-associativity caches and on-the-fly panel packing (e.g., GotoBLAS and BLIS), contemporary accelerators rely heavily on explicitly partitioned, non-associative memories: 32-bank GPU shared memory and Hopper/Blackwell Tensor Memory (`TMEM`) fed by asynchronous `TMA` engines, single-row-buffer banks in High-Bandwidth Memory and Processing-in-Memory (`HBM-PIM`), and DMA-managed NPU scratchpads. Whenever power-of-two strides or concurrent multi-stream transfers hit the same bank or DRAM row, these memories exhibit the same conflict pathologies analyzed in 1998.

This paper revisits and extends hyperblocking to such *zero-associativity partitioned memories* (ZAPMs). First, we resolve five defects in the 1998 formulation: we replace rational matrix inversion on non-unimodular affine references with integer column Hermite Normal Form (HNF), fix loop-bound indexing errors, and remove the 25–50% "dummy array" space overhead through coprime bank-phase rotation and bounded panel workspaces. Second, we generalize the 1998 $CCM^{\ast}(\varepsilon, \rho)$ model to a normalized cost function $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ that accounts for tile eccentricity, effective capacity pressure, bank/row serialization $\kappa$, and amortized packing overhead $\eta_ {\mathrm{copy}}$, giving a closed-form token threshold $M_ {\mathrm{crit}}$ for dynamic tensor shapes. Third, we pair intra-tile $\mathbb{F}_ 2$ XOR swizzle synthesis with cross-stage phase rotation and evaluate the resulting layouts using exact address-trace simulation, cycle-accurate JEDEC HBM replay in `DRAMsim3`, analytical timing models, and CUDA benchmarks on NVIDIA Tesla T4 (`sm_75`) silicon. Across three architectural case studies, the method:

1. reduces GPU `SMEM`/`TMEM` wavefront serialization from $4.20\times$ (unpadded) and $2.00\times$ (intra-swizzle only) to $1.00\times$ with zero capacity waste;
2. lowers analytical `HBM-PIM` row-buffer misses on `INT4` GEMV and paged KV-cache decode to 1.56% (97.0% peak bandwidth) while sustaining 91.0%–91.1% of raw channel peak in `DRAMsim3` ($10.29\times$ to $39.91\times$ over FIFO, $1.44\times$ to $2.49\times$ over 32-entry FR-FCFS, and $3.5\times$ to $9.9\times$ lower DRAM energy per byte);
3. reduces 64-rank MoE p99 prefill latency by $1.89\times$ ($23.59\text{ ms} \to 12.46\text{ ms}$) while lowering 256-expert decode mean rank compute from $3.55\text{ ms}$ to $1.70\text{ ms}$ ($2.09\times$ faster than full tile padding) and barrier latency by $1.35\times$; and
4. confirms on Tesla T4 silicon that $\mathbb{F}_ 2$ swizzling cuts single-warp `SMEM` staging cycles from 16.10 (`ld=128`) and 8.19 (`ld=132`) to 4.47 ($2.33\times$ combined stage+fragment reduction), packed-panel hyperblocking outperforms unpadded `FP32` GEMM end-to-end once $N \ge 3072$ (+4.3%–5.9% including runtime packing), coupled 1024 B `INT4` capsules speed up cold-cache GEMV by 6.6%–11.7% across $D \in [1024, 8192]$, and $\mathcal{J}^{\ast}$-guided ragged MoE dispatch tracks the lower latency envelope ($4.58\times$ to $5.20\times$ faster than full padding below $M_ {\mathrm{crit}}$ and up to $1.50\times$ faster than unpacked micro-tiles above $M_ {\mathrm{crit}}$).

---

## 1. Introduction

In `USC-CS-98-671`, Moon and Saavedra [16] examined why loop tiling often failed to achieve predictable performance on direct-mapped CPU caches. Although tiling [14, 25] shrinks the active working set and reduces capacity misses, non-unit strides across row-major arrays cause concurrently accessed tiles to collide in the cache sets. Tile-size selection heuristics [7, 8, 14] could optimize either tile aspect ratio or working-set capacity, but not both consistently across matrix sizes. Conversely, naive copy optimization [22] recopied blocks inside outer loops, incurring $O(N^3/T)$ copy overhead and risking coherence errors when arrays were modified in place.

Hyperblocking addressed both problems in two steps. First, an analytic diagnostic model ($CCM^{\ast}$) quantified how aspect ratio and working-set pressure interact in direct-mapped caches. Second, a prologue transformation packed accessed tiles into a $(2m+1)$-dimensional *hyperblocked array* $H$, interleaving tiles from concurrently referenced arrays so their footprints partitioned the cache without self- or cross-interference. With conflict misses removed, software prefetching [17, 21] could use long prefetch distances without polluting the cache, dropping simulated L1 miss rates in matrix multiplication from 4.39%–17.18% to 1.93% without prefetching and 0.006% with prefetching, while keeping execution time nearly flat across input sizes $N$ ($\pm 0.52\text{ ns/iter}$ on DEC Alpha 4000/710 vs. $\pm 72.35\text{ ns/iter}$ for LRW) [16].

**Table 1: Comparison between Original Hyperblocking (`USC-CS-98-671`, 1998) and the Extended Formulation.**

| Dimension | Original Hyperblocking (1998) | Extended Formulation |
| :--- | :--- | :--- |
| **Target memory** | Direct-mapped ($k=1$) L1 CPU data cache | Zero-Associativity Partitioned Memories (ZAPM): GPU 32-bank `SMEM`/`TMEM`, `HBM-PIM` 1-way row buffers, NPU `SBUF` |
| **Diagnostic model** | $CCM^{\ast}(\varepsilon, \rho)$ on capacity + cross misses | Unified $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ + dynamic threshold $M_ {\mathrm{crit}}$ |
| **Lattice compression** | Naive matrix inversion ($D = H' H^{-1}$, fractional entries on non-unimodular $H$) | Exact integer Hermite Normal Form, $\tilde{H} U = \Lambda$ with $U \in \mathrm{GL}_ r(\mathbb{Z})$, + 0-based tile/point bounds |
| **Cross-array isolation** | Whole-matrix copy + physical dummy blocks (25–50% memory/cache waste) | Zero-waste ($x=0$) coprime bank-phase rotation ($\Delta_ r$), streaming panels, or offline coupled DRAM capsules |
| **Multi-ref / skewed loops** | 4-way self-aliasing in LU; compiler code-gen slowdown in skewed SOR | Role-colored sub-tiles in LU; diamond/overlapped halo packing for stencils; $\mathbb{F}_ 2$ XOR swizzles |
| **Temporal staging** | Prologue $\to$ Main $\to$ Epilogue (serial CPU prefetch) | Async circular pipelines (`TMA` / `cp.async` / `DMA`) with cross-stage bank arbitration; zero-copy offline weights |

### 1.1 Limitations of the 1998 Formulation and Motivation

Despite those results, `USC-CS-98-671` left five technical issues unresolved (summarized in Table 1):

1. **Dummy-array capacity overhead:** Satisfying $C = (l+x)E$ across an interleaved global array left 25% of cache and DRAM unused in matrix multiplication ($x=1, l=3$) and 50% unused in LU on SPARCstation, penalizing set-associative caches.
2. **Self-aliasing under multiple references:** In-place LU decomposition accessed four distinct tiles of the same matrix $A$; assigning them one array ID produced modulo $C$ set collisions among all four blocks.
3. **Non-unimodular lattice inversion and indexing typos:** Section 4.2 inverted $H = [0, 0, 2;\enspace 1, 0, 1]$ into $D = [-1/2, 1;\enspace 1/2, 0]$ with half-integer entries, and Figures 4 and 5(d) swapped $T_ k/T_ i$ bounds and tile/point indices.
4. **Omitted copy baselines:** Selective copy optimization [22] and bounded panel buffers were not included in the 1998 comparison.
5. **CPU cache evolution:** General-purpose x86 and ARM processors soon adopted 8- to 16-way L1/L2 caches and hardware prefetchers, diminishing the urgency of conflict elimination on CPU L1.

In contrast, current AI and HPC accelerators avoid tag-searched associative caches in local memory tiers in favor of explicitly banked SRAMs and direct-mapped DRAM buffers. On Hopper and Blackwell GPUs, each Streaming Multiprocessor divides shared memory (`SMEM`) into 32 independent 4-byte banks; warp-specialized kernels overlap asynchronous `TMA` fills, `wgmma`/`tcgen05` tensor-core reads, and `TMEM`-to-`SMEM` epilogues across circular pipeline stages, creating cross-stream bank collisions even when each stage is swizzled on its own.

The same structural constraint appears in DRAM and neural accelerators. Each bank in `HBM3e` or Samsung `HBM-PIM` [13] holds a single open row buffer ($k=1$), so quantized LLM decode thrashes row buffers whenever weights and scales (or $K$ and $V$ cache pages) map to the same bank without co-location. Likewise, TPUs, AWS Trainium, and NPU scratchpads rely on DMA-fed multi-bank SRAMs whose transfers mirror hyperblocking's prologue and epilogue; during ragged Mixture-of-Experts (MoE) routing, bank conflicts at power-of-two token counts amplify collective barrier tails across ranks.

This paper repairs the lattice and memory-waste defects of `USC-CS-98-671` and unifies hyperblocking across these three non-associative memory hierarchies. Section 2 reviews related layout and compiler techniques. Section 3 develops the partitioned-memory cost model $\mathcal{J}^{\ast}$ and packing threshold $M_ {\mathrm{crit}}$. Section 4 presents column-HNF compression, $\mathbb{F}_ 2$ swizzle synthesis, and coprime bank-phase rotation. Section 5 details the GPU, HBM-PIM, and NPU constructions, Section 6 evaluates them via trace simulation, `DRAMsim3` replay, and CUDA measurements on Tesla T4 silicon, and Section 7 concludes.

---

## 2. Related Work

Several lines of compiler and systems work developed after 1998 address subsets of the conflict and packing problem.

**Padding, Block Data Layouts, and Recursive Layouts.** Soon after `USC-CS-98-671`, Rivera and Tseng [20] used compile-time intra- and inter-array padding to remove conflict misses without copying. Chatterjee et al. [5] studied 4D blocked layouts and space-filling Morton orders for cache-oblivious execution, and Park, Hong, and Prasanna [19] showed that Block Data Layouts (BDL) avoid both self-interference and TLB thrashing on dense linear algebra. Whereas BDL aligns single arrays into contiguous tiles, hyperblocking coordinates multiple arrays concurrently to maintain bank/row disjointness and stable prefetch distances, a distinction that matters when streaming paired weight and scale arrays (§5.2).

**Panel Packing in Dense Linear Algebra.** PHiPAC [2], ATLAS [24], GotoBLAS [10], and BLIS [26] eliminated whole-matrix copy bloat by packing bounded $m_ c \times k_ c$ and $k_ c \times n_ c$ panels on the fly into L1/L2-sized buffers. Goto and van de Geijn [10] showed that amortizing this copy across inner micro-kernel loops keeps workspace to $O(k_ c(m_ c+n_ c))$ instead of $O(N^2)$. Our cost model $\mathcal{J}^{\ast}$ adopts the same separation between amortized packing cost and full-tensor duplication.

**Polyhedral Compilation and MLIR Packing.** Polyhedral compilers automated affine loop and data transformations in PLUTO [4], introduced overlapped and diamond tiling [1, 11] to eliminate the skew-induced slowdown observed in the 1998 SOR benchmark [16], and lowered packed tiles inside LLVM/MLIR [3, 9]. MLIR's `linalg.pack` and `linalg.unpack` operations correspond directly to hyperblocking's prologue and epilogue, while autotuners such as TVM [6] rely on empirical search to pick tile shapes. Here, $\mathcal{J}^{\ast}$ and $M_ {\mathrm{crit}}$ provide a closed-form analytical criterion for when runtime packing pays off.

**GPU Layout Algebras and Processing-in-Memory.** NVIDIA's `CuTe` layout algebra in `CUTLASS` [23] composes hierarchical `(Shape, Stride)` maps with bitwise XOR `Swizzle<B,M,S>` functors and `TMA`/`TMEM` descriptors. Most closely related to our algebraic solver, Triton Linear Layouts [27] model thread, register, and shared-memory mappings as linear maps over $\mathbb{F}_ 2$, verifying conflict freedom via submatrix rank tests. Building on that $\mathbb{F}_ 2$ formulation, we add cross-stream stage rotation for overlapping `TMA`+`MMA`+`TMEM` pipelines, couple algebraic synthesis with the global-traffic model $\mathcal{J}^{\ast}$, and extend conflict-free allocation to `HBM-PIM` DRAM row buffers [12, 13, 18] and mixed-radix NPU scratchpads.

---

## 3. Cost Model for Partitioned Memories

### 3.1 The 1998 $CCM^{\ast}$ Model

Consider an $N \times N$ tiled matrix multiplication $C[i,j] += A[i,k]\cdot B[k,j]$ on a direct-mapped cache of $C$ words with $b$-word lines. Assuming self-interference is avoided, capacity misses per iteration for $A$, $B$, and $C$ (with tile sizes $T_ j, T_ k$) plus cross-interference on $B$ yield [16]:

$$
CCM = \frac{1}{b}\left(\frac{1}{T_ j} + \frac{1}{T_ k} + \frac{T_ j + T_ k}{C}\right) = \frac{(\varepsilon + 1)(\rho + 1)}{b\sqrt{C \varepsilon \rho}} \qquad \text{(1)}
$$

where $\varepsilon \equiv \max(T_ j,T_ k)/\min(T_ j,T_ k) \ge 1$ is *tile eccentricity* and $\rho \equiv C/(T_ j T_ k) \ge 1$ is the *inverse relative working set*. Minimized at $T_ j = T_ k = \sqrt{C}$ ($CCM_ {\mathrm{ideal}} = 4/(b\sqrt{C}){}$), the normalized miss ratio is:

$$
CCM^{\ast}(\varepsilon,\rho) \equiv \frac{CCM}{CCM_ {\mathrm{ideal}}} = \frac{(\varepsilon+1)(\rho+1)}{4\sqrt{\varepsilon\rho}} \ge 1. \qquad \text{(2)}
$$

Figure 1(a) plots Eq. (2) across $C=1024, b=4, N \in [128,512]$: `ESS` keeps $\rho \approx 1$ at the cost of skewed tiles ($\text{mean } CCM^{\ast} = 5.47 \pm 1.88$), `LRW` enforces $\varepsilon = 1$ while suffering working-set collapse at power-of-two strides ($\text{mean } 1.40 \pm 0.82$, max $8.03$), `TSS` alternates between them ($\text{mean } 1.30 \pm 0.74$, max $8.03$), and 1998 hyperblocking maintains a fixed $CCM^{\ast} = 1.250$ across all $N$.

### 3.2 Zero-Associativity Partitioned Memory (ZAPM)

**Definition 1 (Zero-Associativity Partitioned Memory).** A *Zero-Associativity Partitioned Memory* $\mathrm{ZAPM}(B, w, g, S_ {\mathrm{cap}})$ is a local memory tier of total capacity $S_ {\mathrm{cap}}$ partitioned into $B$ independent, non-associative ($k=1$) physical containers (cache sets, SRAM banks, or DRAM row buffers), each of port/word width $w$ bytes and backed by a slower store of transaction width $g$ words. An instruction or concurrent cycle group issuing $d$ distinct container accesses across $B$ containers incurs $W = \max_ {0 \le b \lt B} D_ b$ serialized wavefronts, where $D_ b$ counts distinct non-broadcast addresses mapped to container $b$, and $W^{\ast} = \lceil d / B \rceil$ is the conflict-free lower bound.

The container serialization penalty is $\kappa \equiv W / W^{\ast} \ge 1$, with $\kappa = 1$ denoting conflict-free execution (or broadcast-merged accesses). When layout padding or dummy blocks reserve a fraction $\omega \in [0, 1)$ of container capacity, the usable working set shrinks to $(1 - \omega)$, increasing the effective inverse working set to $\rho_ {\mathrm{eff}} = \rho / (1 - \omega)$.

![Figure 1: 1998 CCM* Diagnostic Map and 2026 Unified J* Design Space](figures/fig1_unified_contour.png)
**Figure 1.** **(a)** Simulated $CCM^{\ast}(\varepsilon,\rho)$ trajectories ($C=1024, b=4, N \in [128,512]$): `ESS`, `LRW`, and `TSS` trade working-set utilization against tile eccentricity, whereas 1998 hyperblocking remains at $1.25$. **(b)** Extended $\mathcal{J}^{\ast}(\varepsilon,\kappa)$ cost surface ($\rho=1$): `Unpadded PoT` sits at $\kappa=8$ ($\mathcal{J}^{\ast}=4.50$); `Aligned Pad` trades 3.03% waste for $\kappa=4$ ($\mathcal{J}^{\ast}=2.51$); `1998 Dummy HT` reaches $\kappa=1$ with 25% capacity waste ($\mathcal{J}^{\ast}=1.09$); and `Generalized HT` achieves the zero-waste minimum $\mathcal{J}^{\ast}=1.00$.

**Proposition 1 (Normalized Memory and Staging Cost $\mathcal{J}^{\ast}$).** For a tiled $K$-reduction or tensor contraction $C[M,N] += \sum_ K A[M,K]\cdot B[K,N]$ on $\mathrm{ZAPM}(B,w,g,S_ {\mathrm{cap}})$ with tile dimensions $(T_ m, T_ n, T_ k)$, eccentricity $\varepsilon = \max(T_ m,T_ n)/\min(T_ m,T_ n)$, effective inverse working set $\rho_ {\mathrm{eff}} = \rho/(1-\omega)$, container serialization $\kappa$, and amortized reorganization ratio $\eta_ {\mathrm{copy}}$, the normalized memory-and-staging cost relative to an ideal square, zero-waste, conflict-free tile ($\varepsilon = \rho_ {\mathrm{eff}} = \kappa = 1, \eta_ {\mathrm{copy}} = 0$) is:

$$
\mathcal{J}^{\ast}(\varepsilon,\rho_ {\mathrm{eff}},\kappa,\eta_ {\mathrm{copy}}) = \frac{\alpha_ {\mathrm{mem}}\frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}} + \alpha_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}}{\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}}} \ge 1 \qquad \text{(3)}
$$

where $\alpha_ {\mathrm{mem}}$ and $\alpha_ {\mathrm{sram}}$ are calibrated cycle weights for backing-store traffic and local container service.

*Proof sketch.* Total backing-store traffic per output tile over the $K$-loop scales as $\frac{MNK}{g}(1/T_ n + 1/T_ m) = \frac{MNK}{g} \cdot \frac{\varepsilon + 1}{\sqrt{\varepsilon \cdot T_ m T_ n}}$. Under a fixed tile budget $S_ {\mathrm{cap}}(1-\omega)/\rho$ proportional to $T_ m T_ n$ (holding $T_ k$ at the pipeline stage factor), $1/\sqrt{T_ m T_ n}$ scales as $\sqrt{\rho_ {\mathrm{eff}}} / \sqrt{T_ {\mathrm{ideal}}^2}$, giving the normalized backing-store factor $\frac{\varepsilon + 1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}} \ge 1$ (equal to $1$ iff $\varepsilon = \rho_ {\mathrm{eff}} = 1$). Local container accesses scale linearly with $\kappa = W/W^{\ast} \ge 1$, and one-time or per-panel data reorganization adds $\eta_ {\mathrm{copy}} \ge 0$ normalized to ideal compute/access cycles. Dividing by $(\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}})$ yields Eq. (3).

Equation (3) reduces to the square-tile minimum of $CCM^{\ast}$ when $\alpha_ {\mathrm{sram}} \to 0$ and $\eta_ {\mathrm{copy}} = 0$. On GPUs and NPUs where both $\alpha_ {\mathrm{mem}}$ and $\alpha_ {\mathrm{sram}}$ are significant, Figure 1(b) illustrates how removing bank conflicts without dummy blocks lowers $\mathcal{J}^{\ast}$ from $\kappa=8$ ($\mathcal{J}^{\ast}=4.50$) down to $1.00$.

**Proposition 2 (Closed-Form Dynamic Packing Threshold $M_ {\mathrm{crit}}$).** When a tensor dimension $M_ e$ varies dynamically (e.g., tokens routed to an MoE expert) and runtime layout packing incurs amortized cost $\eta_ {\mathrm{copy}}(M_ e) = c_ {\mathrm{pack}} / M_ e$ relative to $O(M_ e K N)$ inner compute, hyperblocking outperforms unpacked tiled execution ($\mathcal{J}^{\ast}_ {\mathrm{HT}} \lt \mathcal{J}^{\ast}_ {\mathrm{unp}}$) if and only if:

$$
M_ e > M_ {\mathrm{crit}} = \left\lceil \frac{c_ {\mathrm{pack}}}{\alpha_ {\mathrm{sram}}\Delta\kappa + \alpha_ {\mathrm{mem}}\Delta\Phi} \right\rceil \qquad \text{(4)}
$$

where $\Delta\kappa = \kappa_ {\mathrm{unp}} - \kappa_ {\mathrm{HT}}$, $\Delta\Phi = \Phi_ {\mathrm{unp}} - \Phi_ {\mathrm{HT}}$, and $\Phi = \frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}}$ captures tile-shape and padding inflation.

---

## 4. Index Compression and Conflict-Free Layout Synthesis

### 4.1 Column-HNF Compression for Non-Unimodular References

In Section 4.2 of `USC-CS-98-671` [16], an affine array reference $\vec{f}(\vec{p}) = H\vec{p} + \vec{c}$ with $H = [0, 0, 2;\enspace 1, 0, 1]$ was mapped to a packed block by inverting its non-zero columns $\tilde{H} = [0, 2;\enspace 1, 1]$ directly, yielding $D = \tilde{H}^{-1} = [-1/2, 1;\enspace 1/2, 0]$. Because $\det(\tilde{H}) = -2 \neq \pm 1$, $\tilde{H} \notin \mathrm{GL}_ 2(\mathbb{Z})$; inverting its non-unit lattice dilation introduced rational entries that break integer indexing on general affine bounds.

We replace direct matrix inversion with right-unimodular column Hermite Normal Form (HNF) compression [4]. Let $\tilde{H} \in \mathbb{Z}^{m \times r}$ collect $r = \mathrm{rank}(H)$ linearly independent columns of $H$ ordered from outermost to innermost loop. Every full-column-rank integer matrix admits an integer right-unimodular transformation $U \in \mathrm{GL}_ r(\mathbb{Z})$ ($\lvert \det U \rvert = 1$, $U^{-1} \in \mathbb{Z}^{r \times r}$) reducing $\tilde{H}$ to an integer lower-triangular column-HNF basis $\Lambda$:

$$
\tilde{H} U = \Lambda, \qquad U \in \mathrm{GL}_ r(\mathbb{Z}), \quad \Lambda \in \mathbb{Z}^{m \times r}. \qquad \text{(5)}
$$

On the 1998 example $\tilde{H} = [0, 2;\enspace 1, 1]$, this yields integer factors:

$$
U = \begin{bmatrix} -1 & 1 \cr 1 & 0 \end{bmatrix} \in \mathrm{SL}_ 2(\mathbb{Z}), \qquad \Lambda = \begin{bmatrix} 2 & 0 \cr 0 & 1 \end{bmatrix}, \qquad U^{-1} = \begin{bmatrix} 0 & 1 \cr 1 & 1 \end{bmatrix}, \qquad \tilde{H} U = \Lambda. \qquad \text{(6)}
$$

Factoring $\tilde{H}^{-1} = U \Lambda^{-1} = [-1/2, 1;\enspace 1/2, 0]$ shows why direct inversion failed in 1998: it inverted the non-unit lattice dilation $\Lambda = \mathrm{diag}(2,1)$. Keeping all loop coordinates in the unimodular basis $\vec{q} = U^{-1}\vec{p}_ {\mathrm{ind}} = [k,\enspace i+k]^T \in \mathbb{Z}^2$ absorbs the stride matrix $\Lambda$ inside the prologue copy rather than using rational $D$:

$$
H[ii, kk, i', k'] \leftarrow A\left[2(kk T_ k + k'),\enspace ii T_ i + i' + kk T_ k + k'\right], \qquad \text{compute: } f\left(H[ii, kk, i', k']\right), \qquad \text{(7)}
$$

for $0 \le ii \lt \lceil N/T_ i \rceil$, $0 \le kk \lt \lceil N/T_ k \rceil$, $0 \le i' \lt \min(T_ i, N - ii\cdot T_ i)$, and $0 \le k' \lt \min(T_ k, N - kk\cdot T_ k)$. This also corrects the swapped $T_ k/T_ i$ bounds and mixed tile/point indices in Figures 4 and 5(d) of [16].

### 4.2 Intra-Tile $\mathbb{F}_ 2$ Swizzle Synthesis

Within a contiguous tile of power-of-two extents, padding a leading dimension by $p$ words wastes a fraction $\omega = p/(T+p)$ of local memory and breaks $V$-word vector alignment unless $V \mid p$. Following Triton Linear Layouts [27] and CuTe swizzles [23], we represent intra-tile address permutations as involutions over $\mathbb{F}_ 2$.

Let $B = 2^\beta$ banks have word bank field $[0..\beta-1]$ (e.g., $\beta=5$ for 32-bank GPU `SMEM`), and let $v = \log_ 2 V_ {\max}$ preserve $V_ {\max}$-word vector alignment across low bits $[0..v-1]$. Write a word address $a$ as $(a_ {\mathrm{low}}, a_ {\mathrm{high}})$, where $a_ {\mathrm{low}}$ holds bits $[v..\beta-1]$ and $s(a)$ extracts source bits at positions $\ge \beta$. Any $(\beta - v) \times n_ s$ binary matrix $F$ over $\mathbb{F}_ 2$ defines the bijective swizzle:

$$
\mathcal{L}_ F(a) = a \oplus \left((F \cdot s(a)) \ll v\right). \qquad \text{(8)}
$$

Because $s(a)$ depends strictly on bits $\ge \beta$ and $\mathcal{L}_ F$ modifies only bits $[v..\beta-1]$, $\mathcal{L}_ F(\mathcal{L}_ F(a)) = a$ for every $F$, so $\mathcal{L}_ F$ is a zero-waste permutation ($\omega = 0$).

**Theorem 1 (Intra-Tile Conflict-Free Synthesis over $\mathbb{F}_ 2$).** Let an access pattern $X$ have lane-bit-to-address map $A_ X$ over $\mathbb{F}_ 2$ with column space $U_ X$, aligned subspace $U_ X^{(0)} = \lbrace u \in U_ X : u_ {[0..v-1]} = 0 \rbrace$ of dimension $r_ 0$, and decomposed differences $L_ X$ (chunk bits $[v..\beta-1]$) and $H_ X$ (source bits $\ge \beta$) on $U_ X^{(0)}$. Pattern $X$ is conflict-free ($\kappa_ X = 1$) under $\mathcal{L}_ F$ iff the linear chunk map $M_ F \equiv L_ X \oplus F H_ X$ on $U_ X^{(0)}$ satisfies:
1. (Injective regime, $r_ 0 \le \beta - v$): $M_ F u \neq 0$ for all nonzero $u \in U_ X^{(0)}$ ($\mathrm{rank}(M_ F) = r_ 0{}$);
2. (Surjective regime, $r_ 0 \gt \beta - v$): $\mathrm{rank}(M_ F) = \beta - v$.

Across multiple patterns $\lbrace X_ 1, \dots, X_ P \rbrace$, $F$ is synthesized by solving the joint avoidance clauses $F (H_ {X_ p} u) \neq L_ {X_ p} u$ while minimizing $\mathrm{nnz}(F)$ (index ALU cost). For non-power-of-two container counts $B$ (mixed-radix NPUs), $\mathcal{L}$ falls back to modular base-rotation $\mathcal{L}_ {\mathrm{mod}}(r, c) = (r \cdot \mathrm{ld} + c + \delta_ r) \bmod S_ {\mathrm{cap}}$ with $\gcd(\mathrm{ld}, B) = 1$.

*Proof.* Let $d = 2^{\dim U_ X}$ distinct word accesses partition into $2^{\dim U_ X - r_ 0}$ sub-chunk residue classes over bits $[0..v-1]$, and consider any fixed residue class corresponding to a coset of $U_ X^{(0)}$. Any two addresses $a, a'$ in the same coset differ by $u = a \oplus a' \in U_ X^{(0)}$; under $\mathcal{L}_ F$, their target bank chunks $[v..\beta-1]$ collide iff $\mathcal{L}_ F(u)_ {[v..\beta-1]} = (L_ X \oplus F H_ X)u = M_ F(u) = 0$. Because $M_ F : U_ X^{(0)} \to \mathbb{F}_ 2^{\beta - v}$ is linear, $\mathrm{im}(M_ F)$ has cardinality $2^{\mathrm{rank}(M_ F)}$, and every reachable bank chunk occurs with uniform multiplicity $\lvert \ker(M_ F) \rvert = 2^{r_ 0 - \mathrm{rank}(M_ F)}$. Summing over $2^{\dim U_ X - r_ 0}$ residue classes modulo $2^v$, the worst-case bank wavefront count is $W = 2^{r_ 0 - \mathrm{rank}(M_ F)}$, compared against the Definition 1 lower bound $W^{\ast} = \lceil 2^{r_ 0} / 2^{\beta - v} \rceil = 2^{\max(0,\enspace r_ 0 - (\beta - v))}$. Consequently, $\kappa_ X = W / W^{\ast} = 1$ iff $\mathrm{rank}(M_ F) = \min(r_ 0, \beta - v)$, matching regimes (1) and (2). Finding minimum $\mathrm{nnz}(F)$ over bounded tile source bits ($n_ s \le 5$) checks at most $2^{(\beta-v)n_ s}$ bitmasks (4,096 in §5.1, taking under 2 ms) or reduces to a finite linear-avoidance MaxSAT/ILP instance for larger $n_ s$.

### 4.3 Eliminating Dummy Arrays via Bank-Phase Rotation

The 1998 formulation required dummy arrays because it concatenated tiles of $l$ arrays into a single hyperarray stride $E_ {\mathrm{slice}} = (l+x)E$ and forced $(l+x)E = C$ so columns stayed aligned across outer iterations, conflating cross-array bank disjointness with power-of-two capacity divisibility.

Separating these two concerns eliminates dummy padding altogether. First, when backing-store size $N^2 \gg S_ {\mathrm{cap}}$, only the active $O(S_ {\mathrm{cap}})$ tiles or panels are packed in a bounded circular buffer (matching the workspace structure of BLIS and MLIR), avoiding $O(N^2)$ DRAM duplication. Second, each concurrently active logical role $r \in \lbrace 0, \dots, R-1 \rbrace$ (an operand $A/B/C$, a circular pipeline stage $s$, or the four active blocks of in-place LU) receives a bank-phase offset $\Delta_ r$:

$$
\mathrm{base}(r) = (r \cdot \delta_ 0) \bmod B, \qquad \gcd(\delta_ 0, B_ {\mathrm{chunks}}) = 1, \qquad \text{(9)}
$$

aligned to $V_ {\max}$ ($\delta_ 0 = V_ {\max} \cdot q$). Across $R$ concurrent streams each touching $w_ {\mathrm{slice}}$ banks per cycle with $R \cdot w_ {\mathrm{slice}} \le B$, setting $\delta_ 0 \ge w_ {\mathrm{slice}}$ yields pairwise disjoint bank windows with zero dummy blocks ($\omega = 0$).

This resolves both multi-reference cases that degraded in Section 5.2 of [16]: in LU, the four live sub-tiles of $A$ are assigned distinct role indices $r \in \lbrace 0,1,2,3 \rbrace$ instead of sharing `id=1`, avoiding 4-way self-aliasing without halving cache capacity; in SOR, pairing diamond/overlapped halo tiling [1] with stage rotation preserves unit stride within each time tile without skew-induced collisions.

---

## 5. Architectural Case Studies

![Figure 2: GPU Shared Memory / TMEM Stage Contention and N-Sweep](figures/fig2_gpu_stages.png)
**Figure 2.** **(a)** Normalized SMEM wavefront penalty across five layouts for a $128\times 128\times 32$ `fp32` tile, separating intra-tile serialization (Model S) from 3-stage concurrent port contention. **(b)** Normalized backing-store + SMEM cost across $N \in [256, 4096]$, showing Full Hyperblocking avoiding both SMEM bank conflicts and power-of-two L2 stride aliasing.

### 5.1 GPU Shared Memory and Multi-Stage Pipelines

Consider a $T_ m \times T_ n \times T_ k = 128 \times 128 \times 32$ `fp32` contraction on a 32-bank GPU shared memory ($B=32, w=4\text{ B}, V_ {\max}=4$ for 128-bit `float4` accesses) using $64 \times 32$ warp tiles ($P=8$ warps) and $S=3$ circular pipeline stages.

During the transposed prologue store (`A_stage`), row-major global $A[m,k]$ is loaded via `float4` and stored transposed into $A_ s[k,m]$ (`ld=128`). Lane $\lambda$ writes $(4 k_ 4 + q)\cdot 128 + m_ {\mathrm{loc}}$ where $k_ 4 = \lambda \bmod 8$ (`lane & 7`) and $m_ {\mathrm{loc}} = \lambda \gg 3 \in \lbrace 0..3 \rbrace$. Because $128 \equiv 0 \pmod{32}$, all 8 values of $k_ 4$ collide on banks $0..3$ ($\kappa = 8.0$). On the subsequent fragment load (`A_frag`), warp lanes $(l_ m, l_ n)$ read $8 l_ m + 4j + (0..3)$ broadcast across $l_ n$; under single-phase 32-lane arbitration (Model S), $l_ m$ and $l_ m+4$ collide ($\kappa = 2.0$), whereas quarter-warp Model Q yields $\kappa = 1.0$. Applying Theorem 1 across `A_stage` and `A_frag` with source bits $\lbrace 5, 9, 10, 11 \rbrace$ ($m_ 5$ and $k_ {2..4}$) and $v=2$ yields 672 conflict-free matrices, with minimum-ALU sparsity $\mathrm{nnz}(F) = 4$:

$$
f(m,k) = \left((k \gg 2) \bmod 8\right) \oplus \left((m \gg 5) \bmod 2\right), \qquad \text{(10)}
$$

which reduces intra-instruction serialization to $\kappa = 1.0$ with 0% capacity waste.

When stage $s$ is read by tensor/SIMT units concurrently with asynchronous fills into stage $(s+1)\bmod 3$ and epilogue writes into stage $(s+2)\bmod 3$, intra-tile swizzling alone leaves every stage's initial bank chunk at $0 \bmod 32$, incurring 3-way cross-stream port contention ($\kappa_ {\mathrm{cross}} = 3.0$). For software-indexed SIMT/`cp.async` pipelines (16 B alignment, $V_ {\max}=4$), Eq. (9) with $\delta_ 0 = 44\text{ words}$ (176 B; $44 \bmod 32 = 12$) shifts stages $0,1,2$ onto disjoint bank windows $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace \pmod{32}$, achieving $\kappa_ {\mathrm{cross}} = 1.0$ with zero dummy padding. For Hopper/Blackwell hardware `TMA` and `wgmma`/`tcgen05` descriptors that require 128 B (32-word) base alignment ($32 \equiv 0 \pmod{32}$), the same cross-stage disjointness is obtained by offsetting each stage's initial $k$-subtile phase $\Delta\varphi_ s = (3s)\bmod 8$ inside `Swizzle<3,4,3>` rather than shifting the 128 B base pointer modulo 32.

![Figure 3: HBM-PIM DRAM Row-Buffer Conflict Rate and Decode Bandwidth](figures/fig3_hbm_pim_llm.png)
**Figure 3.** **(a)** Exact 16-bank HBM-PIM DRAM row-buffer miss rate vs. LLM hidden dimension $D \in [1024, 8192]$ for `INT4` ($G=32$) GEMV, showing a dimension-invariant 1.56% floor under Coupled Hyperblocking. **(b)** Effective HBM-PIM decode bandwidth (% of peak) across `INT4` GEMV and Paged KV-Cache decode ($L=4096$, 524,288 16 B bursts).

### 5.2 HBM and HBM-PIM Row Buffers in LLM Decode

Each bank in `HBM3e` or Samsung `FIM-DRAM`/`HBM-PIM` [13, 18] holds a single open row buffer ($R_ {\mathrm{bytes}} = 1024\text{ B}$ or $2048\text{ B}$), operating as a $k=1$ direct-mapped cache. A row-buffer hit costs $t_ {\mathrm{CAS}} \approx 14\text{ ns}$, whereas a row conflict requires precharge, activate, and column read ($t_ {\mathrm{RP}}+t_ {\mathrm{RCD}}+t_ {\mathrm{CAS}} \approx 42\text{ ns}$, $\alpha_ {\mathrm{rc}} = 3.0\times$). Two dual-array kernels in low-batch LLM decode suffer from row-buffer conflicts.

**Group-Quantized GEMV (`INT4`/`MXFP4`, $G=32$).** Evaluating $y = Wx$ reads packed 4-bit weights $W$ ($0.5\text{ B/elt}$) alongside 16-bit group scales $S$ ($2\text{ B}$ per 32 weights). Unpacked row-major layouts suffer both power-of-two stride aliasing across hidden dimensions $D \in \lbrace 2048, 4096, 8192 \rbrace$ and $W \leftrightarrow S$ bank flips. Single-Array BDL removes intra-array stride aliasing, yet leaves $W$ and $S$ in separate allocations that still evict one another. Because inference weights are static, *Offline Coupled Row-Aligned Hyperblocking* packs each sub-tile's weights (896 B) and matching scales (128 B) into a single 1024 B DRAM row capsule:

$$
H_ {\mathrm{static}}\left[\text{tile-id},\enspace \lbrace W_ {\mathrm{subtile}}\text{ (896 B)},\enspace S_ {\mathrm{subtile}}\text{ (128 B)}\rbrace\right], \qquad \text{(11)}
$$

interleaved symmetrically across all $B_ {\mathrm{dram}} = 16$ banks (matching all-bank and even/odd-bank `FIM-DRAM`/`AttAcc` PIM issue). Runtime copy overhead is zero ($\eta_ {\mathrm{copy}} = 0$), cross-array row conflicts are avoided, and the miss rate reaches the compulsory floor of one row open per 64 internal 16 B PIM bursts ($1/64$, or 1.56%).

**Bank-Partitioned Paged KV-Cache.** In PagedAttention [12], $K$ and $V$ physical pages allocated independently across serving requests collide in shared DRAM banks during long-context decode ($L = 4096$). *Bank-Partitioned KV Hyperblocking* maps $K$ pages exclusively to banks $\lbrace 0..7 \rbrace$ and $V$ pages to banks $\lbrace 8..15 \rbrace$, packing head sub-tiles into 1 KB row-aligned chunks. To preserve full 16-bank utilization across attention phases, FlashDecoding overlaps tile $t+1$'s $QK^T$ reads across $K$-banks $\lbrace 0..7 \rbrace$ with tile $t$'s $PV$ accumulation across $V$-banks $\lbrace 8..15 \rbrace$.

### 5.3 NPU Scratchpads and Ragged MoE Routing

Cloud TPUs, AWS Trainium, and edge NPUs use software-managed multi-bank SRAMs (`SBUF`/`VMEM`) fed by DMA engines, implementing hyperblocking's prologue/compute/epilogue pipeline directly in hardware (and via MLIR `linalg.pack`). In Mixture-of-Experts (MoE) layers, dynamic token routing assigns a different token count $M_ e$ to each expert rank on every step. Unpacked DMA transfers incur stride conflicts at power-of-two and multiple-of-16 values of $M_ e$, while padding every expert to a full $128 \times 128$ systolic tile wastes up to $3\times$ DMA and MAC cycles when $M_ e$ is small.

Proposition 2 gives an $O(1)$ dispatch rule: execute a compact unpacked micro-tile when $M_ e \le M_ {\mathrm{crit}}$, and apply zero-dummy bank-rotated hyperblocking when $M_ e \gt M_ {\mathrm{crit}}$. Bounding conflict-induced variance across expert ranks limits tail skew at the `All-to-All` collective barrier.

---

## 6. Evaluation

![Figure 4: NPU Ragged MoE Crossover M_crit and EP64 Decode Latency](figures/fig4_npu_moe_ragged.png)
**Figure 4.** **(a)** Normalized NPU per-expert cost $\mathcal{J}^{\ast}(M_ e)$ vs. dynamic token count $M_ e$, showing analytical threshold $M_ {\mathrm{crit}} = 40$ selecting the lower envelope. **(b)** Fine-grained 256-expert EP64 decode execution time ($\bar{M}_ e = 24$, 4 local experts/rank): $\mathcal{J}^{\ast}$-Guided Hyperblocking avoids full-padding overhead and outperforms Unpacked Tiled, Always-Pad-128, and Always-Hyperblock across mean rank time, mean barrier, and p99 straggler tail.

We evaluate the layouts above using a deterministic Python address-trace simulator ([`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py), seed `42`, outputs in [`sim/results_summary.json`](sim/results_summary.json)) paired with cycle-accurate JEDEC HBM simulation in `DRAMsim3` [15] ([`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), outputs in [`sim/dramsim3_results.json`](sim/dramsim3_results.json)), parameterized timing models, and real-silicon CUDA benchmarks on an NVIDIA Tesla T4 (`sm_75`, 40 SMs, 4 MB L2, 256-bit GDDR6, 215.7 GB/s measured streaming peak; [`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu)). The measurements fall into four categories: (i) exact hardware-invariant collision counts (32-lane SMEM bank sets, $\mathbb{F}_ 2$ solver verification, 32-partition L2 bucket traces, and 16-bank DRAM row-tag traces), (ii) cycle-accurate HBM timing and energy simulation (modeling `tFAW`, `tRRD_S/L`, `tCCD_S/L`, `tRC`, and periodic `tREFI` refresh), (iii) parameterized cycle-weight models for multi-stage GPU overlap and MoE barrier latency, and (iv) hardware silicon execution across all three architectural regimes.

### 6.1 GPU SMEM/TMEM Multi-Stage Contention

Table 2 and Figure 2(a) report wavefront counts and concurrent stage contention for the $128 \times 128 \times 32$ `fp32` tile. Under Model S, unpadded `ld=128` requires `2,688` wavefronts per $K$-tile ($\kappa_ {\mathrm{stage}}=8.0, \kappa_ {\mathrm{frag}}=2.0$). Odd padding (`ld=129`) removes the stage conflict ($\kappa_ {\mathrm{stage}}=1.0$) but breaks 128-bit alignment and forces scalar accesses (`4,864` wavefronts, $7.60\times$ concurrent slowdown). Aligned padding (`ld=132`) leaves a 4-way stage conflict (`2,176` wavefronts, 3.03% waste). Intra-tile $\mathbb{F}_ 2$ swizzling reaches the intra-instruction lower bound (`1,280` wavefronts under Model S; `4,352` under Model Q, reductions of $2.10\times$ and $1.21\times$ over unpadded), yet still suffers $3.0\times$ cross-stage port collisions across 3 active stages. Combining intra-tile swizzling with stage bank-phase rotation attains $\kappa_ {\mathrm{intra}} = 1.00$ and $\kappa_ {\mathrm{cross}} = 1.00$ at 0.00% capacity overhead. Figure 2(b) overlays the 32-partition 256 B L2 trace across $N \in [256, 4096]$, confirming that Full Hyperblocking removes both SMEM bank conflicts and the $\kappa_ {\mathrm{L2}} \in [8, 32]$ power-of-two L2 aliasing spikes.

**Table 2: GPU 32-Bank SMEM Contention ($128 \times 128 \times 32$ `fp32`, 3 Stages).**

| Layout Scheme | WF (Model S) | WF (Model Q) | $\kappa_ {\mathrm{cross}}$ | $\kappa_ {\mathrm{eff}}$ | Waste |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unpadded (`ld=128`) | 2,688 | 5,248 | 3.00 | 4.20 | 0.00% |
| Odd-Pad (`ld=129`, scalar) | 4,864 | 6,400 | 3.00 | 7.60 | 0.78% |
| Aligned Pad (`ld=132`) | 2,176 | 4,736 | 2.00 | 2.55 | 3.03% |
| $\mathbb{F}_ 2$ Intra-Swizzle Only | 1,280 | 4,352 | 3.00 | 2.00 | 0.00% |
| **Full Hyperblocking (+Rot)** | **1,280** | **4,352** | **1.00** | **1.00** | **0.00%** |

### 6.2 HBM-PIM Quantized LLM Decode

Figure 3(a) shows 16-bank DRAM row-buffer miss rates across 113 LLM hidden dimensions $D \in [1024, 8192]$, the modern counterpart to Figure 6(a) in [16]. Separate row-major $W+S$ and unpacked tiled GEMV incur 41.78% and 41.83% mean miss rates (up to 60.91%), limiting analytical HBM-PIM bandwidth to 56.27%–56.35% of peak (Table 3). Single-array BDL lowers intra-array stride aliasing to a 7.65% miss rate (86.80% BW), but still varies between 6.4% and 12.7% because of uncoordinated $W \leftrightarrow S$ bank evictions. Offline Coupled Hyperblocking reduces the miss rate to a flat 1.56% across all tested $D$ (96.97% peak bandwidth, $1.72\times$ over baseline). On paged KV-cache decode ($L=4096$, 8 KV heads, $d_ {\mathrm{head}}=128$, issuing an identical 524,288 16 B bursts across all three schemes), Pipelined Bank-Partitioned KV Hyperblocking lowers row misses from 100.00% (contiguous strided) and 28.38% (uncoordinated PagedAttention) to 1.56%, increasing effective bandwidth from 33.33% and 63.79% to 96.97% (Figure 3(b)).

**Table 3: HBM-PIM 16-Bank Trace Results (1 KB Row Buffer, $\alpha_ {\mathrm{rc}} = 3.0$).**

| Workload | Layout Scheme | Row Miss Rate (%) | Effective BW (%) |
| :--- | :--- | ---: | ---: |
| INT4 GEMV ($D=1024..8192$) | Separate $W + S$ (Mean) | 41.78 (max 60.91) | 56.27 |
| INT4 GEMV ($D=1024..8192$) | Tiled Unpacked | 41.83 | 56.35 |
| INT4 GEMV ($D=1024..8192$) | Single-Array BDL | 7.65 | 86.80 |
| INT4 GEMV ($D=1024..8192$) | **Coupled Hyperblocking** | **1.56** | **96.97** |
| Paged KV ($524{,}288\times 16\text{ B}$) | Contiguous Strided KV | 100.00 | 33.33 |
| Paged KV ($524{,}288\times 16\text{ B}$) | Naive PagedAttention | 28.38 | 63.79 |
| Paged KV ($524{,}288\times 16\text{ B}$) | **Bank-Partitioned KV HT** | **1.56** | **96.97** |

To check these analytical estimates against JEDEC HBM command, activation-window, and refresh timing, we replayed equal-payload, duplicate-free 16 B burst traces through `DRAMsim3` [15] (1 GHz, 16 banks in 4 bank groups, 1 KB row buffer, $t_ {\mathrm{RP}}=t_ {\mathrm{RCDRD}}=CL=14$, $t_ {\mathrm{RAS}}=34$, `tRRD_S/L` = 4/6, `tCCD_S/L` = 1/2, $t_ {\mathrm{FAW}}=30$, $t_ {\mathrm{REFI}}=3900$, $t_ {\mathrm{RFC}}=260$; 16.0 GB/s raw channel peak, or $\approx 93.3$% ceiling after refresh). Table 4 reports results under both a strict per-bank `FIFO` sequencer (modeling in-order `HBM-PIM` issue) and a 32-entry `FR-FCFS` out-of-order memory controller. Even with 32-entry request reordering, `FR-FCFS` degrades on power-of-two strides at $D=4096$ (50.8% peak) and $D=8192$ (36.6% peak, 17.2% miss) in `INT4` GEMV. Notably, under `FR-FCFS`, Naive PagedAttention achieves lower bandwidth than Contiguous Strided KV (49.3% vs. 63.3%) despite fewer row misses, because random page placement creates bank-group hot spots that stall on `tRRD_L` and `tFAW`. Hyperblocking sustains 91.0%–91.1% of raw channel peak (97.5% of the refresh-adjusted ceiling) across all $D$ with 1.7%–2.0% misses (the 1.56% compulsory floor plus periodic `REF` re-activations), yielding $10.29\times$ ($15.16\times$ at $D=8192$) and $39.91\times$ `FIFO` speedups alongside $3.5\times$ to $9.9\times$ lower DRAM energy per byte.

**Table 4: Cycle-Accurate `DRAMsim3` HBM Replay (16 Banks, 1 KB Row; F = FIFO, O = FR-FCFS).**

| Workload | Layout Scheme | FIFO Miss (%) | FIFO BW (%) | FR-FCFS BW (%) | Speedup (F / O) | Energy (F / O pJ/B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=2048..8192$) | Separate $W + S$ | 43.8 | 9.00 | 52.40 | $1.00\times$ / $1.00\times$ | 113.5 / 39.9 |
| INT4 GEMV ($D=2048..8192$) | Tiled Unpacked | 6.4 | 28.84 | 60.15 | $3.50\times$ / $1.14\times$ | 47.2 / 37.4 |
| INT4 GEMV ($D=2048..8192$) | Single-Array BDL | 1.9 | 39.64 | 75.67 | $5.18\times$ / $1.55\times$ | 38.8 / 32.7 |
| INT4 GEMV ($D=2048..8192$) | **Coupled Hyperblocking** | **1.7** | **78.73** | **90.99** | **$10.29\times$ / $1.86\times$** | **32.4 / 31.7** |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | Contiguous Strided KV | 100.0 | 2.05 | 63.34 | $1.00\times$ / $1.00\times$ | 318.4 / 39.6 |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | Naive PagedAttention | 28.5 | 6.41 | 49.26 | $3.13\times$ / $0.78\times$ | 115.3 / 37.0 |
| Paged KV ($L=4096$, $524{,}288\times 16\text{ B}$) | **Bank-Partitioned KV HT** | **2.0** | **81.88** | **91.06** | **$39.91\times$ / $1.44\times$** | **32.3 / 31.7** |

### 6.3 NPU Scratchpads and Ragged MoE Routing

Figure 4(a) sweeps per-expert token count $M_ e \in [8, 1024]$ on a 64-bank NPU SRAM with a $128 \times 128$ systolic array ($c_ {\mathrm{pack}} = 14.0$). Proposition 2 predicts $M_ {\mathrm{crit}} = 40$ (empirical sweep crossover `32`), tracking the lower cost envelope: avoiding $3.15\times$ padding overhead below $M_ {\mathrm{crit}}$ and eliminating $1.92\times$ power-of-two bank spikes above $M_ {\mathrm{crit}}$.

Table 5 evaluates 200 log-normal routing steps across two 64-rank EP64 regimes. In **Large-Batch Prefill** ($\bar{M}_ e = 200$, 1 expert/rank, where most ranks exceed $M_ {\mathrm{crit}}$), $\mathcal{J}^{\ast}$-Guided Hyperblocking matches Always-Hyperblock, lowering p99 straggler latency from 23.593 ms (Unpacked Tiled) to 12.456 ms ($1.89\times$ speedup). In **Fine-Grained 256-Expert Decode** ($\bar{M}_ e = 24$, 4 experts/rank, Figure 4(b)), ranks regularly straddle $M_ {\mathrm{crit}} = 40$: `Always Full-Pad-128` increases mean rank compute to 3.549 ms and barrier latency to 5.228 ms, whereas `Always Hyperblock` pays unnecessary repack cost (2.019 ms mean rank) on small experts. Selective $\mathcal{J}^{\ast}$-Guided Hyperblocking outperforms the three baselines across all three metrics, lowering mean rank time to 1.701 ms ($2.09\times$ faster than Always-Pad-128), mean barrier to 3.859 ms ($1.35\times$ faster), and p99 straggler latency to 6.968 ms.

**Table 5: 64-Rank EP64 MoE Step Latency (200 Routing Steps).**

| Regime | Strategy | Mean Rank (ms) | Mean Barrier (ms) | p99 Straggler (ms) |
| :--- | :--- | ---: | ---: | ---: |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | Unpacked Tiled | 2.180 | 5.136 | 9.423 |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | Always Full-Pad-128 | 3.549 | 5.228 | 8.179 |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | Always Hyperblock | 2.019 | 4.008 | 7.112 |
| 256-Exp. Decode ($\bar{M}_ e = 24$, 4/rk) | **$\mathcal{J}^{\ast}$-Guided HT** | **1.701** | **3.859** | **6.968** |
| Large-Batch Prefill ($\bar{M}_ e = 200$, 1/rk) | Unpacked Tiled | 3.982 | 13.777 | 23.593 |
| Large-Batch Prefill ($\bar{M}_ e = 200$, 1/rk) | Always Full-Pad-128 | 3.152 | 9.372 | 12.657 |
| Large-Batch Prefill ($\bar{M}_ e = 200$, 1/rk) | Always Hyperblock | 2.945 | 9.000 | 12.456 |
| Large-Batch Prefill ($\bar{M}_ e = 200$, 1/rk) | **$\mathcal{J}^{\ast}$-Guided HT** | **2.945** | **9.000** | **12.456** |

### 6.4 GPU Silicon Validation on Tesla T4

To test these models on physical hardware, we run four standalone CUDA experiments ([`sim/cuda_silicon_bench.cu`](sim/cuda_silicon_bench.cu), output recorded in [`sim/silicon_results_t4.json`](sim/silicon_results_t4.json)) on an NVIDIA Tesla T4 (`sm_75`) after a 250 ms P0 boost-clock warm-up, checking bit-exact or $\lt 10^{-3}$ FP32 numerical parity across all kernels. Using inline PTX `.shared` loads and stores inside a single warp over 64 unrolled repetitions of 16 transposed `A_stage` stores and 32 `A_frag` 4-float loads (Table 6), `A_stage` latency drops from 16.10 cyc/op (`ld=128`, 8-way conflict $\times$ 2 cycles/wavefront) to 8.19 cyc/op (`ld=132`, 4-way conflict) and 4.47 cyc/op under $\mathbb{F}_ 2$ swizzling ($3.60\times$ stage speedup, 0% capacity waste). On `A_frag`, 128-bit `ld.shared.v4.f32` takes 4.46 cyc/op unpadded and 4.34 cyc/op with hoisted `pre_swizzle_m` XOR offsets, confirming directly on silicon that Turing executes `LDS.128` in four quarter-warp phases (Model Q, where unpadded `A_frag` already has $\kappa = 1.0$, matching §5.1) and cutting combined `SMEM` cycles by $2.33\times$ ($20.56 \to 8.82\text{ cyc}$). Breaking 16 B alignment via `Odd-Pad` (`ld=129`) removes stage conflicts (4.46 cyc) but forces scalar transfers in the 8-warp CTA, dropping $N=2048$ `FP32` GEMM throughput from 4.66 to 3.50 TFLOPS (-24.9%). Because `sm_75` lacks hardware `cp.async` and `TMA`/`wgmma` engines, warps arbitrate through a single SIMT LSU queue; 3-stage swizzling reduces concurrent pipeline time by $1.11\times$ ($0.260 \to 0.235\text{ ms}$) while stage rotation ($\delta_ 0 = 44$) is neutral (0.240 ms). Across $N \in [512, 4096]$, register-heavy $8 \times 8$-per-thread SIMT GEMM trades extra XOR base-address registers against L2 locality when $N \le 2112$ (3.44–3.88 TFLOPS for $\mathbb{F}_ 2$-only), whereas pairing $\mathbb{F}_ 2$ swizzling with packed panels reaches 4.65 TFLOPS (GEMM-only) at $N=3072$ and beats unpadded GEMM end-to-end once $A,B$ (36–64 MB each) exceed the 4 MB L2: 4.40 vs. 4.37 TFLOPS at $N=3072$ (0.71 ms pack), 4.22 vs. 3.98 TFLOPS (+5.9%) at $N=4032$ (1.26 ms pack), and 4.30 vs. 4.12 TFLOPS (+4.3%) at $N=4096$ (1.28 ms pack).

On cold-L2 `INT4` ($G=32$) GEMV ($M=16{,}384$, explicit L2 flush before every timed kernel), co-locating 8 rows $\times$ 7 groups of packed weights (896 B) and `FP16` scales (112 B) into 1024 B capsules speeds up execution across all tested $D \in \lbrace 1024, 2048, 3072, 4096, 8192 \rbrace$ by $1.066\times$ to $1.117\times$ ($66.5 \to 74.3\text{ GB/s}$ at $D=4096$; $68.4 \to 76.2\text{ GB/s}$ at $D=8192$, max error 0.0) at zero runtime copy cost, even when cushioned by a 4 MB L2, out-of-order GDDR6 scheduling, and SIMT `FP16` dequantization. On ragged MoE token dispatch ($K=2048, N=1024, M_ e \in [8, 512]$) with SM-occupancy-aware $64 \times 64$ packed tiles, `Unpacked` $16 \times 64$ micro-tiles and `Hyperblock` tie at $M_ e=64$ (0.148 vs. 0.150 ms) and cross cleanly at $M_ {\mathrm{crit}} = 96$ (0.200 vs. 0.174 ms, $1.15\times$). Below $M_ {\mathrm{crit}}$, `Unpacked` avoids `Full-Pad-128` latency bloat by $4.58\times$ to $5.20\times$ (0.085 vs. 0.441 ms at $M_ e=8$; 0.096 vs. 0.441 ms at $\bar{M}_ e=24$) and avoids premature packing (0.143 ms); above $M_ {\mathrm{crit}}$, hyperblocking outperforms `Unpacked` across every size up to $M_ e=512$, reaching $1.50\times$ at $M_ e=128$ (0.178 vs. 0.268 ms, and $2.52\times$ over `Full-Pad-128`), $1.20\times$ at $M_ e=192$, $1.36\times$ at $M_ e=256$ (0.356 vs. 0.483 ms), and $1.37\times$ at $M_ e=512$.

**Table 6: NVIDIA Tesla T4 (`sm_75`) Silicon Validation Summary.**

| Experiment | Baseline | Hyperblocked | Gain |
| :--- | :--- | :--- | ---: |
| SMEM `A_stage` (`clock64`) | 16.10 / 8.19 cyc | **4.48 cyc** | **$3.60\times$ / $1.83\times$** |
| SMEM Stage+Frag Total | 20.56 cyc (`ld=128`) | **8.82 cyc (0% waste)** | **$2.33\times$** |
| FP32 GEMM ($N=4032$) | 3.98 TFLOPS | **4.22 (4.40 kernel)** | **+5.9% (+10.4%)** |
| FP32 GEMM ($N=4096$) | 4.12 TFLOPS | **4.30 (4.48 kernel)** | **+4.3% (+8.6%)** |
| INT4 GEMV ($D=4096$) | 66.5 GB/s (0.568 ms) | **74.3 GB/s** | **$1.12\times$** |
| INT4 GEMV ($D=8192$) | 68.4 GB/s (1.103 ms) | **76.2 GB/s** | **$1.11\times$** |
| MoE ($M_ e=24 \lt M_ {\mathrm{crit}}$) | 0.441 ms (Pad-128) | **0.096 ms ($\mathcal{J}^{\ast}$)** | **$4.58\times$** |
| MoE ($M_ e=128 \ge M_ {\mathrm{crit}}$) | 0.268 ms (Unpacked) | **0.178 ms ($\mathcal{J}^{\ast}$)** | **$1.50\times$** |
| MoE ($M_ e=256 \ge M_ {\mathrm{crit}}$) | 0.483 ms (Unpacked) | **0.356 ms ($\mathcal{J}^{\ast}$)** | **$1.36\times$** |

### 6.5 Scope, Limitations, and Hardware Calibration

While the Tesla T4 (`sm_75`) experiments confirm quarter-warp Model Q bank behavior, L2-exceeding panel packing, cold-cache `INT4` capsules, and the dynamic $M_ {\mathrm{crit}}$ crossover on GDDR6 silicon, three extensions remain for newer hardware targets. First, profiling concurrent `TMA` + `wgmma`/`tcgen05` + `TMEM` cross-stage port arbitration and calibrating $(\Phi, \alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}}, c_ {\mathrm{pack}})$ on Hopper/Blackwell (`sm_90`/`sm_100`) requires paired single-warp microbenchmarks (toggling the bit-5 $m \gg 5$ swizzle term) with Nsight Compute counters `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld` and `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld`. Second, for multi-channel HBM-PIM stacks, extending the single-channel trace harness [15] of §5.2–§6 across 8–16 channels in `Ramulator2` or HBM-PIM silicon captures inter-channel routing and all-bank broadcast overhead. Third, inside MLIR-based compilers, $\mathcal{J}^{\ast}$-selected tiles can lower automatically through `linalg.pack`/`linalg.unpack` (NPU/CPU) or `memref` affine+XOR `nvgpu` descriptors (GPU).

---

## 7. Conclusion

The zero-associativity conflict behavior that Moon and Saavedra [16] analyzed on direct-mapped CPU caches reappears directly in modern GPU shared memory, HBM-PIM row buffers, and DMA-managed NPU scratchpads. Repairing the 1998 formulation with column-HNF lattice compression, $\mathbb{F}_ 2$ intra-tile swizzles with coprime stage rotation, and the $\mathcal{J}^{\ast}$ / $M_ {\mathrm{crit}}$ cost model removes dummy-array memory waste while preserving conflict freedom and stride invariance. Cycle-accurate `DRAMsim3` replay confirms that coupled weight/scale capsules and bank-partitioned KV pages sustain 91.0%–91.1% of raw HBM channel peak across dimensions $D$ and scheduler policies, eliminating the bank-group stalls seen in uncoordinated paged allocation, while CUDA experiments on Tesla T4 silicon confirm the predicted `SMEM` conflict reductions, L2-exceeding packed GEMM crossover, cold-cache `INT4` capsule gains, and dynamic MoE dispatch envelope. Profiling Hopper/Blackwell `TMEM` and multi-channel HBM-PIM silicon remains the primary next step.

---

## Acknowledgments

This paper revisits and extends `USC-CS-98-671`, co-authored with Rafael H. Saavedra at the University of Southern California in 1998. Research development, algebraic and trace modeling, `DRAMsim3` and CUDA benchmark implementation, literature curation, and manuscript writing for this 2026 revisit were heavily assisted by Antigravity, an agentic AI assistant developed by Google DeepMind. The author reviewed and verified all derivations, code, experimental results, and text, and takes full responsibility for the contents of this paper.

---

## References

1. Vinay Bandishti, Irshad Pananilath, and Uday Bondhugula. Tiling stencil computations to maximize parallelism. In *SC*, pp. 40:1–40:11, 2012. DOI: [10.1109/SC.2012.107](https://doi.org/10.1109/SC.2012.107).
2. Jeff Bilmes, Krste Asanović, Chee-Whye Chin, and Jim Demmel. Optimizing matrix multiply using PHiPAC: A portable, high-performance, ANSI C coding methodology. In *ICS*, pp. 340–347, 1997. DOI: [10.1145/263580.263662](https://doi.org/10.1145/263580.263662).
3. Uday Bondhugula. High performance code generation in MLIR: An early case study with GEMM. *arXiv preprint arXiv:2003.00532*, 2020. DOI: [10.48550/arXiv.2003.00532](https://doi.org/10.48550/arXiv.2003.00532).
4. Uday Bondhugula, Albert Hartono, J. Ramanujam, and P. Sadayappan. A practical automatic polyhedral parallelizer and locality optimizer. In *PLDI*, pp. 101–113, 2008. DOI: [10.1145/1375581.1375595](https://doi.org/10.1145/1375581.1375595).
5. Siddhartha Chatterjee, Vibhor V. Jain, Alvin R. Lebeck, Shyam Mundhra, and Mithuna Thottethodi. Nonlinear array layouts for hierarchical memory systems. In *ICS*, pp. 444–453, 1999. DOI: [10.1145/305138.305231](https://doi.org/10.1145/305138.305231).
6. Tianqi Chen, Thierry Moreau, Ziheng Jiang, et al. TVM: An automated end-to-end optimizing compiler for deep learning. In *OSDI*, pp. 578–594, 2018. [https://www.usenix.org/conference/osdi18/presentation/chen](https://www.usenix.org/conference/osdi18/presentation/chen); preprint DOI: [10.48550/arXiv.1802.04799](https://doi.org/10.48550/arXiv.1802.04799).
7. Stephanie Coleman and Kathryn S. McKinley. Tile size selection using cache organization and data layout. In *PLDI*, pp. 279–290, 1995. DOI: [10.1145/207110.207162](https://doi.org/10.1145/207110.207162).
8. Karim Esseghir. *Improving Data Locality for Caches*. Master's thesis, Rice University, 1993. Handle: [https://hdl.handle.net/1911/17049](https://hdl.handle.net/1911/17049).
9. Roman Gareev, Tobias Grosser, and Michael Kruse. High-performance generalized tensor operations: A polyhedral approach. *ACM TACO*, 15(3):34:1–34:27, 2018. DOI: [10.1145/3235029](https://doi.org/10.1145/3235029).
10. Kazushige Goto and Robert A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM TOMS*, 34(3):12:1–12:25, 2008. DOI: [10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053).
11. Sriram Krishnamoorthy, Muthu Baskaran, Uday Bondhugula, J. Ramanujam, Atanas Rountev, and P. Sadayappan. Effective automatic parallelization of stencil computations. In *PLDI*, pp. 235–244, 2007. DOI: [10.1145/1250734.1250761](https://doi.org/10.1145/1250734.1250761).
12. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. Efficient memory management for large language model serving with PagedAttention. In *SOSP*, pp. 611–626, 2023. DOI: [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165).
13. Young-Cheon Kwon, Suk Han Lee, Jaehoon Lee, et al. A 20nm 6GB Function-In-Memory DRAM, based on HBM2 with a 1.2TFLOPS programmable computing unit using bank-level parallelism, for machine learning applications. In *ISSCC*, pp. 350–352, 2021. DOI: [10.1109/ISSCC42613.2021.9365862](https://doi.org/10.1109/ISSCC42613.2021.9365862).
14. Monica S. Lam, Edward E. Rothberg, and Michael E. Wolf. The cache performance and optimizations of blocked algorithms. In *ASPLOS*, pp. 63–74, 1991. DOI: [10.1145/106972.106981](https://doi.org/10.1145/106972.106981).
15. Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. DRAMsim3: A cycle-accurate, thermal-capable DRAM simulator. *IEEE Computer Architecture Letters*, 19(2):106–109, 2020. DOI: [10.1109/LCA.2020.2973991](https://doi.org/10.1109/LCA.2020.2973991).
16. Sungdo Moon and Rafael H. Saavedra. Hyperblocking: A data reorganization method to eliminate cache conflicts in tiled loop nests. Technical Report *USC–CS–98–671*, University of Southern California, 1998.
17. Todd C. Mowry, Monica S. Lam, and Anoop Gupta. Design and evaluation of a compiler algorithm for prefetching. In *ASPLOS*, pp. 62–73, 1992. DOI: [10.1145/143365.143488](https://doi.org/10.1145/143365.143488).
18. Jaehyun Park, Jaewan Choi, Kwanhee Kyung, Michael Jaemin Kim, Yongsuk Kwon, Nam Sung Kim, and Jung Ho Ahn. AttAcc! Unleashing the power of PIM for batched transformer-based generative model inference. In *ASPLOS*, pp. 103–119, 2024. DOI: [10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422).
19. Neungsoo Park, Bo Hong, and Viktor K. Prasanna. Tiling, block data layout, and memory hierarchy performance. *IEEE TPDS*, 14(7):640–654, 2003. DOI: [10.1109/TPDS.2003.1214317](https://doi.org/10.1109/TPDS.2003.1214317).
20. Gabriel Rivera and Chau-Wen Tseng. Data transformations for eliminating conflict misses. In *PLDI*, pp. 38–49, 1998. DOI: [10.1145/277650.277661](https://doi.org/10.1145/277650.277661).
21. Rafael H. Saavedra, Weihua Mao, Daeyeon Park, Jacqueline Chame, and Sungdo Moon. The combined effectiveness of unimodular transformations, tiling, and software prefetching. In *IPPS*, pp. 39–45, 1996. DOI: [10.1109/IPPS.1996.508037](https://doi.org/10.1109/IPPS.1996.508037).
22. Olivier Temam, Elana D. Granston, and William Jalby. To copy or not to copy: A compile-time technique for assessing when data copying should be used to eliminate cache conflicts. In *Supercomputing*, pp. 410–419, 1993. DOI: [10.1145/169627.169762](https://doi.org/10.1145/169627.169762).
23. Vijay Thakkar, Pradeep Ramani, Cris Cecka, et al. CUTLASS 3.x and CuTe: Hierarchical layouts for high-performance tensor linear algebra. [https://github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass), 2023.
24. R. Clint Whaley and Jack J. Dongarra. Automatically tuned linear algebra software. In *SC*, pp. 1–27, 1998. DOI: [10.1109/SC.1998.10004](https://doi.org/10.1109/SC.1998.10004).
25. Michael E. Wolf and Monica S. Lam. A data locality optimizing algorithm. In *PLDI*, pp. 30–44, 1991. DOI: [10.1145/113445.113449](https://doi.org/10.1145/113445.113449).
26. Field G. Van Zee and Robert A. van de Geijn. BLIS: A framework for rapidly instantiating BLAS functionality. *ACM TOMS*, 41(3):14:1–14:33, 2015. DOI: [10.1145/2764454](https://doi.org/10.1145/2764454).
27. Keren Zhou, Mario Lezcano-Casado, Adam P. Goucher, Akhmed Rakhmati, Jeff Niu, Justin Lebar, Pawel Szczerbuk, Peter Bell, Phil Tillet, Thomas Raoux, and Zahi Moudallal. Linear layouts: Robust code generation of efficient tensor computation using $\mathbb{F}_ 2$. In *ASPLOS*, Vol. 1, pp. 132–146, 2025. DOI: [10.1145/3760250.3762221](https://doi.org/10.1145/3760250.3762221).
