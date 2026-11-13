# Hyperblocking Revisited: A Unified Theory of Conflict-Free Tiled Layouts and Deterministic Staging Across Zero-Associativity Memory Hierarchies

**Sungdo Moon** (`sungdo.moon@gmail.com`)  
*Independent Researcher • Author of `USC-CS-98-671`*  
*Based on and extending USC Technical Report USC–CS–98–671 (1998) with Rafael H. Saavedra*  
November 2026

---

## Abstract

In 1998, Moon and Saavedra introduced *hyperblocking* (*hypertiling*) in `USC-CS-98-671` as a compiler data reorganization method to eliminate self- and cross-interference misses in tiled loop nests while keeping copy overhead linear in the array dimension rather than the loop-nest depth. Although subsequent CPU microarchitectures mitigated L1 conflict misses through higher set associativity and hierarchical panel packing (e.g., GotoBLAS/BLIS), modern AI and high-performance computing hardware has swung back to *zero-associativity partitioned memories* (ZAPMs): 32-bank GPU shared memory and Hopper/Blackwell Tensor Memory (`TMEM`) fed by asynchronous `TMA` engines, 1-way direct-mapped DRAM row buffers in High-Bandwidth Memory and Processing-in-Memory (`HBM-PIM`), and software-managed multi-bank NPU scratchpads. In every one of these substrates, uncoordinated strides or concurrent multi-stream accesses recreate the exact conflict pathologies analyzed in 1998.

This paper presents a complete modernization and unification of hyperblocking. First, we critically re-examine the 1998 technical report, resolving its non-unimodular lattice inversion defect via right-unimodular Hermite Normal Form (HNF), correcting index-generation bugs, and eliminating its 25–50% "dummy array" memory waste via coprime bank-phase rotation and bounded streaming workspaces. Second, we generalize the 1998 $CCM^{\ast}(\varepsilon, \rho)$ diagnostic into a unified normalized cost functional $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ that balances tile eccentricity, effective working-set pressure, bank/row serialization $\kappa$, and amortized staging cost $\eta_ {\mathrm{copy}}$, yielding a closed-form profitability threshold $M_ {\mathrm{crit}}$ for dynamic shapes. Third, we unify intra-tile $\mathbb{F}_ 2$ linear swizzle synthesis with cross-stream stage rotation and evaluate the framework via exact address-trace simulation, cycle-accurate JEDEC HBM replay in `DRAMsim3`, and analytical ZAPM modeling across three modern pillars:

1. **Concurrent GPU `SMEM`/`TMEM` pipelines**, reducing wavefront serialization from $4.20\times$ (unpadded) and $2.00\times$ (intra-swizzle only) to $1.00\times$ with 0% waste;
2. **Offline-hyperblocked `INT4` GEMV and pipelined bank-partitioned paged KV-cache on `HBM-PIM`**, collapsing analytical DRAM row-buffer miss rates to 1.56% (97.0% peak bandwidth) and sustaining 91.0%–91.1% of raw HBM channel bandwidth in cycle-accurate `DRAMsim3` replay ($10.29\times$ to $39.91\times$ in-order PIM speedup, $1.44\times$ to $2.49\times$ FR-FCFS speedup, and $3.5\times$ to $9.9\times$ DRAM energy reduction); and
3. **$\mathcal{J}^{\ast}$-guided selective hyperblocking on NPU scratchpads for ragged Mixture-of-Experts (MoE) routing**, cutting p99 straggler latency across 64 ranks by $1.89\times$ ($23.59\text{ ms} \to 12.46\text{ ms}$) in large-batch prefill while achieving $2.09\times$ lower mean rank compute ($3.55\text{ ms} \to 1.70\text{ ms}$) and $1.35\times$ lower barrier latency than full systolic padding in fine-grained 256-expert decode.

---

## 1. Introduction and Retrospective

In 1998, Moon and Saavedra [16] observed a fundamental mismatch between loop-level tiling and cache hardware. While loop tiling [14, 25] dramatically reduced capacity misses by shrinking the active working set, non-unit array strides across row-major matrices caused active tiles to collide in low-associativity or direct-mapped caches. Tile-size selection heuristics [7, 8, 14] could optimize either tile aspect ratio or working-set capacity, never both reliably across problem sizes; meanwhile, naive copy optimization [22] repeated copies inside outer loops, incurring $O(N^3/T)$ overhead and coherence hazards on write-shared arrays.

Hyperblocking proposed a two-part resolution: (i) an analytic diagnostic model ($CCM^{\ast}$) explaining why heuristics fail, and (ii) a structural transformation that packs accessed tiles once in a prologue into a $(2m+1)$-dimensional *hyperblocked array* $H$, interleaving tiles of concurrently used arrays so their cache footprints partition a direct-mapped cache without self- or cross-interference. Once conflicts disappeared, software prefetching [17, 21] could hide capacity latency with long prefetch distances, dropping simulated L1 miss rates in matrix multiplication from 4.39%–17.18% to 1.93% without prefetching and 0.006% with prefetching, while rendering execution time nearly invariant to input size $N$ ($\pm 0.52\text{ ns/iter}$ on DEC Alpha 4000/710 vs. $\pm 72.35\text{ ns/iter}$ for LRW) [16].

**Table 1: Evolution from Original Hyperblocking (`USC-CS-98-671`, 1998) to Generalized Hyperblocking (2026).**

| Dimension | Original Hyperblocking (1998) | Generalized Hyperblocking (2026) |
| :--- | :--- | :--- |
| **Target substrate** | Direct-mapped ($k=1$) L1 CPU data cache | Zero-Associativity Partitioned Memories (ZAPM): GPU 32-bank `SMEM`/`TMEM`, `HBM-PIM` 1-way row buffers, NPU `SBUF` |
| **Diagnostic model** | $CCM^{\ast}(\varepsilon, \rho)$ on capacity + cross misses | Unified $\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}})$ + dynamic threshold $M_ {\mathrm{crit}}$ |
| **Lattice compression** | Naive matrix inversion ($D = H' H^{-1}$, fractional entries on non-unimodular $H$) | Exact integer Hermite Normal Form, $\tilde{H} U = \Lambda$ with $U \in \mathrm{GL}_ r(\mathbb{Z})$, + 0-based tile/point bounds |
| **Cross-array isolation** | Whole-matrix copy + physical dummy blocks (25–50% memory/cache waste) | Zero-waste ($x=0$) coprime bank-phase rotation ($\Delta_ r$), streaming panels, or offline coupled DRAM capsules |
| **Multi-ref / skewed loops** | 4-way self-aliasing in LU; compiler code-gen slowdown in skewed SOR | Role-colored sub-tiles in LU; diamond/overlapped halo packing for stencils; $\mathbb{F}_ 2$ XOR swizzles |
| **Temporal staging** | Prologue $\to$ Main $\to$ Epilogue (serial CPU prefetch) | Async circular pipelines (`TMA` / `cp.async` / `DMA`) with cross-stage bank arbitration; zero-copy offline weights |

### 1.1 Why `USC-CS-98-671` Felt Unfinished—and Why It Matters Again

Despite those insights, `USC-CS-98-671` remained an unfinished technical report with five concrete gaps (summarized in Table 1):

1. **Dummy-array capacity waste:** Enforcing $C = (l+x)E$ across an interleaved global array wasted 25% of cache and DRAM in matrix multiplication ($x=1, l=3$) and 50% in LU on SPARCstation, hurting performance on set-associative caches.
2. **Self-aliasing on multi-reference kernels:** In-place LU decomposition accessed four distinct tiles of the *same* matrix $A$; assigning them a single array ID caused modulo $C$ set collisions across all four blocks.
3. **Non-unimodular lattice math and code typos:** Section 4.2 inverted $H = [0, 0, 2;\enspace 1, 0, 1]$ into $D = [-1/2, 1;\enspace 1/2, 0]$ with half-integer entries, and Figures 4 and 5(d) contained off-by-one and swapped tile-index typos.
4. **Missing hierarchical/copy baselines:** Selective copy optimization [22] and bounded panel buffers were omitted from the empirical comparison.
5. **Hardware drift away from direct-mapped CPU L1:** Subsequent x86/ARM CPUs adopted 8- to 16-way L1/L2 caches and hardware stream prefetchers, reducing urgency on CPU L1.

Today, however, *the hardware pendulum has swung squarely back to zero associativity*. Modern accelerators achieve peak energy efficiency by replacing tag-searched associative caches with explicitly banked SRAMs and direct-mapped DRAM buffers:

- **GPU Shared Memory and Tensor Memory:** Each Streaming Multiprocessor partitions shared memory (`SMEM`) into 32 independent 4-byte banks with zero associativity. On Hopper and Blackwell GPUs, warp-specialized kernels run asynchronous `TMA` producers, `wgmma`/`tcgen05` tensor-core consumers, and `TMEM`-to-`SMEM` epilogues concurrently across circular stages, reintroducing *cross-stream* bank conflicts.
- **HBM-PIM DRAM Row Buffers:** Every bank in High-Bandwidth Memory (`HBM3e`/`HBM-PIM`) holds exactly *one* active row buffer ($k=1$ direct-mapped cache). Quantized LLM decode simultaneously streams weight tiles and scale metadata (or $K$ and $V$ cache pages) that thrash row buffers unless co-located into aligned bank/row capsules.
- **NPU DMA Scratchpads and Ragged MoE:** Tensor Processing Units and neural accelerators rely on multi-banked scratchpads fed by explicit DMA engines—a hardware realization of hyperblocking's prologue/epilogue—where ragged Mixture-of-Experts (MoE) token counts create severe straggler tails across collective barriers.

This paper closes the architectural and mathematical gaps of the 1998 report and synthesizes hyperblocking into a unified framework spanning all three modern substrates.

---

## 2. Twenty-Eight Years of Related Work (1998–2026)

Hyperblocking sits at the intersection of four research lineages that matured after 1998. Positioning our framework accurately against each clarifies both what the 1998 report anticipated and what modern systems require.

**Padding, Block Data Layouts, and Recursive Layouts (1998–2004).** Immediately following `USC-CS-98-671`, Rivera and Tseng [20] eliminated conflict misses via compile-time intra- and inter-array padding without copying. Chatterjee et al. [5] analyzed 4D tiled layouts alongside space-filling Morton/Z-order layouts for recursive cache obliviousness, and Park, Hong, and Prasanna [19] proved that Block Data Layouts (BDL) eliminate both self-interference and TLB thrashing on dense linear algebra. Whereas BDL focused on single-array block contiguity, hyperblocking explicitly targeted *multi-array cache partitioning* and *prefetch distance stability*—a distinction that proves decisive in coupled quantized weight/scale layouts (§5.2).

**Hierarchical Panel Packing in BLAS (1998–2015).** PHiPAC [2], ATLAS [24], GotoBLAS [10], and BLIS [26] solved hyperblocking's whole-matrix memory bloat by packing $m_ c \times k_ c$ and $k_ c \times n_ c$ panels *on the fly* into bounded, L1/L2-aligned scratch buffers. Goto and van de Geijn [10] demonstrated that amortizing packing across the inner micro-kernel loop achieves near-peak throughput with $O(k_ c(m_ c+n_ c))$ workspace rather than $O(N^2)$ copies. Our unified cost model $\mathcal{J}^{\ast}$ incorporates this bounded-buffer principle, separating copy frequency from full-tensor duplication.

**Polyhedral Tile Packing, Stencil Tilings, and MLIR (2007–2022).** The polyhedral community automated affine loop and data transformations in PLUTO [4], introduced overlapped and diamond tiling [1, 11] to cure the exact wavefront-skewing degradation seen in our 1998 SOR benchmark, and formalized compile-time tile packing inside LLVM/MLIR [3, 9]. Today, MLIR's `linalg.pack` and `linalg.unpack` operations directly mirror hyperblocking's prologue and epilogue, while TVM [6] and modern autotuners search tile shapes empirically. Our $\mathcal{J}^{\ast}$ model supplies the missing analytical cost prior to guide when `linalg.pack` is profitable without exhaustive search.

**Algebraic GPU/NPU Layouts and HBM-PIM Co-Design (2021–2026).** NVIDIA's `CuTe` layout algebra in `CUTLASS` 3.x/4.x [23] formalizes hierarchical `(Shape, Stride)` layouts composed with bitwise XOR `Swizzle<B,M,S>` functors and `TMA`/`TMEM` descriptors. Most closely related to our algebraic formulation, OpenAI's Triton Linear Layouts [27] represent thread, register, and shared-memory mappings as linear transformations over $\mathbb{F}_ 2$, verifying bank-conflict freedom via rank tests on bit-vector submatrices. We explicitly build on and credit this $\mathbb{F}_ 2$ algebraic viewpoint, extending it in three ways: (1) adding a continuous *cross-stream stage rotation* constraint for concurrent `TMA`+`MMA`+`TMEM` pipelines, (2) pairing algebraic conflict tests with the global-traffic objective $\mathcal{J}^{\ast}$, and (3) extending conflict-free layout synthesis beyond power-of-two SRAMs to `HBM-PIM` DRAM row buffers [12, 13, 18] and non-power-of-two NPU scratchpads.

---

## 3. Unified Cost Model: From $CCM^{\ast}$ to $\mathcal{J}^{\ast}$

### 3.1 Recap of the 1998 $CCM^{\ast}$ Diagnostic

Consider an $N \times N$ tiled matrix multiplication $C[i,j] += A[i,k]\cdot B[k,j]$ on a direct-mapped cache of $C$ words with $b$-word lines. Assuming self-interference has been suppressed, capacity misses per iteration for $A$, $B$, and $C$ (with tile sizes $T_ j, T_ k$) plus cross-interference on $B$ yield [16]:

$$
CCM = \frac{1}{b}\left(\frac{1}{T_ j} + \frac{1}{T_ k} + \frac{T_ j + T_ k}{C}\right) = \frac{(\varepsilon + 1)(\rho + 1)}{b\sqrt{C \varepsilon \rho}} \qquad \text{(1)}
$$

where $\varepsilon \equiv \max(T_ j,T_ k)/\min(T_ j,T_ k) \ge 1$ is *tile eccentricity* and $\rho \equiv C/(T_ j T_ k) \ge 1$ is the *inverse relative working set*. Minimized at $T_ j = T_ k = \sqrt{C}$ ($CCM_ {\mathrm{ideal}} = 4/(b\sqrt{C}){}$), the normalized miss ratio is:

$$
CCM^{\ast}(\varepsilon,\rho) \equiv \frac{CCM}{CCM_ {\mathrm{ideal}}} = \frac{(\varepsilon+1)(\rho+1)}{4\sqrt{\varepsilon\rho}} \ge 1. \qquad \text{(2)}
$$

Figure 1(a) reproduces our simulation of Eq. (2) for $C=1024, b=4, N \in [128,512]$: `ESS` hugs $\rho \approx 1$ with severe eccentricity ($\text{mean } CCM^{\ast} = 5.47 \pm 1.88$); `LRW` locks $\varepsilon = 1$ but collapses working sets at power-of-two strides (mean $1.40 \pm 0.82$, max $8.03$); `TSS` trades between them (mean $1.30 \pm 0.74$, max $8.03$); and 1998 hyperblocking locks onto a constant $CCM^{\ast} = 1.250$ across all $N$.

### 3.2 Zero-Associativity Partitioned Memory (ZAPM)

**Definition 1 (Zero-Associativity Partitioned Memory).** A *Zero-Associativity Partitioned Memory* $\mathrm{ZAPM}(B, w, g, S_ {\mathrm{cap}})$ is a fast memory tier of total capacity $S_ {\mathrm{cap}}$ partitioned into $B$ independent, non-associative ($k=1$) physical containers (cache sets, SRAM banks, or DRAM row buffers) each of port/word width $w$ bytes, serviced from a backing store with transaction width $g$ words. An instruction or concurrent cycle group issuing $d$ distinct container accesses across $B$ containers incurs $W = \max_ {0 \le b \lt B} D_ b$ serialized wavefronts, where $D_ b$ counts distinct non-broadcast addresses mapped to container $b$, and $W^{\ast} = \lceil d / B \rceil$ is the collision-free lower bound.

The container serialization penalty is $\kappa \equiv W / W^{\ast} \ge 1$, with $\kappa = 1$ denoting conflict-free execution (or broadcast-merged conflict freedom). When layout padding or dummy blocks reserve a fraction $\omega \in [0, 1)$ of container capacity, the usable working set shrinks by $(1 - \omega)$, inflating the effective inverse working set to $\rho_ {\mathrm{eff}} = \rho / (1 - \omega)$.

![Figure 1: 1998 CCM* Diagnostic Map and 2026 Unified J* Design Space](figures/fig1_unified_contour.png)
**Figure 1.** **(a)** Modern reproduction of the 1998 $CCM^{\ast}(\varepsilon,\rho)$ contour map ($C=1024, b=4, N \in [128,512]$), showing how `ESS`, `LRW`, and `TSS` trade working set against eccentricity while 1998 hyperblocking holds constant $1.25$. **(b)** The 2026 unified $\mathcal{J}^{\ast}(\varepsilon,\kappa)$ design space ($\rho=1$): `Unpadded PoT` sits at $\kappa=8$ ($\mathcal{J}^{\ast}=4.50$); `Aligned Pad` trades 3.03% waste for $\kappa=4$ ($\mathcal{J}^{\ast}=2.51$); `1998 Dummy HT` eliminates conflicts ($\kappa=1$) at 25% capacity waste ($\mathcal{J}^{\ast}=1.09$); `Generalized HT` reaches the conflict-free, zero-waste optimum $\mathcal{J}^{\ast}=1.00$.

**Proposition 1 (Unified Normalized Cost $\mathcal{J}^{\ast}$).** For a tiled $K$-reduction or tensor contraction $C[M,N] += \sum_ K A[M,K]\cdot B[K,N]$ on $\mathrm{ZAPM}(B,w,g,S_ {\mathrm{cap}})$ with tile dimensions $(T_ m, T_ n, T_ k)$, eccentricity $\varepsilon = \max(T_ m,T_ n)/\min(T_ m,T_ n)$, effective inverse working set $\rho_ {\mathrm{eff}} = \rho/(1-\omega)$, container serialization $\kappa$, and amortized reorganization ratio $\eta_ {\mathrm{copy}}$, the normalized memory-and-staging cost relative to an ideal square, zero-waste, conflict-free tile ($\varepsilon = \rho_ {\mathrm{eff}} = \kappa = 1, \eta_ {\mathrm{copy}} = 0$) is:

$$
\mathcal{J}^{\ast}(\varepsilon,\rho_ {\mathrm{eff}},\kappa,\eta_ {\mathrm{copy}}) = \frac{\alpha_ {\mathrm{mem}}\frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}} + \alpha_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}}{\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}}} \ge 1 \qquad \text{(3)}
$$

where $\alpha_ {\mathrm{mem}}$ and $\alpha_ {\mathrm{sram}}$ are architecture-calibrated cycle weights for backing-store traffic and local container service.

*Proof sketch.* Total backing-store traffic per output tile over the $K$-loop scales as $\frac{MNK}{g}(1/T_ n + 1/T_ m) = \frac{MNK}{g} \cdot \frac{\varepsilon + 1}{\sqrt{\varepsilon \cdot T_ m T_ n}}$. Under a fixed tile budget $S_ {\mathrm{cap}}(1-\omega)/\rho$ proportional to $T_ m T_ n$, $1/\sqrt{T_ m T_ n}$ scales as $\sqrt{\rho_ {\mathrm{eff}}} / \sqrt{T_ {\mathrm{ideal}}^2}$, giving the normalized backing-store factor $\frac{\varepsilon + 1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}} \ge 1$ (equal to $1$ iff $\varepsilon = \rho_ {\mathrm{eff}} = 1$). Local container accesses scale linearly with $\kappa = W/W^{\ast} \ge 1$, and one-time or per-panel data reorganization adds $\eta_ {\mathrm{copy}} \ge 0$. Dividing by $(\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}})$ yields Eq. (3).

**Proposition 2 (Closed-Form Dynamic Packing Threshold $M_ {\mathrm{crit}}$).** When a tensor dimension $M_ e$ varies dynamically (e.g., tokens routed to an MoE expert) and runtime layout packing incurs amortized cost $\eta_ {\mathrm{copy}}(M_ e) = c_ {\mathrm{pack}} / M_ e$ relative to $O(M_ e K N)$ inner compute, hyperblocking outperforms unpacked tiled execution ($\mathcal{J}^{\ast}_ {\mathrm{HT}} \lt \mathcal{J}^{\ast}_ {\mathrm{unp}}$) if and only if:

$$
M_ e > M_ {\mathrm{crit}} = \left\lceil \frac{c_ {\mathrm{pack}}}{\alpha_ {\mathrm{sram}}\Delta\kappa + \alpha_ {\mathrm{mem}}\Delta\Phi} \right\rceil \qquad \text{(4)}
$$

where $\Delta\kappa = \kappa_ {\mathrm{unp}} - \kappa_ {\mathrm{HT}}$, $\Delta\Phi = \Phi_ {\mathrm{unp}} - \Phi_ {\mathrm{HT}}$, and $\Phi = \frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}}$ captures tile-shape and padding inflation.

---

## 4. Zero-Waste Polyhedral and Algebraic Synthesis

### 4.1 Fixing the 1998 Non-Unimodular Lattice Defect

In Section 4.2 of `USC-CS-98-671` [16], an affine array reference $\vec{f}(\vec{p}) = H\vec{p} + \vec{c}$ was mapped to a packed block by inverting the non-zero columns $\tilde{H} = [0, 2;\enspace 1, 1]$ directly, producing rational matrix $D = \tilde{H}^{-1}$:

$$
\tilde{H} = \begin{bmatrix} 0 & 2 \cr 1 & 1 \end{bmatrix}, \qquad D = \tilde{H}^{-1} = \begin{bmatrix} -1/2 & 1 \cr 1/2 & 0 \end{bmatrix}.
$$

Because $\det(\tilde{H}) = -2 \neq \pm 1$, $\tilde{H}$ is *not* in $\mathrm{GL}_ 2(\mathbb{Z})$: inverting its non-unit lattice dilation produces rational entries that fail when indexing non-strided sub-lattices or general affine bounds.

We replace direct matrix inversion with right-unimodular column **Hermite Normal Form (HNF)** compression [4]. Let $\tilde{H} \in \mathbb{Z}^{m \times r}$ collect the $r = \mathrm{rank}(H)$ linearly independent columns of $H$ ordered from outermost to innermost loop. Every full-column-rank integer matrix admits an integer right-unimodular transformation $U \in \mathrm{GL}_ r(\mathbb{Z})$ ($\lvert \det U \rvert = 1$, $U^{-1} \in \mathbb{Z}^{r \times r}$) reducing $\tilde{H}$ to an integer lower-triangular column-HNF basis $\Lambda$:

$$
\tilde{H} U = \Lambda, \qquad U \in \mathrm{GL}_ r(\mathbb{Z}), \quad \Lambda \in \mathbb{Z}^{m \times r}. \qquad \text{(5)}
$$

On the 1998 counterexample $\tilde{H}$, this yields explicit integer factors:

$$
U = \begin{bmatrix} -1 & 1 \cr 1 & 0 \end{bmatrix} \in \mathrm{SL}_ 2(\mathbb{Z}), \qquad \Lambda = \begin{bmatrix} 2 & 0 \cr 0 & 1 \end{bmatrix}, \qquad U^{-1} = \begin{bmatrix} 0 & 1 \cr 1 & 1 \end{bmatrix}. \qquad \text{(6)}
$$

Observe why 1998 failed: computing $\tilde{H}^{-1} = U \Lambda^{-1} = D$ inverted the non-unit lattice dilation $\Lambda = \mathrm{diag}(2,1)$. Keeping indexing purely in the unimodular coordinates $\vec{q} = U^{-1}\vec{p}_ {\mathrm{ind}} = [k,\enspace i+k]^T \in \mathbb{Z}^2$ absorbs the stride matrix $\Lambda$ during prologue packing—never via rational $D$:

$$
H[ii, kk, i', k'] \leftarrow A\left[2(kk T_ k + k'),\enspace ii T_ i + i' + kk T_ k + k'\right] \qquad \text{(7)}
$$

```text
Prologue (0-based):
  for ii = 0 .. ceil(N/Ti)-1, kk = 0 .. ceil(N/Tk)-1:
    for i' = 0 .. min(Ti, N - ii*Ti)-1, k' = 0 .. min(Tk, N - kk*Tk)-1:
      H[ii, kk, i', k'] := A[2*(kk*Tk + k'), (ii*Ti + i') + (kk*Tk + k')]

Main Body:
  for ii, jj, kk ...:
    f(H[ii, kk, i', k'])
```

This directly corrects the swapped $T_ k/T_ i$ bounds and mixed tile/point indices in Figures 4 and 5(d) of the 1998 report [16].

### 4.2 Bijective Intra-Tile $\mathbb{F}_ 2$ Swizzle Synthesis

Within a contiguous tile (or shared-memory buffer) of power-of-two extents, padding a leading dimension by $p$ words wastes $\omega = p/(T+p)$ capacity and breaks $V$-word vector alignment unless $V \mid p$. Following Triton Linear Layouts [27] and CuTe swizzles [23], we represent address permutations as involutions over $\mathbb{F}_ 2$.

Let $B = 2^\beta$ banks have word bank field $[0..\beta-1]$ (e.g., $\beta=5$ for 32-bank GPU `SMEM`), and let $v = \log_ 2 V_ {\max}$ preserve $V_ {\max}$-word vector alignment across low bits $[0..v-1]$. Write a word address $a$ as $(a_ {\mathrm{low}}, a_ {\mathrm{high}})$, where $a_ {\mathrm{low}}$ holds bits $[v..\beta-1]$ and $s(a)$ extracts source bits at positions $\ge \beta$. Any $(\beta - v) \times n_ s$ binary matrix $F$ over $\mathbb{F}_ 2$ defines the bijective swizzle:

$$
\mathcal{L}_ F(a) = a \oplus \left((F \cdot s(a)) \ll v\right). \qquad \text{(8)}
$$

Because $s(a)$ depends strictly on bits $\ge \beta$ and $\mathcal{L}_ F$ modifies only bits $[v..\beta-1]$, $\mathcal{L}_ F(\mathcal{L}_ F(a)) = a$ for *every* $F$: the layout is guaranteed to be a zero-waste permutation ($\omega = 0$).

**Theorem 1 (Intra-Tile Conflict-Free Synthesis over $\mathbb{F}_ 2$).** Let an access pattern $X$ have lane-bit-to-address map $A_ X$ over $\mathbb{F}_ 2$ with column space $U_ X$, aligned subspace $U_ X^{(0)} = \lbrace u \in U_ X : u_ {[0..v-1]} = 0 \rbrace$ of dimension $r_ 0$, and decomposed differences $L_ X$ (chunk bits $[v..\beta-1]$) and $H_ X$ (source bits $\ge \beta$) on $U_ X^{(0)}$. Pattern $X$ is conflict-free ($\kappa_ X = 1$) under $\mathcal{L}_ F$ iff the linear chunk map $M_ F \equiv L_ X \oplus F H_ X$ on $U_ X^{(0)}$ satisfies:
1. (Injective regime, $r_ 0 \le \beta - v$): $M_ F u \neq 0$ for all nonzero $u \in U_ X^{(0)}$ ($\mathrm{rank}(M_ F) = r_ 0{}$);
2. (Surjective regime, $r_ 0 \gt \beta - v$): $\mathrm{rank}(M_ F) = \beta - v$.

Across multiple patterns $\lbrace X_ 1, \dots, X_ P \rbrace$, $F$ is synthesized by solving the joint avoidance clauses $F (H_ {X_ p} u) \neq L_ {X_ p} u$ while minimizing $\mathrm{nnz}(F)$ (index ALU cost). For non-power-of-two container counts $B$ (mixed-radix NPUs), $\mathcal{L}$ falls back to modular base-rotation $\mathcal{L}_ {\mathrm{mod}}(r, c) = (r \cdot \mathrm{ld} + c + \delta_ r) \bmod S_ {\mathrm{cap}}$ with $\gcd(\mathrm{ld}, B) = 1$.

*Proof.* Let $d = 2^{\dim U_ X}$ distinct word accesses partition into $2^{\dim U_ X - r_ 0}$ sub-chunk residue classes over bits $[0..v-1]$, and consider any fixed residue class corresponding to a coset of $U_ X^{(0)}$. Any two addresses $a, a'$ in the same coset differ by $u = a \oplus a' \in U_ X^{(0)}$; under $\mathcal{L}_ F$, their target bank chunks $[v..\beta-1]$ collide iff $\mathcal{L}_ F(u)_ {[v..\beta-1]} = (L_ X \oplus F H_ X)u = M_ F(u) = 0$. Because $M_ F : U_ X^{(0)} \to \mathbb{F}_ 2^{\beta - v}$ is linear, $\mathrm{im}(M_ F)$ has cardinality $2^{\mathrm{rank}(M_ F)}$, and every reachable bank chunk occurs with uniform multiplicity $\lvert \ker(M_ F) \rvert = 2^{r_ 0 - \mathrm{rank}(M_ F)}$. Summing over $2^{\dim U_ X - r_ 0}$ residue classes modulo $2^v$, the worst-case bank wavefront count is $W = 2^{r_ 0 - \mathrm{rank}(M_ F)}$, compared against the Definition 1 lower bound $W^{\ast} = \lceil 2^{r_ 0} / 2^{\beta - v} \rceil = 2^{\max(0,\enspace r_ 0 - (\beta - v))}$. Consequently, $\kappa_ X = W / W^{\ast} = 1$ iff $\mathrm{rank}(M_ F) = \min(r_ 0, \beta - v)$, matching regimes (1) and (2). Finding minimum $\mathrm{nnz}(F)$ over bounded tile source bits ($n_ s \le 5$) checks at most $2^{(\beta-v)n_ s}$ bitmasks (4,096 in §5.1, taking under 2 ms) or reduces to a finite linear-avoidance MaxSAT/ILP instance for larger $n_ s$.

### 4.3 Eliminating Dummy Arrays via Bank-Phase Rotation

Why did 1998 hyperblocking need dummy arrays? Because it concatenated tiles of $l$ distinct arrays inside a single hyperarray stride $E_ {\mathrm{slice}} = (l+x)E$ and relied on $(l+x)E = C$ to align columns across outer iterations. That conflated *cross-array bank/set disjointness* with *power-of-two capacity divisibility*. Instead, we decouple the two mechanisms:

**Streaming Panel Workspaces (BLIS/MLIR Model).** When backing-store capacity $N^2 \gg S_ {\mathrm{cap}}$, reorganize only the active $O(S_ {\mathrm{cap}})$ tiles or panels in a bounded circular buffer, eliminating $O(N^2)$ dummy DRAM allocation.

**Coprime Role / Stage Bank-Phase Rotation.** Assign each concurrently live logical role $r \in \lbrace 0, \dots, R-1 \rbrace$ (distinct operand $A/B/C$, pipeline stage $s$, or the 4 simultaneous tiles of in-place LU) a dedicated bank-phase offset $\Delta_ r$:

$$
\mathrm{base}(r) = (r \cdot \delta_ 0) \bmod B, \quad \gcd(\delta_ 0, B_ {\mathrm{chunks}}) = 1 \qquad \text{(9)}
$$

aligned to $V_ {\max}$ ($\delta_ 0 = V_ {\max} \cdot q$). Across $R$ concurrent streams each touching $w_ {\mathrm{slice}}$ banks per cycle with $R \cdot w_ {\mathrm{slice}} \le B$, choosing $\delta_ 0 \ge w_ {\mathrm{slice}}$ yields pairwise disjoint bank windows with **zero dummy blocks ($\omega = 0$)**.

This immediately cures the two algorithmic failures reported in 1998 Section 5.2 [16]: (i) in **LU**, the 4 live sub-tiles of $A$ receive distinct role indices $r \in \lbrace 0,1,2,3 \rbrace$ rather than sharing `id=1`, eliminating 4-way self-aliasing without halving cache capacity; (ii) in **SOR**, combining diamond/overlapped halo tiling [1] with stage rotation preserves unit stride inside each time-tile without skew-induced boundary overlap.

---

## 5. Modern Architectural Instantiations

![Figure 2: GPU Shared Memory / TMEM Stage Contention and N-Sweep](figures/fig2_gpu_stages.png)
**Figure 2.** **(a)** Normalized SMEM wavefront penalty across five layouts for a $128\times 128\times 32$ `fp32` tile, separating intra-tile serialization (Model S) from Hopper/Blackwell 3-stage concurrent port contention. **(b)** Normalized memory + SMEM cost across $N \in [256, 4096]$, showing Full Hyperblocking eliminating both SMEM bank conflicts and power-of-two stride camping.

### 5.1 Pillar 1: GPU Banked SMEM, TMEM, and Async TMA Stages

Consider a $T_ m \times T_ n \times T_ k = 128 \times 128 \times 32$ `fp32` contraction on a 32-bank GPU shared memory ($B=32, w=4\text{ B}, V_ {\max}=4$ for 128-bit `float4` loads) with warp tile $64 \times 32$ ($P=8$ warps) and $S=3$ circular pipeline stages:

**Transposed stage store (`A_stage`).** Row-major global $A[m,k]$ is loaded via `float4` and stored transposed into $A_ s[k,m]$ (`ld=128`). Lane $\lambda$ writes $(4 k_ 4 + q)\cdot 128 + m_ {\mathrm{loc}}$ where $k_ 4 = \lambda \bmod 8$ (`lane & 7`), $m_ {\mathrm{loc}} = \lambda \gg 3 \in \lbrace 0..3 \rbrace$. Because $128 \equiv 0 \pmod{32}$, all 8 values of $k_ 4$ collide on banks $0..3$ ($\kappa = 8.0$).

**Fragment compute load (`A_frag`).** Warp lanes $(l_ m, l_ n)$ read $8 l_ m + 4j + (0..3)$ broadcast across $l_ n$. Under a 32-lane single-phase arbitration model (Model S), $l_ m$ and $l_ m+4$ share chunk ids, giving $\kappa = 2.0$ (whereas a 4-phase quarter-warp model Q yields $\kappa = 1.0$).

**Joint $\mathbb{F}_ 2$ synthesis.** Applying Theorem 1 with source bits $\lbrace 5, 9, 10, 11 \rbrace$ ($m_ 5$ and $k_ {2..4}$) and $v=2$ across both `A_stage` and `A_frag` simultaneously yields 672 feasible matrices, with minimum-ALU sparsity $\mathrm{nnz}(F) = 4$:

$$
f(m,k) = \left((k \gg 2) \bmod 8\right) \oplus \left((m \gg 5) \bmod 2\right) \qquad \text{(10)}
$$

reducing intra-instruction serialization to $\kappa = 1.0$ with 0% waste.

**Concurrent stage rotation (SIMT/`cp.async` vs. `TMA`/`wgmma`).** When stage $s$ is read concurrently with asynchronous fills into stage $(s+1)\bmod 3$ and epilogue writes into stage $(s+2)\bmod 3$, intra-tile swizzling alone leaves every stage's initial bank chunk at $0 \bmod 32$, risking 3-way cross-stream port collisions ($\kappa_ {\mathrm{cross}} = 3.0$). Under software-indexed SIMT/`cp.async` pipelines (16 B alignment, $V_ {\max}=4$), applying Eq. (9) with $\delta_ 0 = 44\text{ words}$ (176 B; $44 \bmod 32 = 12$) shifts stages $0,1,2$ to disjoint bank windows $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace \pmod{32}$, driving $\kappa_ {\mathrm{cross}} = 1.0$ with 0% dummy capacity. Conversely, Hopper/Blackwell hardware `TMA` and `wgmma`/`tcgen05` descriptors mandate 128 B (32-word) base alignment ($32 \equiv 0 \pmod{32}$); hardware-descriptor pipelines achieve the exact same cross-stage bank disjointness by offsetting the initial $k$-subtile phase $\Delta\varphi_ s = (3s)\bmod 8$ within `Swizzle<3,4,3>` rather than shifting the 128 B pointer modulo 32.

![Figure 3: HBM-PIM DRAM Row-Buffer Conflict Rate and Decode Bandwidth](figures/fig3_hbm_pim_llm.png)
**Figure 3.** **(a)** Exact 16-bank HBM-PIM DRAM row-buffer miss rate vs. LLM hidden dimension $D \in [1024, 8192]$ for `INT4` ($G=32$) GEMV, demonstrating dimension-invariant 1.56% floor under Coupled Hyperblocking. **(b)** Effective HBM-PIM decode bandwidth (% of peak) across `INT4` GEMV and Paged KV-Cache decode ($L=4096$, identical 524,288 16 B bursts).

### 5.2 Pillar 2: HBM-PIM 1-Way Row Buffers for LLM Decode

Each bank in `HBM3e` or Samsung `FIM-DRAM`/`HBM-PIM` [13, 18] contains a single open row buffer ($R_ {\mathrm{bytes}} = 1024\text{ B}$ or $2048\text{ B}$): a literal $k=1$ direct-mapped cache. A row-buffer hit costs $t_ {\mathrm{CAS}} \approx 14\text{ ns}$, whereas a conflict miss incurs precharge + activate + column read ($t_ {\mathrm{RP}}+t_ {\mathrm{RCD}}+t_ {\mathrm{CAS}} \approx 42\text{ ns}$, $\alpha_ {\mathrm{rc}} = 3.0\times$).

During autoregressive LLM decode ($\text{batch} = 1$ or small batch), two coupled dual-array workloads suffer severe cross-array row thrashing:

**1. Group-Quantized GEMV (`INT4`/`MXFP4`, $G=32$).** Computing $y = Wx$ reads packed 4-bit weights $W$ ($0.5\text{ B/elt}$) alongside 16-bit group scales $S$ ($2\text{ B}$ per 32 weights). Standard row-major layouts suffer both power-of-two row-stride aliasing across hidden dimensions $D \in \lbrace 2048, 4096, 8192 \rbrace$ and $W \leftrightarrow S$ bank flips. Even Single-Array BDL leaves $W$ and $S$ in separate allocations that evict each other's row buffers. Because LLM weights are static at inference time, *Offline Coupled Row-Aligned Hyperblocking* packs each sub-tile's weights (896 B) and matching scales (128 B) into a single 1024 B DRAM row capsule:

$$
H_ {\mathrm{static}}\left[\text{tile-id},\enspace \lbrace W_ {\mathrm{subtile}}\text{ (896 B)},\enspace S_ {\mathrm{subtile}}\text{ (128 B)}\rbrace\right] \qquad \text{(11)}
$$

distributed symmetrically across all $B_ {\mathrm{dram}} = 16$ banks (also matching all-bank or even/odd-bank lockstep `FIM-DRAM`/`AttAcc` PIM issue). Runtime prologue overhead is **strictly zero** ($\eta_ {\mathrm{copy}} = 0$), cross-array row conflicts vanish, and miss rate drops to the single compulsory open per 64 internal 16 B PIM bursts ($1/64$, or 1.56%).

**2. Pipelined Paged KV-Cache Attention.** In PagedAttention [12], $K$ and $V$ physical pages allocated independently across serving requests collide in DRAM banks when attending over long contexts ($L = 4096$). *Bank-Partitioned KV Hyperblocking* assigns $K$-cache pages to banks $\lbrace 0..7 \rbrace$ and $V$-cache pages to banks $\lbrace 8..15 \rbrace$ while packing head sub-tiles into 1 KB row-aligned chunks, reproducing 1998 cache-region isolation directly inside HBM banks. To prevent halving active bank parallelism during sequential phases, FlashDecoding software-pipelines tile $t+1$'s $QK^T$ reads across $K$-banks $\lbrace 0..7 \rbrace$ concurrently with tile $t$'s $PV$ reduction across $V$-banks $\lbrace 8..15 \rbrace$, keeping all 16 banks active.

### 5.3 Pillar 3: NPU Scratchpads, Ragged MoE, and Determinism

Cloud TPUs, AWS Trainium, and edge NPUs employ software-managed multi-bank SRAMs (`SBUF`/`VMEM`) fed by explicit DMA descriptors—directly instantiating hyperblocking's prologue/compute/epilogue structure (and MLIR's `linalg.pack`). In Mixture-of-Experts (MoE) layers, dynamic token routing produces a different token count $M_ e$ on every expert rank each step. Unpacked DMA transfers suffer stride conflicts at power-of-two/multiple-of-16 $M_ e$, whereas blindly padding every expert to a full $128 \times 128$ systolic tile wastes up to $3\times$ DMA and MAC cycles when $M_ e$ is small.

Evaluating Proposition 2 yields an $O(1)$ compile-time/runtime dispatch rule: for $M_ e \le M_ {\mathrm{crit}}$, execute a compact micro-tile without repacking; for $M_ e \gt M_ {\mathrm{crit}}$, apply zero-dummy bank-rotated hyperblocking. Eliminating conflict-induced latency variance across ranks shrinks the `All-to-All` collective barrier tail—reclaiming the "input-size invariance" property of 1998 [16] at multi-chip cluster scale.

---

## 6. Evaluation and Validation Protocol

![Figure 4: NPU Ragged MoE Crossover M_crit and EP64 Decode Latency](figures/fig4_npu_moe_ragged.png)
**Figure 4.** **(a)** Normalized NPU per-expert cost $\mathcal{J}^{\ast}(M_ e)$ vs. dynamic token count $M_ e$, showing analytical threshold $M_ {\mathrm{crit}} = 40$ selecting the lower envelope. **(b)** Fine-grained 256-expert EP64 decode execution time ($\bar{M}_ e = 24$, 4 local experts/rank): $\mathcal{J}^{\ast}$-Guided Hyperblocking avoids full-padding bloat and outperforms both Unpacked Tiled and Always-Pad-128 across mean rank time, mean barrier, and p99 straggler tail.

We evaluate the unified framework using our deterministic pure-Python analytical and address-trace simulator ([`sim/hyperblocking_sim.py`](sim/hyperblocking_sim.py), fixed seed `42`, outputs in [`sim/results_summary.json`](sim/results_summary.json)) paired with cycle-accurate JEDEC HBM simulation via `DRAMsim3` [15] ([`sim/run_dramsim3_validation.py`](sim/run_dramsim3_validation.py), outputs in [`sim/dramsim3_results.json`](sim/dramsim3_results.json)). We distinguish explicitly between *exact hardware-invariant address/collision counts* (32-lane SMEM bank sets, $\mathbb{F}_ 2$ solver verification, exact 32-partition L2 bucket collisions, and exact 16-bank DRAM row-tag traces), *cycle-accurate DRAM timing/energy replay* (modeling `tFAW`, `tRRD_S/L`, `tCCD_S/L`, `tRC`, and periodic `tREFI` refresh), and *parameterized cycle-weight projections* (concurrent GPU stage overlap, MoE rank barrier latency).

### 6.1 GPU SMEM/TMEM Concurrent Stage Results

Table 2 and Figure 2(a) report exact wavefront counts and concurrent stage contention for the $128 \times 128 \times 32$ `fp32` tile. Under Model S, unpadded `ld=128` incurs `2,688` wavefronts per $K$-tile ($\kappa_ {\mathrm{stage}}=8.0, \kappa_ {\mathrm{frag}}=2.0$). Odd padding (`ld=129`) eliminates the stage conflict ($\kappa_ {\mathrm{stage}}=1.0$) but breaks 128-bit alignment, forcing scalar fallback (`4,864` wavefronts, $7.60\times$ concurrent slowdown). Aligned padding (`ld=132`) leaves a 4-way stage conflict (`2,176` wavefronts, 3.03% waste). Intra-tile $\mathbb{F}_ 2$ swizzling hits the intra-instruction minimum (`1,280` wavefronts under Model S; `4,352` under Model Q, $2.10\times$ and $1.21\times$ reductions over unpadded), yet still suffers $3.0\times$ cross-stage port collisions when 3 streams execute concurrently. Adding stage bank-phase rotation achieves $\kappa_ {\mathrm{intra}} = 1.00$ and $\kappa_ {\mathrm{cross}} = 1.00$ simultaneously with 0.00% capacity waste. Figure 2(b) overlays our exact 32-partition 256 B L2 bucket trace across $N \in [256, 4096]$, showing Full Hyperblocking eliminating both SMEM bank conflicts and the exact $\kappa_ {\mathrm{L2}} \in [8, 32]$ power-of-two stride camping spikes.

**Table 2: GPU 32-Bank SMEM Contention ($128 \times 128 \times 32$ `fp32`, 3 Stages).**

| Layout Scheme | WF (Model S) | WF (Model Q) | $\kappa_ {\mathrm{cross}}$ | $\kappa_ {\mathrm{eff}}$ | Waste |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unpadded (`ld=128`) | 2,688 | 5,248 | 3.00 | 4.20 | 0.00% |
| Odd-Pad (`ld=129`, scalar) | 4,864 | 6,400 | 3.00 | 7.60 | 0.78% |
| Aligned Pad (`ld=132`) | 2,176 | 4,736 | 2.00 | 2.55 | 3.03% |
| $\mathbb{F}_ 2$ Intra-Swizzle Only | 1,280 | 4,352 | 3.00 | 2.00 | 0.00% |
| **Full Hyperblocking (+Rot)** | **1,280** | **4,352** | **1.00** | **1.00** | **0.00%** |

### 6.2 HBM-PIM Quantized LLM Decode Results

Figure 3(a) presents the modern analogue of 1998 Figure 6(a): exact 16-bank DRAM row-buffer miss rates traced across 113 LLM hidden dimensions $D \in [1024, 8192]$. Separate row-major $W+S$ and unpacked tiled GEMV suffer 41.78% and 41.83% mean miss rates (peaking at 60.91%), degrading effective HBM-PIM bandwidth to 56.27%–56.35% of peak (Table 3). Single-array BDL cuts intra-array stride aliasing to a 7.65% miss rate (86.80% BW), but still fluctuates (6.4%–12.7%) due to uncoordinated $W \leftrightarrow S$ bank evictions. Offline Coupled Hyperblocking collapses the miss rate to a flat, dimension-invariant 1.56% (96.97% peak bandwidth, $1.72\times$ over baseline). On Paged KV-cache decode ($L=4096$, 8 KV heads, $d_ {\mathrm{head}}=128$, issuing an identical 524,288 16 B bursts across all three schemes), Pipelined Bank-Partitioned KV Hyperblocking drops row misses from 100.00% (contiguous strided) and 28.38% (uncoordinated PagedAttention) down to 1.56%, lifting effective bandwidth from 33.33% and 63.79% to 96.97% (Figure 3(b)).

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

To verify these gains under full JEDEC HBM command, activation-window, and refresh constraints, we replayed equal-payload, duplicate-free 16 B burst traces through cycle-accurate `DRAMsim3` [15] (1 GHz, 16 banks in 4 bank groups, 1 KB row buffer, $t_ {\mathrm{RP}}=t_ {\mathrm{RCDRD}}=CL=14$, $t_ {\mathrm{RAS}}=34$, `tRRD_S/L` = 4/6, `tCCD_S/L` = 1/2, $t_ {\mathrm{FAW}}=30$, $t_ {\mathrm{REFI}}=3900$, $t_ {\mathrm{RFC}}=260$; 16.0 GB/s raw channel peak, or $\approx 93.3$% ceiling after refresh). Table 4 evaluates both a strict per-bank `FIFO` sequencer (modeling lockstep `HBM-PIM` issue) and a 32-entry `FR-FCFS` out-of-order memory controller. Even with 32-entry lookahead, `FR-FCFS` cannot eliminate power-of-two stride camping at $D=4096$ (50.8% peak) and $D=8192$ (36.6% peak, 17.2% miss) in `INT4` GEMV, and Naive PagedAttention actually falls below Contiguous Strided KV (49.3% vs. 63.3%) due to random bank-group hot spots triggering `tRRD_L`/`tFAW` stalls. Hyperblocking sustains 91.0%–91.1% of raw channel peak (97.5% of the refresh-adjusted ceiling) across all $D$ with only 1.7%–2.0% misses (the 1.56% compulsory floor plus periodic `REF` re-activations), delivering $10.29\times$ ($15.16\times$ at $D=8192$) and $39.91\times$ `FIFO` speedups alongside $3.5\times$ to $9.9\times$ lower DRAM energy per byte.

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

### 6.3 NPU Scratchpads and Ragged MoE Results

Figure 4(a) sweeps per-expert token count $M_ e \in [8, 1024]$ on a 64-bank NPU SRAM with $128 \times 128$ systolic array ($c_ {\mathrm{pack}} = 14.0$). Proposition 2 predicts $M_ {\mathrm{crit}} = 40$ (empirical sweep crossover `32`), cleanly tracking the lower cost envelope: avoiding $3.15\times$ padding bloat below $M_ {\mathrm{crit}}$ and eliminating $1.92\times$ power-of-two bank spikes above $M_ {\mathrm{crit}}$.

Table 5 evaluates 200 log-normal routing steps across two distinct 64-rank EP64 regimes. In **Large-Batch Prefill** ($\bar{M}_ e = 200$, 1 expert/rank, where most ranks exceed $M_ {\mathrm{crit}}$), $\mathcal{J}^{\ast}$-Guided Hyperblocking matches Always-Hyperblock, cutting p99 straggler latency from 23.593 ms (Unpacked Tiled) to 12.456 ms ($1.89\times$ speedup). In **Fine-Grained 256-Expert Decode** ($\bar{M}_ e = 24$, 4 experts/rank, Figure 4(b)), ranks frequently straddle $M_ {\mathrm{crit}} = 40$: `Always Full-Pad-128` bloats mean rank compute to 3.549 ms and barrier latency to 5.228 ms, and `Always Hyperblock` pays unnecessary repack overhead (2.019 ms mean rank) on small experts. Selective $\mathcal{J}^{\ast}$-Guided Hyperblocking strictly dominates all baselines, lowering mean rank time to 1.701 ms ($2.09\times$ faster than Always-Pad-128), mean barrier to 3.859 ms, and p99 straggler latency to 6.968 ms.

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

### 6.4 Hardware Calibration and Measurement Protocol

Because wide GPU shared-memory phase partitioning ($\Phi$: single-phase Model S vs. quarter-warp Model Q on 128-bit loads and `ldmatrix`/`wgmma` descriptors) and cycle weights $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}}, c_ {\mathrm{pack}})$ are microarchitecture-specific, deploying the cost model on silicon follows a three-step calibration protocol:

1. **GPU SMEM phase calibration:** Run paired single-warp microbenchmarks (with and without the bit-5 $m \gg 5$ swizzle term) under NVIDIA Nsight Compute, querying `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld` and `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld` to empirically identify $\Phi$ and fit $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}})$.
2. **Multi-channel PIM and silicon HBM deployment:** Having validated single-channel JEDEC HBM timing and refresh behavior with `DRAMsim3` [15] in §5.2–§6, full-stack deployment extends trace replay across 8–16 stacked channels and PIM command-bus protocols (`Ramulator2`/RTL) to incorporate intra-channel all-bank broadcast overhead.
3. **MLIR compiler integration:** Lower $\mathcal{J}^{\ast}$-selected tiles through `linalg.pack`/`linalg.unpack` (NPU/CPU) or `memref` affine+XOR `nvgpu` descriptors (GPU).

---

## 7. Conclusion

Twenty-eight years after Moon and Saavedra [16], the core principle of hyperblocking—eliminating zero-associativity memory conflicts by construction so data movement becomes predictable and input-size invariant—is more relevant than ever. By repairing the 1998 report's lattice math via Hermite Normal Form, replacing dummy-block bloat with coprime bank-phase rotation and $\mathbb{F}_ 2$ linear swizzles, and generalizing $CCM^{\ast}$ into the unified cost functional $\mathcal{J}^{\ast}$, hyperblocking bridges classical compiler loop-and-data optimization with contemporary GPU tensor pipelines, HBM-PIM LLM accelerators, and ragged NPU workloads.

---

## References

1. Vinay Bandishti, Irshad Pananilath, and Uday Bondhugula. Tiling stencil computations to maximize parallelism. In *SC*, pp. 40:1–40:11, 2012.
2. Jeff Bilmes, Krste Asanović, Chee-Whye Chin, and Jim Demmel. Optimizing matrix multiply using PHiPAC: A portable, high-performance, ANSI C coding methodology. In *ICS*, pp. 340–347, 1997.
3. Uday Bondhugula. High performance code generation in MLIR: An early case study with GEMM. *arXiv preprint arXiv:2003.00532*, 2020.
4. Uday Bondhugula, Albert Hartono, J. Ramanujam, and P. Sadayappan. A practical automatic polyhedral parallelizer and locality optimizer. In *PLDI*, pp. 101–113, 2008.
5. Siddhartha Chatterjee, Vibhor V. Jain, Alvin R. Lebeck, Shyam Mundhra, and Mithuna Thottethodi. Nonlinear array layouts for hierarchical memory systems. In *ICS*, pp. 444–453, 1999.
6. Tianqi Chen, Thierry Moreau, Ziheng Jiang, et al. TVM: An automated end-to-end optimizing compiler for deep learning. In *OSDI*, pp. 578–594, 2018.
7. Stephanie Coleman and Kathryn S. McKinley. Tile size selection using cache organization and data layout. In *PLDI*, pp. 279–290, 1995.
8. Karim Esseghir. *Improving Data Locality for Caches*. Master's thesis, Rice University, 1993.
9. Roman Gareev, Tobias Grosser, and Michael Kruse. High-performance generalized tensor operations: A polyhedral approach. *ACM TACO*, 15(3):34:1–34:27, 2018.
10. Kazushige Goto and Robert A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM TOMS*, 34(3):12:1–12:25, 2008.
11. Sriram Krishnamoorthy, Muthu Baskaran, Uday Bondhugula, J. Ramanujam, Atanas Rountev, and P. Sadayappan. Effective automatic parallelization of stencil computations. In *PLDI*, pp. 235–244, 2007.
12. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. Efficient memory management for large language model serving with PagedAttention. In *SOSP*, pp. 611–626, 2023.
13. Young-Cheon Kwon, Suk Han Lee, Jaehoon Lee, et al. A 20nm 6GB Function-In-Memory DRAM, based on HBM2 with a 1.2TFLOPS programmable computing unit using bank-level parallelism, for machine learning applications. In *ISSCC*, pp. 350–352, 2021.
14. Monica S. Lam, Edward E. Rothberg, and Michael E. Wolf. The cache performance and optimizations of blocked algorithms. In *ASPLOS*, pp. 63–74, 1991.
15. Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. DRAMsim3: A cycle-accurate, thermal-capable DRAM simulator. *IEEE Computer Architecture Letters*, 19(2):106–109, 2020.
16. Sungdo Moon and Rafael H. Saavedra. Hyperblocking: A data reorganization method to eliminate cache conflicts in tiled loop nests. Technical Report *USC–CS–98–671*, University of Southern California, 1998.
17. Todd C. Mowry, Monica S. Lam, and Anoop Gupta. Design and evaluation of a compiler algorithm for prefetching. In *ASPLOS*, pp. 62–73, 1992.
18. Jaehyun Park, Jaewan Choi, Kwanhee Kyung, Michael Jaemin Kim, Yongsuk Kwon, Nam Sung Kim, and Jung Ho Ahn. AttAcc! Unleashing the power of PIM for batched transformer-based generative model inference. In *ASPLOS*, pp. 103–119, 2024.
19. Neungsoo Park, Bo Hong, and Viktor K. Prasanna. Tiling, block data layout, and memory hierarchy performance. *IEEE TPDS*, 14(7):640–654, 2003.
20. Gabriel Rivera and Chau-Wen Tseng. Data transformations for eliminating conflict misses. In *PLDI*, pp. 38–49, 1998.
21. Rafael H. Saavedra, Weihua Mao, Daeyeon Park, Jacqueline Chame, and Sungdo Moon. The combined effectiveness of unimodular transformations, tiling, and software prefetching. In *IPPS*, pp. 39–45, 1996.
22. Olivier Temam, Elana D. Granston, and William Jalby. To copy or not to copy: A compile-time technique for assessing when data copying should be used to eliminate cache conflicts. In *Supercomputing*, pp. 410–419, 1993.
23. Vijay Thakkar, Pradeep Ramani, Cris Cecka, et al. CUTLASS 3.x and CuTe: Hierarchical layouts for high-performance tensor linear algebra. `https://github.com/NVIDIA/cutlass`, 2023.
24. R. Clint Whaley and Jack J. Dongarra. Automatically tuned linear algebra software. In *SC*, pp. 1–27, 1998.
25. Michael E. Wolf and Monica S. Lam. A data locality optimizing algorithm. In *PLDI*, pp. 30–44, 1991.
26. Field G. Van Zee and Robert A. van de Geijn. BLIS: A framework for rapidly instantiating BLAS functionality. *ACM TOMS*, 41(3):14:1–14:33, 2015.
27. Keren Zhou, Mario Lezcano-Casado, Adam P. Goucher, Akhmed Rakhmati, Jeff Niu, Justin Lebar, Pawel Szczerbuk, Peter Bell, Phil Tillet, Thomas Raoux, and Zahi Moudallal. Linear layouts: Robust code generation of efficient tensor computation using $\mathbb{F}_ 2$. *arXiv preprint arXiv:2505.23819*, 2025.
