# Hyperblocking Revisited: Conflict-Free Layouts for Partitioned Memories

**Sungdo Moon** (`sungdo.moon@cyberperseus.com`)  
*PERSEUS, Co., Ltd.*  
*Modernizing and extending USC Technical Report USC--CS--98--671 (1998) • Artifact: [github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking)*  
November 2026

---

## Abstract

While hardware set associativity largely hid cache conflict misses on modern CPUs, AI accelerators have reintroduced the same pathology across banked, non-associative memories—including GPU shared memory, single-row-buffer DRAM banks, and software-managed scratchpads. In tiled tensor contractions, strided convolutions, and ragged Mixture-of-Experts (MoE) routing, power-of-two tile strides, strided overlapping index mappings, and asymmetric producer–consumer access patterns repeatedly map concurrent requests onto the same bank or open row. Existing remedies remain fragmented: array padding wastes local capacity and breaks wide vector alignment, fixed contiguous-bit XOR templates fail when store and load phases require disjoint address bits, and unconditional tile packing penalizes sparse dynamic batches. We revisit classical hyperblocking for direct-mapped caches and generalize it into an automated layout-synthesis framework for zero-associativity memory hierarchies. Lowering from a single target-parameterized workload representation, our compiler pass composes exact integer column Hermite Normal Form (HNF) compression for rank-deficient affine subscripts, joint minimum-sparsity binary XOR swizzle synthesis (with a zero-waste modular-rotation fallback for non-power-of-two bank counts) to resolve multi-pattern bank conflicts with minimal address arithmetic, and co-located DRAM row capsules for coupled quantized weights and scales. When data-dependent indexing precludes static transformation, an analytical streaming-multiprocessor (SM) wave crossover rule decides at runtime whether conflict-free packing amortizes its copy overhead, while automatically disabling transformations such as full-warp stage rotation when address arithmetic cost outweighs bank separation. Physical measurements across NVIDIA T4, A100, and H100 GPUs show that synthesized layouts eliminate residual shared-memory bank conflicts with lower instruction overhead than dense linear bit-swizzles, match hand-tuned CUTLASS 3.x Tensor Core throughput at equal tile geometry on H100 ($3.99\times$ over unswizzled execution), shrink strided-convolution workspaces by $1.88\times$, and accelerate end-to-end MoE layers by up to $2.34\times$ over eager PyTorch while matching grouped Triton (94.0% zero-shot selection accuracy across unseen models). Complementary cycle-accurate JEDEC HBM2 simulations and analytical scratchpad models further validate halved row-buffer misses and zero-waste conflict elimination on off-chip and mixed-radix memory tiers.

---

## 1. Introduction

Loop tiling is a foundational optimization across dense linear algebra, stencil computations, and deep-learning kernels, staging sub-tensors into fast local memories so operands are reused before eviction. On early direct-mapped CPU caches, however, power-of-two array strides routinely mapped distinct elements of a tile onto the same cache set, motivating classical conflict-elimination schemes such as array padding, block data layouts, and hyperblocking [25, 30, 34]. As general-purpose processors adopted 8- to 16-way set-associative caches alongside contiguous panel packing in high-performance BLAS libraries (GotoBLAS [17], BLIS [46]), severe conflict thrashing largely receded on host CPUs: once a strided submatrix is copied into a contiguous panel buffer, sequential streaming distributes accesses smoothly across associative cache sets. Modern AI accelerators have reversed this hardware trend. To maximize SRAM bitcell density, multi-port crossbar bandwidth, and energy efficiency under massive SIMD and tensor-core concurrency, GPUs and neural processing units (NPUs) omit associative tag directories and hardware replacement logic from their local memories—exposing 32-bank GPU shared memory (`SMEM`), multi-bank NPU DMA scratchpads (`SBUF`), and single-row-buffer HBM DRAM banks. In these memories, copying a tile into a contiguous buffer no longer guarantees conflict-free execution: intra-cycle SRAM bank routing and DRAM open-row sensing behave like direct-mapped containers, reviving the conflict and copy-versus-bypass trade-offs of direct-mapped caches in a far more parallel regime.

### Motivating Pathologies in AI Workloads and Limits of Point Fixes

Four recurring memory access patterns in modern AI workloads illustrate why isolated, hand-crafted layout fixes fall short:

1. **Conflicting write and read orders in on-chip scratchpads:** Matrix multiplication and attention kernels typically load a tile into shared memory row by row, then read it back column by column or in tiled sub-blocks. Adding padding columns avoids bank collisions, but wastes scarce scratchpad space—sometimes reducing pipeline depth or occupancy—and breaks wide vector alignment. Bitwise XOR swizzling avoids padding, yet fixed template libraries [39] only XOR a single contiguous slice of address bits, leaving residual bank conflicts when the write and read patterns depend on non-adjacent address bits. General linear bit-swizzles [47, 48] remove that restriction on power-of-two bank counts, but add extra address-calculation instructions unless kept sparse, and bitwise XORs do not work when a scratchpad has a non-power-of-two number of banks.
2. **Strided and overlapping array accesses:** Strided convolutions and stencil loops step through input tensors at non-unit intervals while reusing overlapping elements across neighboring windows. Expanding every window into a duplicated matrix (`Im2Col`) multiplies intermediate memory footprint and off-chip read traffic, whereas naive stride compression can miss accessed elements when multiple loop indices combine into the same tensor dimension.
3. **Paired streams thrashing DRAM row buffers:** Quantized large language model (LLM) decoding reads compact low-bit weights together with separate per-group scale factors at every step. Storing weights and scales in separate arrays either triggers repeated row-buffer misses as accesses alternate between different DRAM rows or wastes space when each array is padded independently to row boundaries, hurting throughput especially on in-order queues.
4. **Unpredictable batch sizes in Mixture-of-Experts (MoE) routing:** In MoE layers, tokens are routed dynamically to experts at runtime, so one expert may receive only a handful of tokens while another receives hundreds, and indirect index arrays prevent static compile-time layout analysis. Repacking inputs into a conflict-free layout for every expert wastes copy time on lightly loaded experts, whereas never repacking leaves heavily loaded experts bottlenecked by uncoalesced reads and bank conflicts—and the batch size where repacking begins to pay off shifts across GPU generations and expert dimensions.

### Revisiting Classical Hyperblocking

In technical report `USC-CS-98-671`, Moon and Saavedra [30] captured the fundamental balance between tile aspect ratio, working-set footprint, and conflict misses on direct-mapped CPU caches through an analytical miss-ratio model and hyperarray blocking. Translating that framework to modern banked accelerator memories, however, revealed four structural gaps summarized in Table 1: the original rational column-subset inversion fails when dependent loop indices combine into a subscript; the blocked loop nests in [30] mixed tile and element bounds; whole-matrix dummy arrays wasted 25%–50% capacity; and multi-reference self-aliasing (such as in-place LU factorization and stencil skewing) remained unhandled without per-buffer bank-offset isolation.

**Table 1: Original 1998 Hyperblocking ([30]) vs. This Work's Unified Compiler Formulation (`hb_compiler.py`).**

| Dimension | Original Formulation [30] (1998) | Unified Compiler Pass (`hb_compiler.py`) |
| :--- | :--- | :--- |
| **Target memory** | Direct-mapped L1 CPU cache | Banked and row-buffered local memories (ZAPMs, Sec. 3.2): GPU shared memory (`SMEM`), DRAM row buffers, NPU scratchpad (`SBUF`) |
| **Cost model** | Analytical miss-rate model (Moon and Saavedra [30]) | Hardware-calibrated tile cost model (Sec. 3.3) with zero-shot streaming-multiprocessor (SM) wave transfer (Sec. 3.4) |
| **Lattice compression** | Partial-column rational inversion (breaks off-image and on dependent columns) | Full-matrix integer Hermite Normal Form (HNF) compression with invariant hoisting and deduplicated write-back |
| **Cross-array isolation** | Whole-matrix copy + 25–50% dummy padding | Zero-waste phase rotation, bounded active-panel packing, or offline DRAM capsules |
| **Multi-ref / swizzling** | Unhandled self-aliasing / SOR skew | Joint minimum-gate bitwise XOR (`GF(2)`) swizzles, Hopper Tensor Memory Accelerator (`TMA`) descriptors, and modular rotation |

### Unified Compiler Contribution and Evidence Separation

This work advances **one primary systems contribution**: *automated conflict-free layout synthesis across banked accelerator memories through a single compiler-facing representation (`ZAPMTarget` and `WorkloadSpec` in `sim/hb_compiler.py`)*. Rather than treating algebraic lattice repairs, shared-memory XOR swizzling, DRAM capsule packing, NPU modular rotation, and dynamic MoE cutoffs as disconnected mechanisms, `hb_compiler.py` ingests one structured specification and lowers every supported tier into C++/CUDA primitives (`sim/generated_hb_kernels.cuh`):

- **Exact Integer Compression:** Full-matrix right-unimodular column Hermite Normal Form (HNF) with invariant hoisting and deduplicated write-back for affine array subscripts with strides or linear dependencies across loop indices.
- **Minimal Address-ALU Bank Synthesis:** Joint minimum-gate bitwise XOR swizzles (linear maps over the binary field $\mathbb{F}_ 2$) and NVIDIA Hopper Tensor Memory Accelerator (`TMA`) descriptor lowering for power-of-two `SMEM`, automatic suppression of counterproductive full-warp cross-stage rotation, and zero-waste modular rotation for odd-radix scratchpads.
- **Co-Located Row Capsules & Ragged Fallback:** Static 1 KB DRAM capsules co-locating quantized weights and group scales, plus `NON_AFFINE_INDEX` detection routing ragged Mixture-of-Experts (MoE) gathers to a frozen-parameter SM-wave threshold.

Because only NVIDIA GPUs (**T4 `sm_75`**, **A100 PCIe `sm_80`**, and **H100 HBM3 `sm_90a`**) are measured on physical silicon in this study, our primary empirical validation evaluates GPU `SMEM`/`TMA` kernels, HNF convolution, and end-to-end MoE layers against both matched controls and production libraries (`CUTLASS 3.x`, autotuned `Triton`, `FlashAttention-2`, `cuDNN`, `Marlin`, `cuBLAS`). Cycle-accurate JEDEC HBM2 `DRAMsim3` replay and analytical neural-processing-unit (NPU) and processing-in-memory (PIM) models serve strictly as secondary simulation validation of the same compiler representation. Table 2 explicitly classifies the evidence tier, platform, baselines, findings, and limitations of every claim in this study.

**Table 2: Master Evidence Matrix Across All Claims in This Work (Strictly Separating Physical Silicon, Simulator, Trace, and Projected Claims).**

| Claim & Pass | Evidence Type | Hardware / Sim | Matched & Prod. Baselines | Key Finding & Explicit Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **Joint min-gate XOR & Hopper `TMA`** (Sec. 4, 5.1) | **[Physical GPU]** (Primary) + **[Analytical / Trace]** | T4, A100, H100; `ncu` (Nsight Compute), `cuobjdump` | `Unpad`, `Pad72`, `CuTe<3,2,3>`/`<3,2,7>`, `CUTLASS 3.x`, `Triton`, `FA-2` (`FlashAttention-2`), `cuDNN` | 0/0 conflicts; -30% `LOP3` (3-input logic ops); **516.8 TF** two-warpgroup `TMA` ($3.99\times$ `NONE`, matches `CUTLASS 128x128`; $0.69\times$ `cuBLAS`). *Limit:* lacks warp-spec. cluster scheduling; `FA-2`/`cuDNN` lead single-warpgroup Attn. |
| **Cross-stage phase rotation** (Sec. 4.3, 5.1) | **[Physical GPU]** (Neg. Result on Full Warp) | A100, H100; `Exp 1C`, `5`, `6A`, `6B` | Static XOR / `TMA` (no rotation); 32 B sub-beat baseline | Sub-beat strides ($\le$ bank width) speed up $1.12\times$ to $1.15\times$; **full-warp rotation hurts (-3.2% to -19.1%)** via inner-loop ALU. *Limit:* compiler disables rotation above bank width. |
| **Column-HNF lattice compression** (Sec. 4.1, 6.4) | **[Physical GPU]** + Self-Test | T4, A100, H100 (`Exp 7`); `ncu` | `Im2Col`, `direct_unswz`, `im2col_cublas` | **1.88x** smaller workspace (17 vs. 32 MiB), **1.58x–2.10x** faster pack, -31.6% DRAM rd. *Limit:* in-loop HNF ALU puts `hnf_gf2` at $0.68\times$ to $0.95\times$ `im2col_cublas`. |
| **Frozen SM-wave cutoff & E2E Decoder+MoE** (Sec. 3.4, 6.4) | **[Physical GPU]** + Collective Replay | T4, A100, H100 (`Exp 4/4B/6C/6D/8`) | Fixed thresh., leave-one-out (`LOO`), `PyTorch` eager, grouped `Triton`, `cuBLAS` | **282/300 (94.0%)** zero-shot transfer; `Exp 8` **1.65x–2.34x** vs. `PyTorch`, **0.95x–1.09x** vs. `Triton`. *Limit:* A100 secondary wave inflection (57.9% tail point); `T4 Exp 8` trails at batch $\ge 128$. |
| **Cold-L2 `INT4` W4A16 capsules** (Sec. 5.2, App. B) | **[Physical GPU]** + **[DRAMsim3 HBM2 Model]** | T4, A100, H100 (`Exp 3`); `DRAMsim3` | `Separate`, `Marlin-SIMT`, `Wave-BDL`, official `Marlin`, `int4pack` | GPU SIMT **+11.4%–12.0%** (-12.2% L1 sec.); HBM2 -9.9% alloc., +6.8 pp `FIFO` (first-in first-out). *Limit:* SIMT capsule (596.8 GB/s) trails Tensor Core `int4pack` (1275.3 GB/s); HBM2 first-ready (`FR-FCFS`) within 1.4 pp of Wave-BDL. |
| **Mixed-radix modular rotation & HBM-PIM / NPU** | **[NPU / PIM Projection]** + **[Analytical / Trace]** | Analytical model; NPU 12–48 banks; 64-rank expert parallel (`EP64`) | Coprime pad (up to 8.57% waste), pure XOR, NPU unpacked/pad | Modular rotation hits zero bank conflicts at 0% waste; $1.33\times$ modeled `EP64` barrier gain. *Limit:* **unmeasured on NPU/HBM-PIM silicon**; HBM3e not directly simulated. |

---

## 2. Related Work

**Padding, Block Data Layouts, and Panel Packing.** Rivera and Tseng [34] eliminated cache conflicts via array padding at the cost of capacity inflation and vector misalignment. Nonlinear Morton layouts [6] and Block Data Layouts (BDL) [33] remove single-array self-interference, while PHiPAC [2], ATLAS [43], GotoBLAS [17], and BLIS [46] bound temporary packing scratchpads to active matrix panels. Our work extends multi-array isolation into coupled DRAM row capsules and conflict-free SRAM swizzles.

**Polyhedral Compilation and Analytical Tile Models.** Polyhedral storage compression frameworks [4, 12, 26, 28, 44], diamond stencil tiling [1, 22], MLIR `linalg.pack` lowering [3, 16], and search-based autotuners (TVM [7]) address unimodular lattice transformations and cache blocking. Extending classic and modern analytical tile selectors [8, 13, 25, 29, 31, 45], our compiler cost model isolates sub-bank serialization penalties and dynamic MoE repack thresholds, while `hb_compiler.py` applies full-matrix right-unimodular column HNF to rank-deficient GPU reductions.

**GPU Swizzles, Tensor Cores, and Memory Systems.** Volkov and Demmel [41], `CuTe` [39], Triton [40, 48], FlashAttention-2/3 [11, 36], ThunderKittens [38], Hexcute [47], and Horga et al. [18] analyze or synthesize conflict-free GPU SRAM maps and `TMA`+`wgmma` (Hopper warpgroup matrix multiply-accumulate) schedules [5]. We provide a granular comparison against these systems in Section 4.4. On off-chip and MoE workloads, `HBM-PIM` [24, 32], PATTON [21], RH+ [20], Marlin [14], and ExactMoE [35] optimize weights or KV layouts in separate allocations, whereas MegaBlocks [15], Mixtral [19], DeepSeekMoE [10], BuddyMoE [42], RaMP [37], and Cui et al. [9] execute ragged expert routing where dynamic token loads cross the repack break-even threshold.

---

## 3. Cost Model for Partitioned Memories

### 3.1 The 1998 $CCM^{\ast}$ Formulation [Analytical / Trace]

For an $N \times N$ tiled matrix multiplication $C[i,j] \mathrel{+}= A[i,k] \cdot B[k,j]$ on a direct-mapped cache of $C$ words ($b$-word lines) with tile extents $(T_ j, T_ k)$, Moon and Saavedra [30] normalized analytical conflict-free cache misses, $CCM = (1/b)(1/T_ j + 1/T_ k + (T_ j + T_ k)/C)$, against the square-tile optimum $T_ j = T_ k = \sqrt{C}$ ($CCM_ {\mathrm{ideal}} = 4/(b\sqrt{C}){}$) using tile eccentricity $\varepsilon \equiv \max(T_ j, T_ k)/\min(T_ j, T_ k) \ge 1$ and inverse relative working set $\rho \equiv C/(T_ j T_ k) \ge 1$:

$$
CCM^{\ast}(\varepsilon, \rho) \equiv \frac{CCM}{CCM_ {\mathrm{ideal}}} = \frac{(\varepsilon+1)(\rho+1)}{4\sqrt{\varepsilon\rho}} \ge 1 \qquad \text{(1)}
$$

Figure 1(a) plots Eq. (1) across $C=1024, b=4, N \in [128, 512]$: baseline tiling policies from Esseghir [13], Lam–Rothberg–Wolf [25], and Coleman–McKinley [8] suffer conflict spikes up to $CCM^{\ast} = 8.03$ at power-of-two strides, whereas 1998 hyperblocking holds $CCM^{\ast} = 1.250$ across all $N$ via 25% dummy-array padding.

### 3.2 Zero-Associativity Partitioned Memory (ZAPM)

**Definition 1 (Zero-Associativity Partitioned Memory).** A *Zero-Associativity Partitioned Memory* $\mathrm{ZAPM}(B, w, g, S_ {\mathrm{cap}})$ is a local memory tier of capacity $S_ {\mathrm{cap}}$ partitioned into $B$ non-associative physical containers (cache sets, SRAM banks, or DRAM row buffers) of word width $w$ bytes backed by a store of line width $g$ words. Under a concurrent request group issuing $d$ distinct container-slot requests where $D_ b$ requests map to container $b$, execution incurs $W = \max_ {0 \le b \lt B} D_ b$ serialized wavefronts against the conflict-free lower bound $W^{\ast} = \lceil d / B \rceil$, with serialization penalty $\kappa \equiv W / W^{\ast} \ge 1$.

When layout padding reserves a fraction $\omega \in [0, 1)$ of capacity, the effective inverse working set becomes $\rho_ {\mathrm{eff}} = \rho/(1-\omega)$. Physical ZAPMs diverge in *state retention*: GPU `SMEM` and NPU `SBUF` perform **stateless intra-cycle crossbar arbitration** (conflicts depend solely on simultaneous beat addresses), whereas direct-mapped CPU caches and DRAM row buffers perform **stateful temporal tag retention** (eviction policies such as First-Ready First-Come-First-Served, `FR-FCFS`, versus `FIFO` matter alongside address layout).

![Figure 1: Analytical 1998 CCM* Surface and Extended Heuristic Cost Surface J*](figures/fig1_unified_contour.png)

**Figure 1:** **[Analytical / Trace]** Analytical model surfaces (diagnostic curves, not silicon measurements): **(a)** 1998 $CCM^{\ast}(\varepsilon, \rho)$ contours vs. tile eccentricity $\varepsilon$ ($C=1024, b=4, N \in [128, 512]$). **(b)** Extended heuristic cost surface $\mathcal{J}^{\ast}(\varepsilon, \kappa)$ ($\rho=1$, reference off-chip/local hardware weights $\alpha_ {\mathrm{mem}}=\alpha_ {\mathrm{sram}}=1$): on $128 \times 128 \times 32$, `Unpadded power-of-two (PoT)` sits at $\kappa=8$ ($\mathcal{J}^{\ast}=4.50$; $3.54$ under H100 $\alpha_ {\mathrm{sram}}=0.58$), `Aligned Pad` at $\kappa=4$ ($\mathcal{J}^{\ast}=2.51$), `1998 Dummy HT` (original dummy-padded hyperblocking) at $\kappa=1$ with 25% waste ($\mathcal{J}^{\ast}=1.09$), and `Generalized HT` at $\mathcal{J}^{\ast}=1.00$.

### 3.3 Heuristic Cost Functional $\mathcal{J}^{\ast}$ and Dynamic Cutoff

Consider a contraction tile with output extents $(T_ m, T_ n)$, reduction depth $T_ k$, circular pipeline stage count $S$, eccentricity $\varepsilon$, and padding waste $\omega$. Normalized backing-memory traffic $\Phi(\varepsilon, \rho_ {\mathrm{eff}}) \ge 1$ equals $\Phi_ {\mathrm{area}} = \frac{\varepsilon+1}{2\sqrt{\varepsilon}}\sqrt{\rho_ {\mathrm{eff}}}$ under single-stage capacity bounds ($T_ m T_ n w \le S_ {\mathrm{cap}}(1-\omega)/\rho{}$) and $\Phi_ {\mathrm{perim}} = \frac{(\varepsilon+1)^2}{4\varepsilon}\rho_ {\mathrm{eff}}$ under circular perimeter bounds ($S T_ k(T_ m+T_ n)w \le S_ {\mathrm{cap}}(1-\omega)/\rho{}$). Weighting off-chip traffic against local serialization by hardware weights $(\alpha_ {\mathrm{mem}}, \alpha_ {\mathrm{sram}})$ and amortized packing overhead $\eta_ {\mathrm{copy}} \ge 0$ gives the compact *engineering heuristic*:

$$
\mathcal{J}^{\ast}(\varepsilon, \rho_ {\mathrm{eff}}, \kappa, \eta_ {\mathrm{copy}}) = \frac{\alpha_ {\mathrm{mem}}\Phi(\varepsilon, \rho_ {\mathrm{eff}}) + \alpha_ {\mathrm{sram}}\kappa + \eta_ {\mathrm{copy}}}{\alpha_ {\mathrm{mem}} + \alpha_ {\mathrm{sram}}} \ge 1 \qquad \text{(2)}
$$

We emphasize that Eq. (2) is *not* claimed as an ab initio microarchitectural cycle simulator like TileMind [45] or TileSight [29]; rather, it fixes tile geometry via $\Phi$, isolates layout penalties $(\omega, \kappa, \eta_ {\mathrm{copy}})$, and motivates the functional form of the dynamic MoE dispatch gate:

**Proposition 1 (Affine Dynamic Packing Cutoff $M_ {\mathrm{crit}}$).** Consider an expert receiving $M_ e$ tokens whose kernel-launch and packing setup adds a fixed time cost $c_ 0 \gt 0$, while conflict-free hyperblocking yields a net per-token time saving $s$ over unpacked execution, so the total latency difference follows $\Delta T(M_ e) \equiv T_ {\mathrm{HB}}(M_ e) - T_ {\mathrm{unp}}(M_ e) \approx c_ 0 - s M_ e$. When $s \gt 0$ (otherwise $M_ {\mathrm{crit}} = +\infty$), hyperblocking improves total execution time ($\Delta T(M_ e) \lt 0{}$) if and only if

$$
M_ e \ge M_ {\mathrm{crit}} \equiv \left\lfloor \frac{c_ 0}{s} \right\rfloor + 1 \qquad \text{(3)}
$$

### 3.4 Frozen-Parameter Cross-Model Transfer, Multi-Tile Selection, and Sensitivity [Physical GPU]

Normalizing $\alpha_ {\mathrm{mem}} \equiv 1.0$, isolated `Exp 1A` `A_stage` conflict probes measuring 8-way slowdown ratios of $3.42\times$ to $3.59\times$ yield $\alpha_ {\mathrm{sram}} = 0.59$ (T4), 0.53 (A100 PCIe), and 0.58 (H100). Fitting total latency $\Delta T(M_ e)$ rather than per-token $\Delta T(M_ e)/M_ e$ preserves homoskedastic variance across $M_ e$. Consider a MoE layer with $E$ experts, hidden input width $K$, expert output width $N$ (tiled into 64-column blocks), and GPU SM count $N_ {\mathrm{SM}}$. To evaluate genuine *out-of-distribution generalization*, we freeze $\hat{M}_ {\mathrm{crit}}^{\mathrm{train}}$ calibrated solely on *one* synthetic source workload (`Train_E8_K1024_N512`, with $E_ {\mathrm{train}}=8, N_ {\mathrm{train}}=512$ at non-endpoint anchors $M_ e \in \lbrace 16, 64, 256 \rbrace$) and predict cutoffs for unseen MoE architectures $(E', N')$ zero-shot via the SM-wave under-fill factor $u(E,N) = \max(1,\enspace N_ {\mathrm{SM}} / (E \lceil N/64 \rceil))$:

$$
\hat{M}_ {\mathrm{crit}}(E', N') = \max\left(8,\enspace \mathrm{round}\left(\hat{M}_ {\mathrm{crit}}^{\mathrm{train}} \cdot \frac{u(E', N')}{u(E_ {\mathrm{train}}, N_ {\mathrm{train}})}\right)\right) \qquad \text{(4)}
$$

**Table 3: [Physical GPU] Within-Family Calibration (63 Held-Out Points) and Frozen-Parameter Zero-Shot Cross-Model Transfer (300 Unseen Points Across `Qwen`, `DeepSeek`, `Mixtral`, and `WideFFN`; $\hat{M}_ {\mathrm{tr}} \equiv \hat{M}_ {\mathrm{crit}}^{\mathrm{train}}$, Emp. = Empirical Oracle Cutoff, CI = 95% Wilson Confidence Interval).**

| Protocol / Device | $\alpha_ {\mathrm{sram}}$ | $\hat{M}_ {\mathrm{crit}}$ | Emp. | Acc. | Regret (Mean / p95 / Max) | vs. cuBLAS | Unseen / Scope |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| **Within-family 3-anchor ($M_ e \in \lbrace 8, 16, 1024 \rbrace$ on synthetic $E=8, N=128$; 21 held-out/GPU):** | | | | | | | |
| GPU `sm_75` (T4) | 0.59 | 69 | 56 | 18/21 (85.7%) | 0.51% / -- / 25.4% | -- | 40 SMs (`Exp 4`) |
| GPU `sm_80` (A100) | 0.53 | 661 | 384 | 20/21 (95.2%) | 0.62% / -- / 11.6% | -- | 108 SMs (`Exp 4`) |
| GPU `sm_90a` (H100) | 0.58 | 291 | 320 | 20/21 (95.2%) | 0.02% / -- / 0.2% | -- | 132 SMs (`Exp 4`) |
| **3-GPU Combined** | -- | -- | -- | **58/63 (92.1%)** | **0.38%** mean | -- | vs. Fixed 48/63 (3.0%) / leave-one-out 42/63 (7.9%) |
| **Frozen-parameter zero-shot cross-model (`Train_E8_K1024_N512` $\lbrace 16, 64, 256 \rbrace \to$ 4 unseen LLMs $\times 15\enspace M_ e$):** | | | | | | | |
| T4 `FP32` ($\hat{M}_ {\mathrm{tr}}=47$) | 0.59 | 47 | 48 | **60/60** (100%) | 0.00% / 0.00% / 0.00% | $0.731\times$ | 95% CI $[94.0, 100]$% (`Exp 4B`) |
| A100 `FP32` ($\hat{M}_ {\mathrm{tr}}=202$) | 0.53 | 120 | 64–128 | 48/60 (80.0%) | 4.32% / -- / 57.9% | **$1.042\times$** | 95% CI $[68.2, 88.2]$% (`Exp 4B`) |
| H100 `FP32` ($\hat{M}_ {\mathrm{tr}}=114$) | 0.58 | 55–57 | 64–96 | **54/60** (90.0%) | 0.70% / -- / 18.9% | $0.732\times$ | 95% CI $[79.9, 95.3]$% (`Exp 4B`) |
| **FP32 3-GPU Subtotal** | -- | -- | -- | **162/180 (90.0%)** | **1.67%** / 10.77% / 57.9% | -- | Median/p90: 0.00%, p99: 30.89% |
| **All 300 Unseen (FP32+16)** | -- | $\lt 8$ | $\lt 8$ | **282/300 (94.0%)** | **1.00%** / **1.79%** / 57.9% | $0.75\times$ to $0.86\times$ | 95% CI $[90.7, 96.2]$%; `FP16` 120/120 |

Table 3 summarizes four empirical findings (detailed in Appendix B, Table 13):

1. **Within-family & multi-tile choice (`Exp 4`, $\lbrace 16 \times 64, 64 \times 64, 128 \times 128 \rbrace$):** SM-wave quantization shifts crossovers across GPUs (56, 384, 320). Across all 24 shapes per GPU, $128 \times 128$ full padding wins 0/24 shapes on A100 and H100 (averaging $4.46\times$ and $3.17\times$ slower than best) and only 2/24 on T4 ($2.43\times$ slower on average). Switching between unpacked $16 \times 64$ and packed $64 \times 64$ via $\hat{M}_ {\mathrm{crit}}$ incurs just **1.86% (T4), 0.52% (A100), and 0.01% (H100)** mean regret against the full 3-tile (and 5-variant) oracle.
2. **Zero-shot cross-model accuracy & regret quantiles (`Exp 4B` / `6D`):** Evaluated zero-shot on `Qwen_E8_K2048_N1408`, `DeepSeek_E16_K2048_N768` [10], `Mixtral_E8_K4096_N1024` [19], and `WideFFN_E4_K1536_N2048`, Eq. (4) achieves **282/300 (94.0%)** accuracy (1.00% mean, 0.00% median/p90, 1.79% p95, 27.25% p99, 57.94% max regret; vs. 92.0% naive unscaled transfer) and 162/180 (90.0%) on `FP32` alone. Compared against batched/grouped `cuBLAS` on these single-expert GEMMs, the selected kernel reaches geometric-mean speedups of $1.042\times$ (A100 `FP32`, up to $2.58\times$ at small $M_ e$), $0.731\times$ (T4), $0.732\times$ (H100 `FP32`), and $0.754\times$ to $0.863\times$ (`FP16` H100/A100).
3. **Anchor stability & threshold sensitivity:** Sweeping all $\binom{6}{3}=20$ non-endpoint triples from $\lbrace 16, 24, 32, 64, 128, 256 \rbrace$ maintains 91.40% $\pm$ 1.76% accuracy (1.32% mean regret). Scaling $\hat{M}_ {\mathrm{crit}}$ by a multiplicative perturbation factor $\gamma \in [0.50, 2.00]$ shows graceful degradation under conservative under-estimation ($\gamma \in [0.75, 0.90]$ yields 91.3%–94.0% accuracy, 1.00%–1.39% mean regret), whereas over-estimating by $\gamma \ge 1.10$ without clamping `FP16` Tensor-Core dispatch flips $M_ e=8$ off packed matrix multiply-accumulate (`MMA`) and spikes tail regret to 383.8% (Table 13).
4. **Routing skew invariance & secondary wave limit:** Under synthetic Zipf token-routing skew ($s_ {\mathrm{zipf}} \in \lbrace 0.0, 0.5, 1.0, 1.5 \rbrace$), oracle regret remains 1.32%, 0.26%, 4.92%, 2.08%. A secondary wave inflection on A100 where $64 \times 64$ dips at $M_ e \in \lbrace 64, 128 \rbrace$ causes the 57.94% max point regret and represents an explicit limit of linear Eq. (3).

---

## 4. Index Compression, Synthesis, and Unified Compiler Pass

### 4.1 Column-HNF Compression for Non-Unimodular References

Consider an $m$-dimensional array subscript $\vec{f}(\vec{p}) = H\vec{p} + \vec{c}$ indexed by a $d$-dimensional integer loop vector $\vec{p} \in \mathbb{Z}^d$, with integer stride matrix $H \in \mathbb{Z}^{m \times d}$ of rank $r \le \min(m,d)$ and constant offset vector $\vec{c} \in \mathbb{Z}^m$. When $H$ has non-unit strides or dependent columns ($r \lt d$), naive column-subset inversion [30] fails off-lattice and silently drops index combinations reachable via dependent columns (proof and 1998 errata appear in Appendix A). Instead, `hb_compiler.py` applies *full-matrix right-unimodular column Hermite Normal Form* (HNF) [12, 26, 28] using a unimodular integer change-of-basis matrix $U \in \mathbb{Z}^{d \times d}$ ($|\det U|=1$, guaranteeing an integer inverse $U^{-1}$):

$$
H U = \left[\Lambda \enspace \mathbf{0}_ {m \times (d-r)}\right], \qquad |\det U| = 1,\quad \Lambda \in \mathbb{Z}^{m \times r},\quad Q \equiv (U^{-1})_ {0..r-1,:} \in \mathbb{Z}^{r \times d} \qquad \text{(5)}
$$

Here $\Lambda$ is the compressed lower-triangular basis matrix and $Q$ holds the first $r$ rows of $U^{-1}$. Setting integer packed coordinates $\vec{q} = Q\vec{p} \in \mathbb{Z}^r$ yields $H\vec{p} = (HU)(U^{-1}\vec{p}) = \Lambda\vec{q}$, absorbing the entire lattice dilation into prologue/epilogue gather/scatter $\vec{q} \mapsto \Lambda\vec{q}$ in exact bijection with the reachable subscript lattice $\Lambda\mathbb{Z}^r$. When $r \lt d$, multiple iterations share each constant-index reuse group; the prologue loads each distinct active compressed key $\vec{q}$ once from $A[\Lambda\vec{q}]$, inner compute updates the compressed hyperblocked buffer $H_ {\mathrm{blk}}[\vec{q}]$, and the epilogue issues a single deduplicated write-back per $\vec{q}$. On strided 1D convolution $X[b, 4h_ o + 6t, c]$ (`Exp 7`, $H=[4,6]$, $d=2$ indices $(h_ o, t)$, rank $r=1$), Eq. (5) computes $\Lambda=[2]$, $Q=[2,3]$, and unimodular factor ($|\det U|=1$):

$$
U = \begin{bmatrix} -1 & 3 \cr 1 & -2 \end{bmatrix}
$$

mapping all $64 \times 4 = 256$ output-filter offsets onto 134 unique contiguous compressed rows (0 dropped odd combinations, $1.88\times$ smaller buffer than replicated `Im2Col`).

### 4.2 Intra-Tile Binary Field and Mixed-Radix Bank Synthesis

Let a scratchpad have $B = 2^\beta$ banks ($\beta=5$ on 32-bank GPU `SMEM`) and aligned vector access width $V = 2^v$ words spanning low address bits $[0..v-1]$, and let $\mathbb{F}_ 2 = \lbrace 0, 1 \rbrace$ denote the binary field under bitwise XOR ($\oplus$). Given word address $a$ with bank-selector bits at positions $[v..\beta-1]$ and $n_ s$ higher source address bits $s(a)$ at positions $\ge \beta$, any $(\beta-v) \times n_ s$ binary matrix $F$ over $\mathbb{F}_ 2$ defines a zero-padding ($\omega=0$) self-inverse permutation:

$$
\mathcal{L}_ F(a) = a \oplus \bigl((F \cdot s(a)) \ll v\bigr), \qquad \mathcal{L}_ F(\mathcal{L}_ F(a)) = a \qquad \text{(6)}
$$

Here the nonzero entry count $\mathrm{nnz}(F)$ measures how many source bits must be XORed per bank bit, directly governing address-arithmetic instruction count.

**Theorem 1 (Joint Conflict-Free Synthesis over $\mathbb{F}_ 2$ and $\mathcal{L}_ {\mathrm{mod}}$ Fallback).** Let access pattern $X$ map warp lane bits linearly over $\mathbb{F}_ 2$ into an address subspace $U_ X$ ($d = 2^{\dim U_ X}$ distinct word addresses), with vector-aligned subspace $U_ X^{(0)} = \lbrace u \in U_ X : u_ {[0..v-1]} = 0 \rbrace$ of dimension $r_ 0$, sub-vector bit rank $v_ X \equiv \dim U_ X - r_ 0 \in [0, v]$, and bank/high bit projections $(L_ X, H_ X)$ on $U_ X^{(0)}$. Assume $v_ X = v$ (otherwise align width relaxes to $v \gets v_ X$). Then $X$ is conflict-free ($\kappa_ X = W/W^{\ast} = 1$ against $W^{\ast} = \lceil d/B \rceil$) under $\mathcal{L}_ F$ iff $M_ F \equiv L_ X \oplus F H_ X$ on $U_ X^{(0)}$ satisfies:

1. **(Injective, $r_ 0 \le \beta - v$):** $M_ F u \neq 0$ for all nonzero $u \in U_ X^{(0)}$ ($\mathrm{rank}(M_ F) = r_ 0{}$);
2. **(Surjective, $r_ 0 \gt \beta - v$):** $\mathrm{rank}(M_ F) = \beta - v$.

Across multiple patterns $\lbrace X_ 1, \dots, X_ P \rbrace$, minimizing $\mathrm{nnz}(F)$ subject to (1) on injective patterns and (2) on surjective patterns synthesizes sparse swizzles. For non-power-of-two bank counts $B = 2^\beta q$ ($q \gt 1$ odd, e.g., NPU scratchpads), binary XORs cannot wrap cleanly across odd factors $q$; the solver instead emits a modular affine rotation at row $r$, column $c$, stage $s$, and leading row stride $\mathrm{ld}$: $\mathcal{L}_ {\mathrm{mod}}(r, c; s) = \bigl(r(\mathrm{ld} + \delta_ {\mathrm{row}}) + c + s\delta_ {\mathrm{stage}}\bigr) \bmod S_ {\mathrm{cap}}$ inside a circular buffer divisible by $B$, selecting $V$-aligned skew/stage offsets $(\delta_ {\mathrm{row}}, \delta_ {\mathrm{stage}})$ with $\gcd(\mathrm{ld}+\delta_ {\mathrm{row}}, B) = \gcd(B, V)$ at $\omega = 0$%.

*Proof.* The $2^{r_ 0+v_ X}$ addresses partition into $2^{v_ X}$ disjoint cosets modulo $2^v$ because $\mathcal{L}_ F$ fixes bits $[0..v-1]$. Within each coset, two addresses $a$ and $a'$ hit the same bank iff $u = a \oplus a' \in U_ X^{(0)}$ satisfies $M_ F u = 0$, yielding uniform multiplicity $W = 2^{r_ 0 - \mathrm{rank}(M_ F)}$ against $W^{\ast} = 2^{\max(0,\enspace r_ 0 + v_ X - \beta)}$. When $v_ X = v$, $\kappa_ X = 1 \iff \mathrm{rank}(M_ F) = \min(r_ 0, \beta-v)$, proving (1)–(2); when $v_ X \lt v$ and $r_ 0 \gt \beta-v$, no $\mathcal{L}_ F$ reaches $W^{\ast}$ without lowering $v \gets v_ X$. Exhaustive pure-Python search over all $2^{3 \times 4} = 4{,}096$ split-bit masks takes 6.87 ms (0.79 ms on canonical 3-bit FP16 `TMA`). $\square$

### 4.3 Eliminating Dummy Arrays via Circular Bank-Phase Rotation

To eliminate the 25%–50% dummy padding of [30], only active tiles ($O(S_ {\mathrm{cap}}){}$) reside in circular scratchpads. When $R$ concurrently live buffers ($r \in \lbrace 0, \dots, R-1 \rbrace$) each span $w_ {\mathrm{slice}}$ consecutive banks with total footprint $R w_ {\mathrm{slice}} \le B$, each buffer receives a $V$-aligned modular bank offset:

$$
\mathrm{base}(r) = (r\delta_ 0) \bmod B,\quad \min\bigl((\mathrm{base}(r)-\mathrm{base}(r'))\bmod B,\enspace (\mathrm{base}(r')-\mathrm{base}(r))\bmod B\bigr) \ge w_ {\mathrm{slice}} \qquad \text{(7)}
$$

for all $0 \le r \lt r' \lt R$, with $V \mid \delta_ 0$. When $R w_ {\mathrm{slice}} \gt B$ (full-warp pipelines such as 3-stage $128 \times 128$ GEMM where each stage already spans all $B=32$ banks), cross-stage rotation is disabled by the compiler because extra SMEM address arithmetic degrades silicon throughput (Section 5.1).

### 4.4 Unified Compiler Workflow and Comparison Against Modern Layout Systems

In `sim/hb_compiler.py`, `compile_workload(spec: WorkloadSpec, target: ZAPMTarget)` provides a single entry point unifying every tier of this paper before emitting `sim/generated_hb_kernels.cuh`. Table 4 answers five key design questions comparing `hb_compiler.py` against modern layout systems, writing `LOP3` for NVIDIA's 3-input bitwise logic instruction that executes SMEM XOR swizzles.

**Table 4: Exact Input, Output, Failure/Fallback Behavior, Expressibility Boundary, and Measured Overhead vs. Modern Layout Systems.**

| System | Exact Input | Exact Output | Failure / Fallback Mode | Expressibility vs. Ours | Compile / Runtime Cost |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CuTe Swizzle<B,M,S>`** [39] | Manual 3-tuple $(B,M,S)$ on pow-2 SMEM tile | XOR $a \oplus ((a \gg (M+S) \mathbin{\mathrm{AND}} \mathrm{msk}) \ll M)$ | None automatic; silent conflicts if patterns split bits | Subset on pow-2 ($B=32$): misses split bits $\lbrace 5, 9, 10, 11 \rbrace$; no odd $B$ / HNF | 0 ms solve; low ALU when slice matches |
| **`Triton Linear Layouts` / `Hexcute`** [47, 48] | MLIR layout map on pow-2 hardware axes | General $\mathbb{F}_ 2$ basis conversion across layouts | Out-of-scope on non-pow-2 $B$ or non-affine indices | **Equivalent** on pow-2 $\mathbb{F}_ 2$; lacks minimum $\mathrm{nnz}$, HNF, & capsules | Compile pass; same $\kappa$ on pow-2, more `LOP3` if unminimized |
| **`CUTLASS 3.x`** [39] | GEMM template + `TMA` / `GMMA` atoms | Warp-spec. cluster kernels + `SWIZZLE_128B` | Static template asserts on tile / alignment | Fixed hand-tuned TC atoms; excels at warp-spec. clusters | Heavy C++ template compile; peak TC utilization |
| **`MLIR linalg.pack` / `PLUTO`** [3, 4] | Affine MLIR loop nests | Unimodular tile / pack schedules | Bails on non-affine gather (`idx[m]`) | Overlapping CPU/NPU HNF lattice; no GPU $\mathbb{F}_ 2$ / DRAM capsules | Polyhedral ILP compile; zero runtime SMEM swz. |
| **`hb_compiler.py` (Ours)** | `WorkloadSpec` ($A[H\vec{p}+\vec{c}]$, patterns, quant, $S$) + `ZAPMTarget` | `generated_hb_kernels.cuh`: HNF pack, min-nnz $\mathbb{F}_ 2$ / `TMA`, $\mathcal{L}_ {\mathrm{mod}}$, capsule, $M_ {\mathrm{crit}}$ | (1) `NON_AFFINE_INDEX` $\to M_ {\mathrm{crit}}$; (2) $v_ X \lt v \to$ relax $v$; (3) $R w_ {\mathrm{slice}} \gt B \to$ no rot.; (4) odd $B \to \mathcal{L}_ {\mathrm{mod}}$ | Strictly $\gt$ `CuTe` on split bits; matches `Triton`/`Hexcute` on pow-2 w/ min-nnz (-30% `LOP3`); + odd $B$, HNF, & capsules | **Compile:** 0.005 ms HNF, 6.87 ms $\mathbb{F}_ 2$, 0.79 ms TMA, 8.4 ms total. *Run:* 0 swz; 0.017 ms HNF pack |

Regarding layout expressibility: **`hb_compiler.py` does not invent a strictly larger mathematical class than arbitrary $\mathbb{F}_ 2$ linear layouts on power-of-two $B$ once joint constraints are given** (Triton Linear Layouts and Hexcute cover the same intra-tile $\mathbb{F}_ 2$ space on $B=2^\beta$). Rather, our contributions over prior compilers are: (i) **strictly greater expressibility than `CuTe Swizzle<B,M,S>`** on multi-pattern split-bit constraints, (ii) **minimum $\mathrm{nnz}(F)$ basis minimization** reducing SIMT `LOP3` ops by 30% (56 vs. 80), and (iii) **unified composition** across rank-deficient Column-HNF compression ($H U = [\Lambda \enspace \mathbf{0}]$), odd-radix modular rotation ($\mathcal{L}_ {\mathrm{mod}}$), coupled 1 KB DRAM capsules, and frozen $M_ {\mathrm{crit}}$ routing on non-affine MoE subscripts.

### 4.5 Explicit Theory-to-Practice Traceability

Table 5 traces each mathematical formulation directly to its synthesis routine, generated code artifact, and experimental validation.

**Table 5: Theory-to-Practice Chain Linking Each Formulation to `sim/hb_compiler.py`, `sim/generated_hb_kernels.cuh`, and Evaluation.**

| Theorem / Eq. | Compiler Algorithm (`hb_compiler.py`) | Emitted C++/CUDA Artifact | Validation & Proven Limitation |
| :--- | :--- | :--- | :--- |
| Column HNF (Eq. 5) | `parse_subscript_spec()`, `compute_column_hnf()` | `hb_gen_hnf_conv_pack_kernel`, `hnf_conv_q/phys_row` | **[Physical GPU]** `Exp 7` ($1.88\times$ mem, $2.10\times$ pack vs. `Im2Col`); compute trails `im2col_cublas` via HNF ALU |
| Minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ (Thm. 1) | `synthesize_gf2_swizzle()` ($\beta, v$, split src) | `gf2_swizzle_fp32_m/k_xor`, `fp16_128b_half`, `TMA 128B` | **[Physical GPU]** `Exp 1A/1D` (0/0 `ncu`), `Exp 6A` 516.8 TF ($3.99\times$ `NONE`), `Exp 6B` 260.9 TF |
| $\mathcal{L}_ {\mathrm{mod}}$ / Phase Rot. (Thm. 1, Eq. 7) | `synthesize_mixed_radix_rotation()`, `decide_cross_stage_rotation()` | Disjoint $(\delta_ {\mathrm{row}}, \delta_ {\mathrm{stage}})$ plan; disables full-warp rot. ($R w_ {\mathrm{slice}} \gt B$) | **[Physical GPU]** `Exp 1C` ($1.15\times$ sub-beat); rejects full-warp rot. (`Exp 6A/6B` -3% to -19%); **[NPU / PIM Proj.]** 6/6 NPU $B$ |
| Coupled Capsule (Sec. 5.2) | `synthesize_dram_row_capsule()` | `hb_gen::Capsule1KBConfig` (56 grps, 896 W + 112 S = 1008/1024 B) | **[Physical GPU]** `Exp 3` SIMT (+11.4% vs. Marlin-T); **[DRAMsim3 HBM2]** (-9.9% alloc., +6.8 pp `FIFO`; `FR-FCFS` $\approx$ Wave-BDL) |
| $\mathcal{J}^{\ast} \to M_ {\mathrm{crit}}$ (Prop. 1, Eq. 4) | `compile_workload()` `NON_AFFINE_INDEX` guard | `predict_m_crit_sm_wave()`, MoE hybrid C++ gate | **[Physical GPU]** `Exp 4B/6D` 282/300 (94.0%) unseen transfer; `Exp 8` 1.65x–2.34x vs. PyTorch |

---

## 5. Architectural Case Studies

### 5.1 [Physical GPU] GPU Shared Memory and Multi-Stage Pipelines

Consider a $128 \times 128 \times 32$ single-precision (`fp32`) contraction tile stored in 32-bank GPU `SMEM` ($B=32$, $V=4$ words per 128-bit `float4` access). When staging the transposed tile into `SMEM` (`A_stage`), warp lanes write 4-word chunks along a stride of $128 \equiv 0 \pmod{32}$, mapping eight concurrent column groups onto banks $0..3$ and causing 8-way serialization ($\kappa=8.0$). When reading operand fragments back (`A_frag`), why do 128-bit (`LDS.128`) and 32-bit (`LDS.32`) instructions behave differently? Across `sm_70` through `sm_90a`, `LDS.128` issues across four 128 B quarter-warp phases (**Model Q**), keeping upper and lower warp halves separated; conversely, `LDS.32` executes all 32 lanes in a single phase (**Model S**), colliding lane pairs spaced four apart ($\kappa=2.0$). Both regimes are confirmed on H100 `ncu`: `Exp 1A` (`LDS.128`) sees 0 load conflicts across all schemes, whereas `Exp 1D` (`LDS.32`) incurs 33 load conflicts (66 vs. 33 wavefronts) on both unpadded storage and `CuTe Swizzle<3,2,7>` ($a \oplus ((a\gg 9 \mathbin{\mathrm{AND}} 7)\ll 2){}$, which misses address bit 5). Conversely, `CuTe Swizzle<3,2,3>` ($a \oplus ((a\gg 5 \mathbin{\mathrm{AND}} 7)\ll 2){}$) clears `A_frag` but leaves 504 store conflicts on `A_stage`. Solving Theorem 1 jointly over split source bits $\lbrace 5, 9, 10, 11 \rbrace$ produces 672 conflict-free matrices with minimum sparsity $\mathrm{nnz}(F)=4$:

$$
f(m,k) = \bigl((k \gg 2) \mathbin{\mathrm{AND}} 7\bigr) \oplus \bigl((m \gg 5) \mathbin{\mathrm{AND}} 1\bigr) \qquad \text{(8)}
$$

where $(m, k)$ index the tile's row and reduction coordinates, simultaneously clearing `A_stage` ($504 \to 0$ `st`) and Model S/Q `A_frag` ($33 \to 0$ `ld`) at $\omega=0$% while cutting SIMT GEMM `LOP3` instructions by 30% (56 vs. 80 dense $\mathbb{F}_ 2$).

**Sub-Beat Stage Rotation, Hopper `TMA` Probe, and Negative Full-Warp Finding.** On narrow 8-bank (32 B) sub-beats with three stages ($R=3, w_ {\mathrm{slice}}=8$, so $R w_ {\mathrm{slice}}=24 \le 32$, `Exp 1C`), phase step $\delta_ 0=44 \equiv 12 \pmod{32}$ places concurrent stages on disjoint banks $\lbrace 0..7 \rbrace, \lbrace 12..19 \rbrace, \lbrace 24..31 \rbrace$, cutting H100 `ncu` conflicts $128/130 \to 0/0$ ($1.12\times$ A100, $1.15\times$ H100). On Hopper `TMA`+`wgmma`, `Exp 5c` verifies 128 B descriptor alignment (at +384 B stage offset, `base_offset=0` matches `cuBLAS` within $1.19 \times 10^{-7}$ vs. 1.30 corruption when double-shifted). Crucially, however, `Exp 6A` / `6B` show that **dynamic per-stage phase rotation hurts full-warp GPU pipelines** (-3.2% to -19.1%, raising `LOP3` count $56 \to 66$ in GEMM and $41 \to 95$ in FlashAttention), so `hb_compiler.py` disables rotation whenever $R w_ {\mathrm{slice}} \gt B$.

![Figure 2: Intra-Tile SMEM Serialization and Measured H100 FP16 Tensor-Core GEMM](figures/fig2_gpu_stages.png)

**Figure 2:** **[Analytical / Trace] + [Physical GPU]** **(a)** Exact SMEM wavefront serialization for $128 \times 128 \times 32$ `fp32` (`CuTe<3,2,3>` retains $8\times$ stage conflicts; `CuTe<3,2,7>` retains $2\times$ Model S `LDS.32`; `MinGF2` hits $1.0\times$ with 30% fewer `LOP3` than `DenseF2`). **(b)** *Measured H100 (`sm_90a`) silicon* `FP16` GEMM ($N=8192$): 2-warpgroup `TMA+wgmma` `SWIZZLE_128B` reaches **516.8 TFLOPS** ($3.99\times$ `NONE`), matching matched-tile `CUTLASS 3.x` (502.1 TF) vs. Coop `CUTLASS` (574.1 TF), `Triton` (694.7 TF), and `cuBLAS` (751.7 TF).

### 5.2 [DRAMsim3 HBM2 Model] + [NPU / PIM Projection] Coupled Row Capsules in LLM Decode

Every HBM bank exposes a single 1024 B open row buffer acting as a direct-mapped stateful cache. During group-quantized `INT4` GEMV (group size $G=32$), keeping 1 KB-aligned weight tiles (896 B + 128 B slack) separate from 1 KB scale rows (`Row-Aligned Wave-BDL`, 1,136 B allocated per 1,008 B useful data = 88.73% density) triggers extra cross-row activations. `synthesize_dram_row_capsule()` emits `hb_gen::Capsule1KBConfig`, co-locating 56 groups (896 B weights + 112 B `FP16` scales = 1,008 B useful payload + 16 B alignment pad) inside each 1024 B row capsule (98.44% density, eliminating 10.9% extra allocation in `Wave-BDL`, i.e., 9.9% footprint reduction). For PagedAttention [23], partitioning attention key ($K$) and value ($V$) cache blocks onto disjoint bank halves ($\lbrace 0..7 \rbrace$ and $\lbrace 8..15 \rbrace$) overlaps score ($QK^T$) and weighted-sum ($PV$) memory streams. We reiterate that our cycle-accurate DRAM replay models JEDEC **HBM2** (`HBM2_8Gb_x128`), whereas HBM3e and physical `HBM-PIM` hardware remain analytical extrapolations.

### 5.3 [Physical GPU] + [NPU / PIM Projection] Ragged MoE Dispatch

For dynamic Mixture-of-Experts routing, non-affine token-gather indexing triggers `NON_AFFINE_INDEX` in `hb_compiler.py` and routes execution to Proposition 1: run unpacked micro-tiles when $M_ e \lt \hat{M}_ {\mathrm{crit}}$, and hyperblocked tiles when $M_ e \ge \hat{M}_ {\mathrm{crit}}$, validated both physically inside an End-to-End Decoder+Top-2 Zipf MoE layer (`Exp 8`, batch tokens $B_ {\mathrm{tok}} \in [64, 1024]$) and in silicon-driven 64-rank expert-parallel (`EP64`) collective replays (Figure 4).

![Figure 3: Cycle-Accurate JEDEC HBM2 DRAMsim3 Replay Across INT4 GEMV and Paged KV Decode](figures/fig3_hbm_pim_llm.png)

**Figure 3:** **[DRAMsim3 HBM2 Model]** Cycle-accurate JEDEC **HBM2** `DRAMsim3` replay (`HBM2_8Gb_x128`, 1 KB row, matrix dimension $D \in \lbrace 2048, 4096, 8192 \rbrace$, context length $L=4096$; simulation model, not physical HBM3e/PIM hardware). `Row-Aligned Wave-BDL` matches raw `FR-FCFS` throughput (89.4%–89.8%), while `Coupled HT` halves row misses (3.50% $\to$ 1.94%), lifts `FIFO` by +6.2–6.8 pp, and reduces footprint allocation vs. 1,136 B Wave-BDL (-9.9%).

![Figure 4: Measured H100 MoE Latency and End-to-End Decoder+MoE Layer Speedups](figures/fig4_npu_moe_ragged.png)

**Figure 4:** **[Physical GPU]** **(a)** Measured H100 (`sm_90a`) 24-point MoE kernel latency across $M_ e \in [8, 1024]$ (`Always-HB` $64 \times 64$ beats `Unpacked 64x64`, `Pack-Unsw`, and `Pad64` on 24/24 shapes; $\hat{M}_ {\mathrm{crit}}=291$ classifies 20/21 held-out shapes at 0.02% regret). **(b)** End-to-End Decoder+Top-2 Zipf MoE (`Exp 8`, A100 & H100, $B_ {\mathrm{tok}} \in [64, 1024]$): $M_ {\mathrm{crit}}$ hybrid gating achieves **1.65x–2.34x** (A100) and **1.76x–1.96x** (H100) vs. PyTorch eager and $0.95\times$ to $1.09\times$ parity vs. grouped `Triton`.

---

## 6. Evaluation

We evaluate across four strictly labeled tiers ([github.com/sungdomo/Hyperblocking](https://github.com/sungdomo/Hyperblocking)): (1) **[Physical GPU]** measured NVIDIA silicon (`T4 sm_75`, 40 SMs; `A100 PCIe sm_80`, 108 SMs; `H100 HBM3 sm_90a`, 132 SMs) versus `CUTLASS 3.x`, autotuned `Triton`, `FlashAttention-2` / `cuDNN`, official `IST-DASLab/marlin`, `torch._weight_int4pack_mm`, `cuBLAS`, `cuobjdump`, and `ncu`. (2) **[DRAMsim3 HBM2 Model]** 1-/8-channel JEDEC HBM2 replay in `DRAMsim3` [27]. (3) **[Analytical / Trace]** exact algebraic/wavefront verification (`hb_compiler.py --self-test`, `HOST_SELF_TEST`). (4) **[NPU / PIM Projection]** mixed-radix NPU `SBUF` and HBM-PIM models.

### 6.1 [Physical GPU] + [Analytical / Trace] + [NPU / PIM Projection] GPU SMEM and Mixed-Radix Scratchpad Contention

Table 6 reports exact intra-tile wavefronts (`WF`, **[Analytical / Trace]**)—separating prologue store serialization $\kappa_ {\mathrm{st}}$ and Model S fragment-load serialization $\kappa_ {\mathrm{fr,S}}$—alongside measured H100 `Exp 1A` / `1D` `ncu` counters (**[Physical GPU]**) on $128 \times 128 \times 32$ `fp32`. Only `Min-nnz GF(2)` ($\mathrm{nnz}=4$) clears both `A_stage` ($504 \to 0$ `st`) and Model S `LDS.32` ($33 \to 0$ `ld`) at $\omega=0$% while cutting `LOP3` instructions by 30% (56 vs. 80 dense). Table 7 shows modeled NPU scratchpads (**[NPU / PIM Projection]**) reporting intra-stage ($\kappa_ {\mathrm{in}}$) and cross-stage ($\kappa_ {\mathrm{cr}}$) serialization: pure $\mathbb{F}_ 2$ cannot eliminate odd-factor conflicts ($q \gt 1$) and retains $\kappa_ {\mathrm{in}}=2.00$, coprime padding wastes 1.59%–8.57%, whereas $\mathcal{L}_ {\mathrm{mod}}$ achieves $\kappa_ {\mathrm{in}}=\kappa_ {\mathrm{cr}}=1.00$ at 0% waste.

**Table 6: [Analytical / Trace] + [Physical GPU] GPU 32-Bank SMEM Contention ($128 \times 128 \times 32$ `fp32`): Exact Wavefronts vs. H100 `ncu` Silicon.**

| Layout Scheme | WF (S) | WF (Q) | $\kappa_ {\mathrm{st}} / \kappa_ {\mathrm{fr,S}}$ | H100 1A cyc | H100 `ncu` (`st` / 1D `ld`) | Waste |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| Unpadded (`ld=128`) | 2,688 | 5,248 | 8.0 / 2.0 | 15.72 | 504 / 33 confl. | 0.00% |
| Odd-Pad (`ld=129`, scalar) | 4,864 | 6,400 | 1.0 / 2.0 | 4.41 | scalar break | 0.78% |
| Aligned Pad (`ld=132`) | 2,176 | 4,736 | 4.0 / 2.0 | 7.95 | 216 / 33 confl. | 3.03% |
| `CuTe Swizzle<3,2,3>` | 2,176 | 5,248 | 8.0 / 1.0 | 15.72 | 504 / 0 confl. | 0.00% |
| `CuTe Swizzle<3,2,7>` | 1,792 | 4,352 | 1.0 / 2.0 | 4.46 | 0 / 33 confl. | 0.00% |
| `Dense GF(2)` ($\mathrm{nnz}=10$) | 1,280 | 4,352 | 1.0 / 1.0 | 4.42 | 0 / 0 (80 `LOP3`) | 0.00% |
| **`Min-nnz GF(2)` ($\mathrm{nnz}=4$)** | **1,280** | **4,352** | **1.0 / 1.0** | **4.42** | **0 / 0 (56 `LOP3`)** | **0.00%** |

**Table 7: [NPU / PIM Projection] Mixed-Radix NPU Scratchpad Contention (Analytical Model; $\mathcal{L}_ {\mathrm{mod}}$ Reaches 0.00% Waste).**

| Banks ($B, V$, `ld`) | Unp. ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) | Pad $\omega$ | Pad ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) | $\mathbb{F}_ 2$ ($\kappa_ {\mathrm{in}}$) | $\mathcal{L}_ {\mathrm{mod}}$ ($\delta_ {\mathrm{r}}, \delta_ {\mathrm{s}}$) | $\mathcal{L}_ {\mathrm{mod}}$ ($\kappa_ {\mathrm{in}} / \kappa_ {\mathrm{cr}}$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $B=12, V=4, \texttt{ld}=96$ | 3.00/3.00 | 4.00% | 1.00/3.00 | 1.00 | $(4,4)$ | **1.00/1.00** |
| $B=24, V=4, \texttt{ld}=96$ | 6.00/3.00 | 4.00% | 1.00/3.00 | 1.00 | $(4,8)$ | **1.00/1.00** |
| $B=24, V=4, \texttt{ld}=128$ | 2.00/3.00 | 8.57% | 1.00/3.00 | 1.00 | $(12,8)$ | **1.00/1.00** |
| $B=36, V=4, \texttt{ld}=144$ | 9.00/3.00 | 2.70% | 1.00/3.00 | 2.00 | $(4,8)$ | **1.00/1.00** |
| $B=48, V=4, \texttt{ld}=96$ | 12.00/3.00 | 4.00% | 1.00/3.00 | 2.00 | $(4,8)$ | **1.00/1.00** |
| $B=31, V=1, \texttt{ld}=62$ | 31.00/3.00 | 1.59% | 1.00/3.00 | 2.00 | $(1,8)$ | **1.00/1.00** |

### 6.2 [DRAMsim3 HBM2 Model] Cycle-Accurate JEDEC HBM2 `DRAMsim3` Evaluation

Table 8 evaluates `INT4` GEMV (weight matrix width $D \in \lbrace 2, 4, 8 \rbrace\text{K}$) and Paged KV decode (sequence length $L=4096$) inside JEDEC HBM2 `DRAMsim3` (`HBM2_8Gb_x128`, 16 GB/s 1-channel and 128 GB/s 8-channel), comparing fine-grained bank-interleaved (`rorab`) versus coarse channel-sharded (`rochr`) address mappings. While `Row-Aligned Wave-BDL` matches raw `FR-FCFS` bandwidth within 1.24–1.36 pp (89.37%–89.79% vs. 90.61%–91.15%), `Coupled HT` halves `FIFO` row-buffer misses (`Miss_F`: 3.58% $\to$ 1.73%), lifts in-order `FIFO` throughput by +6.22–6.82 pp, and reduces storage allocation (1,024 B vs. 1,136 B, 98.44% vs. 88.73% density; full $2 \times 2$ schedule-vs.-layout ablation in Appendix C). Under coarse channel sharding (`rochr`), `Bank-Part. HT` maintains 90.54% where `Bank-XOR 1 KB` drops to 45.27%.

**Table 8: [DRAMsim3 HBM2 Model] Cycle-Accurate JEDEC HBM2 `DRAMsim3` Replay Across 1-Ch (16 GB/s) and 8-Ch (128 GB/s) Stacks (`FR-FCFS` [O] vs. `FIFO` [F]). Note: simulates HBM2 timing, not physical HBM3e or HBM-PIM hardware.**

| Workload | Layout | 1ch O (%) | 1ch F (%) | Miss_F | 8ch O (`rorab`) | 8ch O (`rochr`) | 8ch F (%) | Density / Imb. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 GEMV ($D=2..8\text{K}$) | Separate $W+S$ | 52.40 | 9.00 | 43.76% | 28.79 | 12.91 | 6.44 | 100% / 1.00 |
|  | Single-Array BDL | 75.67 | 39.64 | 1.93% | 13.25 | 12.55 | 5.56 | 100% / 1.00 |
|  | Wave-Striped BDL | 88.88 | 69.15 | 1.95% | 88.89 | 45.79 | 29.29 | 100% / 1.00 |
|  | Row-Aligned Wave-BDL | 89.64 | 71.91 | 3.58% | 89.79 | 89.37 | 72.41 | 88.73% / 1.00 |
|  | **Coupled HT** | **90.99** | **78.73** | **1.73%** | **91.15** | **90.61** | **78.63** | **98.44% / 1.00** |
| Paged KV ($L=4096$) | Contiguous KV | 63.34 | 2.05 | 100.0% | 20.14 | 8.64 | 0.26 | 100% / 2.00 |
|  | Naive PagedAttn | 49.26 | 6.41 | 28.46% | 14.69 | 16.35 | 3.97 | 100% / 1.13 |
|  | Bank-Colored 4 KB | 47.27 | 7.72 | 100.0% | 22.98 | 50.16 | 19.68 | 100% / 1.00 |
|  | Bank-XOR 1 KB | **91.93** | 75.62 | 1.81% | **91.92** | 45.27 | 76.42 | 100% / 1.00 |
|  | **Bank-Part. HT** | 91.06 | **81.88** | **2.03%** | 91.18 | **90.54** | **82.09** | **100% / 1.00** |

### 6.3 [Physical GPU] + [NPU / PIM Projection] Ragged MoE Collective Replay

Driving 25-seed (5,000-step) 64-rank expert-parallel (`EP64`) replays from physical T4, A100, and H100 kernel curves (Table 9) confirms that $\mathcal{J}^{\ast}$-Guided $M_ {\mathrm{crit}}$ dispatch outperforms or matches all fixed policies: on Decode (mean per-expert load $\bar{M}_ e=24$), it beats `Unpacked`, `Pad-128`, and `Always-HB` on T4 (0.629 ms) while avoiding `Always-HB`'s $1.39\times$ to $1.76\times$ decode penalty on A100/H100; on H100 Prefill ($\bar{M}_ e=200$), it cuts Max-Rank to 0.143 ms ($1.18\times$ vs. `Unpacked`). On a modeled 64-bank NPU `SBUF` (**[NPU / PIM Projection]**, $M_ {\mathrm{crit}}=40$), modeled decode barrier latency drops $1.331\times$ (3.859 vs. 5.136 ms).

**Table 9: [Physical GPU] Silicon-Driven 64-Rank EP64 MoE Collective Replay (25 Seeds $\times$ 200 Steps; 95% CIs).**

| GPU / Regime | Strategy | Mean (ms) | Max/Bar. (ms) | Wait | p99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| T4 Dec. ($\bar{M}_ e=24$, $\hat{M}=69$, 4/rk) | Unp $16 \times 64$ / HB $64 \times 64$ | 0.414 / 0.584 | 0.690 / 0.739 | 0.276 / 0.155 | 1.164 / 0.996 |
|  | **$\mathcal{J}^{\ast}$-Guided** | **0.412 $\pm$ 0.000** | **0.629 $\pm$ 0.002** | 0.217 | **0.898 $\pm$ 0.019** |
| A100 Pref. ($\bar{M}_ e=384$, $\hat{M}=661$, 1/rk) | Unpacked / Always-HB | 0.190 / 0.204 | 0.405 / **0.369** | 0.215 / 0.165 | 0.406 / **0.370** |
|  | **$\mathcal{J}^{\ast}$-Guided** | **0.185 $\pm$ 0.000** | **0.369 $\pm$ 0.000** | 0.184 | **0.370 $\pm$ 0.000** |
| H100 Dec. ($\bar{M}_ e=24$, $\hat{M}=291$, 4/rk) | Unpacked / **Guided** | **0.250 $\pm$ 0.000** | **0.261 $\pm$ 0.000** | 0.011 | **0.283** / 0.296 |
|  | Always Pad-128 / Always-HB | 0.972 / 0.352 | 0.973 / 0.362 | 0.001 / 0.010 | 0.977 / 0.368 |
| H100 Pref. ($\bar{M}_ e=200$, $\hat{M}=291$, 1/rk) | Unpacked / Always Pad-128 | 0.081 / 0.244 | 0.168 / 0.250 | 0.087 / 0.006 | 0.223 / 0.256 |
|  | Always-HB / **Guided** | 0.095 / **0.079** | **0.143 $\pm$ 0.000** | 0.048 / 0.064 | **0.158 $\pm$ 0.000** |

### 6.4 [Physical GPU] Multi-Generation GPU Silicon: Isolated Layout vs. Best Production Baselines

To separate pure layout synthesis efficiency from orthogonal schedule optimizations (persistent cluster CTAs, warp specialization), Table 10 reports **both (a) isolated layout speedup** under identical tile/schedule choices and **(b) end-to-end performance relative to the strongest production baseline**, while Table 11 details `FP16` Tensor-Core GEMM (`Exp 6A`) and FlashAttention (`Exp 6B`) across production libraries. Extended `W4A16`, `Exp 1A/1C/2/5/6C`, and counter breakdowns appear in Appendix B.

**Table 10: [Physical GPU] Dual Evaluation Across Physical GPU Workloads: (a) Isolated Layout Gain Under Identical Tile/Schedule vs. (b) Ratio Against Strongest Production Baselines.**

| Workload (Physical GPU) | Metric | (a) Isolated Layout Benefit (Matched Tile/Schedule) | (b) Ratio vs. Best Production Baselines | Verification / Scope Note |
| :--- | :--- | :--- | :--- | :--- |
| **`Exp 6A` FP16 GEMM** (H100 $N=8192$) | **516.8 TF** | **3.99x** vs. 2-WG `TMA_NONE` (129.6 TF); 1-WG $3.67\times$ ($4.32\times$ at 4K) | **1.03x** matched `CUTLASS 128x128` (502.1); $0.90\times$ `128x256 Coop`; $0.74\times$ `Triton`; **0.69x** `cuBLAS` | `rel_err = 0.0`; A100 1-WG 138.5 TF ($2.94\times$ Unp, $0.62\times$ best) |
| **`Exp 6B` FlashAttn** (H100 $L=4096$) | **260.9 TF** | **5.19x** vs. `Unpad` (50.3 TF); +26.4% vs. `Pad72` ($3.68\times$ L2 sec.) | **1.98x** `PyTorch MemEff` (131.5); $0.84\times$ `FA-2` (312.0); $0.78\times$ `Triton`; **0.49x** `cuDNN` | `err = 0.0` vs. FP32 C++ ref ($\le 4.8\times 10^{-6}$ PyTorch); A100 $3.78\times$ Unp |
| **`Exp 3` Cold W4A16** ($D=8192, M=1$) | **596.8 GB/s** (H100) | **+11.4%–12.0%** vs. Separate & Marlin-SIMT tiles (-12.2% L1 sec.) | **2.10–2.15x** `Triton W4A16`; $0.41\times$ `Marlin` A100 (866.5, `Xid 13` H100); $0.47\times$ `int4pack` (1275.3) | Capsule evaluated on SIMT; warp-spec. TC integration is future work |
| **`Exp 7` HNF Conv** ($H=[4,6]$) | **17.0 MiB**, **0.017 ms** | **1.88x** less mem, **1.58–2.10x** faster pack vs. `Im2Col`; `im2col_gf2` +5–8% dir. | `im2col_gf2` reaches $0.97\times$ T4 / $0.93\times$ A100 / $0.82\times$ H100 `im2col_cuBLAS`; `hnf_gf2` $0.95 / 0.82 / 0.68\times$ | `hnf_gf2` cuts DRAM rd 31.6% (8.64 vs. 12.63 MB) at ALU cost |
| **`Exp 8` E2E MoE** (Top-2 Zipf) | **0.449 ms** (H100) | `Always-HB` beats `Pack-Unpad` 24/24 (`Exp 6C` $2.18\times$ to $4.12\times$) | **1.65–2.34x** A100 & **1.76–1.96x** H100 vs. PyTorch; **0.95–1.09x** grouped `Triton` | `err <= 1.95e-3`; T4 $1.42\times$ at $B_ {\mathrm{tok}}=64$ ($0.85\times$ to $0.88\times$ at $\ge 128$) |

**Table 11: [Physical GPU] Measured `FP16` Tensor-Core GEMM (`Exp 6A`) & FlashAttention (`Exp 6B`) vs. Production Baselines (TFLOPS).**

| GPU / Workload | Size | Unpad | Pad72 | Swiz128 | Swz+Rot | TMA 2WG | CUTLASS | Triton | cuBLAS / cuDNN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A100 `Exp 6A` GEMM | $N=4096$ | 44.0 | 142.9 | **149.6** | 136.8 | -- | 243.1 | 211.7 | 226.7 |
|  | $N=8192$ | 47.1 | 127.8 | **138.5** | 134.2 | -- | 209.2 | 219.6 | 225.4 |
| H100 `Exp 6A` GEMM | $N=1024$ | 29.7 | 77.7 | 84.2 | 81.9 | 107.1 (**143.2** 1W) | 102.9 | 45.3 | 149.3 |
|  | $N=4096$ | 75.0 | 292.8 | 324.4 | 262.5 | **481.7** | 484.5 (550.6) | 650.2 | 726.1 |
|  | $N=8192$ | 78.2 | 300.2 | 286.7 | 268.2 | **516.8** | 502.1 (574.1) | 694.7 | 751.7 |
| A100 `Exp 6B` Attn | $L=4096$ | 32.5 | 105.8 | **122.7** | 109.1 | -- | 76.4 (MemEff) | 135.1 | 165.1 (FA2) / 185.0 |
| H100 `Exp 6B` Attn | $L=2048$ | 45.9 | 177.2 | **233.5** | 202.5 | -- | 127.8 (MemEff) | 311.3 | 296.5 (FA2) / 484.9 |
|  | $L=4096$ | 50.3 | 206.5 | **260.9** | 220.9 | -- | 131.5 (MemEff) | 333.6 | 312.0 (FA2) / 534.2 |

Summarizing Tables 10–11: on Hopper `TMA+wgmma`, `SWIZZLE_128B` yields a $3.99\times$ isolated layout speedup and matches `CUTLASS 3.x` at the $128 \times 128$ tile (516.8 vs. 502.1 TF), while CTA clusters and $128 \times 256$ cooperative schedules explain the remaining gap to `cuBLAS` (751.7 TF). Similarly, co-locating 1 KB capsules yields a clean +11.4%–12.0% SIMT gain and beats `Triton W4A16` by $\gt 2.1\times$ on A100/H100, whereas `torch._weight_int4pack_mm` and `IST-DASLab/marlin` reach 866–1,275 GB/s through asynchronous Tensor-Core MMA pipelines (while official `Marlin` traps with `Xid 13` on H100 `sm_90` due to `sm_80` inline PTX). On `Exp 8`, our adaptive C++ MoE dispatcher achieves $1.65\times$ to $2.34\times$ over PyTorch eager and full parity ($0.95\times$ to $1.09\times$) with grouped `Triton` on A100 and H100.

### 6.5 Scope, Limitations, and Hardware Targets

Four boundaries delimit our claims: **(1) Warp-specialized clusters & Blackwell `TMEM`:** Closing the remaining gap to persistent cluster `cuBLAS` (516.8 vs. 751.7 TF), `cuDNN SDPA` (260.9 vs. 534.2 TF), and `int4pack` (596.8 vs. 1,275.3 GB/s) requires fusing capsule/HNF layouts directly into warp-specialized cluster pipelines, and Blackwell `sm_100` `TMEM` remains unmeasured; **(2) HBM2/PIM & NPU `SBUF` simulation-only status:** `DRAMsim3` validates JEDEC HBM2 (1024 B row) and does not prove behavior on physical HBM3e, HBM-PIM, or commercial NPU silicon; **(3) HBM `FR-FCFS` parity:** `Row-Aligned Wave-BDL` matches raw `FR-FCFS` bandwidth within 1.24–1.36 pp, focusing coupled capsule benefits on capacity allocation (-9.9%), row misses (-45% to -52%), and `FIFO` scheduling (+6.2–6.8 pp); and **(4) Nonlinear wave inflections:** A100 exhibits a secondary wave boundary around $M_ e \in \lbrace 64, 128 \rbrace$ causing our linear rule's single 57.9% tail point regret, and over-estimating $\hat{M}_ {\mathrm{crit}}$ by $\ge 10$% on `FP16` without clamping triggers a 383.8% cliff at $M_ e=8$.

---

## 7. Conclusion

**[Physical GPU]** Framing hyperblocking around a single unified layout-synthesis pass (`sim/hb_compiler.py`) resolves longstanding algebraic limitations and delivers validated conflict-free acceleration on banked GPU `SMEM`. Across T4, A100 PCIe, and H100 silicon, sparse joint $\mathbb{F}_ 2$ swizzles clear conflicts left by contiguous `CuTe` slices with 30% fewer `LOP3` ops, propel Hopper 2-WG `TMA+wgmma` to parity with matched-tile `CUTLASS 3.x`, enable $1.88\times$ smaller convolution intermediates via compiler-emitted column HNF, accelerate end-to-end Decoder+MoE layers past PyTorch eager and to parity with grouped `Triton`, and transfer zero-shot across four unseen MoE models (94.0% accuracy, 1.00% mean regret)—while rigorously documenting where full-warp cross-stage rotation hurts.

**[DRAMsim3 HBM2 Model] + [NPU / PIM Projection]** On unmeasured off-chip and mixed-radix tiers under the same compiler IR, JEDEC HBM2 simulation demonstrates that coupled 1 KB row capsules cut misses and capacity waste over `Row-Aligned Wave-BDL` while improving in-order `FIFO` throughput, and modular $\mathcal{L}_ {\mathrm{mod}}$ eliminates odd-radix NPU scratchpad conflicts at zero capacity overhead. Integrating capsule co-location directly into warp-specialized Tensor-Core DMA loaders and modeling multi-piece wave inflections remain promising directions for future compiler back ends.

---

## Appendix A: Archival Corrections to Original Hyperblocking (1998)

To maintain self-contained archival clarity without detracting from the primary GPU compiler contribution in the main text, this appendix documents four specific algebraic and algorithmic corrections to Moon and Saavedra (`USC-CS-98-671` [30]):

### A.1 Failure of Rational Column-Subset Inversion

Section 4.2 of [30] mapped an affine reference by inverting an independent column subset $\tilde{H}$ into $D_ {\mathrm{sub}} = \tilde{H}^{-1}$:

$$
H = \begin{bmatrix} 0 & 0 & 2 \cr 1 & 0 & 1 \end{bmatrix}, \qquad
\tilde{H} = \begin{bmatrix} 0 & 2 \cr 1 & 1 \end{bmatrix}, \qquad
D_ {\mathrm{sub}} = \tilde{H}^{-1} = \begin{bmatrix} -1/2 & 1 \cr 1/2 & 0 \end{bmatrix}
$$

This breaks in two cases: (a) ambient scans visiting coordinates $(2k+1, y_ 2)^T \notin \mathrm{im}(\tilde{H})$ yield half-integers under $D_ {\mathrm{sub}}$, and (b) when $H$ has nonzero dependent columns ($r \lt d$), e.g., $A[2i + 3j]$ ($H=[2,3], r=1$) or $A[4i+6k,\enspace 2j+2k]$ ($r=2, d=3$), subset $\tilde{H}=\mathrm{diag}(4,2)$ misses 268 of 332 distinct accessed elements over $i,j,k \in [0,8)$ ($\tilde{H}^{-1}\mathbf{h}_ 2 = [3/2, 1]^T$). Right-unimodular column-HNF Eq. (5) produces

$$
H = \begin{bmatrix} 4 & 0 & 6 \cr 0 & 2 & 2 \end{bmatrix}, \quad
U = \begin{bmatrix} -1 & 0 & -3 \cr -1 & 1 & -2 \cr 1 & 0 & 2 \end{bmatrix} \enspace (|\det U|=1), \quad
\Lambda = \mathrm{diag}(2,2), \quad
Q = \begin{bmatrix} 2 & 0 & 3 \cr 0 & 1 & 1 \end{bmatrix}
$$

compressing all 512 iterations onto all 332 unique image keys with zero mismatches.

### A.2 Swapped Blocked Nest Bounds (Figs. 4 and 5(d) of [30])

Applying canonical HNF yields

$$
U = \begin{bmatrix} -1 & 1 \cr 1 & 0 \end{bmatrix}, \qquad
\Lambda = \mathrm{diag}(2,1), \qquad
Q = \begin{bmatrix} 0 & 1 \cr 1 & 1 \end{bmatrix}, \qquad
\vec{q} = [k,\enspace i+k]^T
$$

and the corrected 0-based blocked nest:

$$
\begin{aligned}
H[ii, kk, i', k'] &\leftarrow A\bigl[2(kk T_ k + k'),\enspace ii T_ i + i' + kk T_ k + k'\bigr], \cr
\text{compute}&\quad f\bigl(H[ii, kk, i', k']\bigr),
\end{aligned}
$$

for $0 \le ii \lt \lceil N/T_ i \rceil$, $0 \le kk \lt \lceil N/T_ k \rceil$, $0 \le i' \lt \min(T_ i, N - ii T_ i)$, and $0 \le k' \lt \min(T_ k, N - kk T_ k)$, fixing the swapped $T_ k/T_ i$ loop limits and mixed tile/point subscripts in [30].

### A.3 LU 4-Way Self-Aliasing and SOR Skew Interference

1. **LU 4-Way Self-Aliasing (Section 5.2 of [30]):** Assigning all four concurrently live blocks ($A_ {kk}, A_ {ik}, A_ {kj}, A_ {ij}$) of in-place LU to a shared role ID caused 4-way self-aliasing; assigning distinct role indices $r \in \lbrace 0, 1, 2, 3 \rbrace$ under circular Eq. (7) eliminates interference without halving usable local capacity.
2. **SOR Skew Interference:** Skewing SOR wavefronts induces cross-diagonal collisions; pairing diamond/overlapped halo tiling [1] with per-stage bank rotation preserves unit-stride inner loads within each tile.

## Appendix B: Extended Physical GPU Counter, W4A16, and MoE Sensitivity Data

**[Physical GPU] Detailed Kernel & Counter Notes (`Exp 1C`, `2`, `5`, `6C`, `7`).** On `Exp 1A` across T4/A100/H100, minimum $\mathrm{nnz}$ $\mathbb{F}_ 2$ reduces transposed `A_stage` cycles $3.42\times$ to $3.59\times$ ($16.11 \to 4.49$ T4, $16.06 \to 4.70$ A100, $15.72 \to 4.42$ H100). On `Exp 1C` 128 B 3-stage sub-beats, $(3s)\bmod 8$ lifts A100 ($15.74 \to 14.11$ cyc, $1.12\times$) and H100 ($16.52 \to 14.41$ cyc, $1.15\times$). On Hopper `Exp 5a`, `UTMALDG SWIZZLE_128B` holds producer cycles unchanged (609.0 cyc) while eliminating $119 \to 0$ `ncu` gather conflicts. On `Exp 2` `FP32` SIMT GEMM, equal-tiling `Pack+HB` wins at $N=1088$ (9.42 vs. 8.98/8.64 TF A100; 16.59 vs. 15.41/15.98 TF H100), whereas at $N=8192$ `Pack-Unsw` leads (40.01 e2e vs. 31.14 TF H100) because inner-loop XOR raises `LOP3` ops from 12 to 58. On `Exp 6A` ($N=4096$), `Swizzle 128B` eliminates $5{,}505{,}024 \to 0$ `ncu` `ld` conflicts and reduces L2 read sectors $2.31\times$ vs. `Pad72` (655,112 vs. 1,513,384); on `Exp 6B`, `ld` conflicts drop $4{,}128{,}768 \to 0$ with $3.68\times$ fewer L2 read sectors (209,528 vs. 771,188). On `Exp 7` HNF conv, H100 `ncu` confirms `hnf_gf2` drops contraction DRAM reads by 31.6% (8.64 vs. 12.63 MB `im2col_gf2`) and `st` bank conflicts by 95.0% vs. `direct_unswizzled` (92,650 vs. 1,835,008), while equal $64 \times 64$ `Always-HB` beats `Pack-Unpad` 24/24 on `Exp 4` ($1.00\times$ to $1.22\times$ A100/H100) and `Exp 6C` `FP16` MoE ($2.81\times$ to $3.59\times$ A100, $2.18\times$ to $4.12\times$ H100).

**Table 12: [Physical GPU] Cold-L2 Quantized `INT4` W4A16 GEMV/GEMM ($D \in \lbrace 4096, 8192 \rbrace$, $M \in \lbrace 1, 16 \rbrace$; Bandwidth in GB/s).**

| GPU | $D$ / $M$ | Sep. SIMT | Marlin-T | Capsule | Iso. Gain | Triton $G=32$ | `int4pack` $G=32$ | Official Marlin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | $4096 / M=1$ | 67.1 | 67.2 | **75.0** | +11.6% | 61.6 | -- | -- |
|  | $8192 / M=1$ | 67.6 | 67.6 | **71.7** | +6.0% | 89.6 ($16$: 74.6) | -- | -- |
| A100 | $4096 / M=1$ | 313.7 | 315.1 | **347.8** | +10.4% | 91.2 ($16$: 79.4) | 418.9 (188.1) | 352.0 (337.9) |
|  | $8192 / M=1$ | 320.6 | 321.3 | **357.9** | +11.4% | 170.7 ($16$: 141.8) | 837.8 (273.1) | **866.5** (866.5) |
| H100 | $4096 / M=1$ | 519.4 | 523.1 | **574.3** | +9.8% | 141.7 ($16$: 105.9) | 624.8 (323.7) | `Xid 13` (`sm_80`) |
|  | $8192 / M=1$ | 532.7 | 535.5 | **596.8** | +11.4% | 277.4 ($16$: 225.6) | **1275.3** (433.7) | `Xid 13` (`sm_80`) |

**Table 13: [Physical GPU] Frozen $M_ {\mathrm{crit}}$ Threshold Perturbation Sensitivity ($\gamma \cdot \hat{M}_ {\mathrm{crit}}$, 300 Unseen Points) and `Exp 4` 3-Tile Choice.**

| $\gamma$ | All-300 Acc. | Mean Reg. | p95 Reg. | Max Reg. | FP32-180 Acc. | FP32 Mean | FP32 p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 262/300 (87.3%) | 2.58% | 21.41% | 58.61% | 142/180 (78.9%) | 4.30% | 27.15% |
| 0.75 | 274/300 (91.3%) | 1.39% | 10.68% | 57.94% | 154/180 (85.6%) | 2.31% | 15.64% |
| 0.90 | **282/300 (94.0%)** | **1.00%** | **1.79%** | 57.94% | **162/180 (90.0%)** | **1.67%** | **10.77%** |
| **1.00** | **282/300 (94.0%)** | **1.00%** | **1.79%** | 57.94% | **162/180 (90.0%)** | **1.67%** | **10.77%** |
| 1.10 | 266/300 (88.7%) | 7.13% | 18.85% | 383.78% | 154/180 (85.6%) | 2.30% | 17.72% |
| 1.25 | 264/300 (88.0%) | 7.22% | 18.85% | 383.78% | 152/180 (84.4%) | 2.46% | 17.72% |
| 1.50 | 260/300 (86.7%) | 7.89% | 28.40% | 383.78% | 148/180 (82.2%) | 3.57% | 21.54% |
| 2.00 | 260/300 (86.7%) | 7.50% | 19.95% | 383.78% | 148/180 (82.2%) | 2.93% | 18.34% |

**`Exp 4` Multi-Tile Choice (24 points/GPU across $\lbrace 16 \times 64, 64 \times 64, 128 \times 128 \rbrace$):**

| Device | 16x64 Wins | 64x64 Wins | 128x128 Wins | Pad-128 Slowdown | 3-Tile Oracle Reg. | 5-Var. Reg. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 (`sm_75`) | 7 / 24 | 15 / 24 | 2 / 24 | $2.43\times$ | 1.86% | 1.86% |
| A100 (`sm_80`) | 20 / 24 | 4 / 24 | 0 / 24 | $4.46\times$ | 0.52% | 0.63% |
| H100 (`sm_90a`) | 17 / 24 | 7 / 24 | 0 / 24 | $3.17\times$ | **0.01%** | **0.01%** |

Notes: $\gamma \ge 1.10$ without FP16 floor clamping flips $M_ e=8$ off TC MMA; when clamped to $M_ {\mathrm{crit}} \le 8$, FP16 remains 120/120 across $\gamma$. Anchor sensitivity ($\binom{6}{3}=20$ triples): 91.40% $\pm$ 1.76% accuracy, 1.32% mean regret. Zipf routing skew ($s_ {\mathrm{zipf}}=0..1.5$): 1.32%, 0.26%, 4.92%, 2.08% regret.

## Appendix C: JEDEC HBM2 `DRAMsim3` $2 \times 2$ Layout-vs.-Schedule Ablation

To decouple DRAM bank wave interleaving from coupled row-capsule layout at $D=4096$, Table 14 isolates all four combinations on 1-channel JEDEC HBM2 (`HBM2_8Gb_x128`, 16 GB/s raw peak). Under sequential issue, coupled capsules reduce `ACT` / `PRE` commands by 16.4% (`FIFO`) and 14.9% (`FR-FCFS`), improving raw bandwidth from 75.67% to 79.63% (`FR-FCFS`). Adding 16-bank wave interleaving recovers most out-of-order bandwidth even on separate BDL (75.67% $\to$ 88.88%), after which capsule alignment eliminates 128 B weight slack (98.44% useful payload density) and adds +2.11 pp raw (`FR-FCFS`) and +9.58 pp in-order (`FIFO`) efficiency.

**Table 14: [DRAMsim3 HBM2 Model] $2 \times 2$ Ablation at $D=4096$ Separating 16-Bank Wave Schedule from Coupled Row-Capsule Layout (1-Ch HBM2).**

| Layout $\times$ Schedule | Policy | Cycles | Miss (%) | ACT Cmds | Raw BW (%) | Dens. (%) | Use. BW (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate BDL + Sequential | `FIFO` / `FR-FCFS` | 661,357 / 346,441 | 1.93 / 1.91 | 5,086 / 5,006 | 39.64 / 75.67 | 100.00 | 39.64 / 75.67 |
| Capsule HT + Sequential | `FIFO` / `FR-FCFS` | 645,275 / 329,186 | 1.61 / 1.61 | 4,222 / 4,259 | 40.63 / 79.63 | 98.44 | 40.00 / 78.39 |
| Wave-Striped BDL + 16-Bank | `FIFO` / `FR-FCFS` | 379,073 / 294,952 | 1.95 / 1.88 | 5,125 / 4,969 | 69.15 / 88.88 | 100.00 | 69.15 / 88.88 |
| **Capsule HT + 16-Bank** | `FIFO` / `FR-FCFS` | **332,984** / **288,125** | **1.73** / 1.95 | **4,682** / 5,176 | **78.73** / **90.99** | **98.44** | **77.50** / **89.57** |

---

## Acknowledgments

Research development, algebraic modeling, `DRAMsim3` and CUDA benchmark implementation, compiler automation, and manuscript writing were heavily assisted by Antigravity, an agentic AI assistant developed by Google DeepMind. All quantitative claims were verified through deterministic suites in `sim/`: Python compiler tests (`hb_compiler.py --self-test`), 12 C++17 host invariant checks (`HOST_SELF_TEST`), `DRAMsim3` trace checks, FP32/FP16 parity checks against `cuBLAS`, PyTorch, `CUTLASS 3.x`, `Triton`, `FA-2`, and `IST-DASLab/marlin`, plus `cuobjdump` and `ncu` counters. The author takes full responsibility for all contents of this paper.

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

[10] Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Y. Wu, Zhenda Xie, Y. K. Li, Panpan Huang, Fuli Luo, Chong Ruan, and Zhifang Sui. DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. In *Proceedings of the Association for Computational Linguistics (ACL)*, 2024. arXiv:2401.06066; DOI: [10.48550/arXiv.2401.06066](https://doi.org/10.48550/arXiv.2401.06066).

[11] Tri Dao. FlashAttention-2: Faster attention with better parallelism and work partitioning. In *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2307.08691; DOI: [10.48550/arXiv.2307.08691](https://doi.org/10.48550/arXiv.2307.08691).

[12] Alain Darte, Robert Schreiber, and Gilles Villard. Lattice-based memory allocation. *IEEE Transactions on Computers*, 54(10):1242–1257, 2005. DOI: [10.1109/TC.2005.195](https://doi.org/10.1109/TC.2005.195).

[13] Karim Esseghir. Improving data locality for caches. Master's thesis, Department of Computer Science, Rice University, 1993. Handle: https://hdl.handle.net/1911/17049.

[14] Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In *Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)*, pages 239–251, 2025. DOI: [10.1145/3710848.3710871](https://doi.org/10.1145/3710848.3710871).

[15] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia. MegaBlocks: Efficient sparse training with mixture-of-experts. In *Proceedings of Machine Learning and Systems (MLSys)*, 2023. arXiv:2211.15841; DOI: [10.48550/arXiv.2211.15841](https://doi.org/10.48550/arXiv.2211.15841).

[16] Roman Gareev, Tobias Grosser, and Michael Kruse. High-performance generalized tensor operations: A polyhedral approach. *ACM Transactions on Architecture and Code Optimization*, 15(3):34:1–34:27, 2018. DOI: [10.1145/3235029](https://doi.org/10.1145/3235029).

[17] Kazushige Goto and Robert A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM Transactions on Mathematical Software*, 34(3):12:1–12:25, 2008. DOI: [10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053).

[18] Adrian Horga, Ahmed Rezine, Sudipta Chattopadhyay, Petru Eles, and Zebo Peng. Symbolic identification of shared memory based bank conflicts for GPUs. *Journal of Systems Architecture*, 127:102518, 2022. DOI: [10.1016/j.sysarc.2022.102518](https://doi.org/10.1016/j.sysarc.2022.102518).

[19] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. Mixtral of experts. *arXiv preprint arXiv:2401.04088*, 2024. DOI: [10.48550/arXiv.2401.04088](https://doi.org/10.48550/arXiv.2401.04088).

[20] Yongchan Jung, Shafayat Mowla Anik, Byeong Kil Lee, and Jeeho Ryoo. RH+: Row-hit-optimized scheduling for PIM-based LLM inference. *arXiv preprint arXiv:2606.05511*, 2026. DOI: [10.48550/arXiv.2606.05511](https://doi.org/10.48550/arXiv.2606.05511).

[21] Hangyeol Kim, Sanghyun Lee, Teokkyu Suh, and Joo-Young Kim. PATTON: Enabling commodity PIM for production LLM serving. *arXiv preprint arXiv:2609.11392*, 2026. DOI: [10.48550/arXiv.2609.11392](https://doi.org/10.48550/arXiv.2609.11392).

[22] Sriram Krishnamoorthy, Muthu Baskaran, Uday Bondhugula, J. Ramanujam, Atanas Rountev, and P. Sadayappan. Effective automatic parallelization of stencil computations. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 235–244, 2007. DOI: [10.1145/1250734.1250761](https://doi.org/10.1145/1250734.1250761).

[23] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, pages 611–626, 2023. DOI: [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165).

[24] Young-Cheon Kwon, Suk Han Lee, Jaehoon Lee, Sang-Hyuk Kwon, Je Min Ryu, Jong-Pil Son, O Seongil, Hak-Soo Yu, Haesuk Lee, Soo Young Kim, Youngmin Cho, Jin Guk Kim, Jongyoon Choi, Hyun-Sung Shin, Jin Kim, BengSeng Phuah, HyoungMin Kim, Myeong Jun Song, Ahn Choi, Daeyoung Kim, SooYoung Kim, Eun-Bong Kim, David Wang, Shinhaeng Kang, Yuhwan Ro, Seungwoo Seo, Jinsu Song, Jaeyoun Youn, Kyomin Sohn, and Nam Sung Kim. A 20nm 6GB function-in-memory DRAM, based on HBM2 with a 1.2TFLOPS programmable computing unit using bank-level parallelism, for machine learning applications. In *IEEE International Solid-State Circuits Conference (ISSCC)*, pages 350–352, 2021. DOI: [10.1109/ISSCC42613.2021.9365862](https://doi.org/10.1109/ISSCC42613.2021.9365862).

[25] Monica S. Lam, Edward E. Rothberg, and Michael E. Wolf. The cache performance and optimizations of blocked algorithms. In *Proceedings of the Fourth International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, pages 63–74, 1991. DOI: [10.1145/106972.106981](https://doi.org/10.1145/106972.106981).

[26] Vincent Lefebvre and Paul Feautrier. Automatic storage management for parallel programs. *Parallel Computing*, 24(3–4):649–671, 1998. DOI: [10.1016/S0167-8191(98)00029-5](https://doi.org/10.1016/S0167-8191(98)00029-5).

[27] Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. DRAMsim3: A cycle-accurate, thermal-capable DRAM simulator. *IEEE Computer Architecture Letters*, 19(2):106–109, 2020. DOI: [10.1109/LCA.2020.2973991](https://doi.org/10.1109/LCA.2020.2973991).

[28] Wei Li and Keshav Pingali. Access normalization: Loop restructuring for NUMA computers. *ACM Transactions on Computer Systems*, 11(4):353–375, 1993. DOI: [10.1145/161568.161599](https://doi.org/10.1145/161568.161599).

[29] Zhiwen Mo, Yu Cheng, Lei Wang, Zhengju Tang, Lei Xu, Guoyu Li, Yuqi Dong, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, Luo Mai, Zhi Yang, Wayne Luk, and Hongxiang Fan. TileSight: A first-principles tile-centric analytical GPU performance model from cores to clusters. *arXiv preprint arXiv:2607.22432*, 2026. DOI: [10.48550/arXiv.2607.22432](https://doi.org/10.48550/arXiv.2607.22432).

[30] Sungdo Moon and Rafael H. Saavedra. Hyperblocking: A data reorganization method to eliminate cache conflicts in tiled loop nests. Technical Report USC–CS–98–671, Computer Science Department, University of Southern California, Los Angeles, CA, 1998.

[31] Lenore M. Mullin. Machine shape and hierarchical blocking: A mathematics of arrays formalization, with an open problem in hierarchical shape occupancy. *arXiv preprint arXiv:2608.10119*, 2026. DOI: [10.48550/arXiv.2608.10119](https://doi.org/10.48550/arXiv.2608.10119).

[32] Jaehyun Park, Jaewan Choi, Kwanhee Kyung, Michael Jaemin Kim, Yongsuk Kwon, Nam Sung Kim, and Jung Ho Ahn. AttAcc! unleashing the power of PIM for batched transformer-based generative model inference. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, pages 103–119, 2024. DOI: [10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422).

[33] Neungsoo Park, Bo Hong, and Viktor K. Prasanna. Tiling, block data layout, and memory hierarchy performance. *IEEE Transactions on Parallel and Distributed Systems*, 14(7):640–654, 2003. DOI: [10.1109/TPDS.2003.1214317](https://doi.org/10.1109/TPDS.2003.1214317).

[34] Gabriel Rivera and Chau-Wen Tseng. Data transformations for eliminating conflict misses. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 38–49, 1998. DOI: [10.1145/277650.277661](https://doi.org/10.1145/277650.277661).

[35] Amjad Saab. Every expert counts: ExactMoE for memory-efficient W4A16 inference. *arXiv preprint arXiv:2608.15383*, 2026. DOI: [10.48550/arXiv.2608.15383](https://doi.org/10.48550/arXiv.2608.15383).

[36] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:2407.08608; DOI: [10.48550/arXiv.2407.08608](https://doi.org/10.48550/arXiv.2407.08608).

[37] Vyom Sharma and Debajyoti Datta. RaMP: Runtime-aware megakernel polymorphism for mixture-of-experts. *arXiv preprint arXiv:2604.26039*, 2026. DOI: [10.48550/arXiv.2604.26039](https://doi.org/10.48550/arXiv.2604.26039).

[38] Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu, and Christopher Ré. ThunderKittens: Simple, fast, and adorable AI kernels. In *International Conference on Learning Representations (ICLR)*, 2025. arXiv:2410.20399; DOI: [10.48550/arXiv.2410.20399](https://doi.org/10.48550/arXiv.2410.20399).

[39] Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Jack Kosaian, Mark Hoemmen, Haicheng Wu, Andrew Kerr, Matt Nicely, Duane Merrill, Dustyn Blasig, Fengqi Qiao, Piotr Majcher, Paul Springer, Markus Hohnerbach, Jin Wang, and Manish Gupta. CUTLASS 3.x and CuTe: Hierarchical layouts for high-performance tensor linear algebra. https://github.com/NVIDIA/cutlass, 2023.

[40] Philippe Tillet, H. T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)*, 2019. DOI: [10.1145/3315326.3318025](https://doi.org/10.1145/3315326.3318025).

[41] Vasily Volkov and James W. Demmel. Benchmarking GPUs to tune dense linear algebra. In *Proceedings of the ACM/IEEE Conference on Supercomputing (SC)*, pages 31:1–31:11, 2008. DOI: [10.1145/1413370.1413402](https://doi.org/10.1145/1413370.1413402).

[42] Yun Wang, Lingyun Yang, Bingrui Li, Yin Wang, and Fan Wu. BuddyMoE: Communication-efficient distributed MoE training via opportunistic pipelining. *arXiv preprint arXiv:2607.22481*, 2026. DOI: [10.48550/arXiv.2607.22481](https://doi.org/10.48550/arXiv.2607.22481).

[43] R. Clint Whaley and Jack J. Dongarra. Automatically tuned linear algebra software. In *Proceedings of the ACM/IEEE Conference on Supercomputing (SC)*, pages 1–27, 1998. DOI: [10.1109/SC.1998.10004](https://doi.org/10.1109/SC.1998.10004).

[44] Michael E. Wolf and Monica S. Lam. A data locality optimizing algorithm. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pages 30–44, 1991. DOI: [10.1145/113445.113449](https://doi.org/10.1145/113445.113449).

[45] Hang Yuan, Yuchen Zhang, and Wei Chen. TileMind: Decoupled affine cost modeling for automated GPU tensor kernel scheduling. *arXiv preprint arXiv:2608.09127*, 2026. DOI: [10.48550/arXiv.2608.09127](https://doi.org/10.48550/arXiv.2608.09127).

[46] Field G. Van Zee and Robert A. van de Geijn. BLIS: A framework for rapidly instantiating BLAS functionality. *ACM Transactions on Mathematical Software*, 41(3):14:1–14:33, 2015. DOI: [10.1145/2764454](https://doi.org/10.1145/2764454).

[47] Junyi Zhang, Tianyu Zhao, and Ke Wang. Hexcute: Automatic synthesis of conflict-free shared memory layouts for heterogeneous tensor cores. *arXiv preprint arXiv:2605.04192*, 2026. DOI: [10.48550/arXiv.2605.04192](https://doi.org/10.48550/arXiv.2605.04192).

[48] Keren Zhou, Mario Lezcano-Casado, Pawel Szczechura, Jiaqi Wu, and Philippe Tillet. Linear layouts: Robust code generation of efficient tensor computation using $\mathbb{F}_ 2$. *arXiv preprint arXiv:2505.23819*, 2025. DOI: [10.48550/arXiv.2505.23819](https://doi.org/10.48550/arXiv.2505.23819).
