#!/usr/bin/env python3
"""
Unified Hyperblocking Layout-Synthesis Compiler Pass (sim/hb_compiler.py).

Connects all four mechanisms of the paper into one deterministic pipeline:
  1. Access Matrix Extraction & Full-Matrix Integer Column-HNF Compression:
     Parses affine index expressions A[H * p + c] via Python AST, computes exact
     integer right-unimodular Column-HNF H U = [Lambda | 0] (|det U| = 1, Q = U^{-1}[:r,:]),
     and emits compact packed schedules (with deduplication when rank r < d).
     Non-affine / indirect subscripts (e.g., ragged MoE X[idx[m], k]) cleanly trigger
     a Fallback("NON_AFFINE_INDEX") decision routed to Stage 3 (M_crit gate).
  2. Zero-Associativity Partitioned Memory (ZAPM) Layout Synthesis:
     - Power-of-two SRAM (B = 2^beta banks): checks Theorem 1 sub-chunk rank
       coverage v_X == v, solves minimum-nnz GF(2) XOR matrix F across all
       access patterns (injective difference avoidance + surjective row rank),
       recognizes canonical Hopper TMA SWIZZLE_{32B,64B,128B} descriptors, and
       rejects cross-stage phase rotation when R * w_slice > B (full-warp loops).
     - Mixed-radix SRAM (B = 2^beta * q, q > 1): solves modular rotation L_mod
       (delta_row, delta_stage) at 0% waste.
     - Stateful DRAM row buffers (R_bytes = 1024 B): emits coupled row capsules
       for statically co-indexed operands (e.g., W4A16 weights + FP16 scales).
  3. CUDA Code Generation & Frozen-Parameter M_crit Dispatcher:
     Emits sim/generated_hb_kernels.cuh consumed directly by sim/cuda_silicon_bench.cu
     (including Exp 1A/6A swizzles, Exp 7 joint Column-HNF + min-nnz GF(2) strided
     conv-contraction kernels, and the frozen cross-model M_crit(E, N, K) gate).
"""

from __future__ import annotations

import argparse
import ast
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# Stage 1: AST Affine Index Parser & Exact Integer Column-HNF Compression
# =============================================================================


class NonAffineIndexError(ValueError):
    """Raised when an array subscript cannot be represented as H * p + c."""


def _eval_affine_ast(
    node: ast.AST, iterators: Sequence[str], param_env: Dict[str, int]
) -> Tuple[List[int], int]:
    """Parse an AST expression into (coeff_vector_over_iterators, const_offset)."""
    d = len(iterators)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return [0] * d, int(node.value)
        raise NonAffineIndexError(f"Non-integer constant {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in iterators:
            vec = [0] * d
            vec[iterators.index(node.id)] = 1
            return vec, 0
        if node.id in param_env:
            return [0] * d, int(param_env[node.id])
        raise NonAffineIndexError(f"Unbound or dynamic symbol '{node.id}'")
    if isinstance(node, ast.Subscript):
        raise NonAffineIndexError("Indirect subscript (e.g. idx[m]) is non-affine")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        vec, c = _eval_affine_ast(node.operand, iterators, param_env)
        if isinstance(node.op, ast.USub):
            return [-x for x in vec], -c
        return vec, c
    if isinstance(node, ast.BinOp):
        lv, lc = _eval_affine_ast(node.left, iterators, param_env)
        rv, rc = _eval_affine_ast(node.right, iterators, param_env)
        if isinstance(node.op, ast.Add):
            return [a + b for a, b in zip(lv, rv)], lc + rc
        if isinstance(node.op, ast.Sub):
            return [a - b for a, b in zip(lv, rv)], lc - rc
        if isinstance(node.op, ast.Mult):
            l_zero = all(v == 0 for v in lv)
            r_zero = all(v == 0 for v in rv)
            if l_zero:
                return [lc * b for b in rv], lc * rc
            if r_zero:
                return [a * rc for a in lv], lc * rc
            raise NonAffineIndexError("Product of two loop iterators is bilinear, not affine")
        raise NonAffineIndexError(f"Unsupported operator {type(node.op).__name__}")
    raise NonAffineIndexError(f"Unsupported AST node {type(node).__name__}")


def parse_subscript_spec(
    subscripts: Sequence[str], iterators: Sequence[str], param_env: Optional[Dict[str, int]] = None
) -> Tuple[List[List[int]], List[int]]:
    """Extract integer H (m x d) and c (m) from subscript expressions."""
    env = param_env or {}
    H: List[List[int]] = []
    c_vec: List[int] = []
    for expr in subscripts:
        tree = ast.parse(expr.strip(), mode="eval")
        row, c = _eval_affine_ast(tree.body, iterators, env)
        H.append(row)
        c_vec.append(c)
    return H, c_vec


def matmul_int(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> List[List[int]]:
    rows, inner, cols = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(inner)) for j in range(cols)] for i in range(rows)]


@dataclass
class HNFResult:
    H: List[List[int]]
    U: List[List[int]]
    U_inv: List[List[int]]
    Lambda: List[List[int]]
    Q: List[List[int]]
    rank: int
    needs_dedup: bool
    has_dilation: bool


def compute_column_hnf(H_in: Sequence[Sequence[int]]) -> HNFResult:
    """
    Compute exact full-matrix right-unimodular Column Hermite Normal Form:
        H U = [Lambda | 0],   U in GL_d(Z) (|det U| = 1),   Q = (U^{-1})[:r, :]
    Returns U, U^{-1}, Lambda (m x r), and Q (r x d).
    """
    m = len(H_in)
    d = len(H_in[0])
    A = [list(map(int, row)) for row in H_in]
    U = [[1 if i == j else 0 for j in range(d)] for i in range(d)]
    U_inv = [[1 if i == j else 0 for j in range(d)] for i in range(d)]

    def swap_cols(j1: int, j2: int) -> None:
        if j1 == j2:
            return
        for row in A:
            row[j1], row[j2] = row[j2], row[j1]
        for row in U:
            row[j1], row[j2] = row[j2], row[j1]
        U_inv[j1], U_inv[j2] = U_inv[j2], U_inv[j1]

    def negate_col(j: int) -> None:
        for row in A:
            row[j] = -row[j]
        for row in U:
            row[j] = -row[j]
        U_inv[j] = [-x for x in U_inv[j]]

    def add_col_multiple(dst: int, src: int, q: int) -> None:
        # Column op: col[dst] += q * col[src] on A and U; row[src] -= q * row[dst] on U_inv
        if q == 0:
            return
        for row in A:
            row[dst] += q * row[src]
        for row in U:
            row[dst] += q * row[src]
        for c in range(d):
            U_inv[src][c] -= q * U_inv[dst][c]

    piv_col = 0
    for i in range(m):
        if piv_col >= d:
            break
        # Check if any entry in row i columns >= piv_col is nonzero
        while True:
            nz = [j for j in range(piv_col, d) if A[i][j] != 0]
            if not nz:
                break
            # Choose column with smallest nonzero |A[i][j]|
            j_min = min(nz, key=lambda j: abs(A[i][j]))
            swap_cols(piv_col, j_min)
            if A[i][piv_col] < 0:
                negate_col(piv_col)
            piv = A[i][piv_col]
            reduced_all = True
            for j in range(piv_col + 1, d):
                if A[i][j] != 0:
                    q = A[i][j] // piv
                    add_col_multiple(j, piv_col, -q)
                    if A[i][j] != 0:
                        reduced_all = False
            if reduced_all and all(A[i][j] == 0 for j in range(piv_col + 1, d)):
                break
        if A[i][piv_col] != 0:
            if A[i][piv_col] < 0:
                negate_col(piv_col)
            # Reduce previous columns above/left of pivot to canonical HNF (0 <= A[i][j] < A[i][piv_col])
            for j in range(piv_col):
                q = A[i][j] // A[i][piv_col]
                add_col_multiple(j, piv_col, -q)
            piv_col += 1

    r = piv_col
    # Verify exact identities
    ident = [[1 if a == b else 0 for b in range(d)] for a in range(d)]
    assert matmul_int(U, U_inv) == ident, "U * U_inv != I"
    HU = matmul_int(H_in, U)
    for row in HU:
        assert all(val == 0 for val in row[r:]), f"Nonzero kernel tail in HU: {HU}"
    Lambda = [row[:r] for row in HU]
    Q = [list(row) for row in U_inv[:r]]
    has_dilation = any(
        abs(Lambda[i][j]) not in (0, 1) if i == j else Lambda[i][j] != 0
        for i in range(min(m, r))
        for j in range(r)
    )
    return HNFResult(
        H=[list(row) for row in H_in],
        U=U,
        U_inv=U_inv,
        Lambda=Lambda,
        Q=Q,
        rank=r,
        needs_dedup=(r < d),
        has_dilation=has_dilation,
    )


# =============================================================================
# Stage 2: Theorem 1 GF(2) Synthesis, L_mod Solver, & Fallback Diagnostics
# =============================================================================


def _gf2_rank(masks: Sequence[int]) -> int:
    basis: List[int] = []
    for m in masks:
        x = m
        for b in basis:
            lsb = b & -b
            if x & lsb:
                x ^= b
        if x:
            basis.append(x)
    return len(basis)


@dataclass
class AccessPattern:
    name: str
    addrs: List[int]  # distinct word addresses issued concurrently within the pattern beat


@dataclass
class GF2SynthResult:
    status: str  # "OK" or "FALLBACK"
    reason: str
    v_eff: int
    beta: int
    src_bits: List[int]
    cols: Optional[List[int]]  # length len(src_bits), bitmask over [0 .. beta-v-1]
    nnz: int
    feasible_count: int
    tma_swizzle_match: str
    formula: str


def synthesize_gf2_swizzle(
    patterns: Sequence[AccessPattern],
    beta: int = 5,
    v_align: int = 2,
    candidate_src_bits: Optional[Sequence[int]] = None,
) -> GF2SynthResult:
    """
    Exact Theorem 1 solver over linear GF(2) involution F mapping src_bits -> [v .. beta-1].
    Handles both injective (r_0 <= beta-v) and surjective (r_0 > beta-v) access patterns,
    and gracefully relaxes sub-chunk alignment v or returns FALLBACK if unsatisfiable.
    """
    bank_mask = (1 << beta) - 1
    # Determine aligned subspaces U_X^(0) and sub-chunk rank v_X for each pattern
    for v_try in range(v_align, -1, -1):
        v_mask = (1 << v_try) - 1
        chunk_bits = beta - v_try
        if chunk_bits <= 0:
            continue

        # Discover candidate source bits present in high address differences if not provided
        if candidate_src_bits is None:
            high_or = 0
            for pat in patterns:
                base = pat.addrs[0]
                for a in pat.addrs[1:]:
                    high_or |= (a ^ base) >> beta
            src_bits = [beta + b for b in range(20) if (high_or >> b) & 1]
        else:
            src_bits = [b for b in candidate_src_bits if b >= beta]

        if len(src_bits) > 5:
            # Prune to bits appearing in chunk-colliding pairs first to keep search exact & fast
            active = set()
            for pat in patterns:
                for i in range(len(pat.addrs)):
                    for j in range(i + 1, len(pat.addrs)):
                        u = pat.addrs[i] ^ pat.addrs[j]
                        if (u & bank_mask) == 0:
                            for sb in src_bits:
                                if (u >> sb) & 1:
                                    active.add(sb)
            src_bits = sorted(active)[:5]

        # Build aligned-pair constraints per pattern
        pat_pairs: List[Tuple[str, bool, List[int]]] = []
        subchunk_ok = True
        for pat in patterns:
            subchunk_ranks = _gf2_rank([((a ^ pat.addrs[0]) & v_mask) for a in pat.addrs[1:]])
            if subchunk_ranks < v_try:
                subchunk_ok = False
                break
            diffs: List[int] = []
            seen_d = set()
            for i in range(len(pat.addrs)):
                for j in range(i + 1, len(pat.addrs)):
                    u = pat.addrs[i] ^ pat.addrs[j]
                    if u != 0 and (u & v_mask) == 0 and u not in seen_d:
                        seen_d.add(u)
                        diffs.append(u)
            is_surjective = len({a >> v_try for a in pat.addrs}) > (1 << chunk_bits)
            pat_pairs.append((pat.name, is_surjective, diffs))

        if not subchunk_ok or not src_bits:
            continue

        n_s = len(src_bits)
        total_masks = 1 << (chunk_bits * n_s)
        best_nnz = 999
        best_cols: Optional[List[int]] = None
        feasible = 0

        for mask in range(total_masks):
            cols = []
            nnz = 0
            for j in range(n_s):
                cv = 0
                for r in range(chunk_bits):
                    bit = (mask >> (r * n_s + j)) & 1
                    cv |= bit << r
                    nnz += bit
                cols.append(cv)

            ok = True
            for _pname, is_surj, diffs in pat_pairs:
                if not is_surj:
                    for u in diffs:
                        low = (u & bank_mask) >> v_try
                        fh = 0
                        for j, sb in enumerate(src_bits):
                            if (u >> sb) & 1:
                                fh ^= cols[j]
                        if (low ^ fh) == 0:
                            ok = False
                            break
                else:
                    # Full row rank of M_F on chunk outputs (mapped vectors spanning Z_2^(beta-v))
                    out_vecs = []
                    for u in diffs:
                        low = (u & bank_mask) >> v_try
                        fh = 0
                        for j, sb in enumerate(src_bits):
                            if (u >> sb) & 1:
                                fh ^= cols[j]
                        out_vecs.append(low ^ fh)
                    if _gf2_rank(out_vecs) < chunk_bits:
                        ok = False
                if not ok:
                    break

            if ok:
                feasible += 1
                is_canonical = (cols == [(1 << i) if i < chunk_bits else 0 for i in range(n_s)])
                if nnz < best_nnz or (nnz == best_nnz and is_canonical):
                    best_nnz = nnz
                    best_cols = cols

        if best_cols is not None:
            terms = []
            for r in range(chunk_bits):
                xor_bits = [f"((a >> {src_bits[j]}) & 1)" for j in range(n_s) if (best_cols[j] >> r) & 1]
                if xor_bits:
                    terms.append(f"(({' ^ '.join(xor_bits)}) << {v_try + r})")
            formula = "a ^ " + " ^ ".join(terms) if terms else "a"
            # Check match with canonical Hopper TMA SWIZZLE_128B (byte bits [7..9] -> [4..6], i.e., word bits [5..7] -> [2..4] for 16-bit/32-bit 128B rows)
            tma_match = "NONE"
            if beta == 5 and v_try == 2 and src_bits == [5, 6, 7] and best_cols == [1, 2, 4]:
                tma_match = "CU_TENSOR_MAP_SWIZZLE_128B"
            return GF2SynthResult(
                status="OK",
                reason="Synthesized exact Theorem 1 involution",
                v_eff=v_try,
                beta=beta,
                src_bits=src_bits,
                cols=best_cols,
                nnz=best_nnz,
                feasible_count=feasible,
                tma_swizzle_match=tma_match,
                formula=formula,
            )

    return GF2SynthResult(
        status="FALLBACK",
        reason="NO_FEASIBLE_GF2_INVOLUTION",
        v_eff=0,
        beta=beta,
        src_bits=[],
        cols=None,
        nnz=-1,
        feasible_count=0,
        tma_swizzle_match="NONE",
        formula="UNSWIZZLED",
    )


def synthesize_tma_wgmma_plan(
    elem_bytes: int,
    major: str,
    mn_dim: int,
    k_dim: int,
) -> Dict:
    """
    Synthesize legal Hopper TMA (CUtensorMap) + wgmma (GmmaDescriptor) sub-box
    decomposition for arbitrary operand majorness (K-major vs MN-major),
    element width (FP16 2B vs FP8 1B), and non-128B / non-PoT inner widths.
    """
    assert major in ("K", "MN")
    inner_elems = k_dim if major == "K" else mn_dim
    inner_bytes = inner_elems * elem_bytes
    outer_elems = mn_dim if major == "K" else k_dim
    trans_flag = 0 if major == "K" else 1

    atom_meta = {
        128: ("CU_TENSOR_MAP_SWIZZLE_128B", 1, 1024),
        64: ("CU_TENSOR_MAP_SWIZZLE_64B", 2, 512),
        32: ("CU_TENSOR_MAP_SWIZZLE_32B", 3, 256),
        16: ("CU_TENSOR_MAP_SWIZZLE_NONE", 0, 128),
    }

    rem_bytes = inner_bytes
    offset_elems = 0
    sub_boxes: List[Dict] = []
    while rem_bytes > 0:
        chosen = 0
        for ab in (128, 64, 32, 16):
            if rem_bytes >= ab:
                chosen = ab
                break
        if chosen == 0:
            return {"status": "FALLBACK", "reason": f"UNALIGNED_INNER_BYTES_{inner_bytes}"}
        swz_enum, layout_type, sbo_bytes = atom_meta[chosen]
        sub_elems = chosen // elem_bytes
        lbo_bytes = 16 if major == "K" else (outer_elems * chosen if rem_bytes > chosen or offset_elems > 0 else 16)
        sub_boxes.append({
            "atom_bytes": chosen,
            "swizzle_enum": swz_enum,
            "layout_type": layout_type,
            "lbo_bytes": lbo_bytes,
            "sbo_bytes": sbo_bytes,
            "trans_flag": trans_flag,
            "inner_elems": sub_elems,
            "offset_inner_elems": offset_elems,
            "box_dim_0": sub_elems,
            "box_dim_1": outer_elems,
        })
        offset_elems += sub_elems
        rem_bytes -= chosen

    naive_128b_legal = (len(sub_boxes) == 1 and sub_boxes[0]["atom_bytes"] == 128 and major == "K")
    return {
        "status": "OK",
        "elem_bytes": elem_bytes,
        "major": major,
        "mn_dim": mn_dim,
        "k_dim": k_dim,
        "inner_bytes": inner_bytes,
        "is_heterogeneous": len(sub_boxes) > 1,
        "naive_k_major_128b_legal": naive_128b_legal,
        "sub_boxes": sub_boxes,
    }


def synthesize_mixed_radix_rotation(
    B: int, V: int, ld: int, rows: int, cols: int, stages: int = 3, stage_words_slice: int = 0
) -> Dict:
    """
    Synthesize modular rotation L_mod on non-PoT bank counts B = 2^beta * q:
      - When B | ld (and cols == ld, V | ld): in-row barrel shift
            L_mod(r, c; s) = s*(rows*ld) + r*ld + ((c + r*d_row + s*d_stage) % ld)
        is bijective on stages*rows*ld words with 0.00% waste and kappa_in=kappa_cr=1.
      - Otherwise (B does not divide ld): linear stride skew + stage gap
            L_mod(r, c; s) = s*(rows*(ld + d_row) + d_stage) + r*(ld + d_row) + c
        yields kappa_in=kappa_cr=1 with row waste d_row/(ld+d_row) and small stage gap.
    """
    st_words = stage_words_slice if stage_words_slice > 0 else min(8, max(V, (B // stages // V) * V))
    g_target = math.gcd(B, V)
    # Case 1: B | ld -> zero-waste bijective in-row barrel rotation
    if ld % B == 0 and cols == ld and cols % V == 0:
        r_grp = B // V
        for d_row in range(0, B, V):
            if math.gcd(d_row, B) != g_target and B % V == 0:
                pass
            # Check full-tile intra-stage across all row waves & columns
            intra_ok = True
            for r0 in range(0, max(1, rows - r_grp + 1)):
                for c0 in range(0, cols, V):
                    seen_b = {((r0 + r) * ld + ((c0 + (r0 + r) * d_row) % cols) + v) % B for r in range(r_grp) for v in range(V)}
                    if len(seen_b) < r_grp * V:
                        intra_ok = False
                        break
                if not intra_ok:
                    break
            if not intra_ok:
                continue
            for d_stage in range(V, B, V):
                stage_banks = {((s * rows * ld + ((w + s * d_stage) % cols)) % B) for s in range(stages) for w in range(st_words)}
                if len(stage_banks) == stages * st_words:
                    return {
                        "status": "OK",
                        "mode": "barrel_in_row",
                        "B": B,
                        "V": V,
                        "ld": ld,
                        "delta_row": d_row,
                        "delta_stage": d_stage,
                        "kappa_intra": 1.0,
                        "kappa_cross": 1.0,
                        "row_waste_pct": 0.0,
                        "waste_pct": 0.0,
                    }

    # Case 2: B does not divide ld -> coprime stride skew + stage gap
    useful_words = stages * rows * cols
    for d_row in range(0, B, V):
        if math.gcd(ld + d_row, B) != g_target:
            continue
        stride = ld + d_row
        # Verify full-tile intra-stage across all row waves & columns
        r_grp = B // V
        intra_ok = True
        for r0 in range(0, max(1, rows - r_grp + 1)):
            for c0 in range(0, cols, V):
                seen_b = {(((r0 + r) * stride + c0 + v) % B) for r in range(r_grp) for v in range(V)}
                if len(seen_b) < r_grp * V:
                    intra_ok = False
                    break
            if not intra_ok:
                break
        if not intra_ok:
            continue
        for d_stage in range(V, B, V):
            stage_banks = {((s * (rows * stride + d_stage) + w) % B) for s in range(stages) for w in range(st_words)}
            if len(stage_banks) == stages * st_words:
                alloc_words = stages * rows * stride + (stages - 1) * d_stage
                return {
                    "status": "OK",
                    "mode": "linear_stride_skew",
                    "B": B,
                    "V": V,
                    "ld": ld,
                    "delta_row": d_row,
                    "delta_stage": d_stage,
                    "kappa_intra": 1.0,
                    "kappa_cross": 1.0,
                    "row_waste_pct": round(100.0 * (stride - ld) / stride, 2),
                    "waste_pct": round(100.0 * (alloc_words - useful_words) / alloc_words, 2),
                }
    return {"status": "FALLBACK", "reason": "NO_FEASIBLE_LMOD"}


def decide_cross_stage_rotation(B: int, slice_banks: int, num_stages: int) -> Dict:
    """Eq. (9) feasibility test: rotate across stages iff R * w_slice <= B."""
    if num_stages * slice_banks > B:
        return {
            "enable_rotation": False,
            "reason": f"R*w_slice={num_stages}*{slice_banks} > B={B} (full-warp pipeline; rot ALU hurts throughput)",
        }
    v_align = slice_banks // 2 if slice_banks >= 4 else 1
    best_delta = None
    best_dist = -1
    for d in range(v_align, 4 * B, v_align):
        bases = [(r * d) % B for r in range(num_stages)]
        min_dist = min(
            min((bases[i] - bases[j]) % B, (bases[j] - bases[i]) % B)
            for i in range(num_stages)
            for j in range(i + 1, num_stages)
        )
        if min_dist >= slice_banks and min_dist > best_dist:
            best_dist = min_dist
            best_delta = d
            break
    if best_delta is None:
        return {"enable_rotation": False, "reason": "No disjoint circular phase offset"}
    return {"enable_rotation": True, "delta_0": best_delta, "delta_mod_B": best_delta % B, "min_circular_dist": best_dist}


# =============================================================================
# Stage 3: Unified Compiler-Facing Representation (ZAPMTarget + WorkloadSpec)
# =============================================================================


@dataclass(frozen=True)
class ZAPMTarget:
    """Unified hardware target descriptor across SMEM, HBM row buffers, and NPU SBUF."""

    name: str
    tier: str  # "gpu_smem", "npu_sbuf", "dram_row"
    banks: int
    word_bytes: int
    vec_words: int
    capacity_bytes: int
    row_bytes: int = 0
    sm_count: int = 0


@dataclass(frozen=True)
class WorkloadSpec:
    """Unified compiler-facing workload descriptor consumed by compile_workload()."""

    name: str
    subscripts: Sequence[str]
    loop_vars: Sequence[str]
    param_env: Dict[str, int] = field(default_factory=dict)
    access_patterns: Sequence[AccessPattern] = ()
    candidate_src_bits: Optional[Sequence[int]] = None
    num_stages: int = 1
    slice_banks: int = 32
    quant_group_size: int = 0
    weight_bits: int = 16
    scale_bytes: int = 2
    dynamic_m_axis: bool = False


@dataclass(frozen=True)
class CapsulePlan:
    """Offline coupled row capsule layout for stateful DRAM row buffers."""

    status: str
    row_bytes: int
    groups_per_capsule: int
    weight_bytes: int
    scale_bytes: int
    slack_bytes: int
    payload_density_pct: float
    separate_bdl_density_pct: float
    footprint_reduction_pct: float
    bdl_overhead_pct: float


@dataclass
class CompiledLayoutPlan:
    """Unified compiler output across HNF, GF(2)/L_mod, Stage Rotation, Capsule, and M_crit."""

    workload_name: str
    target: ZAPMTarget
    hnf: Optional[HNFResult]
    gf2: Optional[GF2SynthResult]
    mixed_radix: Optional[Dict]
    stage_rotation: Optional[Dict]
    capsule: Optional[CapsulePlan]
    moe_gate: Optional[str]
    fallbacks: List[str]
    compile_time_ms: float


def synthesize_dram_row_capsule(
    row_bytes: int = 1024,
    group_size: int = 32,
    weight_bits: int = 4,
    scale_bytes: int = 2,
    burst_bytes: int = 16,
) -> CapsulePlan:
    """Pack maximal burst-aligned quantization groups (weights + scales) into one DRAM row."""
    if row_bytes <= 0 or group_size <= 0:
        return CapsulePlan("SKIPPED", row_bytes, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    w_bytes_per_grp = (group_size * weight_bits) // 8
    # Choose largest group count k*burst_bytes <= row_bytes with burst-aligned W slice
    best_g = 0
    for g in range(1, row_bytes // (w_bytes_per_grp + scale_bytes) + 1):
        wb = g * w_bytes_per_grp
        sb = g * scale_bytes
        if wb % burst_bytes == 0 and wb + sb <= row_bytes:
            best_g = g
    if best_g == 0:
        return CapsulePlan("FALLBACK", row_bytes, 0, 0, 0, row_bytes, 0.0, 0.0, 0.0, 0.0)
    wb = best_g * w_bytes_per_grp
    sb = best_g * scale_bytes
    useful = wb + sb
    slack = row_bytes - useful
    density_cap = round(100.0 * useful / row_bytes, 2)
    sep_bytes = row_bytes + sb  # Separate row-aligned W row + S tile
    density_bdl = round(100.0 * useful / sep_bytes, 2)
    fp_red = round(100.0 * (sep_bytes - row_bytes) / sep_bytes, 2)
    bdl_ovh = round(100.0 * (sep_bytes - row_bytes) / row_bytes, 2)
    return CapsulePlan(
        status="OK",
        row_bytes=row_bytes,
        groups_per_capsule=best_g,
        weight_bytes=wb,
        scale_bytes=sb,
        slack_bytes=slack,
        payload_density_pct=density_cap,
        separate_bdl_density_pct=density_bdl,
        footprint_reduction_pct=fp_red,
        bdl_overhead_pct=bdl_ovh,
    )


def compile_workload(spec: WorkloadSpec, target: ZAPMTarget) -> CompiledLayoutPlan:
    """Unified compiler entry point lowered onto a common ZAPMTarget IR."""
    t0 = time.perf_counter()
    fallbacks: List[str] = []
    hnf_res: Optional[HNFResult] = None
    moe_gate: Optional[str] = None
    if spec.subscripts:
        try:
            H_mat, _c = parse_subscript_spec(spec.subscripts, spec.loop_vars, spec.param_env)
            hnf_res = compute_column_hnf(H_mat)
        except NonAffineIndexError as exc:
            msg = f"NON_AFFINE_INDEX ({exc}) -> Route to M_crit(E, N, K) runtime gate"
            fallbacks.append(msg)
            moe_gate = msg
    elif spec.dynamic_m_axis:
        moe_gate = "DYNAMIC_M_AXIS -> Route to frozen SM-wave M_crit(E, N, K) gate"

    gf2_res: Optional[GF2SynthResult] = None
    mr_res: Optional[Dict] = None
    is_pot = target.banks > 0 and (target.banks & (target.banks - 1)) == 0
    if spec.access_patterns:
        if is_pot and target.tier == "gpu_smem":
            beta = int(round(math.log2(target.banks)))
            v_align = int(round(math.log2(max(1, target.vec_words))))
            gf2_res = synthesize_gf2_swizzle(
                spec.access_patterns,
                beta=beta,
                v_align=v_align,
                candidate_src_bits=spec.candidate_src_bits,
            )
            if gf2_res.status != "OK":
                fallbacks.append(gf2_res.reason)
        elif not is_pot and target.tier == "npu_sbuf":
            ld_u = max(target.banks * target.vec_words, 64)
            mr_res = synthesize_mixed_radix_rotation(
                B=target.banks, V=target.vec_words, ld=ld_u, rows=32, cols=ld_u, stages=spec.num_stages
            )
            if mr_res.get("status") != "OK":
                fallbacks.append(str(mr_res.get("reason", "NO_FEASIBLE_LMOD")))

    rot_res: Optional[Dict] = None
    if spec.num_stages > 1 and target.tier == "gpu_smem":
        rot_res = decide_cross_stage_rotation(B=target.banks, slice_banks=spec.slice_banks, num_stages=spec.num_stages)
        if not rot_res["enable_rotation"]:
            fallbacks.append(rot_res["reason"])

    cap_res: Optional[CapsulePlan] = None
    if spec.quant_group_size > 0 and target.row_bytes > 0:
        cap_res = synthesize_dram_row_capsule(
            row_bytes=target.row_bytes,
            group_size=spec.quant_group_size,
            weight_bits=spec.weight_bits,
            scale_bytes=spec.scale_bytes,
        )

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return CompiledLayoutPlan(
        workload_name=spec.name,
        target=target,
        hnf=hnf_res,
        gf2=gf2_res,
        mixed_radix=mr_res,
        stage_rotation=rot_res,
        capsule=cap_res,
        moe_gate=moe_gate,
        fallbacks=fallbacks,
        compile_time_ms=dt_ms,
    )


def _avg_ms(fn, reps: int = 20) -> Tuple[object, float]:
    res = fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        res = fn()
    return res, round(((time.perf_counter() - t0) / reps) * 1000.0, 4)


def run_compiler_pipeline() -> Dict:
    """Run all compiler stages on the unified ZAPMTarget + WorkloadSpec suite."""
    t_pipe0 = time.perf_counter()
    tgt_h100_smem = ZAPMTarget("H100_SMEM", "gpu_smem", banks=32, word_bytes=4, vec_words=4, capacity_bytes=228 * 1024, sm_count=132)
    tgt_hbm2 = ZAPMTarget("JEDEC_HBM2", "dram_row", banks=16, word_bytes=4, vec_words=4, capacity_bytes=16384, row_bytes=1024)

    # 1. Column-HNF specs (timed)
    hnf_1998, ms_hnf_1998 = _avg_ms(lambda: compute_column_hnf([[0, 0, 2], [1, 0, 1]]))
    hnf_rankdef, ms_hnf_rank = _avg_ms(lambda: compute_column_hnf([[4, 0, 6], [0, 2, 2]]))
    H_conv, c_conv = parse_subscript_spec(["4*h_o + 6*r"], ["h_o", "r"], {})
    assert c_conv == [0]
    hnf_conv, ms_hnf_conv = _avg_ms(lambda: compute_column_hnf(H_conv))
    H_conv_s2d1, c_conv_s2d1 = parse_subscript_spec(["2*h_o + r"], ["h_o", "r"], {})
    assert c_conv_s2d1 == [0]
    hnf_conv_s2d1, ms_hnf_s2d1 = _avg_ms(lambda: compute_column_hnf(H_conv_s2d1))

    # Non-affine MoE gather routed through compile_workload()
    moe_spec = WorkloadSpec("MoE_Ragged_FFN", subscripts=["idx[m]", "k"], loop_vars=["m", "k"], dynamic_m_axis=True)
    moe_plan, ms_moe = _avg_ms(lambda: compile_workload(moe_spec, tgt_h100_smem))

    # 2. Theorem 1 GF(2) SMEM synthesis specs (timed):
    p_a_stage = AccessPattern("A_stage", [(4 * (lam & 7)) * 128 + (lam >> 3) for lam in range(32)])
    p_a_frag = AccessPattern("A_frag_ModelS", [0 * 128 + 8 * (lam >> 2) + (lam & 3) for lam in range(32)])
    gf2_fp32, ms_gf2_fp32 = _avg_ms(lambda: synthesize_gf2_swizzle([p_a_stage, p_a_frag], beta=5, v_align=2), reps=10)
    assert gf2_fp32.status == "OK" and gf2_fp32.nnz == 4, f"Unexpected fp32 GF(2): {gf2_fp32}"

    p_a_frag_q = [
        AccessPattern(
            f"A_frag_ModelQ_p{ph}",
            [0 * 128 + 8 * (lam >> 2) + (lam & 3) for lam in range(8 * ph, 8 * (ph + 1))],
        )
        for ph in range(4)
    ]
    gf2_fp32_q, ms_gf2_fp32_q = _avg_ms(
        lambda: synthesize_gf2_swizzle([p_a_stage, *p_a_frag_q], beta=5, v_align=2), reps=10
    )
    assert gf2_fp32_q.status == "OK" and gf2_fp32_q.nnz == 3, f"Unexpected ModelQ GF(2): {gf2_fp32_q}"

    tma_plans = {
        "fp16_k64_k": synthesize_tma_wgmma_plan(2, "K", 64, 64),
        "fp16_k32_k": synthesize_tma_wgmma_plan(2, "K", 64, 32),
        "fp16_k48_k": synthesize_tma_wgmma_plan(2, "K", 64, 48),
        "fp16_k96_k": synthesize_tma_wgmma_plan(2, "K", 64, 96),
        "fp16_k64_mn": synthesize_tma_wgmma_plan(2, "MN", 64, 64),
        "fp8_k64_k": synthesize_tma_wgmma_plan(1, "K", 64, 64),
    }

    p_tc_ldmatrix = AccessPattern("ldmatrix_8x8", [r * 32 + c * 4 + w for r in range(8) for c in range(1) for w in range(4)])
    p_tc_col_quads = AccessPattern("col_quads_128B", [r * 32 + w for r in range(8) for w in range(4)])
    gf2_fp16_128b, ms_gf2_fp16 = _avg_ms(
        lambda: synthesize_gf2_swizzle([p_tc_col_quads, p_tc_ldmatrix], beta=5, v_align=2, candidate_src_bits=[5, 6, 7]),
        reps=10,
    )

    # Unified compile_workload check for Exp 7 & Exp 6A
    exp7_plan = compile_workload(
        WorkloadSpec("Exp7_StridedConv_HNF_GF2", ["4*h_o + 6*r"], ["h_o", "r"], access_patterns=[p_a_stage, p_a_frag], num_stages=3, slice_banks=32),
        tgt_h100_smem,
    )

    # 3. Cross-stage rotation checks
    rot_subbeat = decide_cross_stage_rotation(B=32, slice_banks=8, num_stages=3)
    rot_fullwarp = decide_cross_stage_rotation(B=32, slice_banks=32, num_stages=3)

    # 4. Mixed-radix scratchpads (Table 4, timed across all 6 plans)
    def _run_mr():
        return [
            synthesize_mixed_radix_rotation(B=12, V=4, ld=96, rows=32, cols=96, stage_words_slice=4),
            synthesize_mixed_radix_rotation(B=24, V=4, ld=96, rows=32, cols=96, stage_words_slice=8),
            synthesize_mixed_radix_rotation(B=24, V=4, ld=128, rows=32, cols=128, stage_words_slice=8),
            synthesize_mixed_radix_rotation(B=36, V=4, ld=144, rows=32, cols=144, stage_words_slice=8),
            synthesize_mixed_radix_rotation(B=48, V=4, ld=96, rows=32, cols=96, stage_words_slice=8),
            synthesize_mixed_radix_rotation(B=31, V=1, ld=62, rows=32, cols=62, stage_words_slice=8),
        ]

    mixed_radix, ms_mr6 = _avg_ms(_run_mr, reps=20)

    # Unified compile_workload check for mixed-radix NPU SBUF (B=36, V=4)
    tgt_npu = ZAPMTarget("NPU_SBUF_36", "npu_sbuf", banks=36, word_bytes=4, vec_words=4, capacity_bytes=2 * 1024 * 1024)
    npu_spec = WorkloadSpec(
        "NPU_MixedRadix_B36",
        subscripts=["r", "c"],
        loop_vars=["r", "c"],
        access_patterns=[AccessPattern("SBUF_beat", [0])],
        num_stages=3,
    )
    npu_plan = compile_workload(npu_spec, tgt_npu)

    # 5. Coupled DRAM 1KB Row Capsule (W4A16 G=32, timed via unified compile_workload)
    w4a16_spec = WorkloadSpec("W4A16_GEMV_Capsule", [], [], quant_group_size=32, weight_bits=4, scale_bytes=2)
    cap_plan_wrapped, ms_cap = _avg_ms(lambda: compile_workload(w4a16_spec, tgt_hbm2), reps=20)
    capsule_w4a16 = cap_plan_wrapped.capsule
    assert capsule_w4a16 is not None

    compile_timings = {
        "hnf_single_ms": ms_hnf_conv,
        "hnf_3cases_ms": round(ms_hnf_1998 + ms_hnf_rank + ms_hnf_conv, 4),
        "gf2_fp32_split_bits_ms": ms_gf2_fp32,
        "gf2_fp16_tma_128b_ms": ms_gf2_fp16,
        "mixed_radix_6configs_ms": ms_mr6,
        "dram_capsule_ms": ms_cap,
        "moe_ast_fallback_ms": ms_moe,
        "total_all_tiers_ms": round(ms_hnf_conv + ms_gf2_fp32 + ms_gf2_fp16 + ms_mr6 + ms_cap + ms_moe, 4),
        "wall_clock_first_call_ms": round((time.perf_counter() - t_pipe0) * 1000.0, 2),
    }

    return {
        "hnf_1998": hnf_1998,
        "hnf_rankdef": hnf_rankdef,
        "hnf_conv_exp7": hnf_conv,
        "hnf_conv_s2d1": hnf_conv_s2d1,
        "moe_gather_fallback": {"status": "FALLBACK", "detail": moe_plan.moe_gate},
        "gf2_fp32_128x32": gf2_fp32,
        "gf2_fp32_model_q": gf2_fp32_q,
        "gf2_fp16_128B": gf2_fp16_128b,
        "tma_wgmma_plans": tma_plans,
        "rot_subbeat_3stage": rot_subbeat,
        "rot_fullwarp_3stage": rot_fullwarp,
        "mixed_radix_plans": mixed_radix,
        "dram_capsule_w4a16": capsule_w4a16,
        "unified_exp7_plan": exp7_plan,
        "unified_moe_plan": moe_plan,
        "unified_npu_plan": npu_plan,
        "unified_capsule_plan": cap_plan_wrapped,
        "compile_timings_ms": compile_timings,
    }


def emit_cuda_header(out_path: Path, ir: Dict) -> None:
    """Emit compilable CUDA/C++17 header sim/generated_hb_kernels.cuh."""
    hnf_conv: HNFResult = ir["hnf_conv_exp7"]
    gf2_fp32: GF2SynthResult = ir["gf2_fp32_128x32"]
    gf2_fp16: GF2SynthResult = ir["gf2_fp16_128B"]
    cap: CapsulePlan = ir["dram_capsule_w4a16"]
    assert gf2_fp32.cols is not None and gf2_fp16.cols is not None

    q0, q1 = hnf_conv.Q[0][0], hnf_conv.Q[0][1]
    lam0 = hnf_conv.Lambda[0][0]
    u00, u01 = hnf_conv.U[0][0], hnf_conv.U[0][1]
    u10, u11 = hnf_conv.U[1][0], hnf_conv.U[1][1]

    # Build exact C++ bitwise XOR expressions from synthesized GF(2) columns & source bits
    def build_word_swizzle_expr(res: GF2SynthResult) -> str:
        terms = []
        chunk_bits = res.beta - res.v_eff
        assert res.cols is not None
        for r in range(chunk_bits):
            xb = [f"((word_addr >> {res.src_bits[j]}) & 1)" for j in range(len(res.src_bits)) if (res.cols[j] >> r) & 1]
            if xb:
                terms.append(f"(({' ^ '.join(xb)}) << {res.v_eff + r})")
        return "word_addr ^ " + " ^ ".join(terms) if terms else "word_addr"

    def build_hoisted_parts(res: GF2SynthResult) -> tuple[str, str]:
        chunk_bits = res.beta - res.v_eff
        assert res.cols is not None
        m_terms = []
        k_terms = []
        for r in range(chunk_bits):
            mb = [f"((m >> {res.src_bits[j]}) & 1)" for j in range(len(res.src_bits)) if res.src_bits[j] < 7 and ((res.cols[j] >> r) & 1)]
            kb = [f"((k >> {res.src_bits[j] - 7}) & 1)" for j in range(len(res.src_bits)) if res.src_bits[j] >= 7 and ((res.cols[j] >> r) & 1)]
            if mb:
                m_terms.append(f"(({' ^ '.join(mb)}) << {res.v_eff + r})")
            if kb:
                k_terms.append(f"(({' ^ '.join(kb)}) << {res.v_eff + r})")
        m_e = "m ^ " + " ^ ".join(m_terms) if m_terms else "m"
        k_e = " ^ ".join(k_terms) if k_terms else "0"
        return m_e, k_e

    fp32_expr = build_word_swizzle_expr(gf2_fp32)
    fp32_m_expr, fp32_k_expr = build_hoisted_parts(gf2_fp32)
    fp16_expr = build_word_swizzle_expr(gf2_fp16)

    src = f"""// ============================================================================
// AUTO-GENERATED BY sim/hb_compiler.py — DO NOT EDIT BY HAND
// Unified Hyperblocking Layout-Synthesis Compiler Pass (HNF + GF(2) + M_crit)
// ============================================================================
#pragma once

#include <cstdint>

namespace hb_gen {{

// ----------------------------------------------------------------------------
// 1. Column-HNF Lattice Compression Metadata (Exp 7: X[b, 4*h_o + 6*r, c])
//    H = [[{hnf_conv.H[0][0]}, {hnf_conv.H[0][1]}]] -> Lambda = [[{lam0}]], Q = [[{q0}, {q1}]],
//    U = [[{u00}, {u01}], [{u10}, {u11}]] (|det U| = 1, rank r={hnf_conv.rank} < d={len(hnf_conv.H[0])})
// ----------------------------------------------------------------------------
constexpr int HNF_CONV_STRIDE_H = {hnf_conv.H[0][0]};
constexpr int HNF_CONV_DILATION_R = {hnf_conv.H[0][1]};
constexpr int HNF_CONV_LAMBDA = {lam0};
constexpr int HNF_CONV_Q0 = {q0};
constexpr int HNF_CONV_Q1 = {q1};
constexpr int HNF_CONV_U00 = {u00};
constexpr int HNF_CONV_U01 = {u01};
constexpr int HNF_CONV_U10 = {u10};
constexpr int HNF_CONV_U11 = {u11};

__host__ __device__ __forceinline__ int hnf_conv_q(int h_o, int r) {{
  return HNF_CONV_Q0 * h_o + HNF_CONV_Q1 * r;
}}

__host__ __device__ __forceinline__ int hnf_conv_phys_row(int q) {{
  return HNF_CONV_LAMBDA * q;
}}

// ----------------------------------------------------------------------------
// 2. Synthesized Theorem 1 Minimum-nnz GF(2) SMEM Involutions
//    FP32 128x32 (nnz={gf2_fp32.nnz}, {gf2_fp32.feasible_count} feasible): {gf2_fp32.formula}
//    FP16 128B (nnz={gf2_fp16.nnz}, TMA match={gf2_fp16.tma_swizzle_match}): {gf2_fp16.formula}
//    Full-warp cross-stage rotation: {(ir["rot_fullwarp_3stage"]["enable_rotation"] and "ENABLED") or "DISABLED"} ({ir["rot_fullwarp_3stage"]["reason"]})
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__ int gf2_swizzle_fp32_word(int word_addr) {{
  return {fp32_expr};
}}

__host__ __device__ __forceinline__ int gf2_swizzle_fp32_m(int m) {{
  return {fp32_m_expr};
}}

__host__ __device__ __forceinline__ int gf2_swizzle_fp32_k_xor(int k) {{
  return {fp32_k_expr};
}}

__host__ __device__ __forceinline__ int gf2_swizzle_fp16_128b_half(int row, int col) {{
  int word_addr = (row << 5) + (col >> 1);
  int swz_word = {fp16_expr};
  return (swz_word << 1) | (col & 1);
}}

// Compiler-synthesized Hopper TMA + wgmma descriptor constants
constexpr int TMA_K32_LAYOUT_TYPE = {ir["tma_wgmma_plans"]["fp16_k32_k"]["sub_boxes"][0]["layout_type"]};
constexpr int TMA_K32_SBO_BYTES = {ir["tma_wgmma_plans"]["fp16_k32_k"]["sub_boxes"][0]["sbo_bytes"]};
constexpr int TMA_K48_B0_ELEMS = {ir["tma_wgmma_plans"]["fp16_k48_k"]["sub_boxes"][0]["inner_elems"]};
constexpr int TMA_K48_B0_LAYOUT = {ir["tma_wgmma_plans"]["fp16_k48_k"]["sub_boxes"][0]["layout_type"]};
constexpr int TMA_K48_B0_SBO = {ir["tma_wgmma_plans"]["fp16_k48_k"]["sub_boxes"][0]["sbo_bytes"]};
constexpr int TMA_K48_B1_ELEMS = {ir["tma_wgmma_plans"]["fp16_k48_k"]["sub_boxes"][1]["inner_elems"]};
constexpr int TMA_K48_B1_LAYOUT = {ir["tma_wgmma_plans"]["fp16_k48_k"]["sub_boxes"][1]["layout_type"]};
constexpr int TMA_K48_B1_SBO = {ir["tma_wgmma_plans"]["fp16_k48_k"]["sub_boxes"][1]["sbo_bytes"]};
constexpr int TMA_K96_B0_ELEMS = {ir["tma_wgmma_plans"]["fp16_k96_k"]["sub_boxes"][0]["inner_elems"]};
constexpr int TMA_K96_B1_ELEMS = {ir["tma_wgmma_plans"]["fp16_k96_k"]["sub_boxes"][1]["inner_elems"]};
constexpr int TMA_MN64_TRANS_B = {ir["tma_wgmma_plans"]["fp16_k64_mn"]["sub_boxes"][0]["trans_flag"]};
constexpr int TMA_MN64_SBO = {ir["tma_wgmma_plans"]["fp16_k64_mn"]["sub_boxes"][0]["sbo_bytes"]};
constexpr int TMA_FP8_K64_LAYOUT = {ir["tma_wgmma_plans"]["fp8_k64_k"]["sub_boxes"][0]["layout_type"]};
constexpr int TMA_FP8_K64_SBO = {ir["tma_wgmma_plans"]["fp8_k64_k"]["sub_boxes"][0]["sbo_bytes"]};

// ----------------------------------------------------------------------------
// 3. Coupled 1 KB DRAM Row Capsule Specification (Exp 3 / HBM2 Model)
//    Packs {cap.groups_per_capsule} groups ({cap.weight_bytes} B W + {cap.scale_bytes} B S + {cap.slack_bytes} B slack = {cap.row_bytes} B, {cap.payload_density_pct}% density)
// ----------------------------------------------------------------------------
struct Capsule1KBConfig {{
  static constexpr int ROW_BYTES = {cap.row_bytes};
  static constexpr int GROUPS = {cap.groups_per_capsule};
  static constexpr int WEIGHT_BYTES = {cap.weight_bytes};
  static constexpr int SCALE_BYTES = {cap.scale_bytes};
  static constexpr int SLACK_BYTES = {cap.slack_bytes};
}};

// ----------------------------------------------------------------------------
// 4. Frozen-Parameter Predictive M_crit(E, N, K) Gate (Proposition 1)
//    Trained exclusively on one source workload using non-endpoint anchors;
//    evaluated zero-shot on unseen model widths N and reduction depths K.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__ int predict_m_crit_frozen(
    double beta_base,
    double beta_inv_n,
    double beta_inv_k,
    double n_ref,
    double k_ref,
    int K,
    int N) {{
  double m_est = beta_base + beta_inv_n * (n_ref / static_cast<double>(N))
                 + beta_inv_k * (k_ref / static_cast<double>(K));
  int cut = static_cast<int>(m_est);
  return (cut < 1) ? 1 : (cut + 1);
}}

__host__ __device__ __forceinline__ int predict_m_crit_sm_wave(
    int mc_train,
    int e_train,
    int n_train,
    int e_target,
    int n_target,
    int sm_count) {{
  if (mc_train <= 8) return 8;
  double tiles_tr = static_cast<double>(e_train) * (static_cast<double>(n_train) / 64.0);
  double tiles_tg = static_cast<double>(e_target) * (static_cast<double>(n_target) / 64.0);
  double u_tr = static_cast<double>(sm_count) / tiles_tr;
  double u_tg = static_cast<double>(sm_count) / tiles_tg;
  if (u_tr < 1.0) u_tr = 1.0;
  if (u_tg < 1.0) u_tg = 1.0;
  int cut = static_cast<int>(static_cast<double>(mc_train) * (u_tg / u_tr) + 0.5);
  return (cut < 8) ? 8 : cut;
}}

#if defined(__CUDACC__)
// Compiler-emitted Column-HNF compacted prologue kernel for strided dilated conv
// Y[b, h_o, n] = sum_{{r,c}} X[b, 4*h_o + 6*r, c] * W[r, c, n]
// Compacts ONLY the accessed lattice X_hb[b, q, c] = X[b, HNF_CONV_LAMBDA * q, c]
// without duplicating overlapping windows (unlike im2col) and without dropping odd
// offsets (unlike column-subset H_tilde^{{-1}}).
__global__ void hb_gen_hnf_conv_pack_kernel(const float* __restrict__ X_phys,
                                            float* __restrict__ X_hnf,
                                            int B,
                                            int H_phys,
                                            int Q_comp,
                                            int C) {{
  size_t total = static_cast<size_t>(B) * Q_comp * C;
  for (size_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4ULL;
       idx + 3 < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x * 4ULL) {{
    size_t tmp = idx;
    int c = static_cast<int>(tmp % C);
    tmp /= C;
    int q = static_cast<int>(tmp % Q_comp);
    int b = static_cast<int>(tmp / Q_comp);
    int h_phys = hnf_conv_phys_row(q);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (h_phys < H_phys) {{
      v = *reinterpret_cast<const float4*>(
          &X_phys[(static_cast<size_t>(b) * H_phys + h_phys) * C + c]);
    }}
    *reinterpret_cast<float4*>(
        &X_hnf[(static_cast<size_t>(b) * Q_comp + q) * C + c]) = v;
  }}
}}
#endif

}}  // namespace hb_gen
"""
    out_path.write_text(src, encoding="utf-8")


def run_self_test(ir: Dict) -> None:
    """Verify exact compiler guarantees including failure modes, unified IR, and timings."""
    # 1. Verify Column-HNF on 1998, 2D rank-deficient, and Exp 7 dilated conv
    h1: HNFResult = ir["hnf_1998"]
    assert h1.Lambda == [[2, 0], [0, 1]] and h1.needs_dedup
    h2: HNFResult = ir["hnf_rankdef"]
    assert h2.Lambda == [[2, 0], [0, 2]] and h2.Q == [[2, 0, 3], [0, 1, 1]] and h2.needs_dedup
    h3: HNFResult = ir["hnf_conv_exp7"]
    assert h3.Lambda == [[2]] and h3.Q == [[2, 3]] and h3.needs_dedup
    phys_set = set()
    q_set = set()
    for ho in range(64):
        for r in range(4):
            y = 4 * ho + 6 * r
            q = h3.Q[0][0] * ho + h3.Q[0][1] * r
            assert h3.Lambda[0][0] * q == y
            phys_set.add(y)
            q_set.add(q)
    assert len(phys_set) == len(q_set) and len(q_set) == 134, f"len={len(q_set)}"
    h4: HNFResult = ir["hnf_conv_s2d1"]
    assert h4.Lambda == [[1]] and h4.Q == [[2, 1]] and h4.needs_dedup and not h4.has_dilation
    q_s2d1 = {h4.Q[0][0] * ho + h4.Q[0][1] * r for ho in range(64) for r in range(7)}
    assert len(q_s2d1) == 133 and min(q_s2d1) == 0 and max(q_s2d1) == 132

    # 2. Verify graceful fallback on non-affine indexing & unsatisfiable GF(2) pattern
    assert ir["moe_gather_fallback"]["status"] == "FALLBACK"
    assert ir["unified_moe_plan"].moe_gate is not None
    unsat = synthesize_gf2_swizzle(
        [AccessPattern("bad_stride_no_high", [4 * b for b in range(8)])],
        beta=5,
        v_align=2,
        candidate_src_bits=[],
    )
    assert unsat.status == "FALLBACK"

    # 3. Verify GF(2) involution & conflict-freedom + Model Q nnz=3 + TMA sub-box plans
    gf32: GF2SynthResult = ir["gf2_fp32_128x32"]
    assert gf32.status == "OK" and gf32.nnz == 4 and gf32.feasible_count == 672
    gf32q: GF2SynthResult = ir["gf2_fp32_model_q"]
    assert gf32q.status == "OK" and gf32q.nnz == 3 and gf32q.src_bits == [9, 10, 11]
    tmap = ir["tma_wgmma_plans"]
    assert [b["swizzle_enum"] for b in tmap["fp16_k32_k"]["sub_boxes"]] == ["CU_TENSOR_MAP_SWIZZLE_64B"]
    assert [b["swizzle_enum"] for b in tmap["fp16_k48_k"]["sub_boxes"]] == ["CU_TENSOR_MAP_SWIZZLE_64B", "CU_TENSOR_MAP_SWIZZLE_32B"]
    assert [b["swizzle_enum"] for b in tmap["fp16_k96_k"]["sub_boxes"]] == ["CU_TENSOR_MAP_SWIZZLE_128B", "CU_TENSOR_MAP_SWIZZLE_64B"]
    assert [b["swizzle_enum"] for b in tmap["fp8_k64_k"]["sub_boxes"]] == ["CU_TENSOR_MAP_SWIZZLE_64B"]
    assert tmap["fp16_k64_mn"]["sub_boxes"][0]["trans_flag"] == 1 and tmap["fp16_k64_mn"]["sub_boxes"][0]["sbo_bytes"] == 1024
    gf16: GF2SynthResult = ir["gf2_fp16_128B"]
    assert gf16.status == "OK" and gf16.tma_swizzle_match == "CU_TENSOR_MAP_SWIZZLE_128B"
    e7p: CompiledLayoutPlan = ir["unified_exp7_plan"]
    assert e7p.hnf is not None and e7p.gf2 is not None and e7p.gf2.nnz == 4
    assert e7p.stage_rotation is not None and not e7p.stage_rotation["enable_rotation"]

    # 4. Verify cross-stage gate & coupled DRAM row capsule
    assert ir["rot_subbeat_3stage"]["enable_rotation"] and ir["rot_subbeat_3stage"]["min_circular_dist"] >= 8
    assert not ir["rot_fullwarp_3stage"]["enable_rotation"]
    cap: CapsulePlan = ir["dram_capsule_w4a16"]
    assert cap.status == "OK" and cap.groups_per_capsule == 56
    assert cap.weight_bytes == 896 and cap.scale_bytes == 112 and cap.slack_bytes == 16
    assert cap.payload_density_pct == 98.44 and cap.separate_bdl_density_pct == 88.73

    # 5. Verify mixed-radix plans, unified NPU plan & deterministic compiler timings
    for mr in ir["mixed_radix_plans"]:
        assert mr["status"] == "OK" and mr["kappa_intra"] == 1.0 and mr["kappa_cross"] == 1.0
        if mr["ld"] % mr["B"] == 0:
            assert mr["mode"] == "barrel_in_row" and mr["waste_pct"] == 0.0
        else:
            assert mr["mode"] == "linear_stride_skew" and mr["waste_pct"] > 0.0
    npup: CompiledLayoutPlan = ir["unified_npu_plan"]
    assert npup.mixed_radix is not None and npup.mixed_radix["status"] == "OK" and npup.mixed_radix["waste_pct"] == 0.0
    tm = ir["compile_timings_ms"]
    assert tm["total_all_tiers_ms"] > 0.0 and tm["total_all_tiers_ms"] < 50.0

    print("[hb_compiler --self-test] ALL PASS:")
    print(f"  - Column-HNF Exp7a H=[[4,6]] -> Lambda={h3.Lambda}, Q={h3.Q}, unique_q={len(q_set)} (q-box 136 vs im2col 256)")
    print(f"  - Column-HNF Exp7b H=[[2,1]] -> Lambda={h4.Lambda}, Q={h4.Q}, has_dilation={h4.has_dilation}, unique_q={len(q_s2d1)} (vs im2col 448)")
    print(f"  - GF(2) FP32 Model-S nnz={gf32.nnz} ({gf32.feasible_count} feasible): {gf32.formula}")
    print(f"  - GF(2) FP32 Model-Q nnz={gf32q.nnz} (src={gf32q.src_bits}): {gf32q.formula}")
    print(f"  - TMA+wgmma K=48 hetero: {[b['swizzle_enum'] for b in tmap['fp16_k48_k']['sub_boxes']]}, K=96: {[b['swizzle_enum'] for b in tmap['fp16_k96_k']['sub_boxes']]}")
    print(f"  - GF(2) FP16 128B nnz={gf16.nnz} (TMA={gf16.tma_swizzle_match}): {gf16.formula}")
    print(f"  - Non-affine MoE fallback: {ir['moe_gather_fallback']['detail']}")
    print(f"  - DRAM 1KB Capsule: G={cap.groups_per_capsule} ({cap.weight_bytes}B W + {cap.scale_bytes}B S, {cap.payload_density_pct}% vs {cap.separate_bdl_density_pct}% BDL)")
    mr_modes = [(m["B"], m["ld"], m["mode"], m["delta_row"], m["delta_stage"], m["waste_pct"]) for m in ir["mixed_radix_plans"]]
    print(f"  - Mixed-radix L_mod plans ({len(mr_modes)}/{len(mr_modes)}): {mr_modes}")
    print(f"  - Compile timings (ms): {tm}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Hyperblocking Layout-Synthesis Compiler Pass")
    ap.add_argument("--emit-cuda", type=Path, default=ROOT / "sim" / "generated_hb_kernels.cuh")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    ir = run_compiler_pipeline()
    if args.self_test:
        run_self_test(ir)
    if args.emit_cuda is not None:
        emit_cuda_header(args.emit_cuda, ir)
        print(f"Wrote generated CUDA header to {args.emit_cuda}")


if __name__ == "__main__":
    main()
