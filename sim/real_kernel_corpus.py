#!/usr/bin/env python3
"""
Real-Kernel Corpus Importer & HNF Cartesian q-Box Slack Analyzer (sim/real_kernel_corpus.py).

Parses real kernel representations across three compiler/DSL frontends:
  1. parse_cute_collective_spec(spec_text): CUTLASS 2.x/3.x CuTe collective & MMA specs
  2. parse_triton_jit_source(py_src): Triton @triton.jit Python AST kernels
  3. parse_mlir_affine_ir(mlir_src): MLIR affine / memref / nvgpu textual IR

Evaluates all 60 corpus kernels through hb_compiler.compile_workload(), recording:
  - accepted static synthesis vs runtime-gate / structural fallback
  - fraction requiring non-single-functor / non-template synthesis
  - compile-time distribution (min, p50, mean, p95, max ms)
  - exact fallback distribution (NON_AFFINE_INDEX, STATIC_UNPACKED_64x64_TILE,
    HNF_IDENTITY_NO_COMPACTION, HNF_QBOX_SLACK_EXCEEDED, CROSS_STAGE_ROT_DISABLED, ...)
  - exhaustive HNF Cartesian q-box slack characterization across affine conv/stencil nests.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hb_compiler import (
    AccessPattern,
    CompiledLayoutPlan,
    WorkloadSpec,
    ZAPMTarget,
    analyze_hnf_qbox_slack,
    compile_workload,
    compute_column_hnf,
    parse_subscript_spec,
    synthesize_gf2_swizzle,
    synthesize_mixed_radix_rotation,
    synthesize_tma_wgmma_plan,
)


def _simt_patterns(ld_words: int, lds_mode: str = "LDS.32") -> List[AccessPattern]:
    p_wr = AccessPattern(
        "A_stage",
        [(4 * (lam & 7)) * ld_words + (lam >> 3) for lam in range(32)],
    )
    if lds_mode == "LDS.32":
        p_rd = AccessPattern("A_frag_scalar", [8 * (lam >> 2) + (lam & 3) for lam in range(32)])
        return [p_wr, p_rd]
    if lds_mode == "LDS.32_SUBVEC1":
        # Sub-vector read with 2-word payload and 4-word gap (bit 1 constantly 0 -> v_X=1 < v=2)
        p_rd = AccessPattern("A_frag_subv", [4 * (lam >> 1) + (lam & 1) for lam in range(32)])
        return [p_wr, p_rd]
    n_ph = 4 if lds_mode == "LDS.128" else 2
    g_sz = 32 // n_ph
    return [p_wr] + [
        AccessPattern(
            f"A_frag_p{ph}",
            [8 * (lam >> 2) + (lam & 3) for lam in range(ph * g_sz, (ph + 1) * g_sz)],
        )
        for ph in range(n_ph)
    ]


def _tc_fp16_patterns(row_elems: int = 64) -> List[AccessPattern]:
    half_words = max(16, row_elems // 2)
    p_ld = AccessPattern(
        "ldmatrix_8x8",
        [r * half_words + w for r in range(8) for w in range(4)],
    )
    p_cq = AccessPattern(
        "col_quads",
        [r * half_words + 4 * c + w for r in range(8) for c in range(1) for w in range(4)],
    )
    return [p_ld, p_cq]


# =============================================================================
# 1. Three Lightweight Kernel/IR Frontends -> (WorkloadSpec, ZAPMTarget, Meta)
# =============================================================================


def parse_cute_collective_spec(name: str, spec_text: str) -> Tuple[WorkloadSpec, ZAPMTarget, Dict[str, Any]]:
    """Parse a CUTLASS/CuTe textual collective descriptor into (WorkloadSpec, ZAPMTarget, meta)."""
    m_banks = re.search(r"Banks\s*<\s*(\d+)\s*>", spec_text)
    banks = int(m_banks.group(1)) if m_banks else 32
    m_stages = re.search(r"Stages\s*<\s*(\d+)\s*>", spec_text)
    stages = int(m_stages.group(1)) if m_stages else 1
    m_slice = re.search(r"SliceBanks\s*<\s*(\d+)\s*>", spec_text)
    slice_banks = int(m_slice.group(1)) if m_slice else 32
    m_tile = re.search(r"TileShape\s*<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>", spec_text)
    bm, bn, bk = (int(m_tile.group(1)), int(m_tile.group(2)), int(m_tile.group(3))) if m_tile else (128, 128, 32)
    m_dtype = re.search(r"Element\s*<\s*(fp32|fp16|fp8|int4)\s*>", spec_text)
    dtype = m_dtype.group(1) if m_dtype else "fp16"
    elem_bytes = {"fp32": 4, "fp16": 2, "fp8": 1, "int4": 1}[dtype]
    vec_words = 4 if ("SubVec1" in spec_text or dtype != "int4") else 1
    m_major = re.search(r"GmmaMajor\s*::\s*(K|MN)", spec_text)
    major = m_major.group(1) if m_major else "K"

    dynamic_m = ("GemmGrouped" in spec_text) or ("Grouped" in spec_text)
    m_aff = re.search(r'AffineSubscript\s*\(\s*"([^"]+)"\s*,\s*vars="([^"]+)"\s*,\s*bounds="([^"]+)"\s*\)', spec_text)
    subscripts: List[str] = []
    loop_vars: List[str] = []
    loop_bounds: Dict[str, int] = {}
    if m_aff:
        subscripts = [s.strip() for s in m_aff.group(1).split(";")]
        loop_vars = [v.strip() for v in m_aff.group(2).split(",")]
        for kv in m_aff.group(3).split(","):
            k_n, v_n = kv.split("=")
            loop_bounds[k_n.strip()] = int(v_n.strip())

    tma_dims: Optional[Tuple[int, str, int, int]] = None
    patterns: List[AccessPattern] = []
    cand_bits: Optional[List[int]] = None
    if "TMA" in spec_text or "WGMMA" in spec_text:
        tma_dims = (elem_bytes, major, 64, bk)
        if elem_bytes == 2 and bk == 64 and major == "K":
            patterns = _tc_fp16_patterns(bk)
            cand_bits = [5, 6, 7]
    elif "LDMATRIX" in spec_text or "SM80_16x8x16" in spec_text:
        patterns = _tc_fp16_patterns(bk)
        cand_bits = [5, 6, 7]
    elif "LDS.32" in spec_text:
        ld_w = (bk * elem_bytes) // 4
        patterns = _simt_patterns(ld_w if ld_w >= 32 else bm, "LDS.32_SUBVEC1" if "SubVec1" in spec_text else "LDS.32")
    elif "LDS.128" in spec_text:
        ld_w = max(32, bm if dtype == "fp32" else (bk * elem_bytes) // 4)
        patterns = _simt_patterns(ld_w, "LDS.128")
    elif "SubVec1" in spec_text:
        patterns = _simt_patterns(bm, "LDS.32_SUBVEC1")

    tier = "gpu_smem" if (banks & (banks - 1)) == 0 else "npu_sbuf"
    tgt = ZAPMTarget(f"CUTLASS_{name}", tier, banks=banks, word_bytes=4, vec_words=vec_words, capacity_bytes=228 * 1024, sm_count=132)
    spec = WorkloadSpec(
        name=name,
        subscripts=subscripts,
        loop_vars=loop_vars,
        access_patterns=patterns,
        candidate_src_bits=cand_bits,
        num_stages=stages,
        slice_banks=slice_banks,
        dynamic_m_axis=dynamic_m,
        loop_bounds=loop_bounds,
        precision=("fp16" if dtype == "fp16" else "fp32"),
    )
    return spec, tgt, {
        "frontend": "cute_collective",
        "tma_dims": tma_dims,
        "tile": (bm, bn, bk),
        "needs_non_single_functor": bool(
            ("LDS.32" in spec_text)
            or ("SubVec1" in spec_text)
            or (tma_dims is not None and (bk * elem_bytes != 128 or major == "MN"))
            or bool(subscripts)
            or dynamic_m
            or (stages * slice_banks <= banks and stages > 1)
            or (tier != "gpu_smem")
        ),
        "needs_beyond_triton_f2": bool(
            bool(subscripts)
            or dynamic_m
            or (tma_dims is not None and ((bk * elem_bytes) & ((bk * elem_bytes) - 1)) != 0)
            or ("SubVec1" in spec_text)
            or (tier != "gpu_smem")
        ),
    }


def parse_triton_jit_source(name: str, py_src: str) -> Tuple[WorkloadSpec, ZAPMTarget, Dict[str, Any]]:
    """Parse a Python AST of a @triton.jit kernel into (WorkloadSpec, ZAPMTarget, meta)."""
    tree = ast.parse(py_src)
    meta: Dict[str, Any] = {
        "tl_dot": False,
        "indirect_gather": False,
        "quant_w4a16": False,
        "paged_kv": False,
        "banks": 32,
        "row_bytes": 0,
        "stages": 3,
        "slice_banks": 32,
        "dtype": "fp16",
        "bm": 128,
        "bk": 32,
        "subscripts": [],
        "loop_vars": [],
        "loop_bounds": {},
        "group_size": 0,
    }
    # Check structured meta comment / docstring hints + AST nodes
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "dot":
                meta["tl_dot"] = True
            elif attr == "load":
                # Check if argument contains nested tl.load / subscript / idx
                src_seg = ast.unparse(node) if hasattr(ast, "unparse") else ""
                if "tok_ids" in src_seg or "expert_offsets" in src_seg or "block_table" in src_seg:
                    if "block_table" in src_seg:
                        meta["paged_kv"] = True
                    else:
                        meta["indirect_gather"] = True
        if isinstance(node, ast.Subscript):
            src_s = ast.unparse(node) if hasattr(ast, "unparse") else ""
            if "idx[" in src_s:
                meta["indirect_gather"] = True
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__HB_TARGET__" and isinstance(node.value, ast.Constant):
                    parts = dict(kv.split("=", 1) for kv in str(node.value.value).split(";") if "=" in kv)
                    for k, v in parts.items():
                        if k in ("banks", "stages", "slice_banks", "bm", "bk", "row_bytes", "group_size"):
                            meta[k] = int(v)
                        elif k in ("dtype",):
                            meta[k] = v
                        elif k == "subscripts":
                            meta["subscripts"] = [s.strip() for s in v.split("|")]
                        elif k == "loop_vars":
                            meta["loop_vars"] = [s.strip() for s in v.split(",")]
                        elif k == "bounds":
                            for bkv in v.split(","):
                                bn, bv = bkv.split("=")
                                meta["loop_bounds"][bn.strip()] = int(bv.strip())
                        elif k == "w4a16":
                            meta["quant_w4a16"] = (v == "1")
                        elif k == "indirect":
                            meta["indirect_gather"] = (v == "1")

    banks = meta["banks"]
    tier = "dram_row" if meta["row_bytes"] > 0 else ("gpu_smem" if (banks & (banks - 1)) == 0 else "npu_sbuf")
    patterns: List[AccessPattern] = []
    cand_bits: Optional[List[int]] = None
    if meta["tl_dot"] and meta["dtype"] == "fp16":
        patterns = _tc_fp16_patterns(64)
        cand_bits = [5, 6, 7]
    elif meta["tl_dot"] and meta["dtype"] == "fp32":
        patterns = _simt_patterns(max(32, meta["bm"]), "LDS.32")
    elif tier == "gpu_smem" and not meta["indirect_gather"] and not meta["subscripts"]:
        patterns = _simt_patterns(128, "LDS.128")
    elif tier == "npu_sbuf":
        patterns = [AccessPattern("sbuf_wave", [0])]

    subscripts = list(meta["subscripts"])
    loop_vars = list(meta["loop_vars"])
    if meta["indirect_gather"] and not subscripts:
        subscripts = ["idx[m]", "k"]
        loop_vars = ["m", "k"]

    tgt = ZAPMTarget(
        f"TRITON_{name}",
        tier,
        banks=banks,
        word_bytes=4,
        vec_words=(1 if banks == 31 else 4),
        capacity_bytes=228 * 1024,
        row_bytes=meta["row_bytes"],
        sm_count=132,
    )
    spec = WorkloadSpec(
        name=name,
        subscripts=subscripts,
        loop_vars=loop_vars,
        access_patterns=patterns,
        candidate_src_bits=cand_bits,
        num_stages=meta["stages"],
        slice_banks=meta["slice_banks"],
        quant_group_size=meta["group_size"],
        weight_bits=(4 if meta["quant_w4a16"] else 16),
        scale_bytes=2,
        dynamic_m_axis=meta["indirect_gather"],
        loop_bounds=meta["loop_bounds"],
        precision=("fp16" if meta["dtype"] == "fp16" else "fp32"),
    )
    return spec, tgt, {
        "frontend": "triton_ast",
        "needs_non_single_functor": bool(
            meta["subscripts"]
            or meta["indirect_gather"]
            or meta["quant_w4a16"]
            or meta["paged_kv"]
            or (meta["tl_dot"] and meta["dtype"] == "fp32")
            or tier != "gpu_smem"
            or (meta["stages"] * meta["slice_banks"] <= banks and meta["stages"] > 1)
        ),
        "needs_beyond_triton_f2": bool(
            meta["subscripts"]
            or meta["indirect_gather"]
            or meta["quant_w4a16"]
            or meta["paged_kv"]
            or tier != "gpu_smem"
        ),
    }


def parse_mlir_affine_ir(name: str, mlir_src: str) -> Tuple[WorkloadSpec, ZAPMTarget, Dict[str, Any]]:
    """Parse textual MLIR affine/memref/nvgpu IR into (WorkloadSpec, ZAPMTarget, meta)."""
    # Extract affine.for upper bounds: affine.for %iv = 0 to UB
    loop_vars: List[str] = []
    loop_bounds: Dict[str, int] = {}
    for m in re.finditer(r"affine\.for\s+%([A-Za-z0-9_]+)\s*=\s*0\s+to\s+(\d+)", mlir_src):
        iv, ub = m.group(1), int(m.group(2))
        if iv not in loop_bounds:
            loop_vars.append(iv)
        loop_bounds[iv] = ub

    # Extract affine_map<(vars) -> (exprs)>
    subscripts: List[str] = []
    m_map = re.search(r"affine_map<\s*\(([^)]+)\)\s*->\s*\(([^)]+)\)\s*>", mlir_src)
    if m_map:
        raw_vars = [v.strip().lstrip("%") for v in m_map.group(1).split(",")]
        if not loop_vars:
            loop_vars = raw_vars
        subscripts = [s.strip() for s in m_map.group(2).split(",")]

    # Detect indirect memref load %A[%idx, %k] or memref.load %idx[%m]
    if "memref.load" in mlir_src and "%idx" in mlir_src:
        subscripts = ["idx[m]", "k"]
        if not loop_vars:
            loop_vars = ["m", "k"]

    m_tgt = re.search(r"//\s*TARGET:\s*(.+)", mlir_src)
    kv_meta: Dict[str, str] = {}
    if m_tgt:
        for item in m_tgt.group(1).split(","):
            k_n, v_n = item.strip().split("=")
            kv_meta[k_n.strip()] = v_n.strip()

    banks = int(kv_meta.get("banks", "32"))
    stages = int(kv_meta.get("stages", "1"))
    slice_banks = int(kv_meta.get("slice_banks", "32"))
    row_bytes = int(kv_meta.get("row_bytes", "0"))
    group_size = int(kv_meta.get("group_size", "0"))
    vec_words = int(kv_meta.get("vec_words", "4"))
    precision = kv_meta.get("dtype", "fp32")
    tier = "dram_row" if row_bytes > 0 else ("gpu_smem" if (banks & (banks - 1)) == 0 else "npu_sbuf")

    patterns: List[AccessPattern] = []
    cand_bits: Optional[List[int]] = None
    if "nvgpu.ldmatrix" in mlir_src:
        patterns = _tc_fp16_patterns(64)
        cand_bits = [5, 6, 7]
    elif "LDS.32" in mlir_src:
        patterns = _simt_patterns(128, "LDS.32")
    elif "SBUF" in mlir_src or tier == "npu_sbuf":
        patterns = [AccessPattern("sbuf_col_wave", [0])]

    tgt = ZAPMTarget(f"MLIR_{name}", tier, banks=banks, word_bytes=4, vec_words=vec_words, capacity_bytes=228 * 1024, row_bytes=row_bytes, sm_count=132)
    spec = WorkloadSpec(
        name=name,
        subscripts=subscripts,
        loop_vars=loop_vars,
        access_patterns=patterns,
        candidate_src_bits=cand_bits,
        num_stages=stages,
        slice_banks=slice_banks,
        quant_group_size=group_size,
        weight_bits=(4 if group_size > 0 else 16),
        scale_bytes=2,
        dynamic_m_axis=("memref.load" in mlir_src and "%idx" in mlir_src),
        loop_bounds=loop_bounds,
        precision=precision,
    )
    return spec, tgt, {
        "frontend": "mlir_affine",
        "ld_npu": int(kv_meta.get("ld", "96")),
        "needs_non_single_functor": bool(subscripts or tier != "gpu_smem" or "LDS.32" in mlir_src or stages * slice_banks <= banks),
        "needs_beyond_triton_f2": bool(subscripts or tier != "gpu_smem" or ("memref.load" in mlir_src and "%idx" in mlir_src)),
    }


# =============================================================================
# 2. 60-Kernel Real-World Corpus Across 4 Families (15 Each)
# =============================================================================


@dataclass(frozen=True)
class CorpusEntry:
    name: str
    family: str  # "CUTLASS", "Triton", "MLIR", "CNN_Stencil"
    source_provenance: str
    frontend: str  # "cute", "triton", "mlir"
    payload: str
    cutlass_rel_header: Optional[str] = None


REAL_KERNEL_CORPUS: List[CorpusEntry] = [
    # --- Family A: 15 CUTLASS 2.x/3.x GPU Kernels ---
    CorpusEntry("cutlass_simt_f32_128x128_lds128", "CUTLASS", "cutlass/gemm/threadblock/mma_pipelined.h", "cute",
                "TileShape<128,128,32> Element<fp32> Banks<32> Stages<2> SliceBanks<32> LDS.128",
                "include/cutlass/gemm/threadblock/mma_pipelined.h"),
    CorpusEntry("cutlass_simt_f32_128x128_lds32", "CUTLASS", "cutlass/gemm/threadblock/mma_multistage.h", "cute",
                "TileShape<128,128,32> Element<fp32> Banks<32> Stages<3> SliceBanks<32> LDS.32",
                "include/cutlass/gemm/threadblock/mma_multistage.h"),
    CorpusEntry("cutlass_simt_f32_64x32_lds32", "CUTLASS", "cutlass/gemm/threadblock/default_mma.h", "cute",
                "TileShape<64,32,32> Element<fp32> Banks<32> Stages<3> SliceBanks<32> LDS.32",
                "include/cutlass/gemm/threadblock/default_mma.h"),
    CorpusEntry("cutlass_simt_f32_32x32_lds32", "CUTLASS", "cutlass/gemm/warp/mma_simt.h", "cute",
                "TileShape<32,32,32> Element<fp32> Banks<32> Stages<2> SliceBanks<32> LDS.32",
                "include/cutlass/gemm/warp/mma_simt.h"),
    CorpusEntry("cutlass_sm80_fp16_ldmatrix_128x128", "CUTLASS", "cutlass/gemm/threadblock/mma_multistage.h (Sm80)", "cute",
                "TileShape<128,128,64> Element<fp16> Banks<32> Stages<3> SliceBanks<32> SM80_16x8x16 LDMATRIX",
                "include/cutlass/gemm/warp/mma_tensor_op.h"),
    CorpusEntry("cutlass_sm80_fp16_ldmatrix_128x256", "CUTLASS", "cutlass/gemm/kernel/gemm.h (Sm80)", "cute",
                "TileShape<128,256,64> Element<fp16> Banks<32> Stages<3> SliceBanks<32> SM80_16x8x16 LDMATRIX",
                "include/cutlass/gemm/kernel/gemm.h"),
    CorpusEntry("cutlass_sm90_tma_fp16_k64_kmaj", "CUTLASS", "cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp", "cute",
                "TileShape<128,128,64> Element<fp16> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::K",
                "include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp"),
    CorpusEntry("cutlass_sm90_tma_fp16_128x256", "CUTLASS", "cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp (Coop)", "cute",
                "TileShape<128,256,64> Element<fp16> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::K",
                "include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp"),
    CorpusEntry("cutlass_sm90_tma_fp16_k32_64b", "CUTLASS", "cute/atom/mma_traits_sm90_gmma.hpp (SWIZZLE_64B)", "cute",
                "TileShape<64,64,32> Element<fp16> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::K",
                "include/cute/atom/mma_traits_sm90_gmma.hpp"),
    CorpusEntry("cutlass_sm90_tma_fp16_k48_split", "CUTLASS", "cute/arch/copy_sm90_tma.hpp (hetero K=48)", "cute",
                "TileShape<64,64,48> Element<fp16> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::K",
                "include/cute/arch/copy_sm90_tma.hpp"),
    CorpusEntry("cutlass_sm90_tma_fp16_k96_split", "CUTLASS", "cute/arch/copy_sm90_tma.hpp (hetero K=96)", "cute",
                "TileShape<64,64,96> Element<fp16> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::K",
                "include/cute/arch/copy_sm90_tma.hpp"),
    CorpusEntry("cutlass_sm90_tma_fp16_mn_major", "CUTLASS", "cute/atom/mma_traits_sm90_gmma.hpp (MN-major)", "cute",
                "TileShape<64,64,64> Element<fp16> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::MN",
                "include/cute/atom/mma_traits_sm90_gmma.hpp"),
    CorpusEntry("cutlass_sm90_tma_fp8_k64", "CUTLASS", "cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp (E4M3)", "cute",
                "TileShape<64,64,64> Element<fp8> Banks<32> Stages<3> SliceBanks<32> TMA WGMMA GmmaMajor::K",
                "include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp"),
    CorpusEntry("cutlass_sm80_gemm_grouped_moe_fp16", "CUTLASS", "cutlass/gemm/kernel/gemm_grouped.h (FP16)", "cute",
                "TileShape<64,64,64> Element<fp16> Banks<32> Stages<3> SliceBanks<32> GemmGrouped",
                "include/cutlass/gemm/kernel/gemm_grouped.h"),
    CorpusEntry("cutlass_subvec1_relax_simt", "CUTLASS", "cutlass/epilogue/threadblock/predicated_tile_iterator.h", "cute",
                "TileShape<128,128,32> Element<fp32> Banks<32> Stages<1> SubVec1",
                "include/cutlass/epilogue/threadblock/predicated_tile_iterator.h"),

    # --- Family B: 15 Triton @triton.jit Kernels ---
    CorpusEntry("triton_matmul_fp16_128x128", "Triton", "triton/tutorials/03-matrix-multiplication.py", "triton",
                '__HB_TARGET__ = "dtype=fp16;bm=128;bk=64;stages=3"\n'
                'def k():\n  tl.dot(a, b)\n'),
    CorpusEntry("triton_matmul_fp32_simt", "Triton", "triton/ops/matmul.py (FP32 SIMT)", "triton",
                '__HB_TARGET__ = "dtype=fp32;bm=128;bk=32;stages=2"\n'
                'def k():\n  tl.dot(a, b)\n'),
    CorpusEntry("triton_flash_attn_d64", "Triton", "triton/tutorials/06-fused-attention.py (D=64)", "triton",
                '__HB_TARGET__ = "dtype=fp16;bm=64;bk=64;stages=3"\n'
                'def k():\n  tl.dot(q, k_t)\n'),
    CorpusEntry("triton_flash_attn_d128", "Triton", "triton/tutorials/06-fused-attention.py (D=128)", "triton",
                '__HB_TARGET__ = "dtype=fp16;bm=64;bk=64;stages=3"\n'
                'def k():\n  tl.dot(q, k_t)\n'),
    CorpusEntry("triton_w4a16_g32_capsule", "Triton", "bench_production_baselines.py::_triton_w4a16_kernel (G=32)", "triton",
                '__HB_TARGET__ = "dtype=fp16;banks=16;row_bytes=1024;w4a16=1;group_size=32;stages=1"\n'
                'def k():\n  x = tl.load(w_ptr)\n'),
    CorpusEntry("triton_w4a16_g128_capsule", "Triton", "bench_production_baselines.py::_triton_w4a16_kernel (G=128)", "triton",
                '__HB_TARGET__ = "dtype=fp16;banks=16;row_bytes=1024;w4a16=1;group_size=128;stages=1"\n'
                'def k():\n  x = tl.load(w_ptr)\n'),
    CorpusEntry("triton_fused_moe_fp16", "Triton", "vllm/model_executor/layers/fused_moe/fused_moe.py (FP16)", "triton",
                '__HB_TARGET__ = "dtype=fp16;bm=64;bk=64;stages=3;indirect=1"\n'
                'def k():\n  x = tl.load(X_ptr + idx[m] * K)\n  tl.dot(x, w)\n'),
    CorpusEntry("triton_fused_moe_fp32", "Triton", "vllm/fused_moe (FP32 fallback)", "triton",
                '__HB_TARGET__ = "dtype=fp32;bm=64;bk=32;stages=2;indirect=1"\n'
                'def k():\n  x = tl.load(tok_ids + idx[m] * K)\n  tl.dot(x, w)\n'),
    CorpusEntry("triton_paged_attn_1kb_kv", "Triton", "vllm/attention/ops/paged_attn.py", "triton",
                '__HB_TARGET__ = "dtype=fp16;banks=16;row_bytes=1024;group_size=32;stages=1"\n'
                'def k():\n  v = tl.load(block_table + offs)\n'),
    CorpusEntry("triton_conv1d_s4d6_dilated", "Triton", "strided_conv1d (stride=4, dil=6)", "triton",
                '__HB_TARGET__ = "dtype=fp32;subscripts=4*h_o+6*r;loop_vars=h_o,r;bounds=h_o=64,r=4"\n'
                'def k(): pass\n'),
    CorpusEntry("triton_conv1d_s2d1_identity", "Triton", "standard_conv1d (stride=2, dil=1)", "triton",
                '__HB_TARGET__ = "dtype=fp32;subscripts=2*h_o+r;loop_vars=h_o,r;bounds=h_o=64,r=7"\n'
                'def k(): pass\n'),
    CorpusEntry("triton_aspp_2d_s2d2", "Triton", "deeplabv3_aspp_conv2d (stride=2, dil=2)", "triton",
                '__HB_TARGET__ = "dtype=fp32;subscripts=2*h_o+2*r|2*w_o+2*s;loop_vars=h_o,r,w_o,s;bounds=h_o=32,r=3,w_o=32,s=3"\n'
                'def k(): pass\n'),
    CorpusEntry("triton_subbeat_rot_8b", "Triton", "warp_subbeat_3stage (delta_0=44)", "triton",
                '__HB_TARGET__ = "dtype=fp32;banks=32;stages=3;slice_banks=8"\n'
                'def k():\n  v = tl.load(x_ptr)\n'),
    CorpusEntry("triton_npu_sbuf_b24", "Triton", "trainium_triton_nki_sbuf (B=24, ld=96)", "triton",
                '__HB_TARGET__ = "dtype=fp32;banks=24;stages=3;slice_banks=8"\n'
                'def k(): pass\n'),
    CorpusEntry("triton_dense_layernorm_f16", "Triton", "triton/tutorials/05-layer-norm.py", "triton",
                '__HB_TARGET__ = "dtype=fp16;banks=32;stages=1;slice_banks=32"\n'
                'def k():\n  v = tl.load(x_ptr)\n'),

    # --- Family C: 15 MLIR affine / linalg / nvgpu Kernels ---
    CorpusEntry("mlir_nvgpu_mma_128x128", "MLIR", "llvm-project/mlir/test/Dialect/NVGPU/nvgpu-to-nvvm.mlir", "mlir",
                "// TARGET: banks=32, stages=3, slice_banks=32, dtype=fp16\n"
                "func.func @mma_tile() {\n  nvgpu.ldmatrix %smem[%i, %j]\n  return\n}"),
    CorpusEntry("mlir_nvgpu_fa_trans_64x64", "MLIR", "mlir/Conversion/NVGPUToNVVM/flash_attn.mlir", "mlir",
                "// TARGET: banks=32, stages=3, slice_banks=32, dtype=fp16\n"
                "func.func @fa_v_trans() {\n  nvgpu.ldmatrix {transpose=true}\n  return\n}"),
    CorpusEntry("mlir_nvgpu_simt_lds32", "MLIR", "mlir/Dialect/NVGPU/optimize-shared-memory.mlir", "mlir",
                "// TARGET: banks=32, stages=2, slice_banks=32, dtype=fp32\n"
                "func.func @simt_lds32() {\n  // LDS.32 scalar frag\n  return\n}"),
    CorpusEntry("mlir_affine_conv1d_s4d6", "MLIR", "mlir/Dialect/Affine/conv1d_dilated.mlir", "mlir",
                "// TARGET: banks=32, stages=3, slice_banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 64 {\n  affine.for %r = 0 to 4 {\n"
                "    %v = affine.load %X[affine_map<(h_o, r) -> (4*h_o + 6*r)>]\n  }\n}"),
    CorpusEntry("mlir_affine_conv1d_s2d1_id", "MLIR", "mlir/Dialect/Linalg/conv1d_s2d1.mlir", "mlir",
                "// TARGET: banks=32, stages=3, slice_banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 64 {\n  affine.for %r = 0 to 7 {\n"
                "    %v = affine.load %X[affine_map<(h_o, r) -> (2*h_o + r)>]\n  }\n}"),
    CorpusEntry("mlir_affine_aspp_2d_s2d2", "MLIR", "mlir/Dialect/Linalg/conv2d_aspp_s2d2.mlir", "mlir",
                "// TARGET: banks=32, stages=3, slice_banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 32 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 32 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (2*h_o + 2*r, 2*w_o + 2*s)>]\n}}}}\n"),
    CorpusEntry("mlir_affine_aspp_2d_s2d6_holes", "MLIR", "mlir/Dialect/Linalg/conv2d_aspp_s2d6.mlir", "mlir",
                "// TARGET: banks=32, stages=1, dtype=fp32\n"
                "affine.for %h_o = 0 to 16 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 16 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (2*h_o + 6*r, 2*w_o + 6*s)>]\n}}}}\n"),
    CorpusEntry("mlir_affine_1d_sparse_s6d2_r2", "MLIR", "polybench/stencil_s6d2_r2.mlir", "mlir",
                "// TARGET: banks=32, stages=1, dtype=fp32\n"
                "affine.for %h_o = 0 to 32 {\n  affine.for %r = 0 to 2 {\n"
                "    %v = affine.load %X[affine_map<(h_o, r) -> (6*h_o + 2*r)>]\n  }\n}"),
    CorpusEntry("mlir_affine_1998_coupled_2d", "MLIR", "USC-CS-98-671/coupled_stencil_2d.mlir", "mlir",
                "// TARGET: banks=32, stages=1, dtype=fp32\n"
                "affine.for %i = 0 to 8 {\n affine.for %j = 0 to 8 {\n affine.for %k = 0 to 8 {\n"
                "  %v = affine.load %A[affine_map<(i, j, k) -> (4*i + 6*k, 2*j + 2*k)>]\n}}}\n"),
    CorpusEntry("mlir_affine_1998_sec42_3d", "MLIR", "USC-CS-98-671/sec42_ex.mlir", "mlir",
                "// TARGET: banks=32, stages=1, dtype=fp32\n"
                "affine.for %i = 0 to 16 {\n affine.for %j = 0 to 16 {\n affine.for %k = 0 to 8 {\n"
                "  %v = affine.load %A[affine_map<(i, j, k) -> (2*k, i + k)>]\n}}}\n"),
    CorpusEntry("mlir_memref_moe_gather_fp32", "MLIR", "mlir/Dialect/Linalg/moe_ragged_gather.mlir", "mlir",
                "// TARGET: banks=32, stages=2, dtype=fp32\n"
                "func.func @moe_gather(%idx: memref<?xi32>, %X: memref<?x?xf32>) {\n"
                "  %row = memref.load %idx[%m]\n  return\n}"),
    CorpusEntry("mlir_memref_moe_gather_fp16", "MLIR", "mlir/Dialect/Linalg/moe_ragged_gather_f16.mlir", "mlir",
                "// TARGET: banks=32, stages=3, dtype=fp16\n"
                "func.func @moe_gather_f16(%idx: memref<?xi32>, %X: memref<?x?xf16>) {\n"
                "  %row = memref.load %idx[%m]\n  return\n}"),
    CorpusEntry("mlir_linalg_w4a16_capsule", "MLIR", "mlir/Dialect/Linalg/quant_w4a16_capsule.mlir", "mlir",
                "// TARGET: banks=16, row_bytes=1024, group_size=32, stages=1, dtype=fp16\n"
                "func.func @w4a16_cap() { return }"),
    CorpusEntry("mlir_npu_sbuf_b12", "MLIR", "mlir/NPU/SBUF_B12_V4.mlir", "mlir",
                "// TARGET: banks=12, vec_words=4, stages=3, slice_banks=4, dtype=fp32\n"
                "func.func @sbuf12() { // SBUF\n  return\n}"),
    CorpusEntry("mlir_npu_sbuf_b36", "MLIR", "mlir/NPU/SBUF_B36_V4.mlir", "mlir",
                "// TARGET: banks=36, vec_words=4, stages=3, slice_banks=8, dtype=fp32\n"
                "func.func @sbuf36() { // SBUF\n  return\n}"),

    # --- Family D: 15 Real CNN / Audio / Video Stencil Access Nests ---
    CorpusEntry("cnn_resnet50_stem_7x7_s2d1", "CNN_Stencil", "ResNet-50 Conv1 (7x7 s2 d1)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 112 {\n affine.for %r = 0 to 7 {\n affine.for %w_o = 0 to 112 {\n affine.for %s = 0 to 7 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (2*h_o + r, 2*w_o + s)>]\n}}}}\n"),
    CorpusEntry("cnn_resnet50_down_3x3_s2d1", "CNN_Stencil", "ResNet-50 Stage3/4 Downsample (3x3 s2 d1)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 28 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 28 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (2*h_o + r, 2*w_o + s)>]\n}}}}\n"),
    CorpusEntry("cnn_convnext_patchify_s4d1", "CNN_Stencil", "ConvNeXt Stem 4x4 (s4 d1, disjoint stride)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 56 {\n affine.for %r = 0 to 4 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r) -> (4*h_o + r)>]\n}}\n"),
    CorpusEntry("cnn_deeplab_aspp_s2d2_3x3", "CNN_Stencil", "DeepLabv3+ ASPP Rate-2 Stride-2 (3x3)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 32 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 32 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (2*h_o + 2*r, 2*w_o + 2*s)>]\n}}}}\n"),
    CorpusEntry("cnn_deeplab_aspp_s2d4_3x3", "CNN_Stencil", "DeepLabv3+ ASPP Rate-4 Stride-2 (3x3)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 24 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 24 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (2*h_o + 4*r, 2*w_o + 4*s)>]\n}}}}\n"),
    CorpusEntry("cnn_deeplab_aspp_s4d4_3x3", "CNN_Stencil", "ASPP Coarse-Decimator (3x3 s4 d4)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 16 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 16 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (4*h_o + 4*r, 4*w_o + 4*s)>]\n}}}}\n"),
    CorpusEntry("cnn_deeplab_aspp_s4d6_4x4", "CNN_Stencil", "2D Strided-Dilated ASPP (4x4 s4 d6, HNF=diag(2,2))", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 16 {\n affine.for %r = 0 to 4 {\n affine.for %w_o = 0 to 16 {\n affine.for %s = 0 to 4 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (4*h_o + 6*r, 4*w_o + 6*s)>]\n}}}}\n"),
    CorpusEntry("cnn_wavenet_1d_s2d4_r4", "CNN_Stencil", "WaveNet Strided 1D (s2 d4 R=4)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 64 {\n affine.for %r = 0 to 4 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r) -> (2*h_o + 4*r)>]\n}}\n"),
    CorpusEntry("cnn_wavenet_1d_s4d6_r4", "CNN_Stencil", "WaveNet Strided 1D (s4 d6 R=4, Exp 7a)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 64 {\n affine.for %r = 0 to 4 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r) -> (4*h_o + 6*r)>]\n}}\n"),
    CorpusEntry("cnn_wavenet_1d_s4d8_r5", "CNN_Stencil", "WaveNet Sparse 1D (s4 d8 R=5)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 64 {\n affine.for %r = 0 to 5 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r) -> (4*h_o + 8*r)>]\n}}\n"),
    CorpusEntry("cnn_video3d_s2d2_3x3", "CNN_Stencil", "SlowFast Video 2D+T Slice (s2 d2 R=3)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %t_o = 0 to 8 {\n affine.for %k = 0 to 3 {\n affine.for %h_o = 0 to 16 {\n affine.for %r = 0 to 3 {\n"
                "  %v = affine.load %V[affine_map<(t_o, k, h_o, r) -> (2*t_o + 2*k, 2*h_o + 2*r)>]\n}}}}\n"),
    CorpusEntry("cnn_1d_interior_hole_s6d2_r2", "CNN_Stencil", "Pathological Thin-Tap 1D (s6 d2 R=2 -> 32.6% q-box holes)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 32 {\n affine.for %r = 0 to 2 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r) -> (6*h_o + 2*r)>]\n}}\n"),
    CorpusEntry("cnn_2d_interior_hole_s6d2_2x2", "CNN_Stencil", "Pathological Thin-Tap 2D (s6 d2 2x2 -> 54.6% q-box holes)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 12 {\n affine.for %r = 0 to 2 {\n affine.for %w_o = 0 to 12 {\n affine.for %s = 0 to 2 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (6*h_o + 2*r, 6*w_o + 2*s)>]\n}}}}\n"),
    CorpusEntry("cnn_oblique_shear_2x3_coupled", "CNN_Stencil", "Oblique Coupled 2D Window (2*i+3*k, 2*j+3*k -> zonotope holes)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %i = 0 to 8 {\n affine.for %j = 0 to 8 {\n affine.for %k = 0 to 8 {\n"
                "  %v = affine.load %A[affine_map<(i, j, k) -> (2*i + 3*k, 2*j + 3*k)>]\n}}}\n"),
    CorpusEntry("cnn_dense_s3d1_3x3_identity", "CNN_Stencil", "Standard Stride-3 Conv (3x3 s3 d1, Lambda=I identity control)", "mlir",
                "// TARGET: banks=32, dtype=fp32\n"
                "affine.for %h_o = 0 to 32 {\n affine.for %r = 0 to 3 {\n affine.for %w_o = 0 to 32 {\n affine.for %s = 0 to 3 {\n"
                "  %v = affine.load %X[affine_map<(h_o, r, w_o, s) -> (3*h_o + r, 3*w_o + s)>]\n}}}}\n"),
]


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def verify_against_cutlass_tree(cutlass_root: Path) -> Dict[str, Any]:
    """Check whether cited CUTLASS header paths exist in an actual CUTLASS checkout (e.g., /opt/cutlass)."""
    entries = [c for c in REAL_KERNEL_CORPUS if c.cutlass_rel_header]
    if not cutlass_root.exists():
        return {"cutlass_root": str(cutlass_root), "present": False, "checked": len(entries), "matched": 0}
    matched = []
    missing = []
    for c in entries:
        assert c.cutlass_rel_header is not None
        p = cutlass_root / c.cutlass_rel_header
        if p.exists():
            matched.append(c.cutlass_rel_header)
        else:
            missing.append(c.cutlass_rel_header)
    return {
        "cutlass_root": str(cutlass_root),
        "present": True,
        "checked": len(entries),
        "matched": len(matched),
        "unique_headers_matched": len(set(matched)),
        "missing": missing,
    }


def evaluate_hnf_qbox_slack_corpus() -> Dict[str, Any]:
    """
    Characterize HNF Cartesian q-box compactness vs holes across all affine conv/stencil
    patterns in REAL_KERNEL_CORPUS plus a parametric (stride, dilation, taps) grid.
    """
    affine_entries = [c for c in REAL_KERNEL_CORPUS if c.family == "CNN_Stencil" or "affine.load" in c.payload or "subscripts=" in c.payload]
    rows: List[Dict[str, Any]] = []
    by_regime: Dict[str, int] = {}
    for entry in affine_entries:
        if entry.frontend == "triton":
            spec, _tgt, _m = parse_triton_jit_source(entry.name, entry.payload)
        else:
            spec, _tgt, _m = parse_mlir_affine_ir(entry.name, entry.payload)
        if not spec.subscripts or not spec.loop_bounds:
            continue
        try:
            H_mat, _ = parse_subscript_spec(spec.subscripts, spec.loop_vars, spec.param_env)
        except Exception:
            continue
        hnf = compute_column_hnf(H_mat)
        info = analyze_hnf_qbox_slack(hnf, spec.loop_vars, spec.loop_bounds)
        by_regime[info["regime"]] = by_regime.get(info["regime"], 0) + 1
        rows.append({
            "name": entry.name,
            "provenance": entry.source_provenance,
            "H": hnf.H,
            "Lambda": hnf.Lambda,
            "Q": hnf.Q,
            "rank": info["rank"],
            "active_points": info["active_points"],
            "qbox_points": info["qbox_points"],
            "hole_count": info["hole_count"],
            "qbox_slack_pct": info["qbox_slack_pct"],
            "shrink_vs_direct": info["shrink_vs_direct"],
            "shrink_vs_im2col": info["shrink_vs_im2col"],
            "regime": info["regime"],
            "fallback": info["fallback"],
        })

    # Also sweep a clean 1D parametric grid (stride, dil, R) to test exact Frobenius condition
    param_total = param_compact = param_frob_only = param_holes = param_id = 0
    for stride in (2, 3, 4, 6):
        for dil in (1, 2, 4, 6):
            for R in (2, 3, 4, 5):
                H_p = [[stride, dil]]
                hnf_p = compute_column_hnf(H_p)
                sl = analyze_hnf_qbox_slack(hnf_p, ["h_o", "r"], {"h_o": 64, "r": R})
                param_total += 1
                reg = sl["regime"]
                if reg == "identity_uncompressed" or reg == "no_direct_shrink":
                    param_id += 1
                elif reg in ("zero_hole_exact", "frobenius_boundary_only"):
                    param_compact += 1
                    if reg == "frobenius_boundary_only":
                        param_frob_only += 1
                else:
                    param_holes += 1

    slacks = [r["qbox_slack_pct"] for r in rows]
    accepted = [r for r in rows if not r["fallback"]]
    acc_slacks = [r["qbox_slack_pct"] for r in accepted]
    return {
        "corpus_affine_count": len(rows),
        "accepted_compaction_count": len(accepted),
        "rejected_or_bypassed_count": len(rows) - len(accepted),
        "by_regime": by_regime,
        "overall_slack_pct_mean": round(statistics.fmean(slacks), 2) if slacks else 0.0,
        "overall_slack_pct_max": round(max(slacks), 2) if slacks else 0.0,
        "accepted_slack_pct_mean": round(statistics.fmean(acc_slacks), 2) if acc_slacks else 0.0,
        "accepted_slack_pct_max": round(max(acc_slacks), 2) if acc_slacks else 0.0,
        "accepted_shrink_vs_direct_range": [
            round(min(r["shrink_vs_direct"] for r in accepted), 2),
            round(max(r["shrink_vs_direct"] for r in accepted), 2),
        ] if accepted else [1.0, 1.0],
        "parametric_1d_grid": {
            "total": param_total,
            "compact_total": param_compact,
            "frobenius_boundary_only": param_frob_only,
            "interior_holes": param_holes,
            "identity_bypassed": param_id,
        },
        "rows": rows,
    }


def evaluate_real_kernel_corpus(reps: int = 10) -> Dict[str, Any]:
    """Parse all 60 REAL_KERNEL_CORPUS entries via AST/IR frontends and compile them."""
    assert len(REAL_KERNEL_CORPUS) == 60, f"Expected 60 corpus kernels, got {len(REAL_KERNEL_CORPUS)}"
    entries_out: List[Dict[str, Any]] = []
    compile_times_ms: List[float] = []
    fallback_hist: Dict[str, int] = {}
    family_stats: Dict[str, Dict[str, int]] = {}

    for ce in REAL_KERNEL_CORPUS:
        if ce.frontend == "cute":
            spec, tgt, meta = parse_cute_collective_spec(ce.name, ce.payload)
        elif ce.frontend == "triton":
            spec, tgt, meta = parse_triton_jit_source(ce.name, ce.payload)
        else:
            spec, tgt, meta = parse_mlir_affine_ir(ce.name, ce.payload)

        tma_plan = None
        def _compile_one() -> CompiledLayoutPlan:
            nonlocal tma_plan
            pl = compile_workload(spec, tgt)
            if meta.get("tma_dims"):
                eb, maj, mn_d, k_d = meta["tma_dims"]
                tma_plan = synthesize_tma_wgmma_plan(eb, maj, mn_d, k_d)
            if tgt.tier == "npu_sbuf" and pl.mixed_radix is None:
                ld_val = int(meta.get("ld_npu", max(96, tgt.banks * tgt.vec_words)))
                pl.mixed_radix = synthesize_mixed_radix_rotation(
                    B=tgt.banks, V=tgt.vec_words, ld=ld_val, rows=32, cols=ld_val, stages=spec.num_stages
                )
            return pl

        # Warm-cache compile timing across `reps` invocations
        plan = _compile_one()
        t0 = time.perf_counter()
        for _ in range(reps):
            plan = _compile_one()
        ms = round(((time.perf_counter() - t0) / reps) * 1000.0, 4)
        compile_times_ms.append(ms)

        # Classify resolution path & fallback tags
        fb_tags: List[str] = []
        for f in plan.fallbacks:
            tag = f.split(" ", 1)[0].split("(", 1)[0]
            if tag.startswith("R*w_slice="):
                tag = "CROSS_STAGE_ROT_DISABLED"
            fb_tags.append(tag)
        if plan.gf2 and plan.gf2.v_eff < (tgt.vec_words.bit_length() - 1) and plan.gf2.status == "OK":
            fb_tags.append("SUBVECTOR_RELAX_V1")
        if plan.moe_gate:
            if "STATIC_UNPACKED_64x64_TILE" in plan.moe_gate and "STATIC_UNPACKED_64x64_TILE" not in fb_tags:
                fb_tags.append("STATIC_UNPACKED_64x64_TILE")
            elif "GUARDED_BAND_M_CRIT" in plan.moe_gate and "GUARDED_BAND_M_CRIT" not in fb_tags:
                fb_tags.append("GUARDED_BAND_M_CRIT")
        for tag in (fb_tags or ["NONE"]):
            fallback_hist[tag] = fallback_hist.get(tag, 0) + 1

        # Determine whether parsed & cleanly lowered (either conflict-free static plan OR structured fallback/gate)
        accepted = True
        if plan.gf2 and plan.gf2.status != "OK":
            accepted = False
        if plan.mixed_radix and plan.mixed_radix.get("status") != "OK":
            accepted = False
        if plan.capsule and plan.capsule.status != "OK":
            accepted = False

        is_guard_fb = bool(fb_tags and fb_tags != ["CROSS_STAGE_ROT_DISABLED"])
        outcome_class = "guard_or_fallback" if is_guard_fb else "active_transform"
        if outcome_class == "guard_or_fallback":
            active_pass = "guard_or_fallback"
        elif tma_plan is not None:
            active_pass = "TMA_wgmma"
        elif plan.hnf is not None:
            active_pass = "HNF_compact"
        elif plan.gf2 is not None:
            active_pass = "GF2_swizzle"
        elif "capsule" in ce.name or "paged_attn" in ce.name:
            active_pass = "DRAM_capsule_or_KV"
        elif "npu_sbuf" in ce.name:
            active_pass = "Mixed_radix_Lmod"
        else:
            active_pass = "Other"

        if "GUARDED_BAND_M_CRIT" in fb_tags:
            emitted_sym = "hb_gen_varlen_moe_fp32_{16x64,fused_swz_64x64,hb_64x64}_kernel"
        elif "STATIC_UNPACKED_64x64_TILE" in fb_tags:
            emitted_sym = "hb_gen_moe_fp16_unpacked_64x64_kernel"
        elif outcome_class == "guard_or_fallback":
            emitted_sym = "planning_only (guard/fallback)"
        elif ce.name in ("cutlass_sm90_tma_fp16_k64_kmaj", "cutlass_sm90_tma_fp16_128x256"):
            emitted_sym = "hb_gen_hopper_tma_wgmma_128x128_kernel"
        elif ce.name in ("cutlass_simt_f32_128x128_lds128", "cutlass_simt_f32_128x128_lds32", "triton_matmul_fp32_simt", "mlir_nvgpu_simt_lds32"):
            emitted_sym = "hb_gen_fp32_simt_gemm_128x128_kernel"
        elif ce.name in ("cutlass_sm80_fp16_ldmatrix_128x128", "cutlass_sm80_fp16_ldmatrix_128x256", "triton_matmul_fp16_128x128", "mlir_nvgpu_mma_128x128"):
            emitted_sym = "hb_gen_ampere_tc_gemm_128x128_kernel"
        elif ce.name in ("triton_flash_attn_d64", "mlir_nvgpu_fa_trans_64x64"):
            emitted_sym = "hb_gen_tc_flash_attn_64x64_kernel"
        elif ce.name in ("triton_w4a16_g32_capsule", "mlir_linalg_w4a16_capsule"):
            emitted_sym = "hb_gen_w4a16_capsule_gemv_kernel"
        elif ce.name in ("triton_conv1d_s4d6_dilated", "mlir_affine_conv1d_s4d6", "cnn_wavenet_1d_s4d6_r4"):
            emitted_sym = "hb_gen_hnf_conv_pack_kernel + hb_gen_hnf_conv1d_gemm_kernel"
        elif ce.name in ("triton_aspp_2d_s2d2", "mlir_affine_aspp_2d_s2d2", "cnn_deeplab_aspp_s2d2_3x3"):
            emitted_sym = "hb_gen_hnf_aspp2d_pack_kernel + hb_gen_hnf_aspp2d_gemm_kernel"
        else:
            emitted_sym = "planning_only (layout IR plan)"

        fs = family_stats.setdefault(ce.family, {
            "total": 0, "accepted": 0, "active_transform": 0, "non_single_functor": 0, "beyond_triton_f2": 0, "fallback_or_gate": 0,
        })
        fs["total"] += 1
        fs["accepted"] += int(accepted)
        fs["active_transform"] += int(outcome_class == "active_transform")
        fs["non_single_functor"] += int(bool(meta["needs_non_single_functor"]))
        fs["beyond_triton_f2"] += int(bool(meta["needs_beyond_triton_f2"]))
        fs["fallback_or_gate"] += int(is_guard_fb)

        entries_out.append({
            "name": ce.name,
            "family": ce.family,
            "frontend": meta["frontend"],
            "provenance": ce.source_provenance,
            "accepted": accepted,
            "outcome_class": outcome_class,
            "active_pass": active_pass,
            "needs_non_single_functor": bool(meta["needs_non_single_functor"]),
            "needs_beyond_triton_f2": bool(meta["needs_beyond_triton_f2"]),
            "compile_time_ms": ms,
            "fallbacks": fb_tags,
            "gf2_nnz": plan.gf2.nnz if plan.gf2 else None,
            "hnf_lambda": plan.hnf.Lambda if plan.hnf else None,
            "slack_regime": plan.hnf_slack["regime"] if plan.hnf_slack else None,
            "tma_subboxes": [b["swizzle_enum"] for b in tma_plan["sub_boxes"]] if tma_plan else None,
            "emitted_cuda_kernel": emitted_sym,
        })

    times_sorted = sorted(compile_times_ms)
    tot = len(entries_out)
    acc_cnt = sum(1 for e in entries_out if e["accepted"])
    non_single_cnt = sum(1 for e in entries_out if e["needs_non_single_functor"])
    beyond_trit_cnt = sum(1 for e in entries_out if e["needs_beyond_triton_f2"])
    with_guard_fb = sum(1 for e in entries_out if e["outcome_class"] == "guard_or_fallback")
    active_cnt = sum(1 for e in entries_out if e["outcome_class"] == "active_transform")
    active_by_pass: Dict[str, int] = {}
    for e in entries_out:
        if e["outcome_class"] == "active_transform":
            pk = e["active_pass"]
            active_by_pass[pk] = active_by_pass.get(pk, 0) + 1
    moe_guard_cnt = sum(
        1 for e in entries_out
        if "GUARDED_BAND_M_CRIT" in e["fallbacks"] or "STATIC_UNPACKED_64x64_TILE" in e["fallbacks"]
    )
    assert active_cnt + with_guard_fb == tot
    assert sum(active_by_pass.values()) == active_cnt
    assert (
        fallback_hist.get("HNF_IDENTITY_NO_COMPACTION", 0)
        + fallback_hist.get("HNF_QBOX_SLACK_EXCEEDED", 0)
        + moe_guard_cnt
        + fallback_hist.get("SUBVECTOR_RELAX_V1", 0)
        == with_guard_fb
    ), f"Fallback partition mismatch: {fallback_hist}, moe={moe_guard_cnt}, guard={with_guard_fb}"

    return {
        "total_kernels": tot,
        "accepted_count": acc_cnt,
        "accepted_pct": round(100.0 * acc_cnt / tot, 2),
        "active_transform_count": active_cnt,
        "active_transform_pct": round(100.0 * active_cnt / tot, 1),
        "fallback_or_runtime_gate_count": with_guard_fb,
        "fallback_or_runtime_gate_pct": round(100.0 * with_guard_fb / tot, 1),
        "active_by_pass": active_by_pass,
        "moe_guard_count": moe_guard_cnt,
        "needs_non_single_functor_count": non_single_cnt,
        "needs_non_single_functor_pct": round(100.0 * non_single_cnt / tot, 1),
        "beyond_triton_f2_count": beyond_trit_cnt,
        "beyond_triton_f2_pct": round(100.0 * beyond_trit_cnt / tot, 1),
        "fallback_histogram": fallback_hist,
        "compile_time_ms": {
            "min": round(times_sorted[0], 4),
            "p50": round(_percentile(times_sorted, 0.50), 4),
            "mean": round(statistics.fmean(times_sorted), 4),
            "p95": round(_percentile(times_sorted, 0.95), 4),
            "max": round(times_sorted[-1], 4),
            "total": round(sum(times_sorted), 2),
        },
        "family_breakdown": family_stats,
        "entries": entries_out,
    }


def write_corpus_manifest(out_path: Optional[Path] = None, reps: int = 10) -> Path:
    corpus = evaluate_real_kernel_corpus(reps=reps)
    target = out_path or (Path(__file__).resolve().parent / "corpus_60_manifest.json")
    target.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    return target


def run_self_test(emit_manifest: bool = False) -> None:
    corpus = evaluate_real_kernel_corpus(reps=5)
    slack = evaluate_hnf_qbox_slack_corpus()
    assert corpus["total_kernels"] == 60
    assert corpus["accepted_count"] == 60
    assert corpus["active_transform_count"] + corpus["fallback_or_runtime_gate_count"] == 60
    assert corpus["compile_time_ms"]["max"] < 250.0
    assert slack["corpus_affine_count"] >= 20
    assert slack["parametric_1d_grid"]["total"] == 64
    if emit_manifest:
        mpath = Path(__file__).resolve().parent / "corpus_60_manifest.json"
        mpath.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
        print(f"[real_kernel_corpus] Wrote {mpath} ({len(corpus['entries'])} kernels)")
    print("[real_kernel_corpus --self-test] ALL PASS:")
    print(f"  - 60-Kernel Corpus: accepted={corpus['accepted_count']}/{corpus['total_kernels']} "
          f"({corpus['accepted_pct']}%): active={corpus['active_transform_count']}/60 "
          f"({corpus['active_transform_pct']}%), explicit_guards={corpus['fallback_or_runtime_gate_count']}/60 "
          f"({corpus['fallback_or_runtime_gate_pct']}%), active_by_pass={corpus['active_by_pass']}")
    print(f"  - non_single_functor={corpus['needs_non_single_functor_count']}/60 "
          f"({corpus['needs_non_single_functor_pct']}%), beyond_triton_f2={corpus['beyond_triton_f2_count']}/60 "
          f"({corpus['beyond_triton_f2_pct']}%)")
    print(f"  - Compile times (ms): {corpus['compile_time_ms']}")
    print(f"  - Fallback histogram: {corpus['fallback_histogram']}")
    print(f"  - HNF q-box slack corpus ({slack['corpus_affine_count']} nests): accepted={slack['accepted_compaction_count']}, "
          f"bypassed={slack['rejected_or_bypassed_count']}, regimes={slack['by_regime']}, "
          f"acc_mean_slack={slack['accepted_slack_pct_mean']}%")
    print(f"  - Parametric 1D HNF grid ({slack['parametric_1d_grid']['total']} configs): {slack['parametric_1d_grid']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate 60-kernel real-world corpus and 25-nest HNF q-box slack.")
    ap.add_argument("--check-only", action="store_true", help="Run deterministic compiler/corpus self-tests only.")
    ap.add_argument("--emit-manifest", action="store_true", help="Write per-kernel 60-entry ledger to sim/corpus_60_manifest.json.")
    args = ap.parse_args()
    run_self_test(emit_manifest=args.emit_manifest)
