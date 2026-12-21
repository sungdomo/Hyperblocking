#!/usr/bin/env python3
"""
Standalone Modal A100 + H100 verification for Option A:
2D row-to-column bitfield coalescing in `gf2_swizzle_fp16_128b_half`.

Compiles `sim/cuda_silicon_bench.cu` with the updated `sim/generated_hb_kernels.cuh`
and runs:
  1. `cuobjdump --dump-sass --dump-resource-usage` for exact registers/LOP3/inst counts.
  2. `./cuda_silicon_bench --rev3-probe` for matched-session Exp 6B / 6A / 2 / 7 / 3 timings.

Does NOT run `ncu` (avoiding gVisor XID 13 / rc=11) and does NOT modify `sim/silicon_results_*.json`.

Usage:
  modal run sim/bench_optionA_fa_modal.py
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import modal

APP_NAME = "hyperblocking-optionA-fa-verify"
SIM_DIR = Path(__file__).resolve().parent
OUT_JSON = SIM_DIR / "optionA_fa_coalescing.json"

IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("git", "ninja-build", "build-essential")
)

app = modal.App(APP_NAME)


def _parse_sass(bin_path: Path, target_substrings: list[str]) -> dict:
    # Dump resource usage (registers) + SASS instructions per kernel
    res_out = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(bin_path)],
        check=False, capture_output=True, text=True,
    )
    regs_map: dict[str, int] = {}
    cur_fn = None
    for ln in res_out.stdout.splitlines():
        m_fn = re.search(r"Function\s+(\S+):", ln)
        if m_fn:
            cur_fn = m_fn.group(1)
        m_rg = re.search(r"REG:(\d+)", ln)
        if m_rg and cur_fn:
            regs_map[cur_fn] = int(m_rg.group(1))

    sass_out = subprocess.run(
        ["cuobjdump", "--dump-sass", str(bin_path)],
        check=False, capture_output=True, text=True,
    )
    kernels: dict[str, dict] = {}
    cur_k = None
    for ln in sass_out.stdout.splitlines():
        m_k = re.search(r"Function\s*:\s*(\S+)", ln)
        if m_k:
            name = m_k.group(1)
            if any(sub in name for sub in target_substrings):
                cur_k = name
                kernels[cur_k] = {
                    "registers": regs_map.get(cur_k, -1),
                    "LOP3": 0,
                    "LDSM": 0,
                    "LDGSTS": 0,
                    "HMMA": 0,
                    "HGMMA": 0,
                    "sass_inst_count": 0,
                }
            else:
                cur_k = None
            continue
        if cur_k is not None and re.search(r"/\*[0-9a-fA-F]+\*/", ln):
            k = kernels[cur_k]
            k["sass_inst_count"] += 1
            for op in ("LOP3", "LDSM", "LDGSTS", "HMMA", "HGMMA"):
                if re.search(rf"\b{op}\b", ln):
                    k[op] += 1
    for k in kernels.values():
        k["sass_code_bytes"] = k["sass_inst_count"] * 16
    return kernels


@app.function(gpu="A100-80GB", image=IMAGE, timeout=900)
def run_a100(cu_src: str, gen_cuh: str) -> str:
    return _run_on_gpu(cu_src, gen_cuh, "sm_80", "A100")


@app.function(gpu="H100", image=IMAGE, timeout=900)
def run_h100(cu_src: str, gen_cuh: str) -> str:
    return _run_on_gpu(cu_src, gen_cuh, "sm_90a", "H100")


def _run_on_gpu(cu_src: str, gen_cuh: str, arch: str, tag: str) -> str:
    work = Path("/tmp/hb_optA")
    work.mkdir(parents=True, exist_ok=True)
    cu_path = work / "cuda_silicon_bench.cu"
    cuh_path = work / "generated_hb_kernels.cuh"
    bin_path = work / "cuda_silicon_bench"
    out_path = work / "rev3_probe.json"
    cu_path.write_text(cu_src, encoding="utf-8")
    cuh_path.write_text(gen_cuh, encoding="utf-8")

    cmd = [
        "nvcc", "-O3", "-std=c++17", f"-arch={arch}",
        "-I/tmp/hb_optA", "-lcublas", "-lcuda",
        str(cu_path), "-o", str(bin_path),
    ]
    comp = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if comp.returncode != 0:
        return json.dumps({"tag": tag, "compile_error": comp.stderr[-2000:]})

    sass = _parse_sass(
        bin_path,
        [
            "hb_gen_tc_flash_attn_64x64_kernel",
            "exp6b_tc_flash_attn_kernelILi2",
            "hb_gen_ampere_tc_gemm_128x128_kernel",
            "exp6a_tc_gemm_kernelILi2",
            "hb_gen_hopper_tma_wgmma_128x128_kernel",
        ],
    )
    run = subprocess.run(
        [str(bin_path), "--rev3-probe", "--out", str(out_path)],
        check=False, capture_output=True, text=True,
    )
    probe = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    return json.dumps({
        "tag": tag,
        "arch": arch,
        "returncode": run.returncode,
        "sass": sass,
        "flash_attn_exp6b": probe.get("flash_attn_exp6b", []),
        "tc_gemm_exp6a": probe.get("tc_gemm_exp6a", []),
        "stderr_tail": run.stderr[-1000:],
    })


@app.local_entrypoint()
def main() -> None:
    cu_src = (SIM_DIR / "cuda_silicon_bench.cu").read_text(encoding="utf-8")
    gen_cuh = (SIM_DIR / "generated_hb_kernels.cuh").read_text(encoding="utf-8")
    ha = run_a100.spawn(cu_src, gen_cuh)
    hh = run_h100.spawn(cu_src, gen_cuh)
    ra = json.loads(ha.get())
    rh = json.loads(hh.get())
    payload = {"a100": ra, "h100": rh}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(payload, indent=2))
