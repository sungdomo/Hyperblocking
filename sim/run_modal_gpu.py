#!/usr/bin/env python3
"""
Modal Runner for Real-Silicon CUDA Benchmarking (Free $30/month Starter Tier).

Runs sim/cuda_silicon_bench.cu on real NVIDIA T4, L4, A100, or H100 GPUs and
writes the structured JSON output locally to sim/silicon_results_<gpu>.json.

Setup (one-time):
  pip install modal
  modal setup

Usage:
  modal run sim/run_modal_gpu.py --gpu T4
  modal run sim/run_modal_gpu.py --gpu L4
  modal run sim/run_modal_gpu.py --gpu A100
  modal run sim/run_modal_gpu.py --gpu H100
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "hyperblocking-silicon-bench"
CUDA_IMAGE = modal.Image.from_registry(
    "nvidia/cuda:12.6.3-devel-ubuntu24.04",
    add_python="3.12",
)

app = modal.App(APP_NAME)


@app.function(image=CUDA_IMAGE, gpu="T4", timeout=600)
def run_silicon_bench(cu_source: str) -> dict:
    src_path = Path("/tmp/cuda_silicon_bench.cu")
    bin_path = Path("/tmp/cuda_silicon_bench")
    out_path = Path("/tmp/silicon_results.json")
    src_path.write_text(cu_source, encoding="utf-8")

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    first_line = smi.stdout.strip().splitlines()[0]
    cap_str, gpu_name = [x.strip() for x in first_line.split(",", 1)]
    sm_arch = "sm_" + cap_str.replace(".", "")

    compile_cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        f"-arch={sm_arch}",
        str(src_path),
        "-o",
        str(bin_path),
    ]
    print(f"[modal] Detected {gpu_name} ({sm_arch}); compiling: {' '.join(compile_cmd)}")
    subprocess.run(compile_cmd, check=True)

    run_res = subprocess.run(
        [str(bin_path), "--out", str(out_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    print(run_res.stdout)
    if run_res.stderr:
        print(run_res.stderr)

    return {
        "stdout": run_res.stdout,
        "results": json.loads(out_path.read_text(encoding="utf-8")),
    }


@app.local_entrypoint()
def main(gpu: str = "T4") -> None:
    cu_path = Path(__file__).resolve().with_name("cuda_silicon_bench.cu")
    cu_source = cu_path.read_text(encoding="utf-8")

    gpu_norm = gpu.strip()
    print(f"[local] Submitting {cu_path.name} to Modal GPU='{gpu_norm}'...")
    fn = run_silicon_bench.with_options(gpu=gpu_norm)
    payload = fn.remote(cu_source)

    tag = "".join(c.lower() if c.isalnum() else "_" for c in gpu_norm)
    local_out = cu_path.parent / f"silicon_results_{tag}.json"
    local_out.write_text(json.dumps(payload["results"], indent=2), encoding="utf-8")
    print(f"[local] Saved verified silicon results to {local_out}")
