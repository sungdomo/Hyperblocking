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
  modal run sim/run_modal_gpu.py --gpu A100,H100
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "hyperblocking-silicon-bench"
CUDA_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("git", "ninja-build", "build-essential")
    .pip_install("numpy", "setuptools", "wheel", "packaging")
    .run_commands(
        "pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0 triton",
        "git clone --depth 1 --branch v3.6.0 https://github.com/NVIDIA/cutlass.git /opt/cutlass",
        "git clone --depth 1 https://github.com/IST-DASLab/marlin.git /opt/marlin",
    )
)

GPU_SPEC_MAP = {
    "A100": "A100-80GB",
    "H100": "H100!",
}

app = modal.App(APP_NAME)


def _run_ncu_probe(bin_path: Path, probe_flag: str = "--ncu-probe") -> dict:
    """Capture Nsight Compute SMEM bank-conflict/wavefront and DRAM/L2/L1 sector counters."""
    metrics = ",".join([
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
        "dram__bytes_read.sum",
        "dram__sectors_read.sum",
        "lts__t_sectors_srcunit_tex_op_read.sum",
        "lts__t_sector_hit_rate.pct",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    ])
    cmd = ["ncu", "--clock-control", "none", "--csv", "--metrics", metrics, str(bin_path), probe_flag]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc)}


def _collect_sass_summary(bin_path: Path) -> dict:
    """Disassemble SASS with cuobjdump and summarize key memory/ALU/Tensor-Core instruction counts."""
    import re

    opcodes = [
        "UTMALDG",
        "LDGSTS",
        "LDSM",
        "HMMA",
        "HGMMA",
        "LDS.128",
        "LDS",
        "STS.128",
        "STS",
        "LOP3",
        "FFMA",
    ]
    target_substrings = (
        "fp32_gemm_128x128_kernel",
        "exp1a",
        "exp1d",
        "exp3",
        "int4_gemv",
        "exp5",
        "exp6a",
        "exp6b",
        "exp7",
        "moe_fp32_batched",
    )
    try:
        proc = subprocess.run(
            ["cuobjdump", "--dump-sass", str(bin_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return {"returncode": proc.returncode, "stderr": proc.stderr.strip()}
        text = proc.stdout
        total_counts = {
            op: len(re.findall(rf"(?<![A-Za-z0-9_.]){re.escape(op)}(?![A-Za-z0-9_])", text))
            for op in opcodes
        }
        kernels = {}
        cur_name = None
        cur_lines: list[str] = []

        def _flush() -> None:
            if cur_name and any(sub in cur_name for sub in target_substrings):
                body = "\n".join(cur_lines)
                kernels[cur_name] = {
                    op: len(re.findall(rf"(?<![A-Za-z0-9_.]){re.escape(op)}(?![A-Za-z0-9_])", body))
                    for op in opcodes
                }

        for line in text.splitlines():
            m = re.search(r"Function\s*:\s*(\S+)", line)
            if m:
                _flush()
                cur_name = m.group(1)
                cur_lines = []
            elif cur_name is not None:
                cur_lines.append(line)
        _flush()
        return {"returncode": 0, "total_counts": total_counts, "kernels": kernels}
    except Exception as exc:
        return {"returncode": -1, "stderr": str(exc)}


@app.function(image=CUDA_IMAGE, gpu="T4", timeout=2400)
def run_silicon_bench(
    cu_source: str,
    gen_cuh_source: str,
    prod_bench_source: str,
    prod_only: bool = False,
    sec4_probe_only: bool = False,
    sec5_probe_only: bool = False,
    sec6_probe_only: bool = False,
) -> dict:
    src_path = Path("/tmp/cuda_silicon_bench.cu")
    gen_path = Path("/tmp/generated_hb_kernels.cuh")
    prod_path = Path("/tmp/bench_production_baselines.py")
    bin_path = Path("/tmp/cuda_silicon_bench")
    out_path = Path("/tmp/silicon_results.json")
    prod_out_path = Path("/tmp/prod_baselines.json")
    gen_path.write_text(gen_cuh_source, encoding="utf-8")
    src_path.write_text(cu_source, encoding="utf-8")
    prod_path.write_text(prod_bench_source, encoding="utf-8")

    stdout_txt = ""
    results: dict = {}
    if not prod_only:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
        first_line = smi.stdout.strip().splitlines()[0]
        cap_str, gpu_name = [x.strip() for x in first_line.split(",", 1)]
        sm_arch = "sm_" + cap_str.replace(".", "")
        if sm_arch == "sm_90":
            sm_arch = "sm_90a"

        compile_cmd = [
            "nvcc",
            "-O3",
            "-std=c++17",
            f"-arch={sm_arch}",
            str(src_path),
            "-L/usr/local/cuda/lib64/stubs",
            "-lcuda",
            "-lcublas",
            "-o",
            str(bin_path),
        ]
        print(f"[modal] Detected {gpu_name} ({sm_arch}); compiling: {' '.join(compile_cmd)}")
        subprocess.run(compile_cmd, check=True)

        if sec6_probe_only:
            probe_out = Path("/tmp/sec6_probe.json")
            run_res = subprocess.run(
                [str(bin_path), "--sec6-probe", "--out", str(probe_out)],
                check=True,
                capture_output=True,
                text=True,
                timeout=600,
            )
            stdout_txt = run_res.stdout
            print(stdout_txt)
            if run_res.stderr:
                print(run_res.stderr)
            results["sec6_probe"] = json.loads(probe_out.read_text(encoding="utf-8"))
            prod_sec6_out = Path("/tmp/prod_sec6.json")
            prod_proc = subprocess.run(
                ["python3", str(prod_path), "--sec6-only", "--out", str(prod_sec6_out)],
                check=False,
                capture_output=True,
                text=True,
                timeout=600,
            )
            print(f"[modal] prod_sec6 rc={prod_proc.returncode}")
            if prod_proc.stdout:
                print(prod_proc.stdout)
            if prod_proc.returncode == 0 and prod_sec6_out.exists():
                results["prod_sec6"] = json.loads(prod_sec6_out.read_text(encoding="utf-8"))
            else:
                print(prod_proc.stderr)
                results["prod_sec6"] = {"returncode": prod_proc.returncode, "stderr": prod_proc.stderr}
            return {
                "stdout": stdout_txt,
                "results": results,
            }

        if sec4_probe_only or sec5_probe_only:
            tag_p = "sec5" if sec5_probe_only else "sec4"
            probe_out = Path(f"/tmp/{tag_p}_probe.json")
            run_res = subprocess.run(
                [str(bin_path), f"--{tag_p}-probe", "--out", str(probe_out)],
                check=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            stdout_txt = run_res.stdout
            print(stdout_txt)
            if run_res.stderr:
                print(run_res.stderr)
            results[f"{tag_p}_probe"] = json.loads(probe_out.read_text(encoding="utf-8"))
            results[f"ncu_probe_{tag_p}"] = _run_ncu_probe(bin_path, f"--ncu-{tag_p}")
            if sec4_probe_only:
                results["sass_summary"] = _collect_sass_summary(bin_path)
            print(f"[modal] {tag_p} ncu_probe_{tag_p} rc={results[f'ncu_probe_{tag_p}']['returncode']}")
            return {
                "stdout": stdout_txt,
                "results": results,
            }

        tma_offset_probe = None
        if "sm_90" in sm_arch:
            probe_proc = subprocess.run(
                [str(bin_path), "--probe-tma-offset"],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            print(f"[modal] --probe-tma-offset rc={probe_proc.returncode}: {probe_proc.stdout.strip()}")
            try:
                tma_offset_probe = json.loads(probe_proc.stdout.strip())
            except Exception:
                tma_offset_probe = {
                    "returncode": probe_proc.returncode,
                    "stdout": probe_proc.stdout.strip(),
                    "stderr": probe_proc.stderr.strip(),
                }

        run_res = subprocess.run(
            [str(bin_path), "--out", str(out_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        stdout_txt = run_res.stdout
        print(stdout_txt)
        if run_res.stderr:
            print(run_res.stderr)

        results = json.loads(out_path.read_text(encoding="utf-8"))
        if tma_offset_probe is not None:
            results["tma_offset_probe"] = tma_offset_probe
        results["sass_summary"] = _collect_sass_summary(bin_path)
        results["ncu_probe"] = _run_ncu_probe(bin_path)
        print(
            f"[modal] sass rc={results['sass_summary'].get('returncode')} "
            f"ncu_probe rc={results['ncu_probe']['returncode']}"
        )

    prod_proc = subprocess.run(
        ["python3", str(prod_path), "--out", str(prod_out_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    print(f"[modal] prod_baselines rc={prod_proc.returncode}")
    if prod_proc.stdout:
        print(prod_proc.stdout)
    if prod_proc.returncode == 0 and prod_out_path.exists():
        results["production_baselines"] = json.loads(prod_out_path.read_text(encoding="utf-8"))
    else:
        print(prod_proc.stderr)
        results["production_baselines"] = {
            "returncode": prod_proc.returncode,
            "stdout": prod_proc.stdout,
            "stderr": prod_proc.stderr,
        }

    return {
        "stdout": stdout_txt,
        "results": results,
    }


@app.local_entrypoint()
def main(
    gpu: str = "T4",
    prod_only: bool = False,
    sec4_probe_only: bool = False,
    sec5_probe_only: bool = False,
    sec6_probe_only: bool = False,
) -> None:
    cu_path = Path(__file__).resolve().with_name("cuda_silicon_bench.cu")
    gen_path = Path(__file__).resolve().with_name("generated_hb_kernels.cuh")
    prod_path = Path(__file__).resolve().with_name("bench_production_baselines.py")
    cu_source = cu_path.read_text(encoding="utf-8")
    gen_cuh_source = gen_path.read_text(encoding="utf-8")
    prod_bench_source = prod_path.read_text(encoding="utf-8")

    targets = [g.strip() for g in gpu.split(",") if g.strip()]
    jobs = []
    for raw_gpu in targets:
        modal_gpu = GPU_SPEC_MAP.get(raw_gpu, raw_gpu)
        tag = "".join(c.lower() if c.isalnum() else "_" for c in raw_gpu.rstrip("!"))
        mode_lbl = (
            "sec6_probe"
            if sec6_probe_only
            else ("sec5_probe" if sec5_probe_only else ("sec4_probe" if sec4_probe_only else ("prod_only" if prod_only else "full")))
        )
        print(f"[local] Spawning ({mode_lbl}) {cu_path.name} + {prod_path.name} on Modal gpu='{modal_gpu}' (tag='{tag}')...")
        handle = run_silicon_bench.with_options(gpu=modal_gpu).spawn(
            cu_source, gen_cuh_source, prod_bench_source, prod_only, sec4_probe_only, sec5_probe_only, sec6_probe_only
        )
        jobs.append((raw_gpu, modal_gpu, tag, handle))

    for raw_gpu, modal_gpu, tag, handle in jobs:
        payload = handle.get()
        local_out = cu_path.parent / f"silicon_results_{tag}.json"
        if sec6_probe_only and local_out.exists():
            existing = json.loads(local_out.read_text(encoding="utf-8"))
            if "sec6_probe" in payload["results"]:
                existing["sec6_probe"] = payload["results"]["sec6_probe"]
            ps6 = payload["results"].get("prod_sec6", {})
            if "exp8_e2e_decoder_moe" in ps6:
                existing.setdefault("production_baselines", {})["exp8_e2e_decoder_moe"] = ps6["exp8_e2e_decoder_moe"]
            if ps6.get("cutlass_gemm", {}).get("available"):
                existing.setdefault("production_baselines", {}).setdefault("gemm", {})["cutlass_sec6"] = ps6["cutlass_gemm"]
            local_out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        elif (sec4_probe_only or sec5_probe_only) and local_out.exists():
            existing = json.loads(local_out.read_text(encoding="utf-8"))
            for k in ("sec4_probe", "ncu_probe_sec4", "sec5_probe", "ncu_probe_sec5", "sass_summary"):
                if k in payload["results"]:
                    existing[k] = payload["results"][k]
            local_out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        elif prod_only and local_out.exists():
            existing = json.loads(local_out.read_text(encoding="utf-8"))
            existing["production_baselines"] = payload["results"]["production_baselines"]
            local_out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        else:
            local_out.write_text(json.dumps(payload["results"], indent=2), encoding="utf-8")
        print(f"[local] Saved {raw_gpu} ({modal_gpu}) silicon results to {local_out}")
