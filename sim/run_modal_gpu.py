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
    "H100": "H100",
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
        "fp32_gemm_gf2_param_kernel",
        "fp32_gemm_gf2_packed_kernel",
        "exp1a",
        "exp1d",
        "exp3",
        "int4_gemv",
        "exp5",
        "exp6a",
        "exp6b",
        "exp7",
        "moe_fp32_batched",
        "moe_micro",
        "moe_gather",
        "moe_rect",
        "hb_gen_",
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
        kernels: dict[str, dict] = {}
        cur_name = None
        cur_lines: list[str] = []
        inst_off_re = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/")

        def _flush() -> None:
            if cur_name and any(sub in cur_name for sub in target_substrings):
                body = "\n".join(cur_lines)
                entry = {
                    op: len(re.findall(rf"(?<![A-Za-z0-9_.]){re.escape(op)}(?![A-Za-z0-9_])", body))
                    for op in opcodes
                }
                offs = []
                for ln in cur_lines:
                    om = inst_off_re.match(ln)
                    if om:
                        offs.append(int(om.group(1), 16))
                entry["sass_inst_count"] = len(offs)
                entry["sass_code_bytes"] = (max(offs) + 16) if offs else 0
                kernels[cur_name] = entry

        for line in text.splitlines():
            m = re.search(r"Function\s*:\s*(\S+)", line)
            if m:
                _flush()
                cur_name = m.group(1)
                cur_lines = []
            elif cur_name is not None:
                cur_lines.append(line)
        _flush()

        # Best-effort per-kernel register / static shared memory usage via cuobjdump
        res_rc = -1
        try:
            rproc = subprocess.run(
                ["cuobjdump", "--dump-resource-usage", str(bin_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            res_rc = rproc.returncode
            if rproc.returncode == 0:
                rcur_name = None
                for rline in rproc.stdout.splitlines():
                    fm = re.search(r"Function\s*:?\s*(\S+)", rline)
                    if fm:
                        rcur_name = fm.group(1).rstrip(":")
                    elif rcur_name:
                        reg_m = re.search(r"REG\s*[:=]\s*(\d+)", rline)
                        shm_m = re.search(r"SHARED\s*[:=]\s*(\d+)", rline)
                        if reg_m or shm_m:
                            for kname, kinfo in kernels.items():
                                if kname == rcur_name or rcur_name in kname or kname in rcur_name:
                                    if reg_m:
                                        kinfo["registers"] = int(reg_m.group(1))
                                    if shm_m:
                                        kinfo["smem_static_bytes"] = int(shm_m.group(1))
        except Exception:
            pass

        return {
            "returncode": 0,
            "resource_usage_rc": res_rc,
            "total_counts": total_counts,
            "kernels": kernels,
        }
    except Exception as exc:
        return {"returncode": -1, "stderr": str(exc)}


def _sample_gpu_telemetry() -> dict:
    """Query instant clock, power, pstate, temperature, and SKU identity from nvidia-smi."""
    fields = [
        "name",
        "pci.device_id",
        "uuid",
        "driver_version",
        "pstate",
        "clocks.current.sm",
        "clocks.current.memory",
        "clocks.max.sm",
        "clocks.max.memory",
        "power.draw",
        "power.limit",
        "temperature.gpu",
    ]
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        line = proc.stdout.strip().splitlines()[0]
        vals = [v.strip() for v in line.split(",")]
        raw = dict(zip(fields, vals))
        for num_k in ("clocks.current.sm", "clocks.current.memory", "clocks.max.sm", "clocks.max.memory", "power.draw", "power.limit", "temperature.gpu"):
            try:
                raw[num_k] = float(raw[num_k])
            except Exception:
                pass
        return raw
    except Exception as exc:
        return {"error": str(exc)}


def _collect_hw_sw_manifest() -> dict:
    """Collect compiler, framework, library, and repository versions in an isolated subprocess."""
    manifest: dict = {}
    try:
        nvcc_p = subprocess.run(["nvcc", "--version"], check=False, capture_output=True, text=True, timeout=30)
        manifest["nvcc_version"] = nvcc_p.stdout.strip()
    except Exception as exc:
        manifest["nvcc_version"] = f"error: {exc}"
    for repo_name, repo_dir in [("cutlass", "/opt/cutlass"), ("marlin", "/opt/marlin")]:
        try:
            g_rev = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], check=False, capture_output=True, text=True, timeout=15)
            g_tag = subprocess.run(["git", "-C", repo_dir, "describe", "--tags", "--always"], check=False, capture_output=True, text=True, timeout=15)
            manifest[f"{repo_name}_git_head"] = g_rev.stdout.strip()
            manifest[f"{repo_name}_git_describe"] = g_tag.stdout.strip()
        except Exception as exc:
            manifest[f"{repo_name}_git_error"] = str(exc)
    try:
        py_p = subprocess.run(
            [
                "python3",
                "-c",
                (
                    "import json, sys, torch; "
                    "info={'python': sys.version.split()[0], 'torch': torch.__version__, "
                    "'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()}; "
                    "import triton; info['triton']=triton.__version__; "
                    "print(json.dumps(info))"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if py_p.returncode == 0 and py_p.stdout.strip():
            manifest["python_stack"] = json.loads(py_p.stdout.strip().splitlines()[-1])
        else:
            manifest["python_stack_err"] = py_p.stderr.strip()
    except Exception as exc:
        manifest["python_stack_err"] = str(exc)
    return manifest


@app.function(image=CUDA_IMAGE, gpu="T4", timeout=3600)
def run_silicon_bench(
    cu_source: str,
    gen_cuh_source: str,
    prod_bench_source: str,
    prod_only: bool = False,
    sec4_probe_only: bool = False,
    sec5_probe_only: bool = False,
    sec6_probe_only: bool = False,
    rev2_probe_only: bool = False,
    hb_compiler_source: str = "",
    real_corpus_source: str = "",
    rev3_unified: bool = False,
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

        if rev3_unified:
            import sys
            rev3_bundle: dict = {}
            if hb_compiler_source:
                Path("/tmp/hb_compiler.py").write_text(hb_compiler_source, encoding="utf-8")
            if real_corpus_source:
                Path("/tmp/real_kernel_corpus.py").write_text(real_corpus_source, encoding="utf-8")
            if "/tmp" not in sys.path:
                sys.path.insert(0, "/tmp")
            try:
                import real_kernel_corpus as _rkc
                rev3_bundle["cutlass_tree_verification"] = _rkc.verify_against_cutlass_tree(Path("/opt/cutlass"))
            except Exception as exc:
                rev3_bundle["cutlass_tree_verification"] = {"error": str(exc)}

            telemetry_pre = _sample_gpu_telemetry()
            rev3_bundle["manifest"] = _collect_hw_sw_manifest()

            rev3_probe_out = Path("/tmp/rev3_probe.json")
            run_res = subprocess.run(
                [str(bin_path), "--rev3-probe", "--out", str(rev3_probe_out)],
                check=True,
                capture_output=True,
                text=True,
                timeout=1200,
            )
            stdout_txt = run_res.stdout
            print(stdout_txt)
            if run_res.stderr:
                print(run_res.stderr)
            rev3_bundle["rev3_probe"] = json.loads(rev3_probe_out.read_text(encoding="utf-8"))

            telemetry_mid = _sample_gpu_telemetry()
            rev3_bundle["ncu_probe_rev3"] = _run_ncu_probe(bin_path, "--ncu-rev3")
            rev3_bundle["sass_summary"] = _collect_sass_summary(bin_path)
            print(
                f"[modal] rev3 ncu rc={rev3_bundle['ncu_probe_rev3'].get('returncode')} "
                f"sass rc={rev3_bundle['sass_summary'].get('returncode')}"
            )

            prod_rev3_out = Path("/tmp/prod_rev3.json")
            prod_proc = subprocess.run(
                ["python3", str(prod_path), "--rev3-all", "--out", str(prod_rev3_out)],
                check=False,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            print(f"[modal] prod_rev3 rc={prod_proc.returncode}")
            if prod_proc.stdout:
                print(prod_proc.stdout)
            if prod_proc.returncode == 0 and prod_rev3_out.exists():
                rev3_bundle["prod_rev3"] = json.loads(prod_rev3_out.read_text(encoding="utf-8"))
            else:
                print(prod_proc.stderr)
                rev3_bundle["prod_rev3"] = {
                    "returncode": prod_proc.returncode,
                    "stdout": prod_proc.stdout,
                    "stderr": prod_proc.stderr,
                }

            telemetry_post = _sample_gpu_telemetry()
            rev3_bundle["telemetry"] = {
                "pre": telemetry_pre,
                "mid": telemetry_mid,
                "post": telemetry_post,
            }
            results["rev3_unified"] = rev3_bundle
            return {
                "stdout": stdout_txt,
                "results": results,
            }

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

        if rev2_probe_only:
            probe_out = Path("/tmp/rev2_probe.json")
            run_res = subprocess.run(
                [str(bin_path), "--rev2-probe", "--out", str(probe_out)],
                check=True,
                capture_output=True,
                text=True,
                timeout=900,
            )
            stdout_txt = run_res.stdout
            print(stdout_txt)
            if run_res.stderr:
                print(run_res.stderr)
            results["rev2_probe"] = json.loads(probe_out.read_text(encoding="utf-8"))
            results["ncu_probe_rev2"] = _run_ncu_probe(bin_path, "--ncu-rev2")
            results["sass_summary"] = _collect_sass_summary(bin_path)
            prod_rev2_out = Path("/tmp/prod_rev2.json")
            prod_proc = subprocess.run(
                ["python3", str(prod_path), "--rev2-only", "--out", str(prod_rev2_out)],
                check=False,
                capture_output=True,
                text=True,
                timeout=900,
            )
            print(f"[modal] prod_rev2 rc={prod_proc.returncode}")
            if prod_proc.stdout:
                print(prod_proc.stdout)
            if prod_proc.returncode == 0 and prod_rev2_out.exists():
                results["prod_rev2"] = json.loads(prod_rev2_out.read_text(encoding="utf-8"))
            else:
                print(prod_proc.stderr)
                results["prod_rev2"] = {"returncode": prod_proc.returncode, "stderr": prod_proc.stderr}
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
    rev2_probe_only: bool = False,
    rev3_unified: bool = False,
) -> None:
    cu_path = Path(__file__).resolve().with_name("cuda_silicon_bench.cu")
    gen_path = Path(__file__).resolve().with_name("generated_hb_kernels.cuh")
    prod_path = Path(__file__).resolve().with_name("bench_production_baselines.py")
    hbc_path = Path(__file__).resolve().with_name("hb_compiler.py")
    rkc_path = Path(__file__).resolve().with_name("real_kernel_corpus.py")
    cu_source = cu_path.read_text(encoding="utf-8")
    gen_cuh_source = gen_path.read_text(encoding="utf-8")
    prod_bench_source = prod_path.read_text(encoding="utf-8")
    hb_compiler_source = hbc_path.read_text(encoding="utf-8") if hbc_path.exists() else ""
    real_corpus_source = rkc_path.read_text(encoding="utf-8") if rkc_path.exists() else ""

    targets = [g.strip() for g in gpu.split(",") if g.strip()]
    jobs = []
    for raw_gpu in targets:
        modal_gpu = GPU_SPEC_MAP.get(raw_gpu, raw_gpu)
        tag = "".join(c.lower() if c.isalnum() else "_" for c in raw_gpu.rstrip("!"))
        mode_lbl = (
            "rev3_unified"
            if rev3_unified
            else (
                "rev2_probe"
                if rev2_probe_only
                else (
                    "sec6_probe"
                    if sec6_probe_only
                    else ("sec5_probe" if sec5_probe_only else ("sec4_probe" if sec4_probe_only else ("prod_only" if prod_only else "full")))
                )
            )
        )
        print(f"[local] Spawning ({mode_lbl}) {cu_path.name} + {prod_path.name} on Modal gpu='{modal_gpu}' (tag='{tag}')...")
        handle = run_silicon_bench.with_options(gpu=modal_gpu).spawn(
            cu_source,
            gen_cuh_source,
            prod_bench_source,
            prod_only,
            sec4_probe_only,
            sec5_probe_only,
            sec6_probe_only,
            rev2_probe_only,
            hb_compiler_source,
            real_corpus_source,
            rev3_unified,
        )
        jobs.append((raw_gpu, modal_gpu, tag, handle))

    for raw_gpu, modal_gpu, tag, handle in jobs:
        payload = handle.get()
        local_out = cu_path.parent / f"silicon_results_{tag}.json"
        if rev3_unified and local_out.exists():
            existing = json.loads(local_out.read_text(encoding="utf-8"))
            if "rev3_unified" in payload["results"]:
                existing["rev3_unified"] = payload["results"]["rev3_unified"]
            local_out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        elif rev2_probe_only and local_out.exists():
            existing = json.loads(local_out.read_text(encoding="utf-8"))
            for k in ("rev2_probe", "ncu_probe_rev2", "sass_summary", "prod_rev2"):
                if k in payload["results"]:
                    existing[k] = payload["results"][k]
            local_out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        elif sec6_probe_only and local_out.exists():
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
