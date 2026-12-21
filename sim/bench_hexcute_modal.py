#!/usr/bin/env python3
"""
Standalone Modal H100 benchmark for Hexcute (Option B) using its official GHCR
artifact image (`ghcr.io/hexcute/hexcute-bench/hexcute:latest`).

Runs Hexcute's own Hopper warp-specialized GEMM (N = 4096, 8192) and
FlashAttention-3 (BH = 64, L = 4096, D = 64) scripts without privileged
`nvidia-smi -lgc`, saving raw outputs and parsed metrics to `sim/hexcute_h100.json`.

Usage:
  modal run sim/bench_hexcute_modal.py
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import modal

APP_NAME = "hyperblocking-hexcute-h100"
SIM_DIR = Path(__file__).resolve().parent
OUT_JSON = SIM_DIR / "hexcute_h100.json"

IMAGE = modal.Image.from_registry(
    "ghcr.io/hexcute/hexcute-bench/hexcute:latest",
    add_python="3.12",
)

app = modal.App(APP_NAME)


def _run_sh(cmd: str, timeout: int = 600) -> dict:
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout[-12000:],
            "stderr": proc.stderr[-3000:],
        }
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "returncode": -1,
            "timeout": timeout,
            "stdout": out_s[-12000:],
            "stderr": err_s[-3000:],
        }


def _gemm_cmd(n: int) -> str:
    py = (
        "import json, sys, hidet; "
        "sys.path.insert(0, '/workspace/hidet/examples/cute'); "
        f"hidet.option.cache_dir('/tmp/hx_gemm_{n}'); "
        "hidet.option.search_space(2); "
        "import benchmark_warp_specialized_gemm_non_persistent as bm; "
        f"t_hx, t_cb, t_tr = bm.main({n}, {n}, {n}); "
        f"flops = 2.0 * {n} * {n} * {n}; "
        "print('RESULT_JSON:', json.dumps({"
        f"'m': {n}, 'n': {n}, 'k': {n}, "
        "'hexcute_ms': float(t_hx), 'hexcute_tflops': float(flops / (t_hx * 1e9)), "
        "'cublas_ms': float(t_cb), 'cublas_tflops': float(flops / (t_cb * 1e9)), "
        "'triton_ms': float(t_tr), 'triton_tflops': float(flops / (t_tr * 1e9))"
        "}))"
    )
    return (
        "source /workspace/vllm_v8_2/bin/activate && "
        "cd /workspace/hidet/examples/cute && "
        f'python3 -c "{py}"'
    )


def _parse_results(data: dict) -> dict:
    parsed: dict = {}
    for key in ("gemm_4096", "gemm_8192"):
        entry = data.get(key, {})
        if entry.get("returncode") != 0:
            continue
        for line in entry.get("stdout", "").splitlines():
            if line.startswith("RESULT_JSON:"):
                parsed[key] = json.loads(line[len("RESULT_JSON:"):].strip())
                break
    attn = data.get("attn_L4096_d64", {})
    if attn.get("returncode") == 0:
        out = attn.get("stdout", "")
        attn_parsed: dict = {
            "batch_size": 1,
            "num_heads": 64,
            "num_heads_k": 64,
            "head_size": 64,
            "seqlen_q": 4096,
            "seqlen_k": 4096,
        }
        for label, field in (("Hexcute", "hexcute"), ("flash3", "flash3"), ("triton", "triton")):
            m = re.search(
                rf"{label}:\s*time=([0-9.]+)\s*ms,\s*performance=([0-9.]+)\s*TFLOPS",
                out,
            )
            if m:
                attn_parsed[f"{field}_ms"] = float(m.group(1))
                attn_parsed[f"{field}_tflops"] = float(m.group(2))
        if "hexcute_tflops" in attn_parsed:
            parsed["attn_L4096_d64"] = attn_parsed
    return parsed


@app.function(gpu="H100", image=IMAGE, timeout=2400)
def run_hexcute() -> str:
    res: dict = {}
    res["gpu_info"] = _run_sh(
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"
    )
    res["gemm_4096"] = _run_sh(_gemm_cmd(4096), timeout=600)
    res["gemm_8192"] = _run_sh(_gemm_cmd(8192), timeout=600)
    res["attn_L4096_d64"] = _run_sh(
        "source /workspace/vllm_v9_2/bin/activate && "
        "python3 /workspace/hidet/examples/cute/benchmark_flash_attention3.py "
        "--batch-size 1 --num-heads 64 --num-heads-k 64 --head-size 64 "
        "--seqlen-q 4096 --seqlen-k 4096 --search-space 2 "
        "--cache-dir /tmp/hx_attn_d64",
        timeout=600,
    )
    return json.dumps(res, default=str)


@app.local_entrypoint()
def main() -> None:
    raw = run_hexcute.remote()
    data = json.loads(raw)
    data["parsed"] = _parse_results(data)
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("\n=== PARSED ===")
    print(json.dumps(data["parsed"], indent=2))
    for k, v in data.items():
        if k == "parsed":
            continue
        print(f"\n=== {k} (rc={v.get('returncode')}) ===")
        print(v.get("stdout", "")[-1200:])
        if v.get("returncode") != 0:
            print("STDERR:", v.get("stderr", "")[-800:])
