#!/usr/bin/env python3
"""
Standalone Modal H100 probe for Option D:
  - Captures Nsight Compute (`ncu`) SMEM bank-conflict and wavefront counters
    for modern Triton (3.x) and TileLang (0.1.x) kernels on H100.
  - Also collects static IR / generated CUDA / SASS metadata (`ttgir`,
    `Swizzle` / `wgmma` / `cp.async` / TMA markers, `LOP3` counts if cubin
    is accessible).
  - Probes `triton_fp32_128x32` first; if `ncu` fails with a gVisor/driver/
    permission fault, records exact stderr and stops further `ncu` calls
    (never retries or bypasses sandbox restrictions).

Usage:
  modal run sim/bench_optionD_ncu_modal.py
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import modal

APP_NAME = "hyperblocking-optiond-ncu"
ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT_DIR / "sim" / "optionD_ncu_modern_h100.json"

# Identical to sim/bench_modern_compilers_modal.py so Modal hits the cached image.
IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install("numpy", "packaging", "setuptools", "wheel")
    .run_commands(
        "pip install --upgrade --index-url https://download.pytorch.org/whl/cu126 torch",
        "pip install --upgrade triton",
        "pip install --upgrade tilelang || echo 'TILELANG_INSTALL_FAILED'",
    )
)

app = modal.App(APP_NAME)

DRIVER_PY = r'''
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _triton_fp32_tile_kernel(a_ptr, b_ptr, c_ptr, stride_m, stride_n):
    rm = tl.arange(0, 128)
    rk = tl.arange(0, 32)
    a = tl.load(a_ptr + rm[:, None] * stride_m + rk[None, :])
    b = tl.load(b_ptr + rk[:, None] * stride_n + rm[None, :])
    c = tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + rm[:, None] * stride_n + rm[None, :], c)


@triton.jit
def _triton_gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BM + tl.arange(0, BM)) % M
    offs_bn = (pid_n * BN + tl.arange(0, BN)) % N
    offs_k = tl.arange(0, BK)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    offs_cm = pid_m * BM + tl.arange(0, BM)
    offs_cn = pid_n * BN + tl.arange(0, BN)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask)


@triton.jit
def _triton_fa_fwd_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    H, L, qk_scale,
    BM: tl.constexpr, BN: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_vz + off_h * stride_vh
    o_base = Out + off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk, mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, HEAD_DIM], dtype=tl.float32)
    qk_scale_log2 = qk_scale * 1.4426950408889634

    for start_n in range(0, L, BN):
        cols = start_n + offs_n
        k_t = tl.load(k_base + cols[None, :] * stride_kn + offs_d[:, None] * stride_kk, mask=cols[None, :] < L, other=0.0)
        qk = tl.dot(q, k_t) * qk_scale_log2
        qk = tl.where(cols[None, :] < L, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk, mask=cols[:, None] < L, other=0.0)
        acc = tl.dot(p.to(tl.float16), v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok, acc.to(tl.float16), mask=offs_m[:, None] < L)


def _sass_stats_from_cubin(cubin_bytes: bytes) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        tf.write(cubin_bytes)
        p = Path(tf.name)
    try:
        proc = subprocess.run(["cuobjdump", "--dump-sass", str(p)], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return {"returncode": proc.returncode, "stderr": proc.stderr[:500]}
        txt = proc.stdout
        return {
            "returncode": 0,
            "inst_lines": len(re.findall(r"/\*[0-9a-f]+\*/", txt)),
            "LOP3": len(re.findall(r"\bLOP3\b", txt)),
            "LDS": len(re.findall(r"\bLDS(?:\.\w+)*\b", txt)),
            "STS": len(re.findall(r"\bSTS(?:\.\w+)*\b", txt)),
            "LDSM": len(re.findall(r"\bLDSM(?:\.\w+)*\b", txt)),
            "WGMMA": len(re.findall(r"\bWGMMA\b|\bHGMMA\b", txt)),
            "UTMA": len(re.findall(r"\bUTMALDG\b|\bUTMASTG\b", txt)),
            "LDGSTS": len(re.findall(r"\bLDGSTS\b", txt)),
        }
    finally:
        p.unlink(missing_ok=True)


def _inspect_triton_comp(comp) -> dict:
    asm = getattr(comp, "asm", {}) or {}
    ttgir = asm.get("ttgir", "")
    ptx = asm.get("ptx", "")
    info = {
        "n_regs": getattr(comp, "n_regs", None),
        "n_spills": getattr(comp, "n_spills", None),
        "shared_bytes": getattr(comp.metadata, "shared", None) if hasattr(comp, "metadata") else None,
        "has_linear": ("linear" in ttgir.lower()),
        "has_nvmma_shared": ("nvmma_shared" in ttgir),
        "has_swizzled_shared": ("swizzled_shared" in ttgir),
        "ttgir_layout_lines": [ln.strip() for ln in ttgir.splitlines() if ("shared" in ln or "linear" in ln or "swizzl" in ln)][:12],
        "ptx_has_wgmma": ("wgmma" in ptx),
        "ptx_has_cp_async": ("cp.async" in ptx),
        "ptx_has_tma": ("cp.async.bulk.tensor" in ptx),
        "ptx_has_mma_sync": ("mma.sync" in ptx),
    }
    cubin = asm.get("cubin", None)
    if isinstance(cubin, (bytes, bytearray)):
        info["sass"] = _sass_stats_from_cubin(bytes(cubin))
    return info


def _build_tilelang_gemm(N: int, block_N: int):
    import tilelang
    import tilelang.language as T

    @tilelang.jit(out_idx=[-1])
    def matmul(M, N_d, K, block_M=128, block_N=block_N, block_K=64, dtype="float16", accum_dtype="float"):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N_d), dtype),
            C: T.Tensor((M, N_d), dtype),
        ):
            with T.Kernel(T.ceildiv(N_d, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
                A_s = T.alloc_shared((block_M, block_K), dtype)
                B_s = T.alloc_shared((block_K, block_N), dtype)
                C_l = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_l)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                    T.copy(A[by * block_M, k * block_K], A_s)
                    T.copy(B[k * block_K, bx * block_N], B_s)
                    T.gemm(A_s, B_s, C_l)
                T.copy(C_l, C[by * block_M, bx * block_N])
        return main

    return matmul(N, N, N)


def _build_tilelang_fa():
    import tilelang
    import tilelang.language as T

    @tilelang.jit(out_idx=[-1])
    def flashattn(batch, heads, seq_len, dim, block_M=128, block_N=64, num_stages=2, threads=128):
        scale = (1.0 / dim) ** 0.5 * 1.44269504
        @T.prim_func
        def main(
            Q_t: T.Tensor((batch, heads, seq_len, dim), "float16"),
            K_t: T.Tensor((batch, heads, seq_len, dim), "float16"),
            V_t: T.Tensor((batch, heads, seq_len, dim), "float16"),
            Out_t: T.Tensor((batch, heads, seq_len, dim), "float16"),
        ):
            with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=threads) as (bx, by, bz):
                Q_s = T.alloc_shared([block_M, dim], "float16")
                K_s = T.alloc_shared([block_N, dim], "float16")
                V_s = T.alloc_shared([block_N, dim], "float16")
                O_s = T.alloc_shared([block_M, dim], "float16")
                acc_s = T.alloc_fragment([block_M, block_N], "float")
                acc_s_cast = T.alloc_fragment([block_M, block_N], "float16")
                acc_o = T.alloc_fragment([block_M, dim], "float")
                scores_max = T.alloc_fragment([block_M], "float")
                scores_max_prev = T.alloc_fragment([block_M], "float")
                scores_scale = T.alloc_fragment([block_M], "float")
                scores_sum = T.alloc_fragment([block_M], "float")
                logsum = T.alloc_fragment([block_M], "float")

                T.copy(Q_t[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_s)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity("float"))
                for k in T.Pipelined(T.ceildiv(seq_len, block_N), num_stages=num_stages):
                    T.copy(K_t[bz, by, k * block_N : (k + 1) * block_N, :], K_s)
                    T.clear(acc_s)
                    T.gemm(Q_s, K_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity("float"))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_M):
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    for i in T.Parallel(block_M):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    T.copy(acc_s, acc_s_cast)
                    for i, j in T.Parallel(block_M, dim):
                        acc_o[i, j] *= scores_scale[i]
                    T.copy(V_t[bz, by, k * block_N : (k + 1) * block_N, :], V_s)
                    T.gemm(acc_s_cast, V_s, acc_o, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, O_s)
                T.copy(O_s, Out_t[bz, by, bx * block_M : (bx + 1) * block_M, :])
        return main

    return flashattn(1, 64, 4096, 64)


def _inspect_tilelang_kernel(k) -> dict:
    src = ""
    try:
        src = k.get_kernel_source() or ""
    except Exception as exc:
        return {"error": str(exc)}
    swz_lines = [ln.strip() for ln in src.splitlines() if any(t in ln for t in ("Swizzle", "swizzle", "wgmma", "tma", "TMA", "cp_async", "cp.async", "ldmatrix", "mma_sync"))][:16]
    return {
        "src_len": len(src),
        "has_swizzle": ("swizzl" in src.lower()),
        "has_wgmma": ("wgmma" in src.lower()),
        "has_tma": ("tma" in src.lower()),
        "has_cp_async": ("cp_async" in src or "cp.async" in src),
        "has_ldmatrix": ("ldmatrix" in src),
        "sample_lines": swz_lines,
    }


def run_case(case: str, inspect: bool = False):
    torch.manual_seed(0)
    if case == "triton_fp32_128x32":
        A = torch.randn((128, 32), device="cuda", dtype=torch.float32)
        B = torch.randn((32, 128), device="cuda", dtype=torch.float32)
        C = torch.empty((128, 128), device="cuda", dtype=torch.float32)
        comp = _triton_fp32_tile_kernel[(1,)](A, B, C, 32, 128, num_warps=4, num_stages=1)
        torch.cuda.synchronize()
        return _inspect_triton_comp(comp) if inspect else None
    elif case == "triton_gemm_4096":
        N = 4096
        A = torch.randn((N, N), device="cuda", dtype=torch.float16)
        B = torch.randn((N, N), device="cuda", dtype=torch.float16)
        C = torch.empty((N, N), device="cuda", dtype=torch.float32)
        grid = (triton.cdiv(N, 128) * triton.cdiv(N, 256),)
        comp = _triton_gemm_kernel[grid](
            A, B, C, N, N, N,
            A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
            BM=128, BN=256, BK=64, GROUP_M=8, num_stages=3, num_warps=8,
        )
        torch.cuda.synchronize()
        return _inspect_triton_comp(comp) if inspect else None
    elif case == "triton_fa_4096":
        B_fa, H_fa, L_fa, D_fa = 1, 64, 4096, 64
        Q = torch.randn((B_fa, H_fa, L_fa, D_fa), device="cuda", dtype=torch.float16)
        K = torch.randn((B_fa, H_fa, L_fa, D_fa), device="cuda", dtype=torch.float16)
        V = torch.randn((B_fa, H_fa, L_fa, D_fa), device="cuda", dtype=torch.float16)
        O = torch.empty_like(Q)
        comp = _triton_fa_fwd_kernel[(triton.cdiv(L_fa, 128), B_fa * H_fa)](
            Q, K, V, O, *Q.stride(), *K.stride(), *V.stride(), *O.stride(),
            H_fa, L_fa, D_fa ** -0.5,
            BM=128, BN=64, HEAD_DIM=D_fa, num_warps=4, num_stages=2,
        )
        torch.cuda.synchronize()
        return _inspect_triton_comp(comp) if inspect else None
    elif case in ("tilelang_gemm_128", "tilelang_gemm_256"):
        N = 4096
        bn = 128 if case.endswith("128") else 256
        k = _build_tilelang_gemm(N, bn)
        A = torch.randn((N, N), device="cuda", dtype=torch.float16)
        B = torch.randn((N, N), device="cuda", dtype=torch.float16)
        _ = k(A, B)
        torch.cuda.synchronize()
        return _inspect_tilelang_kernel(k) if inspect else None
    elif case == "tilelang_fa_4096":
        k = _build_tilelang_fa()
        Q = torch.randn((1, 64, 4096, 64), device="cuda", dtype=torch.float16)
        K = torch.randn((1, 64, 4096, 64), device="cuda", dtype=torch.float16)
        V = torch.randn((1, 64, 4096, 64), device="cuda", dtype=torch.float16)
        _ = k(Q, K, V)
        torch.cuda.synchronize()
        return _inspect_tilelang_kernel(k) if inspect else None
    else:
        raise ValueError(case)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None)
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()
    if args.inspect_only:
        cases = [
            "triton_fp32_128x32",
            "triton_gemm_4096",
            "triton_fa_4096",
            "tilelang_gemm_128",
            "tilelang_gemm_256",
            "tilelang_fa_4096",
        ]
        out = {}
        for c in cases:
            try:
                out[c] = run_case(c, inspect=True)
            except Exception as exc:
                out[c] = {"error": str(exc)}
        print("INSPECT_JSON:" + json.dumps(out))
    else:
        run_case(args.case, inspect=False)
'''


@app.function(gpu="H100", image=IMAGE, timeout=900)
def run_optiond() -> str:
    import subprocess
    import torch
    import triton

    def sh(cmd: list[str], timeout: int = 180) -> dict:
        try:
            p = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            return {"returncode": p.returncode, "stdout": p.stdout[-12000:], "stderr": p.stderr[-4000:]}
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {"returncode": -1, "timeout": timeout, "stdout": out_s[-6000:], "stderr": err_s[-3000:]}

    tl_ver = "unavailable"
    try:
        import tilelang
        tl_ver = getattr(tilelang, "__version__", "unknown")
    except Exception:
        pass

    driver_path = Path("/tmp/optd_driver.py")
    driver_path.write_text(DRIVER_PY, encoding="utf-8")

    result: dict = {
        "gpu_info": sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], timeout=30),
        "ncu_version": sh(["bash", "-lc", "which ncu && ncu --version"], timeout=30),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "tilelang_version": tl_ver,
    }

    # 1. Warm caches & capture static IR / CUDA / SASS metadata
    insp = sh(["python3", str(driver_path), "--inspect-only"], timeout=300)
    result["static_inspect_raw_rc"] = insp["returncode"]
    if insp["returncode"] == 0:
        for ln in insp["stdout"].splitlines():
            if ln.startswith("INSPECT_JSON:"):
                result["static_inspect"] = json.loads(ln[len("INSPECT_JSON:"):])
                break
    else:
        result["static_inspect_err"] = insp["stderr"]

    # 2. Probe ncu on triton_fp32_128x32 first; stop immediately on sandbox/permission fault
    metrics = ",".join([
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    ])
    case_regex = [
        ("triton_fp32_128x32", "triton"),
        ("triton_gemm_4096", "triton"),
        ("triton_fa_4096", "triton"),
        ("tilelang_gemm_128", "main"),
        ("tilelang_gemm_256", "main"),
        ("tilelang_fa_4096", "main"),
    ]
    ncu_results: dict = {}
    blocked = False
    for case, regex in case_regex:
        cmd = [
            "ncu", "--clock-control", "none", "--csv",
            "--launch-count", "1",
            "--kernel-name", f"regex:{regex}",
            "--metrics", metrics,
            "python3", str(driver_path), "--case", case,
        ]
        r = sh(cmd, timeout=180)
        ncu_results[case] = r
        has_csv = any(ln.startswith('"') for ln in r["stdout"].splitlines())
        blob = (r["stdout"] + "\n" + r["stderr"]).upper()
        if r["returncode"] != 0 or not has_csv:
            if any(tok in blob for tok in ("ERR_NVGPUCTRPERM", "XID 13", "NOT SUPPORTED", "PERMISSION", "PROFILER")):
                blocked = True
                result["ncu_blocked_on"] = case
                break
            if case == "triton_fp32_128x32":
                blocked = True
                result["ncu_blocked_on"] = case
                break
    result["ncu_blocked"] = blocked
    result["ncu"] = ncu_results
    return json.dumps(result, default=str)


def _parse_ncu(data: dict) -> dict:
    parsed: dict = {}
    for case, entry in data.get("ncu", {}).items():
        if entry.get("returncode") != 0:
            continue
        lines = [ln for ln in entry.get("stdout", "").splitlines() if ln.startswith('"')]
        if not lines:
            continue
        row_map: dict = {}
        for row in csv.DictReader(io.StringIO("\n".join(lines))):
            k = row.get("Kernel Name", "")
            m = row.get("Metric Name", "")
            v_s = row.get("Metric Value", "").replace(",", "")
            try:
                val = int(float(v_s))
            except ValueError:
                continue
            d = row_map.setdefault(k, {})
            if "bank_conflicts_pipe_lsu_mem_shared_op_ld" in m:
                d["ld_bc"] = val
            elif "bank_conflicts_pipe_lsu_mem_shared_op_st" in m:
                d["st_bc"] = val
            elif "wavefronts_mem_shared_op_ld" in m:
                d["ld_wf"] = val
            elif "wavefronts_mem_shared_op_st" in m:
                d["st_wf"] = val
        if row_map:
            parsed[case] = row_map
    return parsed


@app.local_entrypoint()
def main() -> None:
    raw = run_optiond.remote()
    data = json.loads(raw)
    data["parsed_ncu"] = _parse_ncu(data)
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("GPU:", data.get("gpu_info", {}).get("stdout", "").strip())
    print("ncu_version:", data.get("ncu_version", {}).get("stdout", "").strip())
    print("versions:", data.get("torch_version"), data.get("triton_version"), data.get("tilelang_version"))
    print("ncu_blocked:", data.get("ncu_blocked"), "on:", data.get("ncu_blocked_on"))
    print("parsed_ncu:", json.dumps(data["parsed_ncu"], indent=2))
    print("static_inspect:", json.dumps(data.get("static_inspect", {}), indent=2)[:3000])
    if data.get("ncu_blocked"):
        c = data.get("ncu_blocked_on")
        print(f"\n=== ncu stderr on {c} ===")
        print(data["ncu"][c].get("stderr", "")[-1500:])
        print(f"=== ncu stdout on {c} ===")
        print(data["ncu"][c].get("stdout", "")[-1500:])
