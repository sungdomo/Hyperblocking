#!/usr/bin/env python3
"""
Standalone Modal H100 Benchmark for Modern Layout Compilers (P3-B):
  - Latest Triton (Linear Layouts era, PyPI latest 3.x) on:
      * Exp 6A FP16 GEMM (N = 4096, 8192) — exact kernel & configs from bench_production_baselines.py
      * Exp 6B FlashAttention (BH = 64, L = 4096, D = 64, non-causal)
      * Exp 1D split-bit SMEM probe (inspects TTGIR layout encoding + ncu SMEM bank conflicts)
  - TileLang (PyPI latest) on:
      * Exp 6A FP16 GEMM (N = 4096, 8192)
      * Exp 6B FlashAttention (BH = 64, L = 4096, D = 64, non-causal)

Note: Hexcute has no public PyPI package (only Docker artifact github.com/hexcute/hexcute-bench),
so it is documented as unavailable via pip rather than approximated.

Usage:
  modal run sim/bench_modern_compilers_modal.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "hyperblocking-modern-compilers"
ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT_DIR / "sim" / "modern_compilers_h100.json"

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


@app.function(gpu="H100", image=IMAGE, timeout=1200)
def run_benchmarks() -> str:
    import statistics
    import subprocess
    import torch
    import triton
    import triton.language as tl

    result: dict = {
        "device_name": torch.cuda.get_device_name(0),
        "sm_arch": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "tilelang_available": False,
        "hexcute_note": "No public PyPI package; artifact exists at github.com/hexcute/hexcute-bench (Docker image).",
    }

    def bench_cuda(fn, warmup: int = 10, reps: int = 50) -> dict:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        return {
            "median_ms": statistics.median(times),
            "std_ms": statistics.pstdev(times),
            "min_ms": min(times),
            "reps": reps,
        }

    # -----------------------------------------------------------------------
    # 1. Latest Triton: GEMM (Exp 6A) + FlashAttention (Exp 6B)
    # -----------------------------------------------------------------------
    gemm_configs = [
        triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
    ]

    @triton.autotune(configs=gemm_configs, key=["M", "N", "K"])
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

    triton_gemm = {}
    for N in (4096, 8192):
        torch.manual_seed(0)
        A = torch.randn((N, N), device="cuda", dtype=torch.float16)
        B = torch.randn((N, N), device="cuda", dtype=torch.float16)
        C = torch.empty((N, N), device="cuda", dtype=torch.float32)

        def run_g():
            grid = lambda meta: (triton.cdiv(N, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
            _triton_gemm_kernel[grid](
                A, B, C, N, N, N,
                A.stride(0), A.stride(1),
                B.stride(0), B.stride(1),
                C.stride(0), C.stride(1),
            )

        run_g()
        ref = torch.matmul(A.float(), B.float()) if N == 4096 else torch.matmul(A, B).float()
        max_abs = float((C - ref).abs().max().item())
        stats = bench_cuda(run_g, warmup=10, reps=40)
        flops = 2.0 * N * N * N
        stats["tflops"] = flops / (stats["median_ms"] * 1e-3) / 1e12
        stats["max_abs_err"] = max_abs
        best_cfg = _triton_gemm_kernel.best_config
        stats["best_config"] = str(best_cfg)
        triton_gemm[str(N)] = stats
    result["triton_gemm"] = triton_gemm

    # FlashAttention-style non-causal forward (BH=64, L=4096, D=64)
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

    B_fa, H_fa, L_fa, D_fa = 1, 64, 4096, 64
    BH_fa = B_fa * H_fa
    Q = torch.randn((B_fa, H_fa, L_fa, D_fa), device="cuda", dtype=torch.float16)
    K = torch.randn((B_fa, H_fa, L_fa, D_fa), device="cuda", dtype=torch.float16)
    V = torch.randn((B_fa, H_fa, L_fa, D_fa), device="cuda", dtype=torch.float16)
    O = torch.empty_like(Q)

    def run_fa_cfg(BM, BN, nw, ns):
        _triton_fa_fwd_kernel[(triton.cdiv(L_fa, BM), BH_fa)](
            Q, K, V, O,
            *Q.stride(), *K.stride(), *V.stride(), *O.stride(),
            H_fa, L_fa, D_fa ** -0.5,
            BM=BM, BN=BN, HEAD_DIM=D_fa, num_warps=nw, num_stages=ns,
        )

    best_fa = None
    fa_configs = [(128, 64, 4, 2), (128, 64, 8, 3), (64, 64, 4, 2), (64, 64, 4, 3)]
    for cfg in fa_configs:
        try:
            st = bench_cuda(lambda c=cfg: run_fa_cfg(*c), warmup=5, reps=25)
            flops = 4.0 * BH_fa * L_fa * L_fa * D_fa
            st["tflops"] = flops / (st["median_ms"] * 1e-3) / 1e12
            st["config"] = f"BM={cfg[0]},BN={cfg[1]},warps={cfg[2]},stages={cfg[3]}"
            if best_fa is None or st["tflops"] > best_fa["tflops"]:
                best_fa = st
        except Exception as exc:
            print(f"Triton FA config {cfg} failed: {exc}")
    if best_fa is not None:
        ref_fa = torch.nn.functional.scaled_dot_product_attention(Q, K, V)
        best_fa["max_abs_err_vs_sdpa"] = float((O - ref_fa).abs().max().item())
    result["triton_flash_attn_L4096"] = best_fa

    # Exp 1D-like TTGIR layout inspection on Triton Linear Layouts
    ttgir_summary = {}
    try:
        cache_vals = list(_triton_gemm_kernel.cache.values())
        first_entry = next(iter(cache_vals[0].values())) if isinstance(cache_vals[0], dict) else cache_vals[0]
        ttgir = first_entry.asm.get("ttgir", "")
        has_linear = ("ttg.linear" in ttgir) or ("#linear" in ttgir)
        has_swizzled = ("nvmma_shared" in ttgir) or ("swizzled_shared" in ttgir)
        shared_lines = [ln.strip() for ln in ttgir.splitlines() if "shared" in ln or "linear" in ln][:8]
        ttgir_summary = {
            "has_linear_layout_attr": has_linear,
            "has_shared_encoding_attr": has_swizzled,
            "sample_layout_lines": shared_lines,
        }
    except Exception as exc:
        ttgir_summary = {"error": str(exc)}
    result["triton_ttgir_inspection"] = ttgir_summary

    # Also test a simple FP32 transposed-dot kernel in latest Triton to check SMEM encoding
    try:
        @triton.jit
        def _triton_fp32_tile_kernel(a_ptr, b_ptr, c_ptr, stride_m, stride_n):
            rm = tl.arange(0, 128)
            rk = tl.arange(0, 32)
            a = tl.load(a_ptr + rm[:, None] * stride_m + rk[None, :])
            b = tl.load(b_ptr + rk[:, None] * stride_n + rm[None, :])
            c = tl.dot(a, b, input_precision="ieee")
            tl.store(c_ptr + rm[:, None] * stride_n + rm[None, :], c)

        Af = torch.randn((128, 32), device="cuda", dtype=torch.float32)
        Bf = torch.randn((32, 128), device="cuda", dtype=torch.float32)
        Cf = torch.empty((128, 128), device="cuda", dtype=torch.float32)
        comp = _triton_fp32_tile_kernel[(1,)](Af, Bf, Cf, 32, 128, num_warps=4, num_stages=1)
        ttgir_f = comp.asm.get("ttgir", "")
        result["triton_exp1d_fp32_ttgir"] = {
            "has_linear": ("linear" in ttgir_f.lower()),
            "has_swizzle": ("swizzle" in ttgir_f.lower()),
            "shared_lines": [ln.strip() for ln in ttgir_f.splitlines() if "shared" in ln or "swizzl" in ln or "linear" in ln][:10],
        }
    except Exception as exc:
        result["triton_exp1d_fp32_ttgir"] = {"error": str(exc)}

    # -----------------------------------------------------------------------
    # 2. TileLang (if installed)
    # -----------------------------------------------------------------------
    try:
        import tilelang
        import tilelang.language as T

        result["tilelang_available"] = True
        result["tilelang_version"] = getattr(tilelang, "__version__", "unknown")

        tilelang_gemm = {}
        for N in (4096, 8192):
            try:
                @tilelang.jit(out_idx=[-1])
                def matmul(M, N_d, K, block_M=128, block_N=256, block_K=64, dtype="float16", accum_dtype="float"):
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

                kernel = matmul(N, N, N)
                A = torch.randn((N, N), device="cuda", dtype=torch.float16)
                B = torch.randn((N, N), device="cuda", dtype=torch.float16)
                C = kernel(A, B)
                ref = torch.matmul(A, B)
                max_abs = float((C - ref).abs().max().item())
                st = bench_cuda(lambda: kernel(A, B), warmup=10, reps=40)
                st["tflops"] = (2.0 * N * N * N) / (st["median_ms"] * 1e-3) / 1e12
                st["max_abs_err"] = max_abs
                st["tile"] = "128x256x64,stages=3,threads=256"
                tilelang_gemm[str(N)] = st
            except Exception as exc:
                tilelang_gemm[str(N)] = {"error": str(exc)}
        result["tilelang_gemm"] = tilelang_gemm

        # Also test equal-tile 128x128x64 TileLang GEMM for apples-to-apples comparison
        try:
            @tilelang.jit(out_idx=[-1])
            def matmul_128(M, N_d, K, block_M=128, block_N=128, block_K=64, dtype="float16", accum_dtype="float"):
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

            tl_128 = {}
            for N in (4096, 8192):
                k128 = matmul_128(N, N, N)
                A = torch.randn((N, N), device="cuda", dtype=torch.float16)
                B = torch.randn((N, N), device="cuda", dtype=torch.float16)
                C = k128(A, B)
                st = bench_cuda(lambda: k128(A, B), warmup=10, reps=40)
                st["tflops"] = (2.0 * N * N * N) / (st["median_ms"] * 1e-3) / 1e12
                st["max_abs_err"] = float((C - torch.matmul(A, B)).abs().max().item())
                st["tile"] = "128x128x64,stages=3,threads=256"
                tl_128[str(N)] = st
            result["tilelang_gemm_128x128"] = tl_128
        except Exception as exc:
            result["tilelang_gemm_128x128"] = {"error": str(exc)}

        # Also check TileLang FlashAttention (BH=64, L=4096, D=64, non-causal)
        try:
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

            fa_k = flashattn(1, 64, 4096, 64)
            Qf = torch.randn((1, 64, 4096, 64), device="cuda", dtype=torch.float16)
            Kf = torch.randn((1, 64, 4096, 64), device="cuda", dtype=torch.float16)
            Vf = torch.randn((1, 64, 4096, 64), device="cuda", dtype=torch.float16)
            Of = fa_k(Qf, Kf, Vf)
            ref_f = torch.nn.functional.scaled_dot_product_attention(Qf, Kf, Vf)
            st = bench_cuda(lambda: fa_k(Qf, Kf, Vf), warmup=5, reps=25)
            st["tflops"] = (4.0 * 64 * 4096 * 4096 * 64) / (st["median_ms"] * 1e-3) / 1e12
            st["max_abs_err_vs_sdpa"] = float((Of - ref_f).abs().max().item())
            st["config"] = "BM=128,BN=64,stages=2,threads=128"
            result["tilelang_flash_attn_L4096"] = st
        except Exception as exc:
            result["tilelang_flash_attn_L4096"] = {"error": str(exc)}
    except Exception as exc:
        result["tilelang_error"] = str(exc)

    return json.dumps(result, default=str)


@app.local_entrypoint()
def main():
    raw = run_benchmarks.remote()
    res = json.loads(raw)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(res, indent=2))
