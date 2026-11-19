#!/usr/bin/env python3
"""
Production-Baseline & End-to-End LLM/MoE Benchmark Suite (Modal GPU Runner).

Measures matched production libraries and real end-to-end workloads on the
exact same NVIDIA GPU instance as sim/cuda_silicon_bench.cu:
  1. FP16 GEMM (N in {1024, 2048, 4096, 8192}):
     - PyTorch cuBLAS (`torch.matmul`)
     - Triton autotuned GEMM (`GROUP_M=8`, FP32 accumulator)
     - CUTLASS TensorOp GEMM (`Sm75`/`Sm80` DefaultGemmConfiguration,
       and `Sm90` CUTLASS 3.x CollectiveBuilder TMA+WGMMA when sm_90a)
  2. FP16 Attention (B=8, H=8 -> BH=64, D=64, L in {1024, 2048, 4096}):
     - Exact FP32 reference check (`max_abs_err`)
     - PyTorch FlashAttention-2 (`SDPBackend.FLASH_ATTENTION`, sm_80+)
     - PyTorch cuDNN Attention (`SDPBackend.CUDNN_ATTENTION`, sm_80+)
     - PyTorch Memory-Efficient Attention (`SDPBackend.EFFICIENT_ATTENTION`)
     - Triton Fused FlashAttention-2 forward kernel
  3. W4A16 Quantized Decode/Microbatch GEMV/GEMM (M in {1, 16}, D in {2048, 4096, 8192}):
     - Official IST-DASLab Marlin (`G=128`, sm_80+)
     - PyTorch native `torch._weight_int4pack_mm` (`G in {32, 128}`, sm_80+)
     - Portable Triton W4A16 dequant+FMA (`G in {32, 128}`, sm_75+)
  4. Exp 8: End-to-End Transformer + Top-2 Skewed Ragged MoE Decoder Layer
     (`B_tok in {64, 128, 256, 512, 1024}`, `K=2048, H=32, D=64, E=8, top_k=2, N=1408`):
     - `pytorch_eager_loop`: SDPA + router + per-expert cuBLAS loop
     - `triton_grouped_moe`: Triton FA + router + single-launch Triton Grouped MoE
     - `hb_guided_hybrid`: Frozen-M_crit hybrid dispatch (unpacked varlen 16x64 below
       M_crit_hat, compacted GF(2)-swizzled 64x64 at/above M_crit_hat) via JIT CUDA.

Reports both warm-L2 and cold-L2 (96 MiB L2 flush) median ms, std ms, and TFLOPS or GB/s.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception as exc:
    HAS_TRITON = False
    TRITON_IMPORT_ERR = str(exc)


# ---------------------------------------------------------------------------
# Timing & Verification Helpers
# ---------------------------------------------------------------------------

def _stats(times_ms: list[float]) -> dict[str, object]:
    st = sorted(times_ms)
    med = float(statistics.median(st))
    sd = float(statistics.stdev(st)) if len(st) > 1 else 0.0
    mean = float(statistics.fmean(st))
    q1 = st[len(st) // 4]
    q3 = st[(3 * len(st)) // 4]
    return {
        "median_ms": med,
        "mean_ms": mean,
        "std_ms": sd,
        "iqr_ms": float(q3 - q1),
        "samples_ms": [round(float(x), 6) for x in times_ms],
    }


def _bootstrap_geomean_ci(
    num_samples_list: list[list[float]],
    den_samples_list: list[list[float]],
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point-estimate geomean speedup (num/den) and stratified bootstrap 95% CI."""
    import random

    rng = random.Random(seed)
    k = len(num_samples_list)
    if k == 0:
        return {"geomean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_points": 0}
    point_ratios = [
        statistics.median(ns) / max(1e-9, statistics.median(ds))
        for ns, ds in zip(num_samples_list, den_samples_list)
    ]
    geomean = math.exp(sum(math.log(r) for r in point_ratios) / k)
    boots = []
    for _ in range(n_boot):
        s_log = 0.0
        for j in range(k):
            ns = num_samples_list[j]
            ds = den_samples_list[j]
            nb = statistics.median(rng.choices(ns, k=len(ns)))
            db = statistics.median(rng.choices(ds, k=len(ds)))
            s_log += math.log(nb / max(1e-9, db))
        boots.append(math.exp(s_log / k))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "geomean": round(geomean, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "min_ratio": round(min(point_ratios), 4),
        "max_ratio": round(max(point_ratios), 4),
        "n_points": k,
    }


def _bench_warm(fn, warmup: int = 5, rep: int = 20) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    ms = [float(ev_s[i].elapsed_time(ev_e[i])) for i in range(rep)]
    return _stats(ms)


def _bench_cold(fn, l2_flush_buf: torch.Tensor, warmup: int = 3, rep: int = 15) -> dict[str, float]:
    sink = 0.0
    for _ in range(warmup):
        _ = torch.sum(l2_flush_buf)
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ms = []
    for i in range(rep):
        s_t = torch.sum(l2_flush_buf)
        sink += float(s_t.item()) if i == -1 else 0.0
        torch.cuda.synchronize()
        ev_s[i].record()
        fn()
        ev_e[i].record()
        torch.cuda.synchronize()
        ms.append(float(ev_s[i].elapsed_time(ev_e[i])))
    _ = sink
    return _stats(ms)


# ---------------------------------------------------------------------------
# 1. Triton Kernels (GEMM, Fused Attention, W4A16, Grouped MoE)
# ---------------------------------------------------------------------------

if HAS_TRITON:
    def _gemm_configs(sm_major: int) -> list[triton.Config]:
        if sm_major >= 8:
            return [
                triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
                triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
                triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
                triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
                triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
            ]
        return [
            triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=8),
            triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
            triton.Config({"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
            triton.Config({"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
        ]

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

    @triton.jit
    def _triton_w4a16_kernel(
        A_ptr, Qw_ptr, Scales_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_qk, stride_qn,
        stride_sk, stride_sn,
        stride_cm, stride_cn,
        G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            offs_pack = offs_k >> 3
            shifts = ((offs_k & 7) * 4).to(tl.uint32)
            a = tl.load(A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                        mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0).to(tl.float16)
            qw = tl.load(Qw_ptr + offs_pack[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                         mask=(offs_pack[:, None] < (K // 8)) & (offs_n[None, :] < N), other=0)
            nibs = ((qw.to(tl.uint32) >> shifts[:, None]) & 0xF).to(tl.float16) - 8.0
            sc = tl.load(Scales_ptr + (offs_k // G)[:, None] * stride_sk + offs_n[None, :] * stride_sn,
                         mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0).to(tl.float16)
            w = (nibs * sc).to(tl.float16)
            acc = tl.dot(a, w, acc)

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    @triton.jit
    def _triton_grouped_moe_gemm_kernel(
        X_ptr, W_ptr, Offsets_ptr, Out_ptr,
        E, K, N,
        stride_xm, stride_xk,
        stride_we, stride_wk, stride_wn,
        stride_om, stride_on,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        e = tl.program_id(0)
        tile_m = tl.program_id(1)
        tile_n = tl.program_id(2)
        m_start = tl.load(Offsets_ptr + e)
        m_end = tl.load(Offsets_ptr + e + 1)
        m_len = m_end - m_start
        row0 = tile_m * BM
        if row0 >= m_len:
            return
        col0 = tile_n * BN
        offs_m = row0 + tl.arange(0, BM)
        offs_n = col0 + tl.arange(0, BN)
        m_mask = offs_m < m_len
        n_mask = offs_n < N

        w_base = W_ptr + e * stride_we
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            x = tl.load(X_ptr + (m_start + offs_m)[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=m_mask[:, None], other=0.0)
            w = tl.load(w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                        mask=n_mask[None, :], other=0.0)
            acc = tl.dot(x, w, acc)
        tl.store(Out_ptr + (m_start + offs_m)[:, None] * stride_om + offs_n[None, :] * stride_on,
                 acc.to(tl.float16), mask=m_mask[:, None] & n_mask[None, :])


# ---------------------------------------------------------------------------
# 2. CUTLASS 2.x (Sm75/Sm80) & 3.x (Sm90) Standalone Runner
# ---------------------------------------------------------------------------

def _run_cutlass_gemm(sm_arch: str, sizes: list[int], l2_flush_mb: int = 96) -> dict:
    cutlass_dir = Path("/opt/cutlass")
    if not cutlass_dir.exists():
        return {"available": False, "reason": "/opt/cutlass not found"}

    is_sm90 = sm_arch.startswith("sm_90")
    is_sm80 = sm_arch.startswith("sm_80") or sm_arch.startswith("sm_86") or sm_arch.startswith("sm_89")
    if is_sm90:
        cu_code = r"""
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <vector>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

__global__ void l2_read_flush_k(const float4* p, size_t n, float* sink);

template <int TILE_M, int TILE_N, int TILE_K>
struct CutlassHopperRunner {
  using ElementA = cutlass::half_t;
  using LayoutA = cutlass::layout::RowMajor;
  using ElementB = cutlass::half_t;
  using LayoutB = cutlass::layout::ColumnMajor;
  using ElementC = float;
  using LayoutC = cutlass::layout::RowMajor;
  using ElementAccumulator = float;
  using ArchTag = cutlass::arch::Sm90;
  using OperatorClass = cutlass::arch::OpClassTensorOp;
  using TileShape = cute::Shape<cute::Int<TILE_M>, cute::Int<TILE_N>, cute::Int<TILE_K>>;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass,
      TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementAccumulator,
      ElementC, LayoutC, 4,
      ElementC, LayoutC, 4,
      cutlass::epilogue::collective::EpilogueScheduleAuto
  >::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OperatorClass,
      ElementA, LayoutA, 8,
      ElementB, LayoutB, 8,
      ElementAccumulator,
      TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto
  >::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static bool run_bench(int N, cutlass::half_t* dA, cutlass::half_t* dB, float* dC,
                        int sm_count, cudaEvent_t es, cudaEvent_t ee, float* d_flush, size_t fbytes,
                        double& warm_ms, double& warm_std_ms, double& cold_ms, double& cold_std_ms, double& rel_err,
                        const std::vector<float>& href, double ref_norm) {
    auto vec_std = [](const std::vector<double>& v) {
      if (v.size() < 2) return 0.0;
      double m = 0.0; for (double x : v) m += x; m /= v.size();
      double s = 0.0; for (double x : v) s += (x - m) * (x - m);
      return std::sqrt(s / (v.size() - 1));
    };
    Gemm gemm_op;
    typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {N, N, N},
      {dA, {int64_t(N), cute::Int<1>{}, int64_t(0)},
       dB, {int64_t(N), cute::Int<1>{}, int64_t(0)}},
      {{1.0f, 0.0f}, dC, {int64_t(N), cute::Int<1>{}, int64_t(0)},
       dC, {int64_t(N), cute::Int<1>{}, int64_t(0)}},
      cutlass::KernelHardwareInfo{0, sm_count}
    };
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) return false;
    size_t ws_bytes = Gemm::get_workspace_size(args);
    void* ws = nullptr;
    if (ws_bytes > 0) cudaMalloc(&ws, ws_bytes);
    if (gemm_op.initialize(args, ws) != cutlass::Status::kSuccess) {
      if (ws) cudaFree(ws);
      return false;
    }
    gemm_op.run();
    cudaDeviceSynchronize();
    if (!href.empty()) {
      std::vector<float> hg(N * N);
      cudaMemcpy(hg.data(), dC, N * N * sizeof(float), cudaMemcpyDeviceToHost);
      double md = 0.0;
      for (int i = 0; i < N * N; ++i) md = std::max(md, std::abs(double(hg[i] - href[i])));
      rel_err = md / std::max(1e-6, ref_norm);
    }
    for (int w = 0; w < 5; ++w) gemm_op.run();
    cudaDeviceSynchronize();
    std::vector<double> wts, cts;
    for (int r = 0; r < 15; ++r) {
      cudaEventRecord(es);
      gemm_op.run();
      cudaEventRecord(ee);
      cudaEventSynchronize(ee);
      float ms = 0.f; cudaEventElapsedTime(&ms, es, ee); wts.push_back(ms);
    }
    for (int r = 0; r < 12; ++r) {
      l2_read_flush_k<<<256, 256>>>(reinterpret_cast<const float4*>(d_flush), fbytes / sizeof(float4), dC);
      cudaDeviceSynchronize();
      cudaEventRecord(es);
      gemm_op.run();
      cudaEventRecord(ee);
      cudaEventSynchronize(ee);
      float ms = 0.f; cudaEventElapsedTime(&ms, es, ee); cts.push_back(ms);
    }
    warm_std_ms = vec_std(wts);
    cold_std_ms = vec_std(cts);
    std::sort(wts.begin(), wts.end());
    std::sort(cts.begin(), cts.end());
    warm_ms = wts[wts.size() / 2];
    cold_ms = cts[cts.size() / 2];
    if (ws) cudaFree(ws);
    return true;
  }
};

__global__ void l2_read_flush_k(const float4* p, size_t n, float* sink) {
  float s = 0.f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float4 v = __ldg(&p[i]);
    s += v.x;
  }
  if ((threadIdx.x & 31) == 0 && blockIdx.x == 0) *sink = s;
}

__global__ void init_f16(cutlass::half_t* p, size_t n, float s, int m) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = float(int(i % m) - (m / 2)) * s;
    p[i] = cutlass::half_t(v);
  }
}

int main() {
  int sm_count = 0;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
  int Ns[] = {1024, 2048, 4096, 8192};
  const int maxN = 8192;
  cutlass::half_t *dA = nullptr, *dB = nullptr;
  float *dC = nullptr, *d_flush = nullptr;
  size_t fbytes = size_t(""" + str(l2_flush_mb) + r""") * 1024ULL * 1024ULL;
  cudaMalloc(&dA, size_t(maxN) * maxN * sizeof(cutlass::half_t));
  cudaMalloc(&dB, size_t(maxN) * maxN * sizeof(cutlass::half_t));
  cudaMalloc(&dC, size_t(maxN) * maxN * sizeof(float));
  cudaMalloc(&d_flush, fbytes);
  init_f16<<<256, 256>>>(dA, size_t(maxN) * maxN, 0.02f, 13);
  init_f16<<<256, 256>>>(dB, size_t(maxN) * maxN, 0.02f, 17);
  cublasHandle_t cbh; cublasCreate(&cbh);
  cudaEvent_t es, ee; cudaEventCreate(&es); cudaEventCreate(&ee);

  std::printf("[");
  bool first = true;
  for (int idx = 0; idx < 4; ++idx) {
    int N = Ns[idx];
    std::vector<float> href;
    double ref_norm = 1.0;
    if (N == 1024) {
      float al = 1.f, be = 0.f;
      cublasGemmEx(cbh, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &al,
                   dB, CUDA_R_16F, N, dA, CUDA_R_16F, N, &be,
                   dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaDeviceSynchronize();
      href.resize(N * N);
      cudaMemcpy(href.data(), dC, N * N * sizeof(float), cudaMemcpyDeviceToHost);
      for (float v : href) ref_norm = std::max(ref_norm, std::abs(double(v)));
    }
    double w128=0, ws128=0, c128=0, cs128=0, r128=0, w256=0, ws256=0, c256=0, cs256=0, r256=0;
    bool ok128 = CutlassHopperRunner<128, 128, 64>::run_bench(N, dA, dB, dC, sm_count, es, ee, d_flush, fbytes, w128, ws128, c128, cs128, r128, href, ref_norm);
    bool ok256 = CutlassHopperRunner<128, 256, 64>::run_bench(N, dA, dB, dC, sm_count, es, ee, d_flush, fbytes, w256, ws256, c256, cs256, r256, href, ref_norm);
    double fl = 2.0 * N * N * N;
    if (!first) std::printf(",");
    first = false;
    std::printf("{\"N\":%d,\"cutlass_128x128_warm_tflops\":%.4f,\"cutlass_128x128_warm_ms\":%.5f,\"cutlass_128x128_warm_std_ms\":%.5f,"
                "\"cutlass_128x128_cold_tflops\":%.4f,\"cutlass_128x128_cold_ms\":%.5f,\"cutlass_128x128_cold_std_ms\":%.5f,"
                "\"cutlass_128x256_warm_tflops\":%.4f,\"cutlass_128x256_warm_ms\":%.5f,\"cutlass_128x256_warm_std_ms\":%.5f,"
                "\"cutlass_128x256_cold_tflops\":%.4f,\"cutlass_128x256_cold_ms\":%.5f,\"cutlass_128x256_cold_std_ms\":%.5f,"
                "\"ok_128\":%s,\"ok_256\":%s,\"max_rel_err\":%.6e}",
                N, ok128 ? (fl / (w128 * 1e-3) / 1e12) : 0.0, w128, ws128,
                ok128 ? (fl / (c128 * 1e-3) / 1e12) : 0.0, c128, cs128,
                ok256 ? (fl / (w256 * 1e-3) / 1e12) : 0.0, w256, ws256,
                ok256 ? (fl / (c256 * 1e-3) / 1e12) : 0.0, c256, cs256,
                ok128 ? "true" : "false", ok256 ? "true" : "false", std::max(r128, r256));
  }
  std::printf("]\n");
  cublasDestroy(cbh); cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(d_flush);
  return 0;
}
"""
    else:
        arch_tag = "cutlass::arch::Sm80" if is_sm80 else "cutlass::arch::Sm75"
        tb_m, tb_n, tb_k = (128, 128, 32) if is_sm80 else (128, 128, 32)
        wp_k, st_n = (32, 3) if is_sm80 else (32, 2)
        ins_k = 16 if is_sm80 else 8
        cu_code = r"""
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

__global__ void l2_read_flush_k(const float4* p, size_t n, float* sink) {
  float s = 0.f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float4 v = __ldg(&p[i]);
    s += v.x;
  }
  if ((threadIdx.x & 31) == 0 && blockIdx.x == 0) *sink = s;
}

__global__ void init_f16(cutlass::half_t* p, size_t n, float s, int m) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = float(int(i % m) - (m / 2)) * s;
    p[i] = cutlass::half_t(v);
  }
}

template <int BN, int BK, int STAGES>
bool bench_cfg(int N, cutlass::half_t* dA, cutlass::half_t* dB, float* dC,
               cudaEvent_t es, cudaEvent_t ee, float* d_flush, size_t fbytes,
               double& warm_ms, double& warm_std_ms, double& cold_ms, double& cold_std_ms, double& rel_err,
               const std::vector<float>& href, double ref_norm) {
  auto vec_std = [](const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double m = 0.0; for (double x : v) m += x; m /= v.size();
    double s = 0.0; for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
  };
  using Gemm = cutlass::gemm::device::Gemm<
      cutlass::half_t, cutlass::layout::RowMajor,
      cutlass::half_t, cutlass::layout::ColumnMajor,
      float, cutlass::layout::RowMajor,
      float,
      cutlass::arch::OpClassTensorOp,
      """ + arch_tag + r""",
      cutlass::gemm::GemmShape<128, BN, BK>,
      cutlass::gemm::GemmShape<64, 64, BK>,
      cutlass::gemm::GemmShape<16, 8, """ + str(ins_k) + r""">,
      cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
      STAGES>;
  Gemm op;
  typename Gemm::Arguments args({N, N, N}, {dA, N}, {dB, N}, {dC, N}, {dC, N}, {1.0f, 0.0f});
  if (op.can_implement(args) != cutlass::Status::kSuccess) return false;
  size_t ws_bytes = Gemm::get_workspace_size(args);
  void* ws = nullptr;
  if (ws_bytes > 0) cudaMalloc(&ws, ws_bytes);
  if (op.initialize(args, ws) != cutlass::Status::kSuccess) {
    if (ws) cudaFree(ws);
    return false;
  }
  op(); cudaDeviceSynchronize();
  if (!href.empty()) {
    std::vector<float> hg(N * N);
    cudaMemcpy(hg.data(), dC, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    double md = 0.0;
    for (int i = 0; i < N * N; ++i) md = std::max(md, std::abs(double(hg[i] - href[i])));
    rel_err = md / std::max(1e-6, ref_norm);
  }
  for (int w = 0; w < 5; ++w) op();
  cudaDeviceSynchronize();
  std::vector<double> wts, cts;
  for (int r = 0; r < 15; ++r) {
    cudaEventRecord(es); op(); cudaEventRecord(ee); cudaEventSynchronize(ee);
    float ms = 0.f; cudaEventElapsedTime(&ms, es, ee); wts.push_back(ms);
  }
  for (int r = 0; r < 12; ++r) {
    l2_read_flush_k<<<256, 256>>>(reinterpret_cast<const float4*>(d_flush), fbytes / sizeof(float4), dC);
    cudaDeviceSynchronize();
    cudaEventRecord(es); op(); cudaEventRecord(ee); cudaEventSynchronize(ee);
    float ms = 0.f; cudaEventElapsedTime(&ms, es, ee); cts.push_back(ms);
  }
  warm_std_ms = vec_std(wts); cold_std_ms = vec_std(cts);
  std::sort(wts.begin(), wts.end()); std::sort(cts.begin(), cts.end());
  warm_ms = wts[wts.size() / 2]; cold_ms = cts[cts.size() / 2];
  if (ws) cudaFree(ws);
  return true;
}

int main() {
  int Ns[] = {1024, 2048, 4096, 8192};
  const int maxN = 8192;
  cutlass::half_t *dA = nullptr, *dB = nullptr;
  float *dC = nullptr, *d_flush = nullptr;
  size_t fbytes = size_t(""" + str(l2_flush_mb) + r""") * 1024ULL * 1024ULL;
  cudaMalloc(&dA, size_t(maxN) * maxN * sizeof(cutlass::half_t));
  cudaMalloc(&dB, size_t(maxN) * maxN * sizeof(cutlass::half_t));
  cudaMalloc(&dC, size_t(maxN) * maxN * sizeof(float));
  cudaMalloc(&d_flush, fbytes);
  init_f16<<<256, 256>>>(dA, size_t(maxN) * maxN, 0.02f, 13);
  init_f16<<<256, 256>>>(dB, size_t(maxN) * maxN, 0.02f, 17);
  cublasHandle_t cbh; cublasCreate(&cbh);
  cudaEvent_t es, ee; cudaEventCreate(&es); cudaEventCreate(&ee);
  std::printf("[");
  for (int i = 0; i < 4; ++i) {
    int N = Ns[i];
    std::vector<float> href;
    double ref_norm = 1.0;
    if (N == 1024) {
      float al = 1.f, be = 0.f;
      cublasGemmEx(cbh, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &al,
                   dB, CUDA_R_16F, N, dA, CUDA_R_16F, N, &be,
                   dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaDeviceSynchronize();
      href.resize(N * N);
      cudaMemcpy(href.data(), dC, N * N * sizeof(float), cudaMemcpyDeviceToHost);
      for (float v : href) ref_norm = std::max(ref_norm, std::abs(double(v)));
    }
    double w128=0, ws128=0, c128=0, cs128=0, r128=0, w256=0, ws256=0, c256=0, cs256=0, r256=0;
    bool ok128 = bench_cfg<128, 32, """ + str(st_n) + r""">(N, dA, dB, dC, es, ee, d_flush, fbytes, w128, ws128, c128, cs128, r128, href, ref_norm);
    bool ok256 = bench_cfg<""" + ("256, 64, 3" if is_sm80 else "256, 32, 2") + r""">(N, dA, dB, dC, es, ee, d_flush, fbytes, w256, ws256, c256, cs256, r256, href, ref_norm);
    double fl = 2.0 * N * N * N;
    if (i > 0) std::printf(",");
    std::printf("{\"N\":%d,\"cutlass_128x128_warm_tflops\":%.4f,\"cutlass_128x128_warm_ms\":%.5f,\"cutlass_128x128_warm_std_ms\":%.5f,"
                "\"cutlass_128x128_cold_tflops\":%.4f,\"cutlass_128x128_cold_ms\":%.5f,\"cutlass_128x128_cold_std_ms\":%.5f,"
                "\"cutlass_128x256_warm_tflops\":%.4f,\"cutlass_128x256_warm_ms\":%.5f,\"cutlass_128x256_warm_std_ms\":%.5f,"
                "\"cutlass_128x256_cold_tflops\":%.4f,\"cutlass_128x256_cold_ms\":%.5f,\"cutlass_128x256_cold_std_ms\":%.5f,"
                "\"ok_128\":%s,\"ok_256\":%s,\"max_rel_err\":%.6e}",
                N, ok128 ? (fl / (w128 * 1e-3) / 1e12) : 0.0, w128, ws128,
                ok128 ? (fl / (c128 * 1e-3) / 1e12) : 0.0, c128, cs128,
                ok256 ? (fl / (w256 * 1e-3) / 1e12) : 0.0, w256, ws256,
                ok256 ? (fl / (c256 * 1e-3) / 1e12) : 0.0, c256, cs256,
                ok128 ? "true" : "false", ok256 ? "true" : "false", std::max(r128, r256));
  }
  std::printf("]\n");
  cublasDestroy(cbh); cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(d_flush);
  return 0;
}
"""
    cu_path = Path("/tmp/bench_cutlass_gemm.cu")
    bin_path = Path("/tmp/bench_cutlass_gemm")
    cu_path.write_text(cu_code, encoding="utf-8")
    nvcc_cmd = [
        "nvcc", "-O3", "-std=c++17", f"-arch={sm_arch}", "--expt-relaxed-constexpr",
        f"-I{cutlass_dir / 'include'}", f"-I{cutlass_dir / 'tools' / 'util' / 'include'}",
        str(cu_path), "-lcublas", "-lcuda", "-o", str(bin_path),
    ]
    comp = subprocess.run(nvcc_cmd, check=False, capture_output=True, text=True, timeout=300)
    if comp.returncode != 0:
        return {
            "available": False,
            "stage": "compile",
            "returncode": comp.returncode,
            "stderr": comp.stderr[-2000:],
        }
    run_p = subprocess.run([str(bin_path)], check=False, capture_output=True, text=True, timeout=300)
    if run_p.returncode != 0:
        return {
            "available": False,
            "stage": "run",
            "returncode": run_p.returncode,
            "stderr": run_p.stderr[-1500:],
            "stdout": run_p.stdout[-1000:],
        }
    return {"available": True, "rows": json.loads(run_p.stdout.strip())}


# ---------------------------------------------------------------------------
# 3. Exp 8 JIT Hyperblocking Hybrid Extension (Varlen Unpacked 16x64 + Packed Swz 64x64 + FA)
# ---------------------------------------------------------------------------

def _load_hb_exp8_ext(sm_major: int):
    from torch.utils.cpp_extension import load_inline

    cpp_src = r"""
#include <torch/extension.h>
torch::Tensor hb_moe_hybrid_forward_fp16(
    torch::Tensor X_flat,
    torch::Tensor W_nk,
    torch::Tensor offsets,
    torch::Tensor sorted_tok_ids,
    torch::Tensor sorted_weights,
    int64_t num_out_rows,
    int64_t m_crit_hat,
    bool is_up,
    torch::Tensor pack_buf,
    torch::Tensor small_exp,
    torch::Tensor large_exp);
torch::Tensor hb_moe_hybrid_forward_fp32(
    torch::Tensor X_flat,
    torch::Tensor W_kn,
    torch::Tensor offsets,
    torch::Tensor sorted_tok_ids,
    torch::Tensor sorted_weights,
    int64_t num_out_rows,
    int64_t m_crit_hat,
    bool is_up,
    torch::Tensor pack_buf,
    torch::Tensor small_exp,
    torch::Tensor large_exp);
torch::Tensor hb_moe_guarded_band_forward_fp32(
    torch::Tensor X_flat,
    torch::Tensor W_kn,
    torch::Tensor offsets,
    torch::Tensor sorted_tok_ids,
    torch::Tensor sorted_weights,
    int64_t num_out_rows,
    int64_t m_crit_hat,
    bool is_up,
    torch::Tensor pack_buf,
    torch::Tensor small_exp,
    torch::Tensor band_exp,
    torch::Tensor large_exp);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hb_moe_hybrid_forward_fp16", &hb_moe_hybrid_forward_fp16, "HB MoE Hybrid FP16");
  m.def("hb_moe_hybrid_forward_fp32", &hb_moe_hybrid_forward_fp32, "HB MoE Hybrid FP32");
  m.def("hb_moe_guarded_band_forward_fp32", &hb_moe_guarded_band_forward_fp32, "HB MoE Guarded-Band FP32 (Emitted)");
}
"""

    cuda_src = r"""
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "generated_hb_kernels.cuh"

namespace {
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  uint32_t r;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\n" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ int gf2_fp16_swz(int r, int c) {
  int b = ((c >> 3) ^ (r & 7)) << 3;
  return r * 64 + b;
}

__device__ __forceinline__ int pre_swz_m(int m) {
  return m ^ (((m >> 5) & 1) << 2);
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = smem_u32(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
  uint32_t a = smem_u32(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
}
#endif
}  // namespace

// Varlen Unpacked Gather-in-Tile 16x64 FP16 TC MoE GEMM + Weighted Scatter-Add
template <bool IS_UP>
__global__ void hb_varlen_moe_tc_16x64_kernel(
    const __half* __restrict__ X_flat,
    const __half* __restrict__ W,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok_ids,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ small_experts,
    int num_small,
    float* __restrict__ Y_acc,
    int K,
    int N) {
#if __CUDA_ARCH__ >= 800
  int se = blockIdx.z;
  if (se >= num_small) return;
  int e = small_experts[se];
  int m0 = static_cast<int>(offsets[e]);
  int m1 = static_cast<int>(offsets[e + 1]);
  int M_e = m1 - m0;
  int tile_m = blockIdx.y * 16;
  int n0 = blockIdx.x * 64;
  if (tile_m >= M_e || n0 >= N) return;

  __shared__ alignas(128) __half As[16 * 64];
  __shared__ alignas(128) __half Bs[64 * 64];

  int tid = threadIdx.x;  // 64 threads
  int warp = tid >> 5;
  int lane = tid & 31;
  const __half* We = W + static_cast<size_t>(e) * N * K;

  float acc[4][4] = {{0.f}};
  int mat = lane >> 3, r_in = lane & 7;
  int m_in = (mat & 1) * 8 + r_in, k_in_a = (mat >> 1) * 8;
  int n_in = (mat >> 1) * 8 + r_in, k_in_b = (mat & 1) * 8;

  for (int kt = 0; kt < K; kt += 64) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      int ch = p * 64 + tid;
      int r = ch >> 3;
      int c = (ch & 7) << 3;
      int sa = r * 64 + (c ^ ((r & 7) << 3));
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tile_m + r < M_e) {
        int src_row = IS_UP ? sorted_tok_ids[m0 + tile_m + r] : (m0 + tile_m + r);
        v = *reinterpret_cast<const uint4*>(&X_flat[static_cast<size_t>(src_row) * K + kt + c]);
      }
      *reinterpret_cast<uint4*>(&As[sa]) = v;
    }
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      int ch = p * 64 + tid;
      int r = ch >> 3;
      int c = (ch & 7) << 3;
      int sb = r * 64 + (c ^ ((r & 7) << 3));
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (n0 + r < N) {
        v = *reinterpret_cast<const uint4*>(&We[static_cast<size_t>(n0 + r) * K + kt + c]);
      }
      *reinterpret_cast<uint4*>(&Bs[sb]) = v;
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int kb = ks * 16;
      uint32_t af[4];
      ldmatrix_x4_u32(af[0], af[1], af[2], af[3],
                      &As[m_in * 64 + ((kb + k_in_a) ^ ((m_in & 7) << 3))]);
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        int nr = warp * 32 + np * 16 + n_in;
        uint32_t bf[4];
        ldmatrix_x4_u32(bf[0], bf[1], bf[2], bf[3],
                        &Bs[nr * 64 + ((kb + k_in_b) ^ ((nr & 7) << 3))]);
        mma_m16n8k16(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                     af[0], af[1], af[2], af[3], bf[0], bf[1]);
        mma_m16n8k16(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                     af[0], af[1], af[2], af[3], bf[2], bf[3]);
      }
    }
    __syncthreads();
  }

  int gid = lane >> 2, tid4 = lane & 3;
  int mr0 = tile_m + gid, mr1 = mr0 + 8;
  float w0 = (IS_UP || mr0 >= M_e) ? 1.f : sorted_weights[m0 + mr0];
  float w1 = (IS_UP || mr1 >= M_e) ? 1.f : sorted_weights[m0 + mr1];
  int dst0 = (mr0 < M_e) ? (IS_UP ? (m0 + mr0) : sorted_tok_ids[m0 + mr0]) : 0;
  int dst1 = (mr1 < M_e) ? (IS_UP ? (m0 + mr1) : sorted_tok_ids[m0 + mr1]) : 0;
  #pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    int gc = n0 + warp * 32 + nb * 8 + tid4 * 2;
    if (mr0 < M_e && gc + 1 < N) {
      if constexpr (IS_UP) {
        Y_acc[static_cast<size_t>(dst0) * N + gc + 0] = acc[nb][0];
        Y_acc[static_cast<size_t>(dst0) * N + gc + 1] = acc[nb][1];
      } else {
        atomicAdd(&Y_acc[static_cast<size_t>(dst0) * N + gc + 0], acc[nb][0] * w0);
        atomicAdd(&Y_acc[static_cast<size_t>(dst0) * N + gc + 1], acc[nb][1] * w0);
      }
    }
    if (mr1 < M_e && gc + 1 < N) {
      if constexpr (IS_UP) {
        Y_acc[static_cast<size_t>(dst1) * N + gc + 0] = acc[nb][2];
        Y_acc[static_cast<size_t>(dst1) * N + gc + 1] = acc[nb][3];
      } else {
        atomicAdd(&Y_acc[static_cast<size_t>(dst1) * N + gc + 0], acc[nb][2] * w1);
        atomicAdd(&Y_acc[static_cast<size_t>(dst1) * N + gc + 1], acc[nb][3] * w1);
      }
    }
  }
#else
  (void)X_flat; (void)W; (void)offsets; (void)sorted_tok_ids; (void)sorted_weights;
  (void)small_experts; (void)num_small; (void)Y_acc; (void)K; (void)N;
#endif
}

// Varlen Packed Gather Prologue (only for large experts M_e >= M_crit_hat)
__global__ void hb_varlen_pack_large_fp16_kernel(
    const __half* __restrict__ X_flat,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ large_experts,
    int num_large,
    __half* __restrict__ X_packed,
    int max_Me,
    int K) {
  int le = blockIdx.z;
  if (le >= num_large) return;
  int e = large_experts[le];
  int m0 = static_cast<int>(offsets[e]);
  int M_e = static_cast<int>(offsets[e + 1]) - m0;
  int k_vec = K / 8;
  size_t total = static_cast<size_t>(M_e) * k_vec;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int m = static_cast<int>(idx / k_vec);
    int k8 = static_cast<int>(idx % k_vec) * 8;
    int tok = sorted_tok_ids[m0 + m];
    *reinterpret_cast<uint4*>(&X_packed[(static_cast<size_t>(le) * max_Me + m) * K + k8]) =
        *reinterpret_cast<const uint4*>(&X_flat[static_cast<size_t>(tok) * K + k8]);
  }
}

// Varlen Packed 3-Stage SWIZZLE_128B 64x64x64 FP16 TC MoE GEMM (with optional gather-in-tile)
template <bool IS_UP, bool GATHER_IN_TILE>
__global__ void hb_varlen_moe_tc_64x64_kernel(
    const __half* __restrict__ X_in,
    const __half* __restrict__ W,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok_ids,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ large_experts,
    int num_large,
    int max_Me,
    float* __restrict__ Y_acc,
    int K,
    int N) {
#if __CUDA_ARCH__ >= 800
  constexpr int BM = 64, BN = 64, BK = 64, STAGES = 3;
  extern __shared__ __half smem_vl[];
  __half* As = smem_vl;
  __half* Bs = As + STAGES * BM * BK;

  int le = blockIdx.z;
  if (le >= num_large) return;
  int e = large_experts[le];
  int m_off = static_cast<int>(offsets[e]);
  int M_e = static_cast<int>(offsets[e + 1]) - m_off;
  int m0 = blockIdx.y * BM;
  int n0 = blockIdx.x * BN;
  if (m0 >= M_e || n0 >= N) return;

  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int warp_m = warp >> 1, warp_n = warp & 1;
  // When GATHER_IN_TILE is true during Up, X_in is X_flat indexed by sorted_tok_ids
  const __half* Xe = (IS_UP && !GATHER_IN_TILE) ? (X_in + static_cast<size_t>(le) * max_Me * K)
                                                : (GATHER_IN_TILE ? X_in : (X_in + static_cast<size_t>(m_off) * K));
  const __half* We = W + static_cast<size_t>(e) * N * K;

  float acc[2][4][4] = {{{0.f}}};
  int num_k_tiles = K / BK;
  auto issue_stage = [&](int kt, int s) {
    int k0 = kt * BK;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int ch = p * 128 + tid;
      int r = ch >> 3;
      int c = (ch & 7) << 3;
      int sa = s * BM * BK + r * 64 + (c ^ ((r & 7) << 3));
      if (m0 + r < M_e) {
        int src_row = (IS_UP && GATHER_IN_TILE) ? sorted_tok_ids[m_off + m0 + r] : (m0 + r);
        cp_async_16(&As[sa], &Xe[static_cast<size_t>(src_row) * K + k0 + c]);
      }
      if (n0 + r < N) {
        cp_async_16(&Bs[sa], &We[static_cast<size_t>(n0 + r) * K + k0 + c]);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (num_k_tiles > 0) issue_stage(0, 0);
  if (num_k_tiles > 1) issue_stage(1, 1);

  int mat = lane >> 3, r_in = lane & 7;
  int m_off_in = (mat & 1) * 8 + r_in, k_off_a = (mat >> 1) * 8;
  int n_off_in = (mat >> 1) * 8 + r_in, k_off_b = (mat & 1) * 8;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int s_cur = kt % STAGES;
    if (kt + 2 < num_k_tiles) {
      issue_stage(kt + 2, (kt + 2) % STAGES);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt + 1 < num_k_tiles) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int kb = ks * 16;
      uint32_t af[2][4], bf[2][4];
      #pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        int mr = warp_m * 32 + mb * 16 + m_off_in;
        int ca = kb + k_off_a;
        ldmatrix_x4_u32(af[mb][0], af[mb][1], af[mb][2], af[mb][3],
                        &As[s_cur * BM * BK + mr * 64 + (ca ^ ((mr & 7) << 3))]);
      }
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        int nr = warp_n * 32 + np * 16 + n_off_in;
        int cb = kb + k_off_b;
        ldmatrix_x4_u32(bf[np][0], bf[np][1], bf[np][2], bf[np][3],
                        &Bs[s_cur * BM * BK + nr * 64 + (cb ^ ((nr & 7) << 3))]);
      }
      #pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          mma_m16n8k16(acc[mb][np * 2 + 0][0], acc[mb][np * 2 + 0][1], acc[mb][np * 2 + 0][2], acc[mb][np * 2 + 0][3],
                       af[mb][0], af[mb][1], af[mb][2], af[mb][3], bf[np][0], bf[np][1]);
          mma_m16n8k16(acc[mb][np * 2 + 1][0], acc[mb][np * 2 + 1][1], acc[mb][np * 2 + 1][2], acc[mb][np * 2 + 1][3],
                       af[mb][0], af[mb][1], af[mb][2], af[mb][3], bf[np][2], bf[np][3]);
        }
      }
    }
    __syncthreads();
  }

  int gid = lane >> 2, tid4 = lane & 3;
  #pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    int gr0 = m0 + warp_m * 32 + mb * 16 + gid;
    int gr1 = gr0 + 8;
    float w0 = (IS_UP || gr0 >= M_e) ? 1.f : sorted_weights[m_off + gr0];
    float w1 = (IS_UP || gr1 >= M_e) ? 1.f : sorted_weights[m_off + gr1];
    int dst0 = (gr0 < M_e) ? (IS_UP ? (m_off + gr0) : sorted_tok_ids[m_off + gr0]) : 0;
    int dst1 = (gr1 < M_e) ? (IS_UP ? (m_off + gr1) : sorted_tok_ids[m_off + gr1]) : 0;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      int gc = n0 + warp_n * 32 + nb * 8 + tid4 * 2;
      if (gr0 < M_e && gc + 1 < N) {
        if constexpr (IS_UP) {
          Y_acc[static_cast<size_t>(dst0) * N + gc + 0] = acc[mb][nb][0];
          Y_acc[static_cast<size_t>(dst0) * N + gc + 1] = acc[mb][nb][1];
        } else {
          atomicAdd(&Y_acc[static_cast<size_t>(dst0) * N + gc + 0], acc[mb][nb][0] * w0);
          atomicAdd(&Y_acc[static_cast<size_t>(dst0) * N + gc + 1], acc[mb][nb][1] * w0);
        }
      }
      if (gr1 < M_e && gc + 1 < N) {
        if constexpr (IS_UP) {
          Y_acc[static_cast<size_t>(dst1) * N + gc + 0] = acc[mb][nb][2];
          Y_acc[static_cast<size_t>(dst1) * N + gc + 1] = acc[mb][nb][3];
        } else {
          atomicAdd(&Y_acc[static_cast<size_t>(dst1) * N + gc + 0], acc[mb][nb][2] * w1);
          atomicAdd(&Y_acc[static_cast<size_t>(dst1) * N + gc + 1], acc[mb][nb][3] * w1);
        }
      }
    }
  }
#else
  (void)X_in; (void)W; (void)offsets; (void)sorted_tok_ids; (void)sorted_weights;
  (void)large_experts; (void)num_large; (void)max_Me; (void)Y_acc; (void)K; (void)N;
#endif
}

// FP32 Varlen Small-Tile Unpacked 16x64 + Large-Tile Packed GF(2)-Swizzled 64x64 (works on T4 sm_75 too!)
template <bool IS_UP>
__global__ void hb_varlen_moe_fp32_16x64_kernel(
    const float* __restrict__ X_flat,
    const float* __restrict__ W,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok_ids,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ small_experts,
    int num_small,
    float* __restrict__ Y_acc,
    int K,
    int N) {
  int se = blockIdx.z;
  if (se >= num_small) return;
  int e = small_experts[se];
  int m0 = static_cast<int>(offsets[e]);
  int M_e = static_cast<int>(offsets[e + 1]) - m0;
  int tile_m = blockIdx.y * 16;
  int n0 = blockIdx.x * 64;
  if (tile_m >= M_e || n0 >= N) return;

  __shared__ float Xs[16 * 32];
  __shared__ float Ws[32 * 68];
  const float* We = W + static_cast<size_t>(e) * K * N;
  int tid = threadIdx.y * 16 + threadIdx.x;
  int r_loc = threadIdx.y, c_loc = threadIdx.x * 4;
  float acc0[4] = {0.f}, acc1[4] = {0.f};

  for (int kt = 0; kt < K; kt += 32) {
    int xr = tid >> 3, xc = (tid & 7) << 2;
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tile_m + xr < M_e) {
      int src_row = IS_UP ? sorted_tok_ids[m0 + tile_m + xr] : (m0 + tile_m + xr);
      xv = *reinterpret_cast<const float4*>(&X_flat[static_cast<size_t>(src_row) * K + kt + xc]);
    }
    *reinterpret_cast<float4*>(&Xs[xr * 32 + xc]) = xv;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int wk = p * 8 + (tid >> 4), wn = (tid & 15) << 2;
      *reinterpret_cast<float4*>(&Ws[wk * 68 + wn]) =
          *reinterpret_cast<const float4*>(&We[static_cast<size_t>(kt + wk) * N + n0 + wn]);
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      float x0 = Xs[r_loc * 32 + k], x1 = Xs[(r_loc + 8) * 32 + k];
      float4 wv = *reinterpret_cast<const float4*>(&Ws[k * 68 + c_loc]);
      acc0[0] = fmaf(x0, wv.x, acc0[0]); acc0[1] = fmaf(x0, wv.y, acc0[1]);
      acc0[2] = fmaf(x0, wv.z, acc0[2]); acc0[3] = fmaf(x0, wv.w, acc0[3]);
      acc1[0] = fmaf(x1, wv.x, acc1[0]); acc1[1] = fmaf(x1, wv.y, acc1[1]);
      acc1[2] = fmaf(x1, wv.z, acc1[2]); acc1[3] = fmaf(x1, wv.w, acc1[3]);
    }
    __syncthreads();
  }
  int mr0 = tile_m + r_loc, mr1 = mr0 + 8;
  if (mr0 < M_e) {
    if constexpr (IS_UP) {
      for (int c = 0; c < 4; ++c) Y_acc[static_cast<size_t>(m0 + mr0) * N + n0 + c_loc + c] = acc0[c];
    } else {
      float w0 = sorted_weights[m0 + mr0];
      int tok0 = sorted_tok_ids[m0 + mr0];
      for (int c = 0; c < 4; ++c) atomicAdd(&Y_acc[static_cast<size_t>(tok0) * N + n0 + c_loc + c], acc0[c] * w0);
    }
  }
  if (mr1 < M_e) {
    if constexpr (IS_UP) {
      for (int c = 0; c < 4; ++c) Y_acc[static_cast<size_t>(m0 + mr1) * N + n0 + c_loc + c] = acc1[c];
    } else {
      float w1 = sorted_weights[m0 + mr1];
      int tok1 = sorted_tok_ids[m0 + mr1];
      for (int c = 0; c < 4; ++c) atomicAdd(&Y_acc[static_cast<size_t>(tok1) * N + n0 + c_loc + c], acc1[c] * w1);
    }
  }
}

__global__ void hb_varlen_pack_large_fp32_kernel(
    const float* __restrict__ X_flat,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ large_experts,
    int num_large,
    float* __restrict__ X_packed,
    int max_Me,
    int K) {
  int le = blockIdx.z;
  if (le >= num_large) return;
  int e = large_experts[le];
  int m0 = static_cast<int>(offsets[e]);
  int M_e = static_cast<int>(offsets[e + 1]) - m0;
  int k_vec = K / 4;
  size_t total = static_cast<size_t>(M_e) * k_vec;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int m = static_cast<int>(idx / k_vec);
    int k4 = static_cast<int>(idx % k_vec) * 4;
    int tok = sorted_tok_ids[m0 + m];
    *reinterpret_cast<float4*>(&X_packed[(static_cast<size_t>(le) * max_Me + m) * K + k4]) =
        *reinterpret_cast<const float4*>(&X_flat[static_cast<size_t>(tok) * K + k4]);
  }
}

template <bool IS_UP>
__global__ void hb_varlen_moe_fp32_64x64_kernel(
    const float* __restrict__ X_in,
    const float* __restrict__ W,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok_ids,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ large_experts,
    int num_large,
    int max_Me,
    float* __restrict__ Y_acc,
    int K,
    int N) {
  constexpr int BM = 64, BN = 64, BK = 32, LD = 128;
  __shared__ float As[BK * LD];
  __shared__ float Bs[BK * LD];
  int le = blockIdx.z;
  if (le >= num_large) return;
  int e = large_experts[le];
  int m_off = static_cast<int>(offsets[e]);
  int M_e = static_cast<int>(offsets[e + 1]) - m_off;
  int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  if (row0 >= M_e || col0 >= N) return;

  const float* Ae = IS_UP ? (X_in + static_cast<size_t>(le) * max_Me * K)
                          : (X_in + static_cast<size_t>(m_off) * K);
  const float* Be = W + static_cast<size_t>(e) * K * N;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int warp_m = warp >> 2, warp_n = warp & 3, lm = lane >> 2, ln = lane & 3;
  float acc[4][4] = {{0.f}};

  int a_row0 = tid >> 3, a_k = (tid & 7) << 2, a_k_xor = ((a_k >> 2) & 7) << 2;
  int b_n = (tid & 15) << 2, b_n_swz = pre_swz_m(b_n), b_k = tid >> 4;
  int wm_off = warp_m * 32 + lm * 4, wn_off = warp_n * 16 + ln * 4;
  int wm_swz = pre_swz_m(wm_off), wn_swz = pre_swz_m(wn_off);

  for (int kt = 0; kt < K; kt += BK) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      int m_loc = p * 32 + a_row0;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row0 + m_loc < M_e) {
        v = *reinterpret_cast<const float4*>(&Ae[static_cast<size_t>(row0 + m_loc) * K + kt + a_k]);
      }
      int m_col = pre_swz_m(m_loc) ^ a_k_xor;
      As[(a_k + 0) * LD + m_col] = v.x;
      As[(a_k + 1) * LD + m_col] = v.y;
      As[(a_k + 2) * LD + m_col] = v.z;
      As[(a_k + 3) * LD + m_col] = v.w;
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      int k_loc = p * 16 + b_k;
      float4 v = *reinterpret_cast<const float4*>(&Be[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
      *reinterpret_cast<float4*>(&Bs[k_loc * LD + (b_n_swz ^ (k_loc & 28))]) = v;
    }
    __syncthreads();
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int k_xor = kg << 2;
      int a0_col = wm_swz ^ k_xor, b0_col = wn_swz ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int k = 4 * kg + q;
        float4 va = *reinterpret_cast<const float4*>(&As[k * LD + a0_col]);
        float4 vb = *reinterpret_cast<const float4*>(&Bs[k * LD + b0_col]);
        float ar[4] = {va.x, va.y, va.z, va.w};
        float br[4] = {vb.x, vb.y, vb.z, vb.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j)
            acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int mr = row0 + wm_off + i;
    if (mr < M_e) {
      float w = IS_UP ? 1.f : sorted_weights[m_off + mr];
      int dst = IS_UP ? (m_off + mr) : sorted_tok_ids[m_off + mr];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) {
          if constexpr (IS_UP) {
            Y_acc[static_cast<size_t>(dst) * N + gn] = acc[i][j];
          } else {
            atomicAdd(&Y_acc[static_cast<size_t>(dst) * N + gn], acc[i][j] * w);
          }
        }
      }
    }
  }
}

__global__ void hb_partition_experts_kernel(
    const int64_t* __restrict__ offsets,
    int E,
    int m_crit,
    int32_t* __restrict__ small_exp,
    int32_t* __restrict__ large_exp,
    int32_t* __restrict__ counts_and_max) {
  int ns = 0, nl = 0, mx = 0, mxs = 0;
  for (int e = 0; e < E; ++e) {
    int len = static_cast<int>(offsets[e + 1] - offsets[e]);
    if (len <= 0) continue;
    if (len < m_crit) {
      small_exp[ns++] = e;
      if (len > mxs) mxs = len;
    } else {
      large_exp[nl++] = e;
      if (len > mx) mx = len;
    }
  }
  counts_and_max[0] = ns;
  counts_and_max[1] = nl;
  counts_and_max[2] = mxs;
  counts_and_max[3] = mx;
}

torch::Tensor hb_moe_hybrid_forward_fp16(
    torch::Tensor X_flat,
    torch::Tensor W_nk,
    torch::Tensor offsets,
    torch::Tensor sorted_tok_ids,
    torch::Tensor sorted_weights,
    int64_t num_out_rows,
    int64_t m_crit_hat,
    bool is_up,
    torch::Tensor pack_buf,
    torch::Tensor small_exp,
    torch::Tensor large_exp) {
  int E = static_cast<int>(W_nk.size(0));
  int N = static_cast<int>(W_nk.size(1));
  int K = static_cast<int>(W_nk.size(2));
  auto Y_acc = torch::zeros({num_out_rows, N}, X_flat.options().dtype(torch::kFloat32));
  auto meta = torch::empty({4}, X_flat.options().dtype(torch::kInt32));
  hb_partition_experts_kernel<<<1, 1>>>(
      offsets.data_ptr<int64_t>(), E, static_cast<int>(m_crit_hat),
      small_exp.data_ptr<int32_t>(), large_exp.data_ptr<int32_t>(), meta.data_ptr<int32_t>());
  auto meta_cpu = meta.cpu();
  int ns = meta_cpu[0].item<int>();
  int nl = meta_cpu[1].item<int>();
  int max_s = meta_cpu[2].item<int>();
  int max_l = meta_cpu[3].item<int>();
  if (ns > 0) {
    dim3 gr_s(N / 64, (max_s + 15) / 16, ns);
    if (is_up) {
      hb_varlen_moe_tc_16x64_kernel<true><<<gr_s, 64>>>(
          reinterpret_cast<const __half*>(X_flat.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(W_nk.data_ptr<at::Half>()),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), small_exp.data_ptr<int32_t>(), ns,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_varlen_moe_tc_16x64_kernel<false><<<gr_s, 64>>>(
          reinterpret_cast<const __half*>(X_flat.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(W_nk.data_ptr<at::Half>()),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), small_exp.data_ptr<int32_t>(), ns,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  if (nl > 0) {
    int max_pad = ((max_l + 63) / 64) * 64;
    static bool attr_set = false;
    int sm_bytes = 3 * 2 * 64 * 64 * static_cast<int>(sizeof(__half));
    bool unpacked_large = (m_crit_hat < 0);
    if (!attr_set) {
      cudaFuncSetAttribute(hb_varlen_moe_tc_64x64_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
      cudaFuncSetAttribute(hb_varlen_moe_tc_64x64_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
      cudaFuncSetAttribute(hb_varlen_moe_tc_64x64_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
      cudaFuncSetAttribute(hb_gen::hb_gen_moe_fp16_unpacked_64x64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
      attr_set = true;
    }
    dim3 gr_l(N / 64, max_pad / 64, nl);
    if (unpacked_large) {
      hb_gen::hb_gen_moe_fp16_unpacked_64x64_kernel<<<gr_l, 128, sm_bytes>>>(
          reinterpret_cast<const __half*>(X_flat.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(W_nk.data_ptr<at::Half>()),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl,
          Y_acc.data_ptr<float>(), K, N, is_up);
    } else if (is_up) {
      hb_varlen_pack_large_fp16_kernel<<<dim3(64, 1, nl), 256>>>(
          reinterpret_cast<const __half*>(X_flat.data_ptr<at::Half>()),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          large_exp.data_ptr<int32_t>(), nl,
          reinterpret_cast<__half*>(pack_buf.data_ptr<at::Half>()), max_pad, K);
      hb_varlen_moe_tc_64x64_kernel<true, false><<<gr_l, 128, sm_bytes>>>(
          reinterpret_cast<const __half*>(pack_buf.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(W_nk.data_ptr<at::Half>()),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl, max_pad,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_varlen_moe_tc_64x64_kernel<false, false><<<gr_l, 128, sm_bytes>>>(
          reinterpret_cast<const __half*>(X_flat.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(W_nk.data_ptr<at::Half>()),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl, max_pad,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  return Y_acc.to(torch::kFloat16);
}

torch::Tensor hb_moe_hybrid_forward_fp32(
    torch::Tensor X_flat,
    torch::Tensor W_kn,
    torch::Tensor offsets,
    torch::Tensor sorted_tok_ids,
    torch::Tensor sorted_weights,
    int64_t num_out_rows,
    int64_t m_crit_hat,
    bool is_up,
    torch::Tensor pack_buf,
    torch::Tensor small_exp,
    torch::Tensor large_exp) {
  int E = static_cast<int>(W_kn.size(0));
  int K = static_cast<int>(W_kn.size(1));
  int N = static_cast<int>(W_kn.size(2));
  auto Y_acc = torch::zeros({num_out_rows, N}, X_flat.options().dtype(torch::kFloat32));
  auto meta = torch::empty({4}, X_flat.options().dtype(torch::kInt32));
  hb_partition_experts_kernel<<<1, 1>>>(
      offsets.data_ptr<int64_t>(), E, static_cast<int>(m_crit_hat),
      small_exp.data_ptr<int32_t>(), large_exp.data_ptr<int32_t>(), meta.data_ptr<int32_t>());
  auto meta_cpu = meta.cpu();
  int ns = meta_cpu[0].item<int>();
  int nl = meta_cpu[1].item<int>();
  int max_s = meta_cpu[2].item<int>();
  int max_l = meta_cpu[3].item<int>();
  if (ns > 0) {
    dim3 gr_s(N / 64, (max_s + 15) / 16, ns);
    if (is_up) {
      hb_varlen_moe_fp32_16x64_kernel<true><<<gr_s, dim3(16, 8)>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), small_exp.data_ptr<int32_t>(), ns,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_varlen_moe_fp32_16x64_kernel<false><<<gr_s, dim3(16, 8)>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), small_exp.data_ptr<int32_t>(), ns,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  if (nl > 0) {
    int max_pad = ((max_l + 63) / 64) * 64;
    dim3 gr_l(N / 64, max_pad / 64, nl);
    if (is_up) {
      hb_varlen_pack_large_fp32_kernel<<<dim3(64, 1, nl), 256>>>(
          X_flat.data_ptr<float>(), offsets.data_ptr<int64_t>(),
          sorted_tok_ids.data_ptr<int32_t>(), large_exp.data_ptr<int32_t>(), nl,
          pack_buf.data_ptr<float>(), max_pad, K);
      hb_varlen_moe_fp32_64x64_kernel<true><<<gr_l, 256>>>(
          pack_buf.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl, max_pad,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_varlen_moe_fp32_64x64_kernel<false><<<gr_l, 256>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl, max_pad,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  return Y_acc;
}

__global__ void hb_partition_experts_3arm_kernel(
    const int64_t* __restrict__ offsets,
    int E,
    int m_crit,
    int32_t* __restrict__ small_exp,
    int32_t* __restrict__ band_exp,
    int32_t* __restrict__ large_exp,
    int32_t* __restrict__ counts_and_max) {
  int ns = 0, nb = 0, nl = 0, mxs = 0, mxb = 0, mxl = 0;
  for (int e = 0; e < E; ++e) {
    int len = static_cast<int>(offsets[e + 1] - offsets[e]);
    if (len <= 0) continue;
    int arm = hb_gen::hb_gen_moe_fp32_select_arm(len, m_crit);
    if (arm == 0) {
      small_exp[ns++] = e;
      if (len > mxs) mxs = len;
    } else if (arm == 1) {
      band_exp[nb++] = e;
      if (len > mxb) mxb = len;
    } else {
      large_exp[nl++] = e;
      if (len > mxl) mxl = len;
    }
  }
  counts_and_max[0] = ns;
  counts_and_max[1] = nb;
  counts_and_max[2] = nl;
  counts_and_max[3] = mxs;
  counts_and_max[4] = mxb;
  counts_and_max[5] = mxl;
}

torch::Tensor hb_moe_guarded_band_forward_fp32(
    torch::Tensor X_flat,
    torch::Tensor W_kn,
    torch::Tensor offsets,
    torch::Tensor sorted_tok_ids,
    torch::Tensor sorted_weights,
    int64_t num_out_rows,
    int64_t m_crit_hat,
    bool is_up,
    torch::Tensor pack_buf,
    torch::Tensor small_exp,
    torch::Tensor band_exp,
    torch::Tensor large_exp) {
  int E = static_cast<int>(W_kn.size(0));
  int K = static_cast<int>(W_kn.size(1));
  int N = static_cast<int>(W_kn.size(2));
  auto Y_acc = torch::zeros({num_out_rows, N}, X_flat.options().dtype(torch::kFloat32));
  auto meta = torch::empty({6}, X_flat.options().dtype(torch::kInt32));
  hb_partition_experts_3arm_kernel<<<1, 1>>>(
      offsets.data_ptr<int64_t>(), E, static_cast<int>(m_crit_hat),
      small_exp.data_ptr<int32_t>(), band_exp.data_ptr<int32_t>(),
      large_exp.data_ptr<int32_t>(), meta.data_ptr<int32_t>());
  auto meta_cpu = meta.cpu();
  int ns = meta_cpu[0].item<int>();
  int nb = meta_cpu[1].item<int>();
  int nl = meta_cpu[2].item<int>();
  int max_s = meta_cpu[3].item<int>();
  int max_b = meta_cpu[4].item<int>();
  int max_l = meta_cpu[5].item<int>();
  if (ns > 0) {
    dim3 gr_s((N + 63) / 64, (max_s + 15) / 16, ns);
    if (is_up) {
      hb_gen::hb_gen_varlen_moe_fp32_16x64_kernel<true><<<gr_s, dim3(16, 8)>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), small_exp.data_ptr<int32_t>(), ns,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_gen::hb_gen_varlen_moe_fp32_16x64_kernel<false><<<gr_s, dim3(16, 8)>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), small_exp.data_ptr<int32_t>(), ns,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  if (nb > 0) {
    dim3 gr_b((N + 63) / 64, (max_b + 63) / 64, nb);
    if (is_up) {
      hb_gen::hb_gen_varlen_moe_fp32_fused_swz_64x64_kernel<true><<<gr_b, 256>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), band_exp.data_ptr<int32_t>(), nb,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_gen::hb_gen_varlen_moe_fp32_fused_swz_64x64_kernel<false><<<gr_b, 256>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), band_exp.data_ptr<int32_t>(), nb,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  if (nl > 0) {
    int max_pad = ((max_l + 63) / 64) * 64;
    dim3 gr_l((N + 63) / 64, max_pad / 64, nl);
    if (is_up) {
      hb_gen::hb_gen_varlen_pack_large_fp32_kernel<<<dim3(64, 1, nl), 256>>>(
          X_flat.data_ptr<float>(), offsets.data_ptr<int64_t>(),
          sorted_tok_ids.data_ptr<int32_t>(), large_exp.data_ptr<int32_t>(), nl,
          pack_buf.data_ptr<float>(), max_pad, K);
      hb_gen::hb_gen_varlen_moe_fp32_hb_64x64_kernel<true><<<gr_l, 256>>>(
          pack_buf.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl, max_pad,
          Y_acc.data_ptr<float>(), K, N);
    } else {
      hb_gen::hb_gen_varlen_moe_fp32_hb_64x64_kernel<false><<<gr_l, 256>>>(
          X_flat.data_ptr<float>(), W_kn.data_ptr<float>(),
          offsets.data_ptr<int64_t>(), sorted_tok_ids.data_ptr<int32_t>(),
          sorted_weights.data_ptr<float>(), large_exp.data_ptr<int32_t>(), nl, max_pad,
          Y_acc.data_ptr<float>(), K, N);
    }
  }
  return Y_acc;
}
"""
    arch_flags = ["-O3", "-std=c++17"]
    if sm_major == 9:
        arch_flags += ["-arch=sm_90a"]
    elif sm_major >= 8:
        arch_flags += [f"-arch=sm_{sm_major}0"]
    else:
        arch_flags += ["-arch=sm_75"]
    return load_inline(
        name="hb_exp8_ext",
        cpp_sources=cpp_src,
        cuda_sources=cuda_src,
        extra_include_paths=[str(Path(__file__).resolve().parent)],
        extra_cuda_cflags=arch_flags,
        verbose=False,
    )


def _load_cutlass_grouped_moe_ext(sm_major: int, use_fp16: bool | None = None):
    cutlass_dir = Path("/opt/cutlass")
    if not cutlass_dir.exists():
        raise RuntimeError("/opt/cutlass not found")
    from torch.utils.cpp_extension import load_inline

    cpp_src = r"""
#include <torch/extension.h>
#include <vector>
void cutlass_grouped_gemm_forward(
    torch::Tensor X_g,
    torch::Tensor W_kn,
    torch::Tensor Y_g,
    torch::Tensor offsets,
    std::vector<int64_t> offsets_host,
    torch::Tensor prob_sizes_u8,
    torch::Tensor ptr_buf_i64,
    torch::Tensor ld_buf_i64,
    torch::Tensor workspace);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cutlass_grouped_gemm_forward", &cutlass_grouped_gemm_forward, "CUTLASS GemmGrouped Forward");
}
"""
    if use_fp16 is None:
        use_fp16 = sm_major >= 8
    cuda_src = (
        r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <vector>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "cutlass/gemm/device/gemm_grouped.h"

"""
        + (
            r"""
using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = cutlass::half_t;
using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
    ElementB, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
    ElementC, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 8, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    3>::GemmKernel;
"""
            if use_fp16
            else r"""
using ElementA = float;
using ElementB = float;
using ElementC = float;
using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 1,
    ElementB, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 1,
    ElementC, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassSimt, cutlass::arch::Sm50,
    cutlass::gemm::GemmShape<128, 128, 8>,
    cutlass::gemm::GemmShape<32, 64, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 1, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    2>::GemmKernel;
"""
        )
        + r"""
using GemmGrouped = cutlass::gemm::device::GemmGrouped<GemmKernel>;

__global__ void setup_cutlass_grouped_kernel(
    const int64_t* __restrict__ offsets,
    int E,
    int K,
    int N,
    ElementA* X_base,
    ElementB* W_base,
    ElementC* Y_base,
    cutlass::gemm::GemmCoord* prob_out,
    ElementA** pa_out,
    ElementB** pb_out,
    ElementC** pc_out,
    int64_t* lda_out,
    int64_t* ldb_out,
    int64_t* ldc_out) {
  if (threadIdx.x != 0) return;
  int idx = 0;
  for (int e = 0; e < E; ++e) {
    int64_t s0 = offsets[e];
    int64_t s1 = offsets[e + 1];
    int m = static_cast<int>(s1 - s0);
    if (m <= 0) continue;
    prob_out[idx] = cutlass::gemm::GemmCoord(m, N, K);
    pa_out[idx] = X_base + s0 * K;
    pb_out[idx] = W_base + static_cast<size_t>(e) * K * N;
    pc_out[idx] = Y_base + s0 * N;
    lda_out[idx] = K;
    ldb_out[idx] = N;
    ldc_out[idx] = N;
    ++idx;
  }
}

void cutlass_grouped_gemm_forward(
    torch::Tensor X_g,
    torch::Tensor W_kn,
    torch::Tensor Y_g,
    torch::Tensor offsets,
    std::vector<int64_t> offsets_host,
    torch::Tensor prob_sizes_u8,
    torch::Tensor ptr_buf_i64,
    torch::Tensor ld_buf_i64,
    torch::Tensor workspace) {
  int E = static_cast<int>(W_kn.size(0));
  int K = static_cast<int>(W_kn.size(1));
  int N = static_cast<int>(W_kn.size(2));
  std::vector<cutlass::gemm::GemmCoord> host_probs;
  host_probs.reserve(E);
  for (int e = 0; e < E; ++e) {
    int m = static_cast<int>(offsets_host[e + 1] - offsets_host[e]);
    if (m > 0) host_probs.emplace_back(m, N, K);
  }
  int problem_count = static_cast<int>(host_probs.size());
  if (problem_count == 0) return;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto* d_probs = reinterpret_cast<cutlass::gemm::GemmCoord*>(prob_sizes_u8.data_ptr<uint8_t>());
  int64_t* p_base = ptr_buf_i64.data_ptr<int64_t>();
  auto** d_pa = reinterpret_cast<ElementA**>(p_base);
  auto** d_pb = reinterpret_cast<ElementB**>(p_base + E);
  auto** d_pc = reinterpret_cast<ElementC**>(p_base + 2 * E);
  int64_t* ld_base = ld_buf_i64.data_ptr<int64_t>();
  int64_t* d_lda = ld_base;
  int64_t* d_ldb = ld_base + E;
  int64_t* d_ldc = ld_base + 2 * E;

  auto* x_ptr = reinterpret_cast<ElementA*>(X_g.data_ptr());
  auto* w_ptr = reinterpret_cast<ElementB*>(W_kn.data_ptr());
  auto* y_ptr = reinterpret_cast<ElementC*>(Y_g.data_ptr());
  setup_cutlass_grouped_kernel<<<1, 32, 0, stream>>>(
      offsets.data_ptr<int64_t>(), E, K, N, x_ptr, w_ptr, y_ptr,
      d_probs, d_pa, d_pb, d_pc, d_lda, d_ldb, d_ldc);

  int tb_count = GemmGrouped::sufficient(host_probs.data(), problem_count);
  typename GemmGrouped::EpilogueOutputOp::Params epi(1.0f, 0.0f);
  typename GemmGrouped::Arguments args(
      d_probs, problem_count, tb_count, epi,
      d_pa, d_pb, d_pc, d_pc,
      d_lda, d_ldb, d_ldc, d_ldc,
      host_probs.data());

  GemmGrouped gemm_op;
  TORCH_CHECK(gemm_op.can_implement(args) == cutlass::Status::kSuccess, "CUTLASS GemmGrouped cannot implement");
  size_t ws_needed = gemm_op.get_workspace_size(args);
  void* ws_ptr = nullptr;
  torch::Tensor ws_tmp;
  if (ws_needed > 0) {
    if (static_cast<size_t>(workspace.numel()) >= ws_needed) {
      ws_ptr = workspace.data_ptr<uint8_t>();
    } else {
      ws_tmp = torch::empty({static_cast<int64_t>(ws_needed)}, X_g.options().dtype(torch::kUInt8));
      ws_ptr = ws_tmp.data_ptr<uint8_t>();
    }
  }
  auto st_init = gemm_op.initialize(args, ws_ptr, stream);
  TORCH_CHECK(st_init == cutlass::Status::kSuccess, "CUTLASS GemmGrouped initialize failed");
  auto st_run = gemm_op.run(stream);
  TORCH_CHECK(st_run == cutlass::Status::kSuccess, "CUTLASS GemmGrouped run failed");
}
"""
    )
    arch_flags = ["-O3", "-std=c++17", "--expt-relaxed-constexpr"]
    if sm_major == 9:
        arch_flags += ["-arch=sm_90a"]
    elif sm_major >= 8:
        arch_flags += [f"-arch=sm_{sm_major}0"]
    else:
        arch_flags += ["-arch=sm_75"]
    return load_inline(
        name=f"hb_cutlass_grouped_{'fp16' if use_fp16 else 'fp32'}_ext",
        cpp_sources=cpp_src,
        cuda_sources=cuda_src,
        extra_include_paths=[str(cutlass_dir / "include"), str(cutlass_dir / "tools" / "util" / "include")],
        extra_cuda_cflags=arch_flags,
        verbose=False,
    )


# ---------------------------------------------------------------------------
# 4. Main Benchmark Drivers
# ---------------------------------------------------------------------------

def run_gemm_baselines(sm_arch: str, sm_major: int, l2_flush_buf: torch.Tensor) -> dict:
    sizes = [1024, 2048, 4096, 8192]
    torch_rows = []
    triton_rows = []
    for N in sizes:
        A = (torch.randn(N, N, device="cuda", dtype=torch.float16) * 0.05).contiguous()
        B = (torch.randn(N, N, device="cuda", dtype=torch.float16) * 0.05).contiguous()
        B_t = B.t()  # K-major view [K, N]
        flops = 2.0 * N * N * N

        w_cb = _bench_warm(lambda: torch.matmul(A, B_t), warmup=5, rep=20)
        c_cb = _bench_cold(lambda: torch.matmul(A, B_t), l2_flush_buf, warmup=3, rep=12)
        torch_rows.append({
            "N": N,
            "warm_ms": w_cb["median_ms"], "warm_std_ms": w_cb["std_ms"],
            "warm_tflops": (flops / (w_cb["median_ms"] * 1e-3)) / 1e12,
            "cold_ms": c_cb["median_ms"], "cold_std_ms": c_cb["std_ms"],
            "cold_tflops": (flops / (c_cb["median_ms"] * 1e-3)) / 1e12,
        })

        if HAS_TRITON:
            C_tr = torch.empty((N, N), device="cuda", dtype=torch.float32)
            autokernel = triton.autotune(configs=_gemm_configs(sm_major), key=["M", "N", "K"])(_triton_gemm_kernel)
            grid = lambda META: (triton.cdiv(N, META["BM"]) * triton.cdiv(N, META["BN"]),)
            def _run_tr():
                autokernel[grid](
                    A, B_t, C_tr, N, N, N,
                    A.stride(0), A.stride(1),
                    B_t.stride(0), B_t.stride(1),
                    C_tr.stride(0), C_tr.stride(1),
                )
            _run_tr()
            torch.cuda.synchronize()
            rel_err = 0.0
            if N == 1024:
                ref = (A.float() @ B.float().t())
                rel_err = float((C_tr - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
            w_tr = _bench_warm(_run_tr, warmup=5, rep=20)
            c_tr = _bench_cold(_run_tr, l2_flush_buf, warmup=3, rep=12)
            triton_rows.append({
                "N": N,
                "warm_ms": w_tr["median_ms"], "warm_std_ms": w_tr["std_ms"],
                "warm_tflops": (flops / (w_tr["median_ms"] * 1e-3)) / 1e12,
                "cold_ms": c_tr["median_ms"], "cold_std_ms": c_tr["std_ms"],
                "cold_tflops": (flops / (c_tr["median_ms"] * 1e-3)) / 1e12,
                "max_rel_err": rel_err,
            })

    cutlass_res = _run_cutlass_gemm(sm_arch, sizes)
    return {
        "torch_cublas": torch_rows,
        "triton_autotuned": triton_rows,
        "cutlass": cutlass_res,
    }


def run_attention_baselines(sm_major: int, l2_flush_buf: torch.Tensor) -> dict:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    B, H, D = 8, 8, 64  # BH = 64 matching Exp 6B
    seq_lens = [1024, 2048, 4096]
    rows = []

    backends = [("pytorch_mem_efficient", SDPBackend.EFFICIENT_ATTENTION)]
    if sm_major >= 8:
        backends = [
            ("pytorch_flash_attn2", SDPBackend.FLASH_ATTENTION),
            ("pytorch_cudnn_attn", getattr(SDPBackend, "CUDNN_ATTENTION", None)),
            ("pytorch_mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
        ]

    for L in seq_lens:
        q = (torch.randn(B, H, L, D, device="cuda", dtype=torch.float16) * 0.08).contiguous()
        k = (torch.randn(B, H, L, D, device="cuda", dtype=torch.float16) * 0.08).contiguous()
        v = (torch.randn(B, H, L, D, device="cuda", dtype=torch.float16) * 0.08).contiguous()
        flops = 4.0 * (B * H) * L * L * D
        scale = 1.0 / math.sqrt(D)

        # True FP32 ground-truth reference
        o_ref = F.scaled_dot_product_attention(
            q[:2].float(), k[:2].float(), v[:2].float(), is_causal=False, scale=scale
        )

        entry = {"L": L, "BH": B * H, "backends": {}}
        for name, be in backends:
            if be is None:
                continue
            try:
                with sdpa_kernel(be):
                    o_chk = F.scaled_dot_product_attention(q[:2], k[:2], v[:2], is_causal=False, scale=scale)
                    max_abs = float((o_chk.float() - o_ref).abs().max())
                    def _call():
                        with sdpa_kernel(be):
                            return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
                    w = _bench_warm(_call, warmup=5, rep=20)
                    c = _bench_cold(_call, l2_flush_buf, warmup=3, rep=12)
                entry["backends"][name] = {
                    "available": True,
                    "warm_ms": w["median_ms"], "warm_std_ms": w["std_ms"],
                    "warm_tflops": (flops / (w["median_ms"] * 1e-3)) / 1e12,
                    "cold_ms": c["median_ms"], "cold_std_ms": c["std_ms"],
                    "cold_tflops": (flops / (c["median_ms"] * 1e-3)) / 1e12,
                    "max_abs_err_vs_fp32": max_abs,
                }
            except Exception as exc:
                entry["backends"][name] = {"available": False, "error": str(exc)[:200]}

        if HAS_TRITON:
            o_tr = torch.empty_like(q)
            bm, bn = (64, 64) if sm_major >= 8 else (64, 32)
            nw, ns = (4, 3) if sm_major >= 8 else (4, 2)
            grid = (triton.cdiv(L, bm), B * H)
            def _run_fa_tr():
                _triton_fa_fwd_kernel[grid](
                    q, k, v, o_tr,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    o_tr.stride(0), o_tr.stride(1), o_tr.stride(2), o_tr.stride(3),
                    H, L, scale, BM=bm, BN=bn, HEAD_DIM=D, num_warps=nw, num_stages=ns,
                )
            _run_fa_tr()
            torch.cuda.synchronize()
            max_abs_tr = float((o_tr[:2].float() - o_ref).abs().max())
            w_tr = _bench_warm(_run_fa_tr, warmup=5, rep=20)
            c_tr = _bench_cold(_run_fa_tr, l2_flush_buf, warmup=3, rep=12)
            entry["backends"]["triton_fused_fa"] = {
                "available": True,
                "warm_ms": w_tr["median_ms"], "warm_std_ms": w_tr["std_ms"],
                "warm_tflops": (flops / (w_tr["median_ms"] * 1e-3)) / 1e12,
                "cold_ms": c_tr["median_ms"], "cold_std_ms": c_tr["std_ms"],
                "cold_tflops": (flops / (c_tr["median_ms"] * 1e-3)) / 1e12,
                "max_abs_err_vs_fp32": max_abs_tr,
            }
        rows.append(entry)
    return {"rows": rows}


def _run_official_marlin_subproc(sm_major: int, l2_flush_mb: int = 96) -> tuple[dict, str]:
    if sm_major < 8:
        return {}, "Marlin requires sm_80+"
    marlin_dir = Path("/opt/marlin")
    if not marlin_dir.exists():
        return {}, "/opt/marlin not found"
    import shutil
    build_dir = Path("/tmp/marlin_build")
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    shutil.copytree(marlin_dir, build_dir)
    setup_py = build_dir / "setup.py"
    if setup_py.exists() and sm_major >= 9:
        stxt = setup_py.read_text(encoding="utf-8")
        stxt = stxt.replace("compute_80", f"compute_{sm_major}0").replace("sm_80", f"sm_{sm_major}0")
        setup_py.write_text(stxt, encoding="utf-8")

    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = f"{sm_major}.0"
    env["CC"] = "gcc"
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -shared"
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "--force-reinstall", str(build_dir)],
        check=False, capture_output=True, text=True, timeout=300, env=env,
    )
    if res.returncode != 0:
        return {}, f"Marlin build failed: {res.stderr[-1200:]}"

    sub_script = f"""
import json, statistics, torch, marlin
l2_flush_buf = torch.ones(({l2_flush_mb} * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
def _stats(ts):
    return {{"median_ms": float(statistics.median(ts)), "std_ms": float(statistics.stdev(ts)) if len(ts) > 1 else 0.0}}
def _bw(fn, rep=20):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    es = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        es[i].record(); fn(); ee[i].record()
    torch.cuda.synchronize()
    return _stats([float(es[i].elapsed_time(ee[i])) for i in range(rep)])
def _bc(fn, rep=15):
    for _ in range(3): _ = torch.sum(l2_flush_buf); fn()
    torch.cuda.synchronize()
    es = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ts = []
    for i in range(rep):
        _ = torch.sum(l2_flush_buf); torch.cuda.synchronize()
        es[i].record(); fn(); ee[i].record(); torch.cuda.synchronize()
        ts.append(float(es[i].elapsed_time(ee[i])))
    return _stats(ts)
out = {{}}
for D in [2048, 4096, 8192]:
    bytes_g128 = D * (D / 2.0) + D * (D / 128.0) * 2.0
    for M in [1, 16]:
        A = (torch.randn(M, D, device="cuda", dtype=torch.float16) * 0.05).contiguous()
        Bp = torch.randint(-2**31, 2**31 - 1, (D // 16, D * 2), device="cuda", dtype=torch.int32)
        s = torch.randn(D // 128, D, device="cuda", dtype=torch.float16) * 0.02
        C = torch.empty((M, D), device="cuda", dtype=torch.float16)
        ws = torch.zeros(max(1024, D // 128 * 32), device="cuda", dtype=torch.int32)
        def _run(): marlin.mul(A, Bp, C, s, ws)
        _run(); torch.cuda.synchronize()
        w = _bw(_run); c = _bc(_run)
        out[f"{{D}}_{{M}}"] = {{
            "available": True,
            "warm_ms": w["median_ms"], "warm_std_ms": w["std_ms"],
            "warm_gbs": (bytes_g128 / (w["median_ms"] * 1e-3)) / 1e9,
            "cold_ms": c["median_ms"], "cold_std_ms": c["std_ms"],
            "cold_gbs": (bytes_g128 / (c["median_ms"] * 1e-3)) / 1e9,
        }}
print("MARLIN_JSON:" + json.dumps(out))
"""
    run_m = subprocess.run([sys.executable, "-c", sub_script], check=False, capture_output=True, text=True, timeout=300)
    if run_m.returncode != 0:
        return {}, f"Marlin runtime error (rc={run_m.returncode}): {run_m.stderr[-600:]}"
    for line in run_m.stdout.splitlines():
        if line.startswith("MARLIN_JSON:"):
            return json.loads(line[len("MARLIN_JSON:"):]), ""
    return {}, f"Marlin produced no JSON: {run_m.stdout[-400:]}"


def run_w4a16_baselines(sm_major: int, l2_flush_buf: torch.Tensor) -> dict:
    marlin_map, marlin_err = _run_official_marlin_subproc(sm_major)
    has_torch_int4 = sm_major >= 8 and hasattr(torch, "_weight_int4pack_mm") and hasattr(torch, "_convert_weight_to_int4pack")
    results = {
        "marlin_available": len(marlin_map) > 0,
        "marlin_error": marlin_err,
        "torch_int4pack_available": has_torch_int4,
        "rows": [],
    }

    for D in [2048, 4096, 8192]:
        for M in [1, 16]:
            A_f16 = (torch.randn(M, D, device="cuda", dtype=torch.float16) * 0.05).contiguous()
            # G=128 raw storage equivalent bytes (nibble + fp16 scale)
            bytes_g128 = D * (D / 2.0) + D * (D / 128.0) * 2.0
            bytes_g32 = D * (D / 2.0) + D * (D / 32.0) * 2.0
            row = {"D": D, "M": M, "methods": {}}

            # 1. Official IST-DASLab Marlin (G=128)
            mkey = f"{D}_{M}"
            if mkey in marlin_map:
                row["methods"]["official_marlin_g128"] = marlin_map[mkey]
            elif sm_major >= 8:
                row["methods"]["official_marlin_g128"] = {"available": False, "error": marlin_err[:200]}

            # 2. PyTorch _weight_int4pack_mm (G=32 and G=128)
            if has_torch_int4:
                A_bf16 = A_f16.bfloat16().contiguous()
                for G, eff_b in [(32, bytes_g32), (128, bytes_g128)]:
                    key = f"torch_int4pack_g{G}"
                    try:
                        # Support both PyTorch 2.2-2.4 uint8 [N, K//2] / int32 [N, K] and 2.5+ pack APIs
                        w_pack = None
                        for make_w, itk in [
                            (lambda: torch.randint(0, 16, (D, D // 8), device="cuda", dtype=torch.int32), 2),
                            (lambda: torch.randint(0, 256, (D, D // 2), device="cuda", dtype=torch.uint8), 2),
                            (lambda: torch.randint(0, 16, (D, D), device="cuda", dtype=torch.int32), 2),
                        ]:
                            try:
                                w_pack = torch._convert_weight_to_int4pack(make_w(), itk)
                                break
                            except Exception:
                                continue
                        if w_pack is None:
                            raise RuntimeError("No compatible _convert_weight_to_int4pack input signature")
                        sz = torch.randn(D // G, D, 2, device="cuda", dtype=torch.bfloat16) * 0.02
                        def _run_tp():
                            return torch._weight_int4pack_mm(A_bf16, w_pack, G, sz)
                        _ = _run_tp()
                        torch.cuda.synchronize()
                        w_p = _bench_warm(_run_tp, warmup=5, rep=20)
                        c_p = _bench_cold(_run_tp, l2_flush_buf, warmup=3, rep=15)
                        row["methods"][key] = {
                            "available": True,
                            "warm_ms": w_p["median_ms"], "warm_std_ms": w_p["std_ms"],
                            "warm_gbs": (eff_b / (w_p["median_ms"] * 1e-3)) / 1e9,
                            "cold_ms": c_p["median_ms"], "cold_std_ms": c_p["std_ms"],
                            "cold_gbs": (eff_b / (c_p["median_ms"] * 1e-3)) / 1e9,
                        }
                    except Exception as exc:
                        row["methods"][key] = {"available": False, "error": str(exc)[:200]}

            # 3. Triton W4A16 baseline (G=32 & G=128)
            if HAS_TRITON:
                for G, eff_b in [(32, bytes_g32), (128, bytes_g128)]:
                    qw = torch.randint(-2**31, 2**31 - 1, (D // 8, D), device="cuda", dtype=torch.int32)
                    sc = torch.ones((D // G, D), device="cuda", dtype=torch.float16) * 0.01
                    out = torch.empty((M, D), device="cuda", dtype=torch.float16)
                    bm = 16
                    bn, bk = (32, 64) if M == 1 else (64, 32)
                    grid = (triton.cdiv(M, bm), triton.cdiv(D, bn))
                    def _run_tw():
                        _triton_w4a16_kernel[grid](
                            A_f16, qw, sc, out, M, D, D,
                            A_f16.stride(0), A_f16.stride(1),
                            qw.stride(0), qw.stride(1),
                            sc.stride(0), sc.stride(1),
                            out.stride(0), out.stride(1),
                            G=G, BM=bm, BN=bn, BK=bk, num_warps=4,
                        )
                    _run_tw()
                    torch.cuda.synchronize()
                    w_t = _bench_warm(_run_tw, warmup=5, rep=20)
                    c_t = _bench_cold(_run_tw, l2_flush_buf, warmup=3, rep=15)
                    row["methods"][f"triton_w4a16_g{G}"] = {
                        "available": True,
                        "warm_ms": w_t["median_ms"], "warm_std_ms": w_t["std_ms"],
                        "warm_gbs": (eff_b / (w_t["median_ms"] * 1e-3)) / 1e9,
                        "cold_ms": c_t["median_ms"], "cold_std_ms": c_t["std_ms"],
                        "cold_gbs": (eff_b / (c_t["median_ms"] * 1e-3)) / 1e9,
                    }
            results["rows"].append(row)
    return results


def _skewed_routing(B_tok: int, E: int = 8, top_k: int = 2, alpha: float = 1.2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic skewed Zipf-like routing ensuring counts span below and above M_crit."""
    total_assign = B_tok * top_k
    probs = torch.tensor([(i + 1) ** (-alpha) for i in range(E)], dtype=torch.float64)
    probs /= probs.sum()
    raw_counts = (probs * total_assign).floor().to(torch.int64)
    rem = int(total_assign - raw_counts.sum().item())
    for i in range(rem):
        raw_counts[i % E] += 1
    # Build sorted expert assignments and deterministic token indices
    tok_list = []
    wt_list = []
    offs = [0]
    for e in range(E):
        cnt = int(raw_counts[e].item())
        offs.append(offs[-1] + cnt)
        for j in range(cnt):
            tok_list.append((e * 17 + j * 13 + 5) % B_tok)
            wt_list.append(0.5 if (j % 2 == 0) else 0.5)
    offsets = torch.tensor(offs, device="cuda", dtype=torch.int64)
    sorted_tok_ids = torch.tensor(tok_list, device="cuda", dtype=torch.int32)
    sorted_weights = torch.tensor(wt_list, device="cuda", dtype=torch.float32)
    return raw_counts, offsets, sorted_tok_ids, sorted_weights


def run_cudnn_conv_baselines(sm_arch: str, sm_major: int, l2_flush_buf: torch.Tensor) -> dict:
    """Benchmark PyTorch/cuDNN implicit-GEMM on Exp 7a (1D s=4,d=6), Exp 7b (1D s=2,d=1), & Exp 7c (2D ASPP)."""
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_dn = torch.backends.cudnn.allow_tf32
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    def _time_conv(fn, flops: float):
        w = _bench_warm(fn, warmup=5, rep=20)
        c = _bench_cold(fn, l2_flush_buf, warmup=3, rep=12)
        return {
            "warm_ms": w["median_ms"],
            "warm_std_ms": w["std_ms"],
            "warm_tflops": round((flops / (w["median_ms"] * 1.0e-3)) / 1.0e12, 3),
            "cold_ms": c["median_ms"],
            "cold_std_ms": c["std_ms"],
            "cold_tflops": round((flops / (c["median_ms"] * 1.0e-3)) / 1.0e12, 3),
        }

    out = {"cudnn_version": torch.backends.cudnn.version(), "sm_arch": sm_arch, "cases": {}}
    tf32_modes = [("fp32", False), ("tf32", True)] if sm_major >= 8 else [("fp32", False)]
    for mode_name, tf32_flag in tf32_modes:
        torch.backends.cuda.matmul.allow_tf32 = tf32_flag
        torch.backends.cudnn.allow_tf32 = tf32_flag

        # Exp 7a: B=64, C=512, L_in=271 -> H_o=64, R=4, s=4, d=6, N=2048
        x7a = torch.randn(64, 512, 271, device="cuda", dtype=torch.float32)
        w7a = torch.randn(2048, 512, 4, device="cuda", dtype=torch.float32) * 0.02
        y7a = F.conv1d(x7a, w7a, stride=4, dilation=6)
        assert y7a.shape == (64, 2048, 64), f"Unexpected 7a shape {y7a.shape}"
        fl7a = 2.0 * (64 * 64) * 2048 * (4 * 512)
        res7a = _time_conv(lambda: F.conv1d(x7a, w7a, stride=4, dilation=6), fl7a)

        # Exp 7b: B=64, C=512, L_in=133 -> H_o=64, R=7, s=2, d=1, N=2048
        x7b = torch.randn(64, 512, 133, device="cuda", dtype=torch.float32)
        w7b = torch.randn(2048, 512, 7, device="cuda", dtype=torch.float32) * 0.02
        y7b = F.conv1d(x7b, w7b, stride=2, dilation=1)
        assert y7b.shape == (64, 2048, 64), f"Unexpected 7b shape {y7b.shape}"
        fl7b = 2.0 * (64 * 64) * 2048 * (7 * 512)
        res7b = _time_conv(lambda: F.conv1d(x7b, w7b, stride=2, dilation=1), fl7b)

        # Exp 7c: B=16, C=128, H=W=67 -> H_o=W_o=32, R=S=3, s=(2,2), d=(2,2), N=512
        x7c_nchw = torch.randn(16, 128, 67, 67, device="cuda", dtype=torch.float32)
        w7c_nchw = torch.randn(512, 128, 3, 3, device="cuda", dtype=torch.float32) * 0.02
        x7c_nhwc = x7c_nchw.to(memory_format=torch.channels_last)
        w7c_nhwc = w7c_nchw.to(memory_format=torch.channels_last)
        y7c = F.conv2d(x7c_nhwc, w7c_nhwc, stride=2, dilation=2)
        assert y7c.shape == (16, 512, 32, 32), f"Unexpected 7c shape {y7c.shape}"
        fl7c = 2.0 * (16 * 32 * 32) * 512 * (9 * 128)
        res7c_nchw = _time_conv(lambda: F.conv2d(x7c_nchw, w7c_nchw, stride=2, dilation=2), fl7c)
        res7c_nhwc = _time_conv(lambda: F.conv2d(x7c_nhwc, w7c_nhwc, stride=2, dilation=2), fl7c)

        out["cases"][mode_name] = {
            "exp7a_1d_dilated": res7a,
            "exp7b_1d_unit_dil": res7b,
            "exp7c_2d_aspp_nchw": res7c_nchw,
            "exp7c_2d_aspp_nhwc": res7c_nhwc,
        }

    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
    torch.backends.cudnn.allow_tf32 = prev_tf32_dn
    torch.backends.cudnn.benchmark = prev_bench
    return out


def run_exp8_e2e_decoder_moe(
    sm_major: int,
    l2_flush_buf: torch.Tensor,
    force_fp32: bool = False,
    m_crit_override: int | None = None,
) -> dict:
    try:
        hb_ext = _load_hb_exp8_ext(sm_major)
    except Exception as exc:
        return {"available": False, "error": f"JIT load failed: {str(exc)[:500]}"}

    K, H, D = 2048, 32, 64
    E, top_k, N_moe = 8, 2, 1408
    use_fp16 = (sm_major >= 8) and (not force_fp32)
    dtype = torch.float16 if use_fp16 else torch.float32
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if not use_fp16:
        torch.backends.cuda.matmul.allow_tf32 = False

    cg_ext = None
    cg_err = ""
    try:
        cg_ext = _load_cutlass_grouped_moe_ext(sm_major, use_fp16=use_fp16)
    except Exception as exc:
        cg_err = str(exc)[:500]
        print(f"[prod_bench] WARN cutlass_grouped_moe load failed: {cg_err}")

    if m_crit_override is not None:
        m_crit_hat = int(m_crit_override)
    else:
        m_crit_hat = 8 if use_fp16 else 48
    has_triton_grouped = bool(HAS_TRITON and use_fp16)

    torch.manual_seed(42)
    W_qkv = (torch.randn(K, 3 * K, device="cuda", dtype=dtype) * 0.02).contiguous()
    W_o = (torch.randn(K, K, device="cuda", dtype=dtype) * 0.02).contiguous()
    W_gate = (torch.randn(K, E, device="cuda", dtype=dtype) * 0.02).contiguous()
    # Store [E, N_moe, K] for FP16 TC (W^T col-major friendly) and [E, K, N_moe] for PyTorch/Triton/CUTLASS/FP32
    W_up_kn = (torch.randn(E, K, N_moe, device="cuda", dtype=dtype) * 0.02).contiguous()
    W_up_nk = W_up_kn.transpose(1, 2).contiguous()
    W_dn_kn = (torch.randn(E, N_moe, K, device="cuda", dtype=dtype) * 0.02).contiguous()
    W_dn_nk = W_dn_kn.transpose(1, 2).contiguous()

    pack_up = torch.empty((E * 1024 * K,), device="cuda", dtype=dtype)
    pack_dn = torch.empty((E * 1024 * N_moe,), device="cuda", dtype=dtype)
    small_exp = torch.empty((E,), device="cuda", dtype=torch.int32)
    band_exp = torch.empty((E,), device="cuda", dtype=torch.int32)
    large_exp = torch.empty((E,), device="cuda", dtype=torch.int32)

    cg_probs = torch.empty((E * 32,), device="cuda", dtype=torch.uint8)
    cg_ptrs = torch.empty((E * 3,), device="cuda", dtype=torch.int64)
    cg_lds = torch.empty((E * 3,), device="cuda", dtype=torch.int64)
    cg_ws = torch.empty((8 * 1024 * 1024,), device="cuda", dtype=torch.uint8)

    rows = []
    # Keep samples for stratified bootstrap CIs over {64..1024} (5 pts) and {16..1024} (7 pts)
    batch_list = [16, 32, 64, 128, 256, 512, 1024]
    for B_tok in batch_list:
        x = (torch.randn(B_tok, K, device="cuda", dtype=dtype) * 0.1).contiguous()
        counts, offsets_ref, tok_ids_ref, wts_ref = _skewed_routing(B_tok, E=E, top_k=top_k, alpha=1.2)
        offsets_list = offsets_ref.cpu().tolist()
        has_triton_torch = has_triton_grouped

        def _attn_block(x_in: torch.Tensor, use_triton_fa: bool) -> torch.Tensor:
            qkv = x_in @ W_qkv
            q, k, v = qkv.view(1, B_tok, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            if use_triton_fa and HAS_TRITON and use_fp16:
                o = torch.empty_like(q)
                grid = (triton.cdiv(B_tok, 64), H)
                _triton_fa_fwd_kernel[grid](
                    q, k, v, o,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    o.stride(0), o.stride(1), o.stride(2), o.stride(3),
                    H, B_tok, 1.0 / math.sqrt(D), BM=64, BN=64, HEAD_DIM=D, num_warps=4, num_stages=3,
                )
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            o_flat = o.transpose(1, 2).contiguous().view(B_tok, K)
            return x_in + (o_flat @ W_o)

        def _rmsnorm_and_route(h: torch.Tensor):
            h_f = h.float()
            rms = torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + 1e-6)
            hn = (h_f * rms).to(dtype)
            _ = torch.topk(F.softmax((hn @ W_gate).float(), dim=-1), top_k, dim=-1)
            return hn

        def _run_pytorch_loop():
            h1 = _attn_block(x, use_triton_fa=False)
            hn = _rmsnorm_and_route(h1)
            out = h1.clone()
            for e in range(E):
                s0, s1 = offsets_list[e], offsets_list[e + 1]
                if s1 <= s0:
                    continue
                idx = tok_ids_ref[s0:s1].long()
                w = wts_ref[s0:s1].to(dtype).unsqueeze(-1)
                xe = hn[idx]
                up = F.silu(xe @ W_up_kn[e])
                dn = up @ W_dn_kn[e]
                out.index_add_(0, idx, dn * w)
            return out

        def _run_triton_or_cublas_per_expert():
            h1 = _attn_block(x, use_triton_fa=True)
            hn = _rmsnorm_and_route(h1)
            X_g = hn[tok_ids_ref.long()].contiguous()
            Up_g = torch.empty((B_tok * top_k, N_moe), device="cuda", dtype=dtype)
            if has_triton_torch:
                max_c = int(counts.max().item())
                grid_u = (E, triton.cdiv(max_c, 64), triton.cdiv(N_moe, 64))
                _triton_grouped_moe_gemm_kernel[grid_u](
                    X_g, W_up_kn, offsets_ref, Up_g, E, K, N_moe,
                    X_g.stride(0), X_g.stride(1),
                    W_up_kn.stride(0), W_up_kn.stride(1), W_up_kn.stride(2),
                    Up_g.stride(0), Up_g.stride(1),
                    BM=64, BN=64, BK=32, num_warps=4, num_stages=3,
                )
                Up_g = F.silu(Up_g)
                Dn_g = torch.empty((B_tok * top_k, K), device="cuda", dtype=dtype)
                grid_d = (E, triton.cdiv(max_c, 64), triton.cdiv(K, 64))
                _triton_grouped_moe_gemm_kernel[grid_d](
                    Up_g, W_dn_kn, offsets_ref, Dn_g, E, N_moe, K,
                    Up_g.stride(0), Up_g.stride(1),
                    W_dn_kn.stride(0), W_dn_kn.stride(1), W_dn_kn.stride(2),
                    Dn_g.stride(0), Dn_g.stride(1),
                    BM=64, BN=64, BK=32, num_warps=4, num_stages=3,
                )
            else:
                # T4 FP32 baseline: gather contiguous rows + per-expert cuBLAS FP32 matmul
                Dn_g = torch.empty((B_tok * top_k, K), device="cuda", dtype=dtype)
                for e in range(E):
                    s0, s1 = offsets_list[e], offsets_list[e + 1]
                    if s1 > s0:
                        Dn_g[s0:s1] = F.silu(X_g[s0:s1] @ W_up_kn[e]) @ W_dn_kn[e]
            out = h1.clone()
            out.index_add_(0, tok_ids_ref.long(), Dn_g * wts_ref.to(dtype).unsqueeze(-1))
            return out

        def _run_cutlass_grouped():
            h1 = _attn_block(x, use_triton_fa=True)
            hn = _rmsnorm_and_route(h1)
            X_g = hn[tok_ids_ref.long()].contiguous()
            Up_g = torch.empty((B_tok * top_k, N_moe), device="cuda", dtype=dtype)
            cg_ext.cutlass_grouped_gemm_forward(
                X_g, W_up_kn, Up_g, offsets_ref, offsets_list,
                cg_probs, cg_ptrs, cg_lds, cg_ws,
            )
            Up_g = F.silu(Up_g)
            Dn_g = torch.empty((B_tok * top_k, K), device="cuda", dtype=dtype)
            cg_ext.cutlass_grouped_gemm_forward(
                Up_g, W_dn_kn, Dn_g, offsets_ref, offsets_list,
                cg_probs, cg_ptrs, cg_lds, cg_ws,
            )
            out = h1.clone()
            out.index_add_(0, tok_ids_ref.long(), Dn_g * wts_ref.to(dtype).unsqueeze(-1))
            return out

        def _make_hb_fn(thresh: int):
            def _fn():
                h1 = _attn_block(x, use_triton_fa=True)
                hn = _rmsnorm_and_route(h1)
                fn = hb_ext.hb_moe_hybrid_forward_fp16 if use_fp16 else hb_ext.hb_moe_hybrid_forward_fp32
                w_up = W_up_nk if use_fp16 else W_up_kn
                w_dn = W_dn_nk if use_fp16 else W_dn_kn
                up_slots = fn(
                    hn, w_up, offsets_ref, tok_ids_ref, wts_ref,
                    B_tok * top_k, thresh, True, pack_up, small_exp, large_exp,
                )
                act_slots = F.silu(up_slots)
                moe_delta = fn(
                    act_slots, w_dn, offsets_ref, tok_ids_ref, wts_ref,
                    B_tok, thresh, False, pack_dn, small_exp, large_exp,
                )
                return h1 + moe_delta
            return _fn

        def _run_hb_band_fp32():
            h1 = _attn_block(x, use_triton_fa=True)
            hn = _rmsnorm_and_route(h1)
            up_slots = hb_ext.hb_moe_guarded_band_forward_fp32(
                hn, W_up_kn, offsets_ref, tok_ids_ref, wts_ref,
                B_tok * top_k, m_crit_hat, True, pack_up, small_exp, band_exp, large_exp,
            )
            act_slots = F.silu(up_slots)
            moe_delta = hb_ext.hb_moe_guarded_band_forward_fp32(
                act_slots, W_dn_kn, offsets_ref, tok_ids_ref, wts_ref,
                B_tok, m_crit_hat, False, pack_dn, small_exp, band_exp, large_exp,
            )
            return h1 + moe_delta

        _run_hb_unp = _make_hb_fn(10**9)
        _run_hb_all = _make_hb_fn(0)
        _run_hb_gui = _make_hb_fn(m_crit_hat)
        _run_hb_u64 = _make_hb_fn(-1) if use_fp16 else None
        _run_hb_band = _run_hb_band_fp32 if (not use_fp16) else None

        y_py = _run_pytorch_loop()
        y_tr = _run_triton_or_cublas_per_expert()
        y_hu = _run_hb_unp()
        y_ha = _run_hb_all()
        y_hb = _run_hb_gui()
        y_u64 = _run_hb_u64() if _run_hb_u64 is not None else None
        y_band = _run_hb_band() if _run_hb_band is not None else None
        torch.cuda.synchronize()
        err_tr = float((y_tr.float() - y_py.float()).abs().max())
        err_hb = float((y_hb.float() - y_py.float()).abs().max())
        err_hu = float((y_hu.float() - y_py.float()).abs().max())
        err_ha = float((y_ha.float() - y_py.float()).abs().max())
        err_u64 = float((y_u64.float() - y_py.float()).abs().max()) if y_u64 is not None else None
        err_band = float((y_band.float() - y_py.float()).abs().max()) if y_band is not None else None

        cg_ok = cg_ext is not None
        err_cg = None
        if cg_ok:
            try:
                y_cg = _run_cutlass_grouped()
                torch.cuda.synchronize()
                err_cg = float((y_cg.float() - y_py.float()).abs().max())
            except Exception as exc:
                cg_ok = False
                cg_err = str(exc)[:300]

        def _pack_stats(fn, extra_err=None):
            w = _bench_warm(fn, warmup=5, rep=25)
            c = _bench_cold(fn, l2_flush_buf, warmup=3, rep=12)
            res = {
                "warm_ms": w["median_ms"],
                "warm_mean_ms": w["mean_ms"],
                "warm_std_ms": w["std_ms"],
                "warm_iqr_ms": w["iqr_ms"],
                "warm_samples_ms": w["samples_ms"],
                "cold_ms": c["median_ms"],
                "cold_std_ms": c["std_ms"],
                "cold_iqr_ms": c["iqr_ms"],
                "cold_samples_ms": c["samples_ms"],
            }
            if extra_err is not None:
                res["max_abs_err"] = extra_err
            return res

        gb_key = "triton_grouped_moe" if has_triton_grouped else "per_expert_cublas_fp32"
        row_obj = {
            "B_tok": B_tok,
            "expert_counts": [int(c) for c in counts.tolist()],
            "m_crit_hat": m_crit_hat,
            "grouped_baseline_kind": gb_key,
            "pytorch_eager_loop": _pack_stats(_run_pytorch_loop),
            gb_key: _pack_stats(_run_triton_or_cublas_per_expert, err_tr),
            "hb_always_unpacked": _pack_stats(_run_hb_unp, err_hu),
            "hb_always_hb": _pack_stats(_run_hb_all, err_ha),
            "hb_guided_hybrid": _pack_stats(_run_hb_gui, err_hb),
        }
        if _run_hb_band is not None:
            row_obj["hb_guarded_band"] = _pack_stats(_run_hb_band, err_band)
        if _run_hb_u64 is not None:
            row_obj["hb_unpacked_64x64"] = _pack_stats(_run_hb_u64, err_u64)
        if cg_ok:
            row_obj["cutlass_grouped_moe"] = _pack_stats(_run_cutlass_grouped, err_cg)
        else:
            row_obj["cutlass_grouped_moe"] = {"available": False, "error": cg_err}
        rows.append(row_obj)

    def _compute_suite_cis(sub_rows):
        out_ci = {}
        gb_k = sub_rows[0]["grouped_baseline_kind"]
        cand_keys = [("grouped_baseline", gb_k), ("pytorch_eager", "pytorch_eager_loop"), ("always_unpacked", "hb_always_unpacked"), ("always_hb", "hb_always_hb")]
        has_band = all("warm_samples_ms" in r.get("hb_guarded_band", {}) for r in sub_rows)
        has_u64 = all("warm_samples_ms" in r.get("hb_unpacked_64x64", {}) for r in sub_rows)
        has_cg = all("warm_samples_ms" in r.get("cutlass_grouped_moe", {}) for r in sub_rows)
        if has_band:
            cand_keys.append(("guarded_band", "hb_guarded_band"))
        if has_u64:
            cand_keys.append(("unpacked_64x64", "hb_unpacked_64x64"))
        if has_cg:
            cand_keys.append(("cutlass_grouped", "cutlass_grouped_moe"))
        for alias, key in cand_keys:
            out_ci[f"guided_vs_{alias}_warm"] = _bootstrap_geomean_ci(
                [r[key]["warm_samples_ms"] for r in sub_rows],
                [r["hb_guided_hybrid"]["warm_samples_ms"] for r in sub_rows],
            )
            out_ci[f"guided_vs_{alias}_cold"] = _bootstrap_geomean_ci(
                [r[key]["cold_samples_ms"] for r in sub_rows],
                [r["hb_guided_hybrid"]["cold_samples_ms"] for r in sub_rows],
            )
        if has_band:
            band_cands = [
                ("grouped_baseline", gb_k),
                ("pytorch_eager", "pytorch_eager_loop"),
                ("always_unpacked", "hb_always_unpacked"),
                ("always_hb", "hb_always_hb"),
                ("guided_hybrid", "hb_guided_hybrid"),
            ]
            if has_cg:
                band_cands.append(("cutlass_grouped", "cutlass_grouped_moe"))
            for alias, key in band_cands:
                out_ci[f"guarded_band_vs_{alias}_warm"] = _bootstrap_geomean_ci(
                    [r[key]["warm_samples_ms"] for r in sub_rows],
                    [r["hb_guarded_band"]["warm_samples_ms"] for r in sub_rows],
                )
                out_ci[f"guarded_band_vs_{alias}_cold"] = _bootstrap_geomean_ci(
                    [r[key]["cold_samples_ms"] for r in sub_rows],
                    [r["hb_guarded_band"]["cold_samples_ms"] for r in sub_rows],
                )
        return out_ci

    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    rows_ge64 = [r for r in rows if r["B_tok"] >= 64]
    return {
        "available": True,
        "precision": "fp16" if use_fp16 else "fp32",
        "m_crit_hat": m_crit_hat,
        "grouped_baseline_kind": "triton_grouped_moe" if has_triton_grouped else "per_expert_cublas_fp32",
        "cutlass_grouped_available": all("warm_samples_ms" in r.get("cutlass_grouped_moe", {}) for r in rows),
        "cutlass_grouped_error": cg_err,
        "point_set_ge64": [r["B_tok"] for r in rows_ge64],
        "point_set_all": [r["B_tok"] for r in rows],
        "summary_geomeans_ge64": _compute_suite_cis(rows_ge64),
        "summary_geomeans_all": _compute_suite_cis(rows),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/prod_baselines.json")
    ap.add_argument("--sec6-only", action="store_true", help="Run CUTLASS GEMM stats + Exp 8 E2E MoE with ablations & CUTLASS grouped GEMM")
    ap.add_argument("--rev2-only", action="store_true", help="Run cuDNN conv baselines + FP32 3-GPU Exp 8 + FP16 Unpacked-64x64 MoE ablation")
    ap.add_argument("--rev3-all", action="store_true", help="Single-session full rev3 production baseline suite")
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    sm_major, sm_minor = props.major, props.minor
    sm_arch = f"sm_{sm_major}{sm_minor}" + ("a" if sm_major == 9 and sm_minor == 0 else "")
    l2_flush_buf = torch.ones((96 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")

    print(
        f"[prod_bench] Running production baselines on {props.name} ({sm_arch}), "
        f"PyTorch={torch.__version__}, Triton={HAS_TRITON}, "
        f"sec6_only={args.sec6_only}, rev2_only={args.rev2_only}, rev3_all={args.rev3_all}"
    )
    if args.rev3_all:
        fp32_mc = 47 if sm_major == 7 else (202 if sm_major == 8 else 114)
        out = {
            "device_name": props.name,
            "sm_arch": sm_arch,
            "torch_version": torch.__version__,
            "triton_available": HAS_TRITON,
            "gemm": run_gemm_baselines(sm_arch, sm_major, l2_flush_buf),
            "attention": run_attention_baselines(sm_major, l2_flush_buf),
            "w4a16": run_w4a16_baselines(sm_major, l2_flush_buf),
            "cudnn_conv_baselines": run_cudnn_conv_baselines(sm_arch, sm_major, l2_flush_buf),
            "exp8_e2e_fp32": run_exp8_e2e_decoder_moe(sm_major, l2_flush_buf, force_fp32=True, m_crit_override=fp32_mc),
            "exp8_e2e_fp16": run_exp8_e2e_decoder_moe(sm_major, l2_flush_buf, force_fp32=False) if sm_major >= 8 else None,
        }
    elif args.rev2_only:
        fp32_mc = 47 if sm_major == 7 else (202 if sm_major == 8 else 114)
        out = {
            "device_name": props.name,
            "sm_arch": sm_arch,
            "torch_version": torch.__version__,
            "triton_available": HAS_TRITON,
            "cudnn_conv_baselines": run_cudnn_conv_baselines(sm_arch, sm_major, l2_flush_buf),
            "exp8_e2e_fp32": run_exp8_e2e_decoder_moe(sm_major, l2_flush_buf, force_fp32=True, m_crit_override=fp32_mc),
            "exp8_e2e_fp16_with_u64": run_exp8_e2e_decoder_moe(sm_major, l2_flush_buf, force_fp32=False) if sm_major >= 8 else None,
        }
    elif args.sec6_only:
        cutlass_gemm = _run_cutlass_gemm(sm_arch, [1024, 2048, 4096, 8192])
        exp8 = run_exp8_e2e_decoder_moe(sm_major, l2_flush_buf)
        out = {
            "device_name": props.name,
            "sm_arch": sm_arch,
            "torch_version": torch.__version__,
            "triton_available": HAS_TRITON,
            "cutlass_gemm": cutlass_gemm,
            "exp8_e2e_decoder_moe": exp8,
        }
    else:
        out = {
            "device_name": props.name,
            "sm_arch": sm_arch,
            "torch_version": torch.__version__,
            "triton_available": HAS_TRITON,
            "gemm": run_gemm_baselines(sm_arch, sm_major, l2_flush_buf),
            "attention": run_attention_baselines(sm_major, l2_flush_buf),
            "w4a16": run_w4a16_baselines(sm_major, l2_flush_buf),
            "exp8_e2e_decoder_moe": run_exp8_e2e_decoder_moe(sm_major, l2_flush_buf),
        }

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[prod_bench] Wrote production baselines to {args.out}")


if __name__ == "__main__":
    main()
