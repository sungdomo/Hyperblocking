#!/usr/bin/env python3
"""
Standalone Modal benchmark for Option E (v2):
  Shared-X + Split-K Tensor-Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
  W4A16 1 KB Coupled Capsule GEMV/GEMM kernel vs. matched Tensor-Core Separate W+S
  baseline, scalar SIMT capsule kernel (`hb_gen_w4a16_capsule_gemv_kernel`),
  and PyTorch `torch._weight_int4pack_mm` (g32, bfloat16) on A100 (sm_80) and H100 (sm_90).

Uses the exact same `GenInt4Capsule1024` layout (`sim/hb_compiler.py`) and
back-to-back stream cold-L2 96 MiB flush protocol as Exp 3 / Table 12 (`tab:app_w4a16`).

Usage:
  modal run sim/bench_optionE_tc_capsule_modal.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "hyperblocking-optione-tc-capsule"
ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT_DIR / "sim" / "optionE_tc_capsule.json"

IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install("numpy", "packaging", "setuptools", "wheel")
    .run_commands(
        "pip install --upgrade --index-url https://download.pytorch.org/whl/cu126 torch",
    )
)

app = modal.App(APP_NAME)

CUDA_SRC = r'''
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

struct alignas(16) GenInt4Capsule1024 {
  uint32_t w[224];   // 896 B: 8 rows x 7 groups x 4 uint32 (8 INT4/word)
  uint16_t s[56];    // 112 B: 8 rows x 7 FP16 scales
  uint16_t pad[8];   //  16 B: row-alignment slack
};
static_assert(sizeof(GenInt4Capsule1024) == 1024, "Capsule must be 1024 B");

static constexpr int SPLIT_K = 8;

extern "C" void pack_w4a16_capsules_host(
    const uint32_t* W_sep,
    const uint16_t* S_sep,
    GenInt4Capsule1024* caps,
    int M,
    int D) {
  const int words_per_row = D / 8;
  const int groups_per_row = D / 32;
  const int num_m_caps = M / 8;
  const int num_k_caps = (D + 223) / 224;
  for (int mc = 0; mc < num_m_caps; ++mc) {
    for (int kc = 0; kc < num_k_caps; ++kc) {
      GenInt4Capsule1024& cap = caps[static_cast<size_t>(mc) * num_k_caps + kc];
      std::memset(&cap, 0, sizeof(cap));
      for (int r = 0; r < 8; ++r) {
        int row = mc * 8 + r;
        for (int lg = 0; lg < 7; ++lg) {
          int gg = kc * 7 + lg;
          if (gg < groups_per_row) {
            cap.s[r * 7 + lg] = S_sep[static_cast<size_t>(row) * groups_per_row + gg];
            for (int w = 0; w < 4; ++w) {
              cap.w[(r * 7 + lg) * 4 + w] =
                  W_sep[static_cast<size_t>(row) * words_per_row + gg * 4 + w];
            }
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
  uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ uint32_t deq_pair_to_h2(uint32_t pk, int bit_off, __half2 sc2) {
  const uint32_t u0 = (pk >> bit_off) & 0xFu;
  const uint32_t u1 = (pk >> (bit_off + 4)) & 0xFu;
  const uint32_t bits = 0x64006400u | u0 | (u1 << 16);
  const __half2 bias = __float2half2_rn(1032.0f);
  const __half2 h = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&bits), bias), sc2);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

// Kernel 1: Shared-X + Split-K Tensor-Core mma.sync.m16n8k16 reading
// GenInt4Capsule1024 with 2-stage cp.async double-buffering (skipping 16 B slack).
// Grid: (N_out / 32, SPLIT_K), Block: 128 threads (4 warps; warp w owns 8 rows).
__global__ void tc_w4a16_capsule_kernel(
    const GenInt4Capsule1024* __restrict__ caps,
    const __half* __restrict__ X,
    float* __restrict__ Y,
    int M_batch,
    int N_out,
    int D) {
  __shared__ alignas(16) __half smem_x[16][224];
  __shared__ alignas(16) uint4 smem_cap[4][2][64];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int mc = blockIdx.x * 4 + warp_id;
  const int base_n = mc * 8;

  const int num_k_caps = (D + 223) / 224;
  const int kc_per = (num_k_caps + SPLIT_K - 1) / SPLIT_K;
  const int kc_beg = blockIdx.y * kc_per;
  const int kc_end = (kc_beg + kc_per < num_k_caps) ? (kc_beg + kc_per) : num_k_caps;
  if (kc_beg >= kc_end) return;

  const int groups_per_row = D / 32;
  const GenInt4Capsule1024* row_caps = caps + static_cast<size_t>(mc) * num_k_caps;
  const int my_iters = kc_end - kc_beg;

  auto issue_load = [&](int kc, int stage) {
    if (base_n < N_out) {
      const uint4* gptr = reinterpret_cast<const uint4*>(&row_caps[kc]);
      cp_async_cg_16b(&smem_cap[warp_id][stage][lane], gptr + lane);
      if (lane + 32 < 63) {
        cp_async_cg_16b(&smem_cap[warp_id][stage][lane + 32], gptr + lane + 32);
      }
    }
    cp_async_commit();
  };

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  issue_load(kc_beg, 0);
  if (my_iters > 1) {
    issue_load(kc_beg + 1, 1);
  }

  const int bit_off = tid4 * 8;
  const bool row0_ok = (gid < M_batch);
  const bool row1_ok = (gid + 8 < M_batch);
  const int total_h2 = M_batch * 112;

  for (int it = 0; it < my_iters; ++it) {
    const int kc = kc_beg + it;
    const int stage = it & 1;

    // Cooperatively load X[0..M_batch-1, kc*224 .. min(D, kc*224+224)] into smem_x
    for (int idx = tid; idx < total_h2; idx += 128) {
      int r = idx / 112;
      int c2 = idx - r * 112;
      int k = kc * 224 + c2 * 2;
      uint32_t v = 0u;
      if (k < D) {
        v = *reinterpret_cast<const uint32_t*>(&X[static_cast<size_t>(r) * D + k]);
      }
      *reinterpret_cast<uint32_t*>(&smem_x[r][c2 * 2]) = v;
    }

    if (it + 1 < my_iters) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (base_n < N_out) {
      const GenInt4Capsule1024* cap_s =
          reinterpret_cast<const GenInt4Capsule1024*>(smem_cap[warp_id][stage]);
      #pragma unroll
      for (int lg = 0; lg < 7; ++lg) {
        const int gg = kc * 7 + lg;
        if (gg < groups_per_row) {
          const __half sc_h = __ushort_as_half(cap_s->s[gid * 7 + lg]);
          const __half2 sc2 = __half2half2(sc_h);
          const uint4 wv = *reinterpret_cast<const uint4*>(&cap_s->w[(gid * 7 + lg) * 4]);
          const int c0 = lg * 32;

          uint32_t a[4] = {0u, 0u, 0u, 0u};
          if (row0_ok) {
            a[0] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + tid4 * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + tid4 * 2 + 8]);
          }
          if (row1_ok) {
            a[1] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + tid4 * 2]);
            a[3] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + tid4 * 2 + 8]);
          }
          uint32_t b[2] = {
              deq_pair_to_h2(wv.x, bit_off, sc2),
              deq_pair_to_h2(wv.y, bit_off, sc2),
          };
          mma_m16n8k16_f32(acc, a, b);

          uint32_t a2[4] = {0u, 0u, 0u, 0u};
          if (row0_ok) {
            a2[0] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + 16 + tid4 * 2]);
            a2[2] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + 16 + tid4 * 2 + 8]);
          }
          if (row1_ok) {
            a2[1] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + 16 + tid4 * 2]);
            a2[3] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + 16 + tid4 * 2 + 8]);
          }
          uint32_t b2[2] = {
              deq_pair_to_h2(wv.z, bit_off, sc2),
              deq_pair_to_h2(wv.w, bit_off, sc2),
          };
          mma_m16n8k16_f32(acc, a2, b2);
        }
      }
    }

    __syncthreads();
    if (it + 2 < my_iters) {
      issue_load(kc + 2, stage);
    }
  }

  if (base_n < N_out) {
    if (row0_ok) {
      atomicAdd(&Y[static_cast<size_t>(gid) * N_out + base_n + tid4 * 2], acc[0]);
      atomicAdd(&Y[static_cast<size_t>(gid) * N_out + base_n + tid4 * 2 + 1], acc[1]);
    }
    if (row1_ok) {
      atomicAdd(&Y[static_cast<size_t>(gid + 8) * N_out + base_n + tid4 * 2], acc[2]);
      atomicAdd(&Y[static_cast<size_t>(gid + 8) * N_out + base_n + tid4 * 2 + 1], acc[3]);
    }
  }
}

// Kernel 2: Matched Shared-X + Split-K Tensor-Core baseline reading separate
// row-major W_sep[N_out, D/8] and S_sep[N_out, D/32].
__global__ void tc_w4a16_separate_kernel(
    const uint32_t* __restrict__ W_sep,
    const uint16_t* __restrict__ S_sep,
    const __half* __restrict__ X,
    float* __restrict__ Y,
    int M_batch,
    int N_out,
    int D) {
  __shared__ alignas(16) __half smem_x[16][224];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int mc = blockIdx.x * 4 + warp_id;
  const int base_n = mc * 8;

  const int num_k_caps = (D + 223) / 224;
  const int kc_per = (num_k_caps + SPLIT_K - 1) / SPLIT_K;
  const int kc_beg = blockIdx.y * kc_per;
  const int kc_end = (kc_beg + kc_per < num_k_caps) ? (kc_beg + kc_per) : num_k_caps;
  if (kc_beg >= kc_end) return;

  const int groups_per_row = D / 32;
  const int words_per_row = D / 8;
  const int w_row = base_n + gid;
  const int bit_off = tid4 * 8;
  const bool row0_ok = (gid < M_batch);
  const bool row1_ok = (gid + 8 < M_batch);
  const int total_h2 = M_batch * 112;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int kc = kc_beg; kc < kc_end; ++kc) {
    for (int idx = tid; idx < total_h2; idx += 128) {
      int r = idx / 112;
      int c2 = idx - r * 112;
      int k = kc * 224 + c2 * 2;
      uint32_t v = 0u;
      if (k < D) {
        v = *reinterpret_cast<const uint32_t*>(&X[static_cast<size_t>(r) * D + k]);
      }
      *reinterpret_cast<uint32_t*>(&smem_x[r][c2 * 2]) = v;
    }
    __syncthreads();

    if (base_n < N_out) {
      #pragma unroll
      for (int lg = 0; lg < 7; ++lg) {
        const int gg = kc * 7 + lg;
        if (gg < groups_per_row) {
          const __half sc_h = __ushort_as_half(S_sep[static_cast<size_t>(w_row) * groups_per_row + gg]);
          const __half2 sc2 = __half2half2(sc_h);
          const uint4 wv = *reinterpret_cast<const uint4*>(
              &W_sep[static_cast<size_t>(w_row) * words_per_row + gg * 4]);
          const int c0 = lg * 32;

          uint32_t a[4] = {0u, 0u, 0u, 0u};
          if (row0_ok) {
            a[0] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + tid4 * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + tid4 * 2 + 8]);
          }
          if (row1_ok) {
            a[1] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + tid4 * 2]);
            a[3] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + tid4 * 2 + 8]);
          }
          uint32_t b[2] = {
              deq_pair_to_h2(wv.x, bit_off, sc2),
              deq_pair_to_h2(wv.y, bit_off, sc2),
          };
          mma_m16n8k16_f32(acc, a, b);

          uint32_t a2[4] = {0u, 0u, 0u, 0u};
          if (row0_ok) {
            a2[0] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + 16 + tid4 * 2]);
            a2[2] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + 16 + tid4 * 2 + 8]);
          }
          if (row1_ok) {
            a2[1] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + 16 + tid4 * 2]);
            a2[3] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + 16 + tid4 * 2 + 8]);
          }
          uint32_t b2[2] = {
              deq_pair_to_h2(wv.z, bit_off, sc2),
              deq_pair_to_h2(wv.w, bit_off, sc2),
          };
          mma_m16n8k16_f32(acc, a2, b2);
        }
      }
    }
    __syncthreads();
  }

  if (base_n < N_out) {
    if (row0_ok) {
      atomicAdd(&Y[static_cast<size_t>(gid) * N_out + base_n + tid4 * 2], acc[0]);
      atomicAdd(&Y[static_cast<size_t>(gid) * N_out + base_n + tid4 * 2 + 1], acc[1]);
    }
    if (row1_ok) {
      atomicAdd(&Y[static_cast<size_t>(gid + 8) * N_out + base_n + tid4 * 2], acc[2]);
      atomicAdd(&Y[static_cast<size_t>(gid + 8) * N_out + base_n + tid4 * 2 + 1], acc[3]);
    }
  }
}

// Kernel 2b: Matched Shared-X + Split-K + 2-stage cp.async Tensor-Core baseline
// reading separate row-major W_sep[N_out, D/8] and S_sep[N_out, D/32].
__global__ void tc_w4a16_separate_cpasync_kernel(
    const uint32_t* __restrict__ W_sep,
    const uint16_t* __restrict__ S_sep,
    const __half* __restrict__ X,
    float* __restrict__ Y,
    int M_batch,
    int N_out,
    int D) {
  __shared__ alignas(16) __half smem_x[16][224];
  __shared__ alignas(16) uint4 smem_w[4][2][56];
  __shared__ alignas(16) uint16_t smem_s[4][2][56];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int mc = blockIdx.x * 4 + warp_id;
  const int base_n = mc * 8;

  const int num_k_caps = (D + 223) / 224;
  const int kc_per = (num_k_caps + SPLIT_K - 1) / SPLIT_K;
  const int kc_beg = blockIdx.y * kc_per;
  const int kc_end = (kc_beg + kc_per < num_k_caps) ? (kc_beg + kc_per) : num_k_caps;
  if (kc_beg >= kc_end) return;

  const int groups_per_row = D / 32;
  const int words_per_row = D / 8;
  const int my_iters = kc_end - kc_beg;

  auto issue_load = [&](int kc, int stage) {
    if (base_n < N_out) {
      int c0 = lane;
      int r0 = c0 / 7;
      int lg0 = c0 - r0 * 7;
      int gg0 = kc * 7 + lg0;
      if (base_n + r0 < N_out && gg0 < groups_per_row) {
        cp_async_cg_16b(
            &smem_w[warp_id][stage][c0],
            &W_sep[static_cast<size_t>(base_n + r0) * words_per_row + gg0 * 4]);
        smem_s[warp_id][stage][c0] =
            S_sep[static_cast<size_t>(base_n + r0) * groups_per_row + gg0];
      }
      int c1 = lane + 32;
      if (c1 < 56) {
        int r1 = c1 / 7;
        int lg1 = c1 - r1 * 7;
        int gg1 = kc * 7 + lg1;
        if (base_n + r1 < N_out && gg1 < groups_per_row) {
          cp_async_cg_16b(
              &smem_w[warp_id][stage][c1],
              &W_sep[static_cast<size_t>(base_n + r1) * words_per_row + gg1 * 4]);
          smem_s[warp_id][stage][c1] =
              S_sep[static_cast<size_t>(base_n + r1) * groups_per_row + gg1];
        }
      }
    }
    cp_async_commit();
  };

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  issue_load(kc_beg, 0);
  if (my_iters > 1) {
    issue_load(kc_beg + 1, 1);
  }

  const int bit_off = tid4 * 8;
  const bool row0_ok = (gid < M_batch);
  const bool row1_ok = (gid + 8 < M_batch);
  const int total_h2 = M_batch * 112;

  for (int it = 0; it < my_iters; ++it) {
    const int kc = kc_beg + it;
    const int stage = it & 1;

    for (int idx = tid; idx < total_h2; idx += 128) {
      int r = idx / 112;
      int c2 = idx - r * 112;
      int k = kc * 224 + c2 * 2;
      uint32_t v = 0u;
      if (k < D) {
        v = *reinterpret_cast<const uint32_t*>(&X[static_cast<size_t>(r) * D + k]);
      }
      *reinterpret_cast<uint32_t*>(&smem_x[r][c2 * 2]) = v;
    }

    if (it + 1 < my_iters) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (base_n < N_out) {
      #pragma unroll
      for (int lg = 0; lg < 7; ++lg) {
        const int gg = kc * 7 + lg;
        if (gg < groups_per_row) {
          const __half sc_h = __ushort_as_half(smem_s[warp_id][stage][gid * 7 + lg]);
          const __half2 sc2 = __half2half2(sc_h);
          const uint4 wv = smem_w[warp_id][stage][gid * 7 + lg];
          const int c0 = lg * 32;

          uint32_t a[4] = {0u, 0u, 0u, 0u};
          if (row0_ok) {
            a[0] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + tid4 * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + tid4 * 2 + 8]);
          }
          if (row1_ok) {
            a[1] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + tid4 * 2]);
            a[3] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + tid4 * 2 + 8]);
          }
          uint32_t b[2] = {
              deq_pair_to_h2(wv.x, bit_off, sc2),
              deq_pair_to_h2(wv.y, bit_off, sc2),
          };
          mma_m16n8k16_f32(acc, a, b);

          uint32_t a2[4] = {0u, 0u, 0u, 0u};
          if (row0_ok) {
            a2[0] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + 16 + tid4 * 2]);
            a2[2] = *reinterpret_cast<const uint32_t*>(&smem_x[gid][c0 + 16 + tid4 * 2 + 8]);
          }
          if (row1_ok) {
            a2[1] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + 16 + tid4 * 2]);
            a2[3] = *reinterpret_cast<const uint32_t*>(&smem_x[gid + 8][c0 + 16 + tid4 * 2 + 8]);
          }
          uint32_t b2[2] = {
              deq_pair_to_h2(wv.z, bit_off, sc2),
              deq_pair_to_h2(wv.w, bit_off, sc2),
          };
          mma_m16n8k16_f32(acc, a2, b2);
        }
      }
    }

    __syncthreads();
    if (it + 2 < my_iters) {
      issue_load(kc + 2, stage);
    }
  }

  if (base_n < N_out) {
    if (row0_ok) {
      atomicAdd(&Y[static_cast<size_t>(gid) * N_out + base_n + tid4 * 2], acc[0]);
      atomicAdd(&Y[static_cast<size_t>(gid) * N_out + base_n + tid4 * 2 + 1], acc[1]);
    }
    if (row1_ok) {
      atomicAdd(&Y[static_cast<size_t>(gid + 8) * N_out + base_n + tid4 * 2], acc[2]);
      atomicAdd(&Y[static_cast<size_t>(gid + 8) * N_out + base_n + tid4 * 2 + 1], acc[3]);
    }
  }
}

// Kernel 3: Exact copy of emitted scalar SIMT capsule GEMV (M=1).
__global__ void scalar_w4a16_capsule_kernel(
    const GenInt4Capsule1024* __restrict__ caps,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int D) {
  __shared__ float smem_row[8][4];
  const int mc = blockIdx.x, base_row = mc * 8;
  if (base_row >= M) return;
  const int tid = threadIdx.x;
  const int num_k_caps = (D + 223) / 224, groups_per_row = D / 32;
  if (tid < 8) {
    for (int w = 0; w < 4; ++w) smem_row[tid][w] = 0.0f;
  }
  __syncthreads();

  float my_sum = 0.0f;
  int r_id = tid / 28, rem = tid % 28, lg = rem >> 2, w = rem & 3;
  for (int kc = 0; kc < num_k_caps; ++kc) {
    const GenInt4Capsule1024& cap = caps[static_cast<size_t>(mc) * num_k_caps + kc];
    if (tid < 224) {
      int gg = kc * 7 + lg;
      if (gg < groups_per_row) {
        uint32_t pk = cap.w[tid];
        float sc = __half2float(__ushort_as_half(cap.s[r_id * 7 + lg]));
        int k0 = gg * 32 + w * 8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
          my_sum = fmaf(static_cast<float>(q) * sc, X[k0 + e], my_sum);
        }
      }
    }
  }
  if (tid < 224) atomicAdd(&smem_row[r_id][rem & 3], my_sum);
  __syncthreads();
  if (tid < 8 && (base_row + tid) < M) {
    Y[base_row + tid] = smem_row[tid][0] + smem_row[tid][1] + smem_row[tid][2] + smem_row[tid][3];
  }
}

extern "C" void launch_tc_capsule(
    const void* caps, const void* X_h, void* Y_f, int M_batch, int N_out, int D) {
  cudaMemsetAsync(Y_f, 0, static_cast<size_t>(M_batch) * N_out * sizeof(float));
  dim3 grid((N_out + 31) / 32, SPLIT_K);
  tc_w4a16_capsule_kernel<<<grid, 128>>>(
      reinterpret_cast<const GenInt4Capsule1024*>(caps),
      reinterpret_cast<const __half*>(X_h),
      reinterpret_cast<float*>(Y_f),
      M_batch, N_out, D);
}

extern "C" void launch_tc_separate(
    const void* W_sep, const void* S_sep, const void* X_h, void* Y_f, int M_batch, int N_out, int D) {
  cudaMemsetAsync(Y_f, 0, static_cast<size_t>(M_batch) * N_out * sizeof(float));
  dim3 grid((N_out + 31) / 32, SPLIT_K);
  tc_w4a16_separate_kernel<<<grid, 128>>>(
      reinterpret_cast<const uint32_t*>(W_sep),
      reinterpret_cast<const uint16_t*>(S_sep),
      reinterpret_cast<const __half*>(X_h),
      reinterpret_cast<float*>(Y_f),
      M_batch, N_out, D);
}

extern "C" void launch_tc_separate_cpasync(
    const void* W_sep, const void* S_sep, const void* X_h, void* Y_f, int M_batch, int N_out, int D) {
  cudaMemsetAsync(Y_f, 0, static_cast<size_t>(M_batch) * N_out * sizeof(float));
  dim3 grid((N_out + 31) / 32, SPLIT_K);
  tc_w4a16_separate_cpasync_kernel<<<grid, 128>>>(
      reinterpret_cast<const uint32_t*>(W_sep),
      reinterpret_cast<const uint16_t*>(S_sep),
      reinterpret_cast<const __half*>(X_h),
      reinterpret_cast<float*>(Y_f),
      M_batch, N_out, D);
}

extern "C" void launch_scalar_capsule(
    const void* caps, const void* X_f, void* Y_f, int N_out, int D) {
  scalar_w4a16_capsule_kernel<<<N_out / 8, 256>>>(
      reinterpret_cast<const GenInt4Capsule1024*>(caps),
      reinterpret_cast<const float*>(X_f),
      reinterpret_cast<float*>(Y_f),
      N_out, D);
}
'''


def _run_on_gpu() -> str:
    import ctypes
    import re
    import statistics
    import subprocess
    import torch

    cap = torch.cuda.get_device_capability(0)
    sm_tag = f"sm_{cap[0]}{cap[1]}"
    cu_path = Path("/tmp/optE_tc_capsule.cu")
    so_path = Path("/tmp/optE_tc_capsule.so")
    cu_path.write_text(CUDA_SRC, encoding="utf-8")

    comp = subprocess.run(
        ["nvcc", "-O3", f"-arch={sm_tag}", "--shared", "-Xcompiler", "-fPIC",
         str(cu_path), "-o", str(so_path)],
        capture_output=True, text=True, check=False,
    )
    if comp.returncode != 0:
        return json.dumps({
            "device_name": torch.cuda.get_device_name(0),
            "sm_arch": sm_tag,
            "compile_rc": comp.returncode,
            "compile_stderr": comp.stderr[-4000:],
        })

    # SASS & register summary (match mangled C++ names!)
    sass_proc = subprocess.run(
        ["cuobjdump", "--dump-sass", "--dump-resource-usage", str(so_path)],
        capture_output=True, text=True, check=False,
    )
    sass_txt = sass_proc.stdout
    sass_summary = {}
    for kname in (
        "tc_w4a16_capsule_kernel",
        "tc_w4a16_separate_kernel",
        "tc_w4a16_separate_cpasync_kernel",
        "scalar_w4a16_capsule_kernel",
    ):
        m_reg = re.search(rf"Function\s+\S*{kname}\S*:.*?REG:(\d+).*?STACK:(\d+).*?SHARED:(\d+)", sass_txt, re.S)
        m_fn = re.search(rf"Function\s*:\s*\S*{kname}\S*", sass_txt)
        blk = ""
        if m_fn:
            start = m_fn.start()
            m_nxt = re.search(r"Function\s*:", sass_txt[m_fn.end():])
            end = m_fn.end() + m_nxt.start() if m_nxt else len(sass_txt)
            blk = sass_txt[start:end]
        sass_summary[kname] = {
            "registers": int(m_reg.group(1)) if m_reg else None,
            "stack": int(m_reg.group(2)) if m_reg else None,
            "shared": int(m_reg.group(3)) if m_reg else None,
            "inst_lines": len(re.findall(r"/\*[0-9a-f]+\*/", blk)),
            "HMMA": len(re.findall(r"\bHMMA\b", blk)),
            "LDGSTS": len(re.findall(r"\bLDGSTS\b", blk)),
            "LOP3": len(re.findall(r"\bLOP3\b", blk)),
        }

    lib = ctypes.CDLL(str(so_path))
    lib.pack_w4a16_capsules_host.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    lib.launch_tc_capsule.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.launch_tc_separate.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.launch_tc_separate_cpasync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.launch_scalar_capsule.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]

    l2_flush = torch.empty(96 * 1024 * 1024 // 4, device="cuda", dtype=torch.int32)

    def bench_cold(fn, warmup: int = 5, reps: int = 25) -> dict:
        for _ in range(warmup):
            l2_flush.zero_()
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            l2_flush.zero_()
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

    # Stream peak (256 MiB D2D copy)
    src_b = torch.randn(64 * 1024 * 1024, device="cuda", dtype=torch.float32)
    dst_b = torch.empty_like(src_b)
    st_pk = bench_cold(lambda: dst_b.copy_(src_b), warmup=3, reps=15)
    stream_peak_gbs = (2.0 * src_b.numel() * 4.0) / (st_pk["median_ms"] * 1e-3) / 1e9
    del src_b, dst_b

    has_int4pack = hasattr(torch, "_weight_int4pack_mm") and hasattr(torch, "_convert_weight_to_int4pack")
    int4pack_conv = None
    int4pack_probe_results = []

    def _pack_int4(q_int_t: torch.Tensor, s_f16_t: torch.Tensor, nibble_order: str, zp_mode: str):
        D_local = q_int_t.shape[0]
        g_local = D_local // 32
        W_i4_u = (q_int_t + 8).to(torch.int32)
        u_pairs = W_i4_u.view(D_local, D_local // 2, 2)
        if nibble_order == "be":
            W_u8 = ((u_pairs[..., 0] << 4) | u_pairs[..., 1]).to(torch.uint8).cuda().contiguous()
        else:
            W_u8 = (u_pairs[..., 0] | (u_pairs[..., 1] << 4)).to(torch.uint8).cuda().contiguous()
        W_i4_packed = torch._convert_weight_to_int4pack(W_u8, 4)
        s_bf = s_f16_t.cuda().to(torch.bfloat16).T.contiguous()
        sz_bf16 = torch.zeros((g_local, D_local, 2), device="cuda", dtype=torch.bfloat16)
        sz_bf16[..., 0] = s_bf
        if zp_mode == "zero":
            sz_bf16[..., 1] = 0.0
        elif zp_mode == "neg8s":
            sz_bf16[..., 1] = -8.0 * s_bf
        elif zp_mode == "pos8s":
            sz_bf16[..., 1] = 8.0 * s_bf
        return W_i4_packed, sz_bf16

    if has_int4pack:
        torch.manual_seed(0)
        Dp = 64
        gp = Dp // 32
        q_p = torch.randint(-8, 8, (Dp, Dp), dtype=torch.int32)
        s_p = (torch.randn(Dp, gp, dtype=torch.float32) * 0.05).to(torch.float16)
        W_p_deq = (q_p.float().view(Dp, gp, 32) * s_p.float().unsqueeze(-1)).view(Dp, Dp).cuda()
        X_p_bf = (torch.randn(1, Dp, device="cuda", dtype=torch.float32) * 0.1).to(torch.float16).to(torch.bfloat16).contiguous()
        ref_p = torch.matmul(X_p_bf.float(), W_p_deq.T)
        best_err = float("inf")
        best_cfg = None
        for nib in ("be", "le"):
            for zp in ("zero", "neg8s", "pos8s"):
                try:
                    wp_t, sz_t = _pack_int4(q_p, s_p, nib, zp)
                    y_t = torch._weight_int4pack_mm(X_p_bf, wp_t, 32, sz_t)
                    torch.cuda.synchronize()
                    err_t = float((y_t.float() - ref_p).abs().max().item())
                    int4pack_probe_results.append({"nibble_order": nib, "zp_mode": zp, "max_abs_err": err_t})
                    if err_t < best_err:
                        best_err = err_t
                        best_cfg = (nib, zp)
                except Exception as exc:
                    int4pack_probe_results.append({"nibble_order": nib, "zp_mode": zp, "error": str(exc)})
        int4pack_conv = {
            "nibble_order": best_cfg[0] if best_cfg else None,
            "zp_mode": best_cfg[1] if best_cfg else None,
            "probe_max_abs_err": best_err if best_cfg else None,
            "all_probes": int4pack_probe_results,
        }
        del W_p_deq, X_p_bf, ref_p

    rows = []
    for D in (4096, 8192):
        torch.manual_seed(0)
        groups = D // 32
        words = D // 8
        q_int = torch.randint(-8, 8, (D, D), dtype=torch.int32)
        u_int = (q_int + 8).view(D, words, 8)
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        W_sep_cpu = (u_int << shifts).sum(dim=-1).to(torch.int32).contiguous()
        S_f16_cpu = (torch.randn(D, groups, dtype=torch.float32) * 0.05).to(torch.float16).contiguous()
        S_u16_cpu = S_f16_cpu.view(torch.int16).contiguous()

        num_k_caps = (D + 223) // 224
        caps_cpu = torch.zeros((D // 8) * num_k_caps * 1024, dtype=torch.uint8)
        lib.pack_w4a16_capsules_host(
            W_sep_cpu.data_ptr(), S_u16_cpu.data_ptr(), caps_cpu.data_ptr(), D, D
        )

        W_sep_d = W_sep_cpu.cuda()
        S_u16_d = S_u16_cpu.cuda()
        caps_d = caps_cpu.cuda()

        W_deq = (q_int.float().view(D, groups, 32) * S_f16_cpu.float().unsqueeze(-1)).view(D, D).cuda()
        useful_bytes = float(D) * (D / 2.0 + (D / 32.0) * 2.0)

        int4_ready = False
        int4_err = "unavailable"
        if has_int4pack and int4pack_conv and int4pack_conv["nibble_order"] is not None:
            try:
                W_i4_packed, sz_bf16 = _pack_int4(
                    q_int, S_f16_cpu, int4pack_conv["nibble_order"], int4pack_conv["zp_mode"]
                )
                int4_ready = True
            except Exception as exc:
                int4_err = str(exc)

        for M in (1, 16):
            X_f = (torch.randn(M, D, device="cuda", dtype=torch.float32) * 0.1).contiguous()
            X_h = X_f.to(torch.float16).contiguous()
            X_bf = X_h.to(torch.bfloat16).contiguous()
            Y_tc_cap = torch.empty(M, D, device="cuda", dtype=torch.float32)
            Y_tc_sep = torch.empty(M, D, device="cuda", dtype=torch.float32)
            Y_tc_sep_cp = torch.empty(M, D, device="cuda", dtype=torch.float32)
            ref = torch.matmul(X_h.float(), W_deq.T)

            lib.launch_tc_capsule(caps_d.data_ptr(), X_h.data_ptr(), Y_tc_cap.data_ptr(), M, D, D)
            lib.launch_tc_separate(W_sep_d.data_ptr(), S_u16_d.data_ptr(), X_h.data_ptr(), Y_tc_sep.data_ptr(), M, D, D)
            lib.launch_tc_separate_cpasync(W_sep_d.data_ptr(), S_u16_d.data_ptr(), X_h.data_ptr(), Y_tc_sep_cp.data_ptr(), M, D, D)
            torch.cuda.synchronize()

            err_cap = float((Y_tc_cap - ref).abs().max().item())
            err_sep = float((Y_tc_sep - ref).abs().max().item())
            err_sep_cp = float((Y_tc_sep_cp - ref).abs().max().item())

            st_cap = bench_cold(
                lambda: lib.launch_tc_capsule(caps_d.data_ptr(), X_h.data_ptr(), Y_tc_cap.data_ptr(), M, D, D)
            )
            st_sep = bench_cold(
                lambda: lib.launch_tc_separate(W_sep_d.data_ptr(), S_u16_d.data_ptr(), X_h.data_ptr(), Y_tc_sep.data_ptr(), M, D, D)
            )
            st_sep_cp = bench_cold(
                lambda: lib.launch_tc_separate_cpasync(W_sep_d.data_ptr(), S_u16_d.data_ptr(), X_h.data_ptr(), Y_tc_sep_cp.data_ptr(), M, D, D)
            )

            entry = {
                "D": D,
                "M": M,
                "useful_bytes": useful_bytes,
                "tc_capsule": {
                    **st_cap,
                    "gbs": (useful_bytes / (st_cap["median_ms"] * 1e-3)) / 1e9,
                    "pct_peak": 100.0 * ((useful_bytes / (st_cap["median_ms"] * 1e-3)) / 1e9) / stream_peak_gbs,
                    "max_abs_err": err_cap,
                },
                "tc_separate": {
                    **st_sep,
                    "gbs": (useful_bytes / (st_sep["median_ms"] * 1e-3)) / 1e9,
                    "pct_peak": 100.0 * ((useful_bytes / (st_sep["median_ms"] * 1e-3)) / 1e9) / stream_peak_gbs,
                    "max_abs_err": err_sep,
                },
                "tc_separate_cpasync": {
                    **st_sep_cp,
                    "gbs": (useful_bytes / (st_sep_cp["median_ms"] * 1e-3)) / 1e9,
                    "pct_peak": 100.0 * ((useful_bytes / (st_sep_cp["median_ms"] * 1e-3)) / 1e9) / stream_peak_gbs,
                    "max_abs_err": err_sep_cp,
                },
            }

            if M == 1:
                Y_sc = torch.empty(D, device="cuda", dtype=torch.float32)
                lib.launch_scalar_capsule(caps_d.data_ptr(), X_f[0].data_ptr(), Y_sc.data_ptr(), D, D)
                torch.cuda.synchronize()
                st_sc = bench_cold(
                    lambda: lib.launch_scalar_capsule(caps_d.data_ptr(), X_f[0].data_ptr(), Y_sc.data_ptr(), D, D)
                )
                entry["scalar_capsule"] = {
                    **st_sc,
                    "gbs": (useful_bytes / (st_sc["median_ms"] * 1e-3)) / 1e9,
                    "pct_peak": 100.0 * ((useful_bytes / (st_sc["median_ms"] * 1e-3)) / 1e9) / stream_peak_gbs,
                    "max_abs_err": float((Y_sc - ref[0]).abs().max().item()),
                }

            if int4_ready:
                try:
                    Y_i4 = torch._weight_int4pack_mm(X_bf, W_i4_packed, 32, sz_bf16)
                    torch.cuda.synchronize()
                    st_i4 = bench_cold(lambda: torch._weight_int4pack_mm(X_bf, W_i4_packed, 32, sz_bf16))
                    i4_err = float((Y_i4.float() - ref).abs().max().item())
                    assert i4_err < 0.15, f"torch_int4pack_g32 max_abs_err too large: {i4_err} (conv={int4pack_conv})"
                    entry["torch_int4pack_g32"] = {
                        **st_i4,
                        "gbs": (useful_bytes / (st_i4["median_ms"] * 1e-3)) / 1e9,
                        "pct_peak": 100.0 * ((useful_bytes / (st_i4["median_ms"] * 1e-3)) / 1e9) / stream_peak_gbs,
                        "max_abs_err": i4_err,
                    }
                except Exception as exc:
                    entry["torch_int4pack_g32"] = {"error": str(exc)}
            else:
                entry["torch_int4pack_g32"] = {"error": int4_err}

            rows.append(entry)
        del W_sep_d, S_u16_d, caps_d, W_deq
        if int4_ready:
            del W_i4_packed, sz_bf16

    return json.dumps({
        "device_name": torch.cuda.get_device_name(0),
        "sm_arch": sm_tag,
        "torch_version": torch.__version__,
        "split_k": 8,
        "stream_peak_gbs": stream_peak_gbs,
        "int4pack_convention": int4pack_conv,
        "sass": sass_summary,
        "rows": rows,
    }, default=str)


@app.function(gpu="A100-80GB", image=IMAGE, timeout=600)
def run_a100() -> str:
    return _run_on_gpu()


@app.function(gpu="H100", image=IMAGE, timeout=600)
def run_h100() -> str:
    return _run_on_gpu()


@app.local_entrypoint()
def main() -> None:
    a_fut = run_a100.spawn()
    h_fut = run_h100.spawn()
    out = {
        "a100": json.loads(a_fut.get()),
        "h100": json.loads(h_fut.get()),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    for g in ("a100", "h100"):
        d = out[g]
        print(f"\n=== {g.upper()} ({d.get('device_name')}, peak={d.get('stream_peak_gbs', 0):.1f} GB/s) ===")
        if "compile_stderr" in d:
            print("COMPILE ERROR:", d["compile_stderr"])
            continue
        print("SASS:", json.dumps(d.get("sass", {})))
        print("INT4PACK_CONV:", json.dumps(d.get("int4pack_convention", {})))
        for r in d.get("rows", []):
            sc_s = f" | scalar={r['scalar_capsule']['gbs']:.1f} (err={r['scalar_capsule']['max_abs_err']:.2e})" if "scalar_capsule" in r else ""
            i4_s = f" | int4pack={r['torch_int4pack_g32']['gbs']:.1f} (err={r['torch_int4pack_g32']['max_abs_err']:.2e})" if "gbs" in r.get("torch_int4pack_g32", {}) else f" | int4pack_err={r.get('torch_int4pack_g32', {}).get('error')}"
            print(
                f"  D={r['D']} M={r['M']:2d}: "
                f"tc_cap={r['tc_capsule']['gbs']:.1f} ({r['tc_capsule']['pct_peak']:.1f}%, err={r['tc_capsule']['max_abs_err']:.2e}) | "
                f"tc_sep_cp={r['tc_separate_cpasync']['gbs']:.1f} ({r['tc_separate_cpasync']['pct_peak']:.1f}%, err={r['tc_separate_cpasync']['max_abs_err']:.2e}) | "
                f"tc_sep={r['tc_separate']['gbs']:.1f} ({r['tc_separate']['pct_peak']:.1f}%, err={r['tc_separate']['max_abs_err']:.2e})"
                + sc_s + i4_s
            )
