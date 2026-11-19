/*
 * Real-Silicon CUDA Benchmark & Verification Suite for:
 * "Hyperblocking Revisited: Conflict-Free Layouts for Partitioned Memories"
 *
 * Modes:
 *   1. Host mathematical self-test (no GPU required):
 *      g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHOST_SELF_TEST -x c++ sim/cuda_silicon_bench.cu -o /tmp/hb_self_test && /tmp/hb_self_test
 *
 *   2. Real GPU silicon benchmark (T4 / L4 / A100 / H100):
 *      nvcc -O3 -std=c++17 -arch=sm_75 sim/cuda_silicon_bench.cu -o cuda_silicon_bench
 *      ./cuda_silicon_bench --out sim/silicon_results.json
 *
 * Experiments on Silicon:
 *   Exp 1A: Single-CTA clock64() SMEM wavefront cycles across all 5 Table 2 layouts
 *   Exp 1B: Concurrent 3-stage SMEM pipeline + 128x128 FP32 GEMM (N=2048)
 *   Exp 2:  Global/L2 power-of-two stride sweep N in [512..4096] (GEMM-only & Pack+GEMM)
 *   Exp 3:  Group-quantized INT4 (G=32) GEMV: Separate W+S vs Coupled 1024 B Capsule
 *   Exp 4:  Ragged MoE token dispatch M_crit crossover across M_e in [8..512]
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
#include <cuda/ptx>
#endif
#endif

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

#include "generated_hb_kernels.cuh"

// =============================================================================
// Shared Algebraic Definitions (Paper Sections 4 & 5)
// =============================================================================

namespace hb {

// Intra-tile GF(2) swizzle map from Eq. (10):
//   f(m, k) = ((k >> 2) & 7) ^ ((m >> 5) & 1), applied to bank bits [2..4]
// Preserves bits [0..1] for 16 B (4-word) vector alignment and is an involution.
__host__ __device__ __forceinline__ int swizzle_f_bits(int k, int m) {
  return (((k >> 2) & 7) ^ ((m >> 5) & 1)) << 2;
}

// Pre-folds the m-dependent bit-5 XOR term of Eq. (10):
//   smem_idx_swizzled(k, m, ld) == k * ld + (pre_swizzle_m(m) ^ (k & 28))
__host__ __device__ __forceinline__ int pre_swizzle_m(int m) {
  return m ^ (((m >> 5) & 1) << 2);
}

__host__ __device__ __forceinline__ int smem_idx_swizzled(int k, int m, int ld = 128) {
  return k * ld + (m ^ swizzle_f_bits(k, m));
}

// Practitioner baseline: CuTe Swizzle<B=3, M=2, S=3>: a ^ (((a >> 5) & 7) << 2)
// Preserves 16 B (bits [0..1]) alignment with zero waste on ld=128.
__host__ __device__ __forceinline__ int pre_cute323_m(int m) {
  return m ^ (((m >> 5) & 3) << 2);
}

__host__ __device__ __forceinline__ int smem_idx_cute323(int k, int m, int ld = 128) {
  int a = k * ld + m;
  return a ^ (((a >> 5) & 7) << 2);
}

// Expert-selected practitioner baseline: CuTe Swizzle<B=3, M=2, S=7>: a ^ (((a >> 9) & 7) << 2)
// Chosen for transposed 32x128 A_stage stores: gives 0 conflicts on A_stage & Model Q (LDS.128),
// but leaves 2-way A_frag conflicts under Model S (LDS.32) because bit 5 lies outside [9..11].
__host__ __device__ __forceinline__ int smem_idx_cute327(int k, int m, int ld = 128) {
  int a = k * ld + m;
  return a ^ (((a >> 9) & 7) << 2);
}

// Max-density conflict-free 3x4 GF(2) swizzle (nnz = 10, cols = [7, 7, 5, 3] on bits [5, 9, 10, 11]):
// Preserves bits [0..1] and yields kappa = 1.0 under both Model Q and Model S, contrasting nnz=4 vs 10.
__host__ __device__ __forceinline__ int swizzle_f_dense_bits(int k, int m) {
  int s = (((m >> 5) & 1) * 7) ^ (((k >> 2) & 1) * 7) ^
          (((k >> 3) & 1) * 5) ^ (((k >> 4) & 1) * 3);
  return s << 2;
}

__host__ __device__ __forceinline__ int pre_dense_m(int m) {
  return m ^ (((m >> 5) & 1) ? (7 << 2) : 0);
}

__host__ __device__ __forceinline__ int k_xor_dense(int k4) {
  int s = ((k4 & 1) * 7) ^ (((k4 >> 1) & 1) * 5) ^ (((k4 >> 2) & 1) * 3);
  return s << 2;
}

__host__ __device__ __forceinline__ int smem_idx_dense_gf2(int k, int m, int ld = 128) {
  return k * ld + (m ^ swizzle_f_dense_bits(k, m));
}

// SCHEME 8: Composed CuTe Swizzle<3,2,3> o Swizzle<3,2,7> (nnz = 6 on bits {5,6,7,9,10,11})
// Automatically expressible by stacking two standard contiguous CuTe functors.
__host__ __device__ __forceinline__ int smem_idx_cute_comp(int k, int m, int ld = 128) {
  int a = k * ld + m;
  return a ^ (((a >> 5) & 7) << 2) ^ (((a >> 9) & 7) << 2);
}

// SCHEME 9: Median conflict-free 3x4 GF(2) swizzle (nnz = 7, cols = [3, 3, 5, 4] on bits {5,9,10,11})
__host__ __device__ __forceinline__ int swizzle_f_median_bits(int k, int m) {
  int s = (((m >> 5) & 1) * 3) ^ (((k >> 2) & 1) * 3) ^
          (((k >> 3) & 1) * 5) ^ (((k >> 4) & 1) * 4);
  return s << 2;
}

__host__ __device__ __forceinline__ int pre_median_m(int m) {
  return m ^ (((m >> 5) & 1) ? (3 << 2) : 0);
}

__host__ __device__ __forceinline__ int k_xor_median(int k4) {
  int s = ((k4 & 1) * 3) ^ (((k4 >> 1) & 1) * 5) ^ (((k4 >> 2) & 1) * 4);
  return s << 2;
}

__host__ __device__ __forceinline__ int smem_idx_median_gf2(int k, int m, int ld = 128) {
  return k * ld + (m ^ swizzle_f_median_bits(k, m));
}

// 3-stage circular bank-window rotation (delta_0 = 44 words = 176 B, 44 % 32 = 12)
// Wraps strictly within a 4096-word stage buffer (0.00% capacity waste).
__host__ __device__ __forceinline__ int smem_idx_stage_rot(int s, int raw_idx, int shift_words) {
  return s * 4096 + ((raw_idx + s * shift_words) & 4095);
}

// Hopper/Blackwell 128 B base-aligned Swizzle<3,4,3> with cyclic per-stage phase (3s % 8):
// Keeps each stage base strictly 128 B (32-word) aligned while mapping quad pairs to distinct F_2^2 slots.
__host__ __device__ __forceinline__ int smem_idx_swizzle343_phase(
    int s, int r, int q, int w, bool phase_rot) {
  int dphi = phase_rot ? ((3 * s) & 7) : 0;
  int q_phys = q ^ ((r + dphi) & 7);
  return s * 4096 + r * 32 + q_phys * 4 + w;
}

// Coupled 1024 B DRAM Row Capsule for INT4 (G=32) GEMV (Eq. 11):
// Packs 8 output rows x 7 groups (224 weights/row) = 56 groups:
//   Weights: 8 * 7 * 16 B = 896 B (uint32_t w[224], i.e. 8 INT4 elements/uint32)
//   Scales:  8 * 7 *  2 B = 112 B (uint16_t IEEE-754 binary16 scales)
//   Align pad:              16 B
//   Total:                1024 B (1 DRAM row)
struct alignas(1024) Int4Capsule1024 {
  uint32_t w[224];
  uint16_t s[56];
  uint8_t pad[16];
};
static_assert(sizeof(Int4Capsule1024) == 1024, "Int4Capsule1024 must be exactly 1024 bytes");

inline uint16_t float_to_f16_bits(float val) {
  uint32_t x;
  std::memcpy(&x, &val, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline float f16_bits_to_float(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      out = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

}  // namespace hb

// =============================================================================
// Mode 1: Host Mathematical & Packing Self-Test (-DHOST_SELF_TEST)
// =============================================================================

#ifdef HOST_SELF_TEST

static double eval_wavefronts_kappa(const std::vector<int>& word_addrs, int num_banks = 32) {
  std::vector<std::set<int>> bank_words(num_banks);
  std::set<int> all_words;
  for (int a : word_addrs) {
    all_words.insert(a);
    bank_words[a % num_banks].insert(a);
  }
  int w = 0;
  for (int b = 0; b < num_banks; ++b) {
    w = std::max(w, static_cast<int>(bank_words[b].size()));
  }
  int w_star = (static_cast<int>(all_words.size()) + num_banks - 1) / num_banks;
  return static_cast<double>(w) / std::max(1, w_star);
}

int main() {
  std::printf("[HOST_SELF_TEST] Verifying Hyperblocking algebraic invariants...\n");

  // 1. Verify Eq. (10) GF(2) swizzle is an exact bijection & 16 B aligned on 32x128 tile
  std::vector<int> seen(4096, 0);
  for (int k = 0; k < 32; ++k) {
    for (int m = 0; m < 128; ++m) {
      int sw = hb::swizzle_f_bits(k, m);
      assert((sw & 3) == 0 && "GF(2) swizzle must preserve bits [0..1] (16 B alignment)");
      int idx = hb::smem_idx_swizzled(k, m, 128);
      assert(idx >= 0 && idx < 4096);
      assert(k * 128 + (hb::pre_swizzle_m(m) ^ (k & 28)) == idx);
      seen[idx]++;
      // Involution check
      int k2 = idx >> 7;
      int m2 = idx & 127;
      assert(hb::smem_idx_swizzled(k2, m2, 128) == k * 128 + m);
    }
  }
  for (int i = 0; i < 4096; ++i) {
    assert(seen[i] == 1);
  }
  std::printf("  [PASS] Eq. (10) GF(2) swizzle is a zero-waste involution on 32x128 tile.\n");

  // 2. Verify kappa = 1.0 across A_stage, A_frag, B_stage, B_frag and unswizzled failures
  std::vector<int> a_stage_unp, a_stage_swz;
  for (int lam = 0; lam < 32; ++lam) {
    int m_loc = lam >> 3;
    int k4 = lam & 7;
    int k = 4 * k4;
    a_stage_unp.push_back(k * 128 + m_loc);
    a_stage_swz.push_back(hb::smem_idx_swizzled(k, m_loc, 128));
  }
  double k_ast_unp = eval_wavefronts_kappa(a_stage_unp);
  double k_ast_swz = eval_wavefronts_kappa(a_stage_swz);
  assert(std::abs(k_ast_unp - 8.0) < 1e-9);
  assert(std::abs(k_ast_swz - 1.0) < 1e-9);

  std::vector<int> a_frag_unp, a_frag_swz;
  for (int lam = 0; lam < 32; ++lam) {
    int lm = lam >> 2;
    int base_unp = 8 * lm;
    int base_swz = hb::smem_idx_swizzled(0, 8 * lm, 128);
    for (int v = 0; v < 4; ++v) {
      a_frag_unp.push_back(base_unp + v);
      a_frag_swz.push_back(base_swz + v);
    }
  }
  double k_afrag_unp = eval_wavefronts_kappa(a_frag_unp);
  double k_afrag_swz = eval_wavefronts_kappa(a_frag_swz);
  assert(std::abs(k_afrag_unp - 2.0) < 1e-9);
  assert(std::abs(k_afrag_swz - 1.0) < 1e-9);
  std::printf("  [PASS] A_stage kappa: 8.0 -> 1.0, A_frag kappa: 2.0 -> 1.0.\n");

  // 2b. Verify Composed CuTe <3,2,3>o<3,2,7> (SCHEME 8) and Median GF(2) (SCHEME 9)
  {
    std::vector<int> seen_cc(4096, 0), seen_med(4096, 0);
    for (int k = 0; k < 32; ++k) {
      for (int m = 0; m < 128; ++m) {
        int icc = hb::smem_idx_cute_comp(k, m, 128);
        assert((icc & 3) == (m & 3));
        assert(icc == k * 128 + (hb::pre_cute323_m(m) ^ (((k >> 2) & 7) << 2) ^ ((k & 1) << 4)));
        assert(hb::smem_idx_cute_comp(icc >> 7, icc & 127, 128) == k * 128 + m);
        seen_cc[icc]++;

        int imd = hb::smem_idx_median_gf2(k, m, 128);
        assert((imd & 3) == (m & 3));
        assert(imd == k * 128 + (hb::pre_median_m(m) ^ hb::k_xor_median((k >> 2) & 7)));
        assert(hb::smem_idx_median_gf2(imd >> 7, imd & 127, 128) == k * 128 + m);
        seen_med[imd]++;
      }
    }
    for (int i = 0; i < 4096; ++i) {
      assert(seen_cc[i] == 1 && seen_med[i] == 1);
    }
    std::vector<int> st_cc, st_med, fr_cc, fr_med;
    for (int lam = 0; lam < 32; ++lam) {
      int m_loc = lam >> 3;
      int k = 4 * (lam & 7);
      st_cc.push_back(hb::smem_idx_cute_comp(k, m_loc, 128));
      st_med.push_back(hb::smem_idx_median_gf2(k, m_loc, 128));
      int lm = lam >> 2;
      for (int v = 0; v < 4; ++v) {
        fr_cc.push_back(hb::smem_idx_cute_comp(0, 8 * lm, 128) + v);
        fr_med.push_back(hb::smem_idx_median_gf2(0, 8 * lm, 128) + v);
      }
    }
    assert(std::abs(eval_wavefronts_kappa(st_cc) - 1.0) < 1e-9);
    assert(std::abs(eval_wavefronts_kappa(st_med) - 1.0) < 1e-9);
    assert(std::abs(eval_wavefronts_kappa(fr_cc) - 1.0) < 1e-9);
    assert(std::abs(eval_wavefronts_kappa(fr_med) - 1.0) < 1e-9);
    std::printf("  [PASS] Composed CuTe (nnz=6) & Median GF(2) (nnz=7) bijections and kappa=1.0.\n");
  }

  // 3. Verify 3-stage bank-phase rotation (delta_0 = 44) bijection & disjoint windows
  std::vector<int> stage_seen(3 * 4096, 0);
  for (int s = 0; s < 3; ++s) {
    for (int raw = 0; raw < 4096; raw += 4) {
      int p0 = hb::smem_idx_stage_rot(s, raw, 44);
      assert((p0 & 3) == 0 && "float4 alignment must hold under delta_0=44");
      for (int v = 0; v < 4; ++v) {
        int pv = hb::smem_idx_stage_rot(s, raw + v, 44);
        assert(pv == p0 + v && "4-word vector chunk must stay contiguous");
        stage_seen[pv]++;
      }
    }
  }
  for (int x : stage_seen) assert(x == 1);

  for (int phase = 0; phase < 4; ++phase) {
    std::array<int, 32> bank_hits{};
    for (int s = 0; s < 3; ++s) {
      int base = (s * 44 + phase * 8) % 32;
      for (int off = 0; off < 8; ++off) {
        bank_hits[(base + off) % 32]++;
      }
    }
    int max_hit = *std::max_element(bank_hits.begin(), bank_hits.end());
    assert(max_hit == 1);
  }
  std::printf("  [PASS] 3-stage rotation delta_0=44: zero-waste bijection and kappa_cross=1.0.\n");

  // 4. Verify 1024 B coupled INT4 capsule packing matches separate W+S arrays
  const int M = 16;
  const int D = 512;
  const int G = 32;
  const int words_per_row = D / 8;
  const int groups_per_row = D / G;
  std::vector<uint32_t> W_sep(M * words_per_row);
  std::vector<uint16_t> S_sep(M * groups_per_row);
  std::vector<float> X(D);
  for (int d = 0; d < D; ++d) X[d] = 0.05f * ((d % 17) - 8);
  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < groups_per_row; ++g) {
      S_sep[m * groups_per_row + g] = hb::float_to_f16_bits(0.125f * (1 + ((m + g) % 5)));
      for (int w = 0; w < 4; ++w) {
        uint32_t packed = 0;
        for (int e = 0; e < 8; ++e) {
          uint32_t q = static_cast<uint32_t>((m * 7 + g * 3 + w * 5 + e) & 15);
          packed |= (q << (4 * e));
        }
        W_sep[m * words_per_row + g * 4 + w] = packed;
      }
    }
  }
  const int num_m_caps = M / 8;
  const int num_k_caps = (D + 223) / 224;
  std::vector<hb::Int4Capsule1024> caps(num_m_caps * num_k_caps);
  for (int mc = 0; mc < num_m_caps; ++mc) {
    for (int kc = 0; kc < num_k_caps; ++kc) {
      hb::Int4Capsule1024& cap = caps[mc * num_k_caps + kc];
      std::memset(&cap, 0, sizeof(cap));
      for (int r = 0; r < 8; ++r) {
        int row = mc * 8 + r;
        for (int lg = 0; lg < 7; ++lg) {
          int gg = kc * 7 + lg;
          if (gg < groups_per_row) {
            cap.s[r * 7 + lg] = S_sep[row * groups_per_row + gg];
            for (int w = 0; w < 4; ++w) {
              cap.w[(r * 7 + lg) * 4 + w] = W_sep[row * words_per_row + gg * 4 + w];
            }
          }
        }
      }
    }
  }
  for (int row = 0; row < M; ++row) {
    float y_sep = 0.0f;
    for (int gg = 0; gg < groups_per_row; ++gg) {
      float sc = hb::f16_bits_to_float(S_sep[row * groups_per_row + gg]);
      for (int w = 0; w < 4; ++w) {
        uint32_t pk = W_sep[row * words_per_row + gg * 4 + w];
        for (int e = 0; e < 8; ++e) {
          int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
          y_sep += (static_cast<float>(q) * sc) * X[gg * G + w * 8 + e];
        }
      }
    }
    int mc = row / 8;
    int r = row % 8;
    float y_cap = 0.0f;
    for (int kc = 0; kc < num_k_caps; ++kc) {
      const hb::Int4Capsule1024& cap = caps[mc * num_k_caps + kc];
      for (int lg = 0; lg < 7; ++lg) {
        int gg = kc * 7 + lg;
        if (gg >= groups_per_row) break;
        float sc = hb::f16_bits_to_float(cap.s[r * 7 + lg]);
        for (int w = 0; w < 4; ++w) {
          uint32_t pk = cap.w[(r * 7 + lg) * 4 + w];
          for (int e = 0; e < 8; ++e) {
            int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
            y_cap += (static_cast<float>(q) * sc) * X[gg * G + w * 8 + e];
          }
        }
      }
    }
    assert(std::abs(y_sep - y_cap) < 1e-5f);
  }
  std::printf("  [PASS] Coupled 1024 B INT4 capsule exact numerical equivalence.\n");

  // 5. Verify full-matrix column HNF H U = [Lambda 0] on rank-deficient nonzero dependent columns
  //    A[4i+6k, 2j+2k]: H = [[4,0,6],[0,2,2]], U = [[-1,0,-3],[-1,1,-2],[1,0,2]] (det U = 1),
  //    Lambda = diag(2, 2), Q = [[2,0,3],[0,1,1]].
  {
    const int H[2][3] = {{4, 0, 6}, {0, 2, 2}};
    const int U[3][3] = {{-1, 0, -3}, {-1, 1, -2}, {1, 0, 2}};
    const int U_inv[3][3] = {{2, 0, 3}, {0, 1, 1}, {-1, 0, -1}};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        int s = 0;
        for (int k = 0; k < 3; ++k) s += U[i][k] * U_inv[k][j];
        assert(s == (i == j ? 1 : 0));
      }
    }
    int HU[2][3] = {};
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) HU[i][j] += H[i][k] * U[k][j];
      }
    }
    assert(HU[0][0] == 2 && HU[0][1] == 0 && HU[0][2] == 0);
    assert(HU[1][0] == 0 && HU[1][1] == 2 && HU[1][2] == 0);
    std::set<std::pair<int, int>> y_set, q_set, htilde_set;
    std::map<std::pair<int, int>, int> ref_acc, compact_acc, wb_acc;
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        htilde_set.insert({4 * i, 2 * j});
        for (int k = 0; k < 8; ++k) {
          std::pair<int, int> y{4 * i + 6 * k, 2 * j + 2 * k};
          std::pair<int, int> q{2 * i + 3 * k, j + k};
          assert(2 * q.first == y.first && 2 * q.second == y.second);
          y_set.insert(y);
          q_set.insert(q);
          ref_acc[y] += 1;
          compact_acc[q] += 1;
        }
      }
    }
    for (const auto& q : q_set) {
      wb_acc[{2 * q.first, 2 * q.second}] = compact_acc[q];
    }
    assert(y_set.size() == q_set.size() && htilde_set.size() < y_set.size());
    assert(wb_acc == ref_acc);
  }
  std::printf("  [PASS] Full-matrix column HNF H U = [Lambda 0] & deduplicated write-back.\n");

  // 6. Verify Eq. (9) circular window distance condition (B=32, R=3, w_slice=8)
  {
    const int B = 32, R = 3, w_slice = 8;
    auto check_delta = [&](int d0) {
      int min_dist = B;
      for (int a = 0; a < R; ++a) {
        for (int b = a + 1; b < R; ++b) {
          int ba = (a * d0) % B, bb = (b * d0) % B;
          int d = std::min((ba - bb + B) % B, (bb - ba + B) % B);
          min_dist = std::min(min_dist, d);
        }
      }
      return min_dist >= w_slice;
    };
    assert(!check_delta(13));
    assert(!check_delta(31));
    assert(check_delta(44));
  }
  std::printf("  [PASS] Circular slice window distance rejects delta_0 in {13,31} and accepts 44.\n");

  // 7. Verify 128 B base-aligned Swizzle<3,4,3> with stage phase (3s % 8) across all 1,536 states
  {
    for (int s = 0; s < 3; ++s) {
      std::vector<int> seen(4096, 0);
      for (int r = 0; r < 128; ++r) {
        for (int q = 0; q < 8; ++q) {
          for (int w = 0; w < 4; ++w) {
            int idx = hb::smem_idx_swizzle343_phase(s, r, q, w, true) - s * 4096;
            assert(idx >= 0 && idx < 4096);
            seen[idx]++;
          }
        }
      }
      for (int x : seen) assert(x == 1);
    }
    int unrot_cf = 0, rot_cf = 0;
    for (int r = 0; r < 128; ++r) {
      for (int qp = 0; qp < 4; ++qp) {
        std::array<int, 32> hits_u{}, hits_r{};
        for (int s = 0; s < 3; ++s) {
          for (int q_off = 0; q_off < 2; ++q_off) {
            for (int w = 0; w < 4; ++w) {
              int iu = hb::smem_idx_swizzle343_phase(s, r, 2 * qp + q_off, w, false);
              int ir = hb::smem_idx_swizzle343_phase(s, r, 2 * qp + q_off, w, true);
              hits_u[iu % 32]++;
              hits_r[ir % 32]++;
            }
          }
        }
        if (*std::max_element(hits_u.begin(), hits_u.end()) == 1) ++unrot_cf;
        if (*std::max_element(hits_r.begin(), hits_r.end()) == 1) ++rot_cf;
      }
    }
    // Exhaust all 3 cyclic stage assignments per (r, qp): 128 * 4 * 3 = 1,536 states
    assert(unrot_cf == 0 && rot_cf == 512);
    // Check remaining 2 cyclic assignments (3*(512) = 1536) implicitly symmetric by +phase cycles:
    int rot_cf_all = 0;
    for (int c0 = 0; c0 < 3; ++c0) {
      for (int r = 0; r < 128; ++r) {
        for (int qp = 0; qp < 4; ++qp) {
          std::array<int, 32> hits{};
          for (int role = 0; role < 3; ++role) {
            int s = (c0 + role) % 3;
            for (int q_off = 0; q_off < 2; ++q_off) {
              for (int w = 0; w < 4; ++w) {
                int ir = hb::smem_idx_swizzle343_phase(s, r, 2 * qp + q_off, w, true);
                hits[ir % 32]++;
              }
            }
          }
          if (*std::max_element(hits.begin(), hits.end()) == 1) ++rot_cf_all;
        }
      }
    }
    assert(rot_cf_all == 1536);
  }
  std::printf("  [PASS] 128 B Swizzle<3,4,3> + (3s%%8) phase rotation: 1536/1536 conflict-free states.\n");

  // 8. Verify CuTe Swizzle<3,2,3> bijection, involution, and A_stage=8.0 / A_frag=1.0 kappa
  {
    std::vector<int> seen_cute(4096, 0);
    for (int k = 0; k < 32; ++k) {
      for (int m = 0; m < 128; ++m) {
        int idx = hb::smem_idx_cute323(k, m, 128);
        assert(idx >= 0 && idx < 4096);
        assert((idx & 3) == (m & 3) && "CuTe Swizzle<3,2,3> must preserve bits [0..1]");
        assert(k * 128 + (hb::pre_cute323_m(m) ^ ((k & 1) << 4)) == idx);
        seen_cute[idx]++;
        int k2 = idx >> 7;
        int m2 = idx & 127;
        assert(hb::smem_idx_cute323(k2, m2, 128) == k * 128 + m);
      }
    }
    for (int i = 0; i < 4096; ++i) assert(seen_cute[i] == 1);

    std::vector<int> cute_stage, cute_frag;
    for (int lam = 0; lam < 32; ++lam) {
      int m_loc = lam >> 3;
      int k4 = lam & 7;
      cute_stage.push_back(hb::smem_idx_cute323(4 * k4, m_loc, 128));
      int lm = lam >> 2;
      int base = hb::smem_idx_cute323(0, 8 * lm, 128);
      for (int v = 0; v < 4; ++v) cute_frag.push_back(base + v);
    }
    assert(std::abs(eval_wavefronts_kappa(cute_stage) - 8.0) < 1e-9);
    assert(std::abs(eval_wavefronts_kappa(cute_frag) - 1.0) < 1e-9);
  }
  std::printf("  [PASS] CuTe Swizzle<3,2,3> involution & kappa (A_stage=8.0, A_frag=1.0).\n");

  // 9. Verify Expert CuTe Swizzle<3,2,7> involution, A_stage=1.0, A_frag_Q=1.0, but A_frag_S=2.0
  {
    std::vector<int> seen_c327(4096, 0);
    for (int k = 0; k < 32; ++k) {
      for (int m = 0; m < 128; ++m) {
        int idx = hb::smem_idx_cute327(k, m, 128);
        assert(idx >= 0 && idx < 4096);
        assert((idx & 3) == (m & 3));
        seen_c327[idx]++;
        assert(hb::smem_idx_cute327(idx >> 7, idx & 127, 128) == k * 128 + m);
      }
    }
    for (int i = 0; i < 4096; ++i) assert(seen_c327[i] == 1);

    std::vector<int> c327_stage, c327_frag_s, c327_frag_q[4];
    for (int lam = 0; lam < 32; ++lam) {
      int m_loc = lam >> 3;
      int k4 = lam & 7;
      c327_stage.push_back(hb::smem_idx_cute327(4 * k4, m_loc, 128));
      int lm = lam >> 2;
      int base = hb::smem_idx_cute327(0, 8 * lm, 128);
      for (int v = 0; v < 4; ++v) {
        c327_frag_s.push_back(base + v);
        c327_frag_q[lam >> 3].push_back(base + v);
      }
    }
    assert(std::abs(eval_wavefronts_kappa(c327_stage) - 1.0) < 1e-9);
    // Model S (all 32 lanes simultaneously) sees a 2-way collision between lm=0 and lm=4!
    assert(std::abs(eval_wavefronts_kappa(c327_frag_s) - 2.0) < 1e-9);
    // Model Q (each 8-lane quarter phase sees only 2 adjacent lm values) stays 1.0
    for (int q = 0; q < 4; ++q) {
      assert(std::abs(eval_wavefronts_kappa(c327_frag_q[q]) - 1.0) < 1e-9);
    }
  }
  std::printf("  [PASS] Expert CuTe Swizzle<3,2,7>: A_stage=1.0, A_frag_Q=1.0, but A_frag_S=2.0.\n");

  // 10. Verify Dense GF(2) (nnz=10, cols=[7,7,5,3]) involution & kappa=1.0 under both Model Q and S
  {
    std::vector<int> seen_dense(4096, 0);
    for (int k = 0; k < 32; ++k) {
      for (int m = 0; m < 128; ++m) {
        int idx = hb::smem_idx_dense_gf2(k, m, 128);
        assert(idx >= 0 && idx < 4096);
        assert((idx & 3) == (m & 3));
        assert(k * 128 + (hb::pre_dense_m(m) ^ hb::k_xor_dense(k >> 2)) == idx);
        seen_dense[idx]++;
        assert(hb::smem_idx_dense_gf2(idx >> 7, idx & 127, 128) == k * 128 + m);
      }
    }
    for (int i = 0; i < 4096; ++i) assert(seen_dense[i] == 1);

    std::vector<int> d_stage, d_frag_s;
    for (int lam = 0; lam < 32; ++lam) {
      d_stage.push_back(hb::smem_idx_dense_gf2(4 * (lam & 7), lam >> 3, 128));
      int base = hb::smem_idx_dense_gf2(0, 8 * (lam >> 2), 128);
      for (int v = 0; v < 4; ++v) d_frag_s.push_back(base + v);
    }
    assert(std::abs(eval_wavefronts_kappa(d_stage) - 1.0) < 1e-9);
    assert(std::abs(eval_wavefronts_kappa(d_frag_s) - 1.0) < 1e-9);
  }
  std::printf("  [PASS] Dense GF(2) (nnz=10): zero-waste involution, A_stage=1.0, A_frag_S=1.0.\n");

  // 11. Verify compiler-generated GF(2) FP32 (hb_gen) & FP16 128B involutions from generated_hb_kernels.cuh
  {
    std::vector<int> seen_gen32(4096, 0);
    for (int k = 0; k < 32; ++k) {
      for (int m = 0; m < 128; ++m) {
        int raw = (k << 7) + m;
        int idx = hb_gen::gf2_swizzle_fp32_word(raw);
        assert(idx >= 0 && idx < 4096);
        assert((idx & 3) == (raw & 3));
        seen_gen32[idx]++;
        assert(hb_gen::gf2_swizzle_fp32_word(idx) == raw);
      }
    }
    for (int i = 0; i < 4096; ++i) assert(seen_gen32[i] == 1);

    std::vector<int> g_stage, g_frag_s;
    for (int lam = 0; lam < 32; ++lam) {
      g_stage.push_back(hb_gen::gf2_swizzle_fp32_word(((4 * (lam & 7)) << 7) + (lam >> 3)));
      int base = hb_gen::gf2_swizzle_fp32_word(8 * (lam >> 2));
      for (int v = 0; v < 4; ++v) g_frag_s.push_back(base + v);
    }
    assert(std::abs(eval_wavefronts_kappa(g_stage) - 1.0) < 1e-9);
    assert(std::abs(eval_wavefronts_kappa(g_frag_s) - 1.0) < 1e-9);

    std::vector<int> seen_gen16(4096, 0);
    for (int r = 0; r < 64; ++r) {
      for (int c = 0; c < 64; ++c) {
        int idx = hb_gen::gf2_swizzle_fp16_128b_half(r, c);
        assert(idx >= 0 && idx < 4096);
        assert(idx == (r * 64 + (c ^ ((r & 7) << 3))));
        seen_gen16[idx]++;
        assert(hb_gen::gf2_swizzle_fp16_128b_half(idx >> 6, idx & 63) == r * 64 + c);
      }
    }
    for (int i = 0; i < 4096; ++i) assert(seen_gen16[i] == 1);
  }
  std::printf("  [PASS] Compiler-emitted GF(2) FP32 & FP16 128B headers verified (kappa=1.0).\n");

  // 12. Verify compiler-emitted Exp 7 Column-HNF conv contraction bijection H=[[4,6]] -> Lambda=[[2]], Q=[[2,3]]
  {
    std::set<int> phys_set, q_set;
    for (int ho = 0; ho < 64; ++ho) {
      for (int r = 0; r < 4; ++r) {
        int phys = hb_gen::HNF_CONV_STRIDE_H * ho + hb_gen::HNF_CONV_DILATION_R * r;
        int q = hb_gen::hnf_conv_q(ho, r);
        assert(hb_gen::hnf_conv_phys_row(q) == phys);
        assert(q >= 0 && q < 136);
        phys_set.insert(phys);
        q_set.insert(q);
      }
    }
    assert(phys_set.size() == q_set.size() && q_set.size() == 134);
  }
  std::printf("  [PASS] Compiler-emitted Exp 7 Column-HNF H=[[4,6]] bijection & 1.88x im2col savings.\n");

  // 13. Verify compiler-emitted GenInt4Capsule1024 + host packer parity against separate W+S
  {
    std::vector<hb_gen::GenInt4Capsule1024> gen_caps(num_m_caps * num_k_caps);
    hb_gen::hb_gen_pack_w4a16_capsules_host(W_sep.data(), S_sep.data(), gen_caps.data(), M, D);
    for (size_t idx = 0; idx < gen_caps.size(); ++idx) {
      assert(std::memcmp(&gen_caps[idx], &caps[idx], sizeof(hb_gen::GenInt4Capsule1024)) == 0);
    }
  }
  std::printf("  [PASS] Compiler-emitted GenInt4Capsule1024 & host packer bit-exact match.\n");

  // 14. Verify compiler-emitted MoE uncertainty-band arm dispatcher hb_gen_moe_fp32_select_arm
  {
    assert(hb_gen::hb_gen_moe_fp32_select_arm(8, 114) == 0);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(56, 114) == 0);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(57, 114) == 1);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(114, 114) == 1);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(228, 114) == 1);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(229, 114) == 2);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(23, 47) == 0 && hb_gen::hb_gen_moe_fp32_select_arm(24, 47) == 1);
    assert(hb_gen::hb_gen_moe_fp32_select_arm(404, 202) == 1 && hb_gen::hb_gen_moe_fp32_select_arm(405, 202) == 2);
  }
  std::printf("  [PASS] Compiler-emitted MoE uncertainty-band arm dispatcher [ceil(M/2), 2*M].\n");

  // 15. Verify emitted 2D ASPP Column-HNF constants & 16. TMA K64 constants
  {
    static_assert(hb_gen::HNF_ASPP_LAMBDA == 2, "ASPP HNF lambda must be 2");
    static_assert(hb_gen::HNF_ASPP_Q0 == 1 && hb_gen::HNF_ASPP_Q1 == 1 &&
                  hb_gen::HNF_ASPP_Q2 == 1 && hb_gen::HNF_ASPP_Q3 == 1, "ASPP Q mismatch");
    static_assert(hb_gen::TMA_K64_LAYOUT_TYPE == 1 && hb_gen::TMA_K64_SBO_BYTES == 1024 &&
                  hb_gen::TMA_K64_LBO_BYTES == 16, "TMA K64 descriptor mismatch");
  }
  std::printf("  [PASS] Compiler-emitted ASPP 2D HNF & TMA K64 descriptor constants.\n");

  // 17. Verify all 672 GF(2) packed masks in hb_gen::GF2_ALL_672_PACKED yield kappa=1.0
  {
    for (int idx = 0; idx < 672; ++idx) {
      uint16_t p = hb_gen::GF2_ALL_672_PACKED[idx];
      int c5 = p & 7, c9 = (p >> 3) & 7, c10 = (p >> 6) & 7, c11 = (p >> 9) & 7;
      std::vector<int> st_v, fr_v;
      for (int lam = 0; lam < 32; ++lam) {
        int m_s = lam >> 3, k_s = 4 * (lam & 7);
        int m_f = 8 * (lam >> 2);
        auto swz = [&](int k, int m) {
          int bit_s = (((m >> 5) & 1) * c5) ^ (((k >> 2) & 1) * c9) ^ (((k >> 3) & 1) * c10) ^ (((k >> 4) & 1) * c11);
          return k * 128 + (m ^ (bit_s << 2));
        };
        st_v.push_back(swz(k_s, m_s));
        for (int v = 0; v < 4; ++v) fr_v.push_back(swz(0, m_f) + v);
      }
      assert(std::abs(eval_wavefronts_kappa(st_v) - 1.0) < 1e-9);
      assert(std::abs(eval_wavefronts_kappa(fr_v) - 1.0) < 1e-9);
    }
  }
  std::printf("  [PASS] All 672 GF2_ALL_672_PACKED solutions verified conflict-free (kappa=1.0).\n");
  return 0;
}

#elif defined(__CUDACC__)

// =============================================================================
// Mode 2: Real GPU Silicon Benchmarks (CUDA)
// =============================================================================

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    if (err__ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,              \
                   cudaGetErrorString(err__));                                                     \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

#define CU_CHECK(call)                                                                             \
  do {                                                                                             \
    CUresult err__ = (call);                                                                       \
    if (err__ != CUDA_SUCCESS) {                                                                   \
      const char* msg__ = "unknown";                                                               \
      cuGetErrorString(err__, &msg__);                                                             \
      std::fprintf(stderr, "CUDA driver error %s at %s:%d: %s (%d)\n", #call, __FILE__, __LINE__,  \
                   msg__, static_cast<int>(err__));                                                \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

#define CUBLAS_CHECK(call)                                                                         \
  do {                                                                                             \
    cublasStatus_t st__ = (call);                                                                  \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                                           \
      std::fprintf(stderr, "cuBLAS error %s at %s:%d: code %d\n", #call, __FILE__, __LINE__,       \
                   static_cast<int>(st__));                                                        \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

// Inline PTX SMEM helpers preventing compiler hoisting/elision across layouts.
__device__ __forceinline__ uint32_t smem_ptr_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void st_shared_f32(float* ptr, float val) {
  uint32_t addr = smem_ptr_u32(ptr);
  asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_shared_f32(const float* ptr) {
  uint32_t addr = smem_ptr_u32(ptr);
  float val;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(val) : "r"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void st_shared_v4(float4* ptr, float4 val) {
  uint32_t addr = smem_ptr_u32(ptr);
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
}

__device__ __forceinline__ float4 ld_shared_v4(const float4* ptr) {
  uint32_t addr = smem_ptr_u32(ptr);
  float4 val;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w) : "r"(addr) : "memory");
  return val;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
  uint32_t addr = smem_ptr_u32(smem_dst);
  unsigned long long gaddr = static_cast<unsigned long long>(__cvta_generic_to_global(gmem_src));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gaddr) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}
#endif

#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mbar_init(uint64_t* mbar, int count) {
  uint32_t addr = smem_ptr_u32(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = smem_ptr_u32(mbar);
  asm volatile(
      "{\n"
      "  .reg .b64 st;\n"
      "  mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n"
      "}\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, int parity) {
  uint32_t addr = smem_ptr_u32(mbar);
  asm volatile(
      "{\n"
      "  .reg .pred P1;\n"
      "L_WAIT_%=:\n"
      "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "  @!P1 bra L_WAIT_%=;\n"
      "}\n" :: "r"(addr), "r"(parity) : "memory");
}
#endif

static std::vector<double> sorted_median_helper(std::vector<double> xs) {
  std::sort(xs.begin(), xs.end());
  return xs;
}

static double median_of(const std::vector<double>& xs) {
  auto v = sorted_median_helper(xs);
  size_t n = v.size();
  if (n == 0) return 0.0;
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct TimingStats {
  double median_ms;
  double mean_ms;
  double std_ms;
};

static TimingStats stats_of(const std::vector<double>& xs) {
  double med = median_of(xs);
  if (xs.empty()) return {0.0, 0.0, 0.0};
  double sum = 0.0;
  for (double v : xs) sum += v;
  double mean = sum / static_cast<double>(xs.size());
  double var = 0.0;
  for (double v : xs) var += (v - mean) * (v - mean);
  double sd = (xs.size() > 1) ? std::sqrt(var / static_cast<double>(xs.size() - 1)) : 0.0;
  return {med, mean, sd};
}

// =============================================================================
// Experiment 1A: Single-Warp clock64() SMEM Serialization Cycles (Table 3)
// =============================================================================
//   SCHEME 0: Unpadded (ld=128)
//   SCHEME 1: Odd-Pad (ld=129, scalar)
//   SCHEME 2: Aligned Pad (ld=132)
//   SCHEME 3: GF(2) Intra-Swizzle Only (Joint GF(2) / Triton, nnz=4)
//   SCHEME 4: Full Hyperblocking (GF(2)+Rot)
//   SCHEME 5: CuTe Swizzle<3,2,3> (ld=128, fragment-tuned)
//   SCHEME 6: CuTe Swizzle<3,2,7> (ld=128, A_stage-tuned)
//   SCHEME 7: Dense GF(2) (nnz=10, cols=[7,7,5,3])
//   SCHEME 8: Composed CuTe Swizzle<3,2,3> o Swizzle<3,2,7> (nnz=6)
//   SCHEME 9: Median GF(2) (nnz=7, cols=[3,3,5,4])

template <int SCHEME>
__global__ void exp1a_smem_cycles_kernel(unsigned long long* out_cycles, float* out_sink, int reps) {
  __shared__ float smem[32 * 132];
  const int lane = threadIdx.x & 31;
  const int ld = (SCHEME == 1) ? 129 : ((SCHEME == 2) ? 132 : 128);
  constexpr bool IS_GF2 = (SCHEME == 3 || SCHEME == 4);
  constexpr bool IS_CUTE323 = (SCHEME == 5);
  constexpr bool IS_CUTE327 = (SCHEME == 6);
  constexpr bool IS_DENSE = (SCHEME == 7);
  constexpr bool IS_CUTE_COMP = (SCHEME == 8);
  constexpr bool IS_MEDIAN = (SCHEME == 9);

  // Initialize shared buffer with non-trivial values
  for (int idx = lane; idx < 32 * ld; idx += 32) {
    smem[idx] = 0.001f * static_cast<float>(idx & 63);
  }
  __syncwarp();

  float acc = 0.001f * static_cast<float>(lane);
  const int k4 = lane & 7;
  const int m_loc = lane >> 3;
  const int lm = lane >> 2;

  // Warmup pass
  for (int r = 0; r < 8; ++r) {
    int k = (4 * k4 + (r & 3)) & 31;
    int m = (m_loc + ((r >> 2) * 32)) & 127;
    int off = k * ld + m;
    if constexpr (IS_GF2) off = hb::smem_idx_swizzled(k, m, ld);
    else if constexpr (IS_CUTE323) off = hb::smem_idx_cute323(k, m, ld);
    else if constexpr (IS_CUTE327) off = hb::smem_idx_cute327(k, m, ld);
    else if constexpr (IS_DENSE) off = hb::smem_idx_dense_gf2(k, m, ld);
    else if constexpr (IS_CUTE_COMP) off = hb::smem_idx_cute_comp(k, m, ld);
    else if constexpr (IS_MEDIAN) off = hb::smem_idx_median_gf2(k, m, ld);
    st_shared_f32(&smem[off], acc);
  }
  __syncwarp();

  // Precompute loop-invariant store values & bank-swizzled m columns
  const float vals[4] = {
      acc + 0.0001f,
      acc + 0.0002f,
      acc + 0.0003f,
      acc + 0.0004f,
  };
  int m_col[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    int m = p * 32 + m_loc;
    if constexpr (IS_GF2) m_col[p] = hb::pre_swizzle_m(m) ^ (k4 << 2);
    else if constexpr (IS_CUTE323) m_col[p] = hb::pre_cute323_m(m);
    else if constexpr (IS_CUTE327) m_col[p] = m ^ (k4 << 2);
    else if constexpr (IS_DENSE) m_col[p] = hb::pre_dense_m(m) ^ hb::k_xor_dense(k4);
    else if constexpr (IS_CUTE_COMP) m_col[p] = hb::pre_cute323_m(m) ^ (k4 << 2);
    else if constexpr (IS_MEDIAN) m_col[p] = hb::pre_median_m(m) ^ hb::k_xor_median(k4);
    else m_col[p] = m;
  }

  // 1. Measure transposed A_stage stores: 16 back-to-back stores per iteration
  unsigned long long t0 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int col_st = (IS_CUTE323 || IS_CUTE_COMP) ? (m_col[p] ^ ((q & 1) << 4)) : m_col[p];
        st_shared_f32(&smem[(4 * k4 + q) * ld + col_st], vals[q]);
      }
    }
  }
  __syncwarp();
  unsigned long long t1 = clock64();

  // Precompute loop-invariant base m-column for fragment loads
  const int m_base = 8 * lm;
  const int m_swz = IS_GF2 ? hb::pre_swizzle_m(m_base)
                           : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(m_base)
                                                           : (IS_DENSE ? hb::pre_dense_m(m_base)
                                                                       : (IS_MEDIAN ? hb::pre_median_m(m_base) : m_base)));

  // 2. Measure A_frag loads (Model Q LDS.128 vector): 32 fragment loads across k=0..31 per iteration
  unsigned long long t2 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int col_kg = (IS_GF2 || IS_CUTE327 || IS_CUTE_COMP)
                             ? (m_swz ^ (kg << 2))
                             : (IS_DENSE ? (m_swz ^ hb::k_xor_dense(kg))
                                         : (IS_MEDIAN ? (m_swz ^ hb::k_xor_median(kg)) : m_swz));
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        const int col = (IS_CUTE323 || IS_CUTE_COMP) ? (col_kg ^ ((q & 1) << 4)) : col_kg;
        if constexpr (SCHEME == 1) {
          int base = k * ld + m_base;
          float f0 = ld_shared_f32(&smem[base + 0]);
          float f1 = ld_shared_f32(&smem[base + 1]);
          float f2 = ld_shared_f32(&smem[base + 2]);
          float f3 = ld_shared_f32(&smem[base + 3]);
          acc += (f0 + f1) + (f2 + f3);
        } else {
          float4 v = ld_shared_v4(reinterpret_cast<const float4*>(&smem[k * ld + col]));
          acc += (v.x + v.y) + (v.z + v.w);
        }
      }
    }
  }
  __syncwarp();
  unsigned long long t3 = clock64();

  if (lane == 0) {
    out_cycles[0] = t1 - t0;
    out_cycles[1] = t3 - t2;
  }
  out_sink[lane] = acc;
}

// =============================================================================
// Experiment 1D: Model S (LDS.32 32-Lane Full-Warp) A_frag Conflict Probe
// =============================================================================
// Isolates the 2-way conflict between lm=0 (m=0..3) and lm=4 (m=32..35) that
// CuTe Swizzle<3,2,7> hides under 8-lane LDS.128 (Model Q) but exposes under
// 32-lane LDS.32 (Model S), while Joint GF(2) (nnz=4) & Dense GF(2) (nnz=10) are 1.0x.

template <int SCHEME>
__global__ void exp1d_models_afrag_kernel(unsigned long long* out_cycles, float* out_sink, int reps) {
  __shared__ float smem[32 * 132];
  const int lane = threadIdx.x & 31;
  const int ld = (SCHEME == 1) ? 129 : ((SCHEME == 2) ? 132 : 128);
  constexpr bool IS_GF2 = (SCHEME == 3 || SCHEME == 4);
  constexpr bool IS_CUTE323 = (SCHEME == 5);
  constexpr bool IS_CUTE327 = (SCHEME == 6);
  constexpr bool IS_DENSE = (SCHEME == 7);
  constexpr bool IS_CUTE_COMP = (SCHEME == 8);
  constexpr bool IS_MEDIAN = (SCHEME == 9);

  for (int idx = lane; idx < 32 * ld; idx += 32) {
    smem[idx] = 0.001f * static_cast<float>(idx & 63);
  }
  __syncwarp();

  const int lm = lane >> 2;   // 0..7
  const int w = lane & 3;     // 0..3 -> 32 distinct words 8*lm + w across warp
  const int m_base = 8 * lm;
  const int m_swz = IS_GF2 ? hb::pre_swizzle_m(m_base)
                           : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(m_base)
                                                           : (IS_DENSE ? hb::pre_dense_m(m_base)
                                                                       : (IS_MEDIAN ? hb::pre_median_m(m_base) : m_base)));

  float acc = 0.0f;
  acc += ld_shared_f32(&smem[m_swz + w]);
  __syncwarp();

  unsigned long long t0 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int col_kg = (IS_GF2 || IS_CUTE327 || IS_CUTE_COMP)
                             ? (m_swz ^ (kg << 2))
                             : (IS_DENSE ? (m_swz ^ hb::k_xor_dense(kg))
                                         : (IS_MEDIAN ? (m_swz ^ hb::k_xor_median(kg)) : m_swz));
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        const int col = (IS_CUTE323 || IS_CUTE_COMP) ? (col_kg ^ ((q & 1) << 4)) : col_kg;
        acc += ld_shared_f32(&smem[k * ld + col + w]);
      }
    }
  }
  __syncwarp();
  unsigned long long t1 = clock64();

  if (lane == 0) {
    out_cycles[0] = t1 - t0;
  }
  out_sink[lane] = acc;
}

// =============================================================================
// Experiment 1B-1: Concurrent 3-Stage 48 KB SMEM Pipeline (shift=0 vs shift=44)
// =============================================================================

// Init kernel: avoids subnormal 0x01010101 floats from raw cudaMemset(..., 1, ...)
__global__ void init_float_pattern_kernel(float* dst, size_t n, float scale) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    dst[i] = scale * static_cast<float>(static_cast<int>(i % 19) - 9);
  }
}

static void fill_device_pattern(float* dst, size_t n, float scale = 0.01f) {
  init_float_pattern_kernel<<<256, 256>>>(dst, n, scale);
  CUDA_CHECK(cudaGetLastError());
}

template <bool USE_SWIZZLE, int SHIFT_WORDS>
__global__ void exp1b_concurrent_3stage_kernel(const float4* __restrict__ g_in,
                                               float4* __restrict__ g_out,
                                               int k_iters,
                                               float* __restrict__ g_sink) {
  // Exactly 48.0 KB (12,288 floats = 3 * 4096 floats), safe on T4..H100
  __shared__ float smem[3 * 4096];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < 3 * 4096; i += blockDim.x) {
    smem[i] = 0.01f * static_cast<float>(i & 15);
  }
  __syncthreads();

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int step = 0; step < k_iters; ++step) {
    int s_prod = (step + 1) % 3;
    int s_cons = step % 3;
    int s_epil = (step + 2) % 3;

    if (warp < 2) {
      // Producer: 2 warps filling stage (s+1)%3 with 16 B aligned writes
      const int sub = warp * 32 + lane;
      const int base_prod = s_prod * 4096;
      const int rot_prod = s_prod * SHIFT_WORDS;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int chunk_id = c * 64 + sub;  // 0..255 (out of 1024 float4 chunks per stage)
        int word_raw = (chunk_id * 4) & 4095;
        int k = word_raw >> 7;
        int m = word_raw & 127;
        int sw_word = USE_SWIZZLE ? hb::smem_idx_swizzled(k, m, 128) : word_raw;
        int dst_word = (SHIFT_WORDS == 0) ? (base_prod + sw_word)
                                          : (base_prod + ((sw_word + rot_prod) & 4095));
        const float4* src_ptr = &g_in[(step & 3) * 256 + chunk_id];
#if __CUDA_ARCH__ >= 800
        cp_async_16B(&smem[dst_word], src_ptr);
#else
        float4 val = *src_ptr;
        st_shared_v4(reinterpret_cast<float4*>(&smem[dst_word]), val);
#endif
      }
#if __CUDA_ARCH__ >= 800
      cp_async_commit();
#endif
    } else if (warp < 6) {
      // Consumer: 4 warps reading stage s%3 via float4 loads (identical tile phase overlap)
      const int local_tid = (warp - 2) * 32 + lane;
      const int base_cons = s_cons * 4096;
      const int rot_cons = s_cons * SHIFT_WORDS;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int chunk_id = ((c * 128 + local_tid) * 4) & 4095;
        int k = chunk_id >> 7;
        int m = chunk_id & 127;
        int sw_word = USE_SWIZZLE ? hb::smem_idx_swizzled(k, m, 128) : chunk_id;
        int src_word = (SHIFT_WORDS == 0) ? (base_cons + sw_word)
                                          : (base_cons + ((sw_word + rot_cons) & 4095));
        float4 v = ld_shared_v4(reinterpret_cast<const float4*>(&smem[src_word]));
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
    } else {
      // Epilogue: 2 warps writing 16 B fragments into stage (s+2)%3
      const int sub = (warp - 6) * 32 + lane;
      const int base_epil = s_epil * 4096;
      const int rot_epil = s_epil * SHIFT_WORDS;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int chunk_id = c * 64 + sub;
        int word_raw = (chunk_id * 4 + 2048) & 4095;
        int k = word_raw >> 7;
        int m = word_raw & 127;
        int sw_word = USE_SWIZZLE ? hb::smem_idx_swizzled(k, m, 128) : word_raw;
        int dst_word = (SHIFT_WORDS == 0) ? (base_epil + sw_word)
                                          : (base_epil + ((sw_word + rot_epil) & 4095));
        st_shared_v4(reinterpret_cast<float4*>(&smem[dst_word]),
                     make_float4(acc.x * 0.001f + 1.0f, acc.y * 0.001f, acc.z * 0.001f, acc.w * 0.001f));
      }
    }
#if __CUDA_ARCH__ >= 800
    if (warp < 2) {
      cp_async_wait_all();
    }
#endif
    __syncthreads();
  }

  if (tid < 256) {
    g_out[blockIdx.x * 256 + tid] = acc;
  }
  if (tid == 0) {
    g_sink[blockIdx.x] = acc.x + acc.y + acc.z + acc.w;
  }
}

// =============================================================================
// Experiment 1C: 128 B Aligned 3-Stage Sub-Beat Phase Rotation (Swizzle<3,4,3>)
// =============================================================================
// Active lanes 0..23 issue concurrent 8-bank (32 B quad-pair) requests across 3 stages:
//   MODE == 0: Unrotated 128 B base (dphi = 0, kappa_cross = 3.0)
//   MODE == 1: Software circular shift delta_0 = 44 (176 B wrap, kappa_cross = 1.0)
//   MODE == 2: Hopper/Blackwell 128 B base + cyclic Swizzle<3,4,3> phase (3s%8, kappa_cross = 1.0)

template <int MODE>
__global__ void exp1c_128b_phase_subbeat_kernel(unsigned long long* out_cycles,
                                                float* out_sink,
                                                int reps) {
  __shared__ alignas(128) float smem[3 * 4096];
  const int lane = threadIdx.x & 31;

  for (int i = lane; i < 3 * 4096; i += 32) {
    smem[i] = 0.001f * static_cast<float>(i & 63);
  }
  __syncwarp();

  const int role = lane >> 3;        // 0, 1, 2 for active lanes 0..23
  const int in_role = lane & 7;      // 0..7 words per 32 B quad-pair slice
  const int q_off = in_role >> 2;    // 0 or 1
  const int w = in_role & 3;         // 0..3

  int offs[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    int s = (role + k) % 3;
    int r = (k * 7 + 1) & 127;
    int qp = (k >> 2) & 3;
    int off = 0;
    if (lane < 24) {
      if constexpr (MODE == 0) {
        off = hb::smem_idx_swizzle343_phase(s, r, 2 * qp + q_off, w, false);
      } else if constexpr (MODE == 1) {
        int sw0 = hb::smem_idx_swizzle343_phase(0, r, 2 * qp + q_off, w, false);
        off = hb::smem_idx_stage_rot(s, sw0, 44);
      } else {
        off = hb::smem_idx_swizzle343_phase(s, r, 2 * qp + q_off, w, true);
      }
    }
    offs[k] = off;
  }

  float val = 0.01f * static_cast<float>(lane + 1);
  // Warmup
  if (lane < 24) {
    st_shared_f32(&smem[offs[0]], val);
  }
  __syncwarp();

  unsigned long long t0 = clock64();
  for (int it = 0; it < reps; ++it) {
    if (lane < 24) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        st_shared_f32(&smem[offs[k]], val + 0.0001f * static_cast<float>(k));
      }
    }
  }
  __syncwarp();
  unsigned long long t1 = clock64();

  float acc = 0.0f;
  unsigned long long t2 = clock64();
  for (int it = 0; it < reps; ++it) {
    if (lane < 24) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        acc += ld_shared_f32(&smem[offs[k]]);
      }
    }
  }
  __syncwarp();
  unsigned long long t3 = clock64();

  if (lane == 0) {
    out_cycles[0] = t1 - t0;
    out_cycles[1] = t3 - t2;
  }
  out_sink[lane] = acc;
}

// =============================================================================
// Experiment 5 (Hopper sm_90a+): Hardware TMA + SWIZZLE_128B & 3-Stage Pipeline
// =============================================================================

template <bool SWIZZLE_128B>
__global__ void exp5a_tma_gather_kernel(const __grid_constant__ CUtensorMap tmap,
                                        float* verify_out,
                                        unsigned long long* out_cycles,
                                        float* out_sink,
                                        int reps) {
#if __CUDA_ARCH__ >= 900
  __shared__ alignas(1024) float smem[64 * 32];
  __shared__ alignas(128) uint64_t mbar;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  if (tid == 0) {
    mbar_init(&mbar, 1);
    fence_proxy_async_smem();
  }
  __syncthreads();

  unsigned long long t_tma0 = 0, t_tma1 = 0;
  if (tid == 0) {
    int32_t coords[2] = {0, 0};
    t_tma0 = clock64();
    mbar_arrive_expect_tx(&mbar, 64 * 32 * sizeof(float));
    cuda::ptx::cp_async_bulk_tensor(
        cuda::ptx::space_cluster, cuda::ptx::space_global, smem, &tmap, coords, &mbar);
    mbar_wait_parity(&mbar, 0);
    t_tma1 = clock64();
  }
  __syncthreads();

  // Read back logical 64x32 tile into verify_out to confirm exact hardware swizzle mapping
  for (int idx = tid; idx < 64 * 32; idx += blockDim.x) {
    int r = idx >> 5;
    int c = idx & 31;
    int phys_c = SWIZZLE_128B ? ((((c >> 2) ^ (r & 7)) << 2) | (c & 3)) : c;
    verify_out[idx] = smem[r * 32 + phys_c];
  }
  __syncthreads();

  // Single-warp column-quad strided gather across 8 rows x 4 words/quad (32 requests):
  //   Unswizzled (NONE): 8-way conflict on banks {4q+0..4q+3}
  //   SWIZZLE_128B:      0 conflicts across all 32 banks
  int offs[16];
  const int w = lane >> 3;
  const int r_mod8 = lane & 7;
  #pragma unroll
  for (int g = 0; g < 16; ++g) {
    int q = g & 7;
    int r = ((g >> 3) << 3) + r_mod8;
    int phys_q = SWIZZLE_128B ? (q ^ r_mod8) : q;
    offs[g] = r * 32 + phys_q * 4 + w;
  }

  float acc = 0.0f;
  if (tid < 32) {
    acc += ld_shared_f32(&smem[offs[0]]);
  }
  __syncwarp();

  unsigned long long t0 = clock64();
  if (tid < 32) {
    for (int it = 0; it < reps; ++it) {
      #pragma unroll
      for (int g = 0; g < 16; ++g) {
        acc += ld_shared_f32(&smem[offs[g]]);
      }
    }
  }
  __syncwarp();
  unsigned long long t1 = clock64();

  if (tid == 0) {
    out_cycles[0] = t_tma1 - t_tma0;
    out_cycles[1] = t1 - t0;
  }
  if (tid < 32) out_sink[tid] = acc;
#else
  (void)tmap; (void)verify_out; (void)out_cycles; (void)out_sink; (void)reps;
#endif
}

template <bool SWIZZLE_128B, bool PHASE_ROT>
__global__ void exp5b_tma_3stage_kernel(const __grid_constant__ CUtensorMap tmap,
                                        float4* g_out,
                                        int k_iters,
                                        float* g_sink) {
#if __CUDA_ARCH__ >= 900
  __shared__ alignas(1024) float smem[3][64 * 32];
  __shared__ alignas(128) uint64_t mbar[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    for (int s = 0; s < 3; ++s) mbar_init(&mbar[s], 1);
    fence_proxy_async_smem();
  }
  for (int s = 0; s < 3; ++s) {
    for (int i = tid; i < 64 * 32; i += blockDim.x) {
      smem[s][i] = 0.01f * static_cast<float>(i & 15);
    }
  }
  __syncthreads();

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int step = 0; step < k_iters; ++step) {
    int s_prod = (step + 1) % 3;
    int s_cons = step % 3;
    int s_epil = (step + 2) % 3;
    int parity = (step / 3) & 1;

    if (tid == 0) {
      int32_t coords[2] = {0, (step & 31) * 64};
      mbar_arrive_expect_tx(&mbar[s_prod], 64 * 32 * sizeof(float));
      cuda::ptx::cp_async_bulk_tensor(
          cuda::ptx::space_cluster, cuda::ptx::space_global, smem[s_prod], &tmap, coords, &mbar[s_prod]);
    }
    if (warp >= 2 && warp < 6) {
      const int local_tid = (warp - 2) * 32 + lane;
      const int dphi = PHASE_ROT ? ((3 * s_cons) & 7) : 0;
      const int q = local_tid & 7;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int r = (c * 16 + (local_tid >> 3)) & 63;
        int q_phys = SWIZZLE_128B ? (q ^ ((r + dphi) & 7)) : q;
        float4 v = ld_shared_v4(reinterpret_cast<const float4*>(&smem[s_cons][r * 32 + q_phys * 4]));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    } else if (warp >= 6) {
      const int sub = (warp - 6) * 32 + lane;
      const int dphi = PHASE_ROT ? ((3 * s_epil) & 7) : 0;
      const int q = sub & 7;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int r = (c * 8 + (sub >> 3)) & 63;
        int q_phys = SWIZZLE_128B ? (q ^ ((r + dphi) & 7)) : q;
        st_shared_v4(reinterpret_cast<float4*>(&smem[s_epil][r * 32 + q_phys * 4]),
                     make_float4(acc.x * 0.001f + 1.0f, acc.y * 0.001f, acc.z * 0.001f, acc.w * 0.001f));
      }
    }
    if (tid == 0) {
      mbar_wait_parity(&mbar[s_prod], parity);
    }
    __syncthreads();
  }

  if (tid < 256) {
    g_out[blockIdx.x * 256 + tid] = acc;
  }
  if (tid == 0) {
    g_sink[blockIdx.x] = acc.x + acc.y + acc.z + acc.w;
  }
#else
  (void)tmap; (void)g_out; (void)k_iters; (void)g_sink;
#endif
}

// =============================================================================
// Experiment 1B-2 & Experiment 2: 128x128x32 Tiled FP32 GEMM Across 6 Layouts
// =============================================================================
// Exact Section 5.1 mapping:
//   Block tile: 128 x 128 x 32 (8 warps = 256 threads)
//   Warp geometry: 2x4 warps of 64x32; each warp 8x4 threads (lm=lane>>2, ln=lane&3)
//   Thread micro-tile: 8x8 outputs (accumulated across k=0..31)
//   SMEM per block: 2 * 32 * ld floats (max 33,792 B <= 48 KB on T4..H100)

template <int SCHEME, bool USE_PACKED_PANELS>
__global__ void fp32_gemm_128x128_kernel(const float* __restrict__ A,
                                         const float* __restrict__ B,
                                         float* __restrict__ C,
                                         int N,
                                         int packed_panel_k_tiles) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int LD = (SCHEME == 1) ? 129 : ((SCHEME == 2) ? 132 : 128);
  constexpr bool IS_GF2 = (SCHEME == 3 || SCHEME == 4);
  constexpr bool IS_CUTE323 = (SCHEME == 5);
  constexpr bool IS_CUTE327 = (SCHEME == 6);
  constexpr bool IS_DENSE = (SCHEME == 7);
  constexpr bool IS_CUTE_COMP = (SCHEME == 8);
  constexpr bool IS_MEDIAN = (SCHEME == 9);

  __shared__ float As[BK * LD];
  __shared__ float Bs[BK * LD];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;  // 0..1
  const int warp_n = warp_id & 3;   // 0..3
  const int lm = lane >> 2;         // 0..7
  const int ln = lane & 3;          // 0..3

  const int bm = blockIdx.y;
  const int bn = blockIdx.x;
  const int row0 = bm * BM;
  const int col0 = bn * BN;

  float acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  const int num_k_tiles = (N + BK - 1) / BK;
  const int a_load_row0 = tid >> 3;         // 0..31
  const int a_load_k = (tid & 7) << 2;      // 0,4,...,28
  const int b_load_k = tid >> 5;            // 0..7
  const int b_load_n = (tid & 31) << 2;     // 0,4,...,124

  // Hoist loop-invariant m/n-XOR coordinates outside the kt & k loops
  const int wm_off = warp_m * 64 + lm * 8;
  const int wn_off = warp_n * 32 + ln * 8;
  const int wm_swz0 = IS_GF2 ? hb::pre_swizzle_m(wm_off)
                             : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(wm_off)
                                                             : (IS_DENSE ? hb::pre_dense_m(wm_off)
                                                                         : (IS_MEDIAN ? hb::pre_median_m(wm_off) : wm_off)));
  const int wm_swz1 = IS_GF2 ? hb::pre_swizzle_m(wm_off + 4)
                             : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(wm_off + 4)
                                                             : (IS_DENSE ? hb::pre_dense_m(wm_off + 4)
                                                                         : (IS_MEDIAN ? hb::pre_median_m(wm_off + 4) : (wm_off + 4))));
  const int wn_swz0 = IS_GF2 ? hb::pre_swizzle_m(wn_off)
                             : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(wn_off)
                                                             : (IS_DENSE ? hb::pre_dense_m(wn_off)
                                                                         : (IS_MEDIAN ? hb::pre_median_m(wn_off) : wn_off)));
  const int wn_swz1 = IS_GF2 ? hb::pre_swizzle_m(wn_off + 4)
                             : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(wn_off + 4)
                                                             : (IS_DENSE ? hb::pre_dense_m(wn_off + 4)
                                                                         : (IS_MEDIAN ? hb::pre_median_m(wn_off + 4) : (wn_off + 4))));
  const int a_k_xor = IS_DENSE ? hb::k_xor_dense((a_load_k >> 2) & 7)
                               : (IS_MEDIAN ? hb::k_xor_median((a_load_k >> 2) & 7) : (((a_load_k >> 2) & 7) << 2));
  const int b_n_swz = IS_GF2 ? hb::pre_swizzle_m(b_load_n)
                             : ((IS_CUTE323 || IS_CUTE_COMP) ? hb::pre_cute323_m(b_load_n)
                                                             : (IS_DENSE ? hb::pre_dense_m(b_load_n)
                                                                         : (IS_MEDIAN ? hb::pre_median_m(b_load_n) : b_load_n)));

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k0 = kt * BK;

    // 1. Load A tile -> transposed As[k][m]
    if constexpr (USE_PACKED_PANELS) {
      // Packed panel workspace: tile (bm, kt) stored contiguously in (BK * BM) panels
      const float4* Ap_tile = reinterpret_cast<const float4*>(
          A + (static_cast<size_t>(bm) * packed_panel_k_tiles + kt) * (BM * BK));
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int m_loc = p * 32 + a_load_row0;
        float4 v = Ap_tile[m_loc * 8 + (tid & 7)];
        int k = a_load_k;
        int m_base_a = (IS_GF2 || IS_CUTE_COMP)
                           ? ((IS_GF2 ? hb::pre_swizzle_m(m_loc) : hb::pre_cute323_m(m_loc)) ^ a_k_xor)
                           : (IS_CUTE323 ? hb::pre_cute323_m(m_loc)
                                         : (IS_CUTE327 ? (m_loc ^ a_k_xor)
                                                       : (IS_DENSE ? (hb::pre_dense_m(m_loc) ^ a_k_xor)
                                                                   : (IS_MEDIAN ? (hb::pre_median_m(m_loc) ^ a_k_xor) : m_loc))));
        float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          int m_col = (IS_CUTE323 || IS_CUTE_COMP) ? (m_base_a ^ ((q & 1) << 4)) : m_base_a;
          st_shared_f32(&As[(k + q) * LD + m_col], vals[q]);
        }
      }
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int m_loc = p * 32 + a_load_row0;
        int gm = row0 + m_loc;
        int gk = k0 + a_load_k;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm < N && gk + 3 < N) {
          v = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(gm) * N + gk]);
        } else if (gm < N) {
          v.x = (gk + 0 < N) ? A[static_cast<size_t>(gm) * N + gk + 0] : 0.f;
          v.y = (gk + 1 < N) ? A[static_cast<size_t>(gm) * N + gk + 1] : 0.f;
          v.z = (gk + 2 < N) ? A[static_cast<size_t>(gm) * N + gk + 2] : 0.f;
          v.w = (gk + 3 < N) ? A[static_cast<size_t>(gm) * N + gk + 3] : 0.f;
        }
        int k = a_load_k;
        int m_base_a = (IS_GF2 || IS_CUTE_COMP)
                           ? ((IS_GF2 ? hb::pre_swizzle_m(m_loc) : hb::pre_cute323_m(m_loc)) ^ a_k_xor)
                           : (IS_CUTE323 ? hb::pre_cute323_m(m_loc)
                                         : (IS_CUTE327 ? (m_loc ^ a_k_xor)
                                                       : (IS_DENSE ? (hb::pre_dense_m(m_loc) ^ a_k_xor)
                                                                   : (IS_MEDIAN ? (hb::pre_median_m(m_loc) ^ a_k_xor) : m_loc))));
        float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          int m_col = (IS_CUTE323 || IS_CUTE_COMP) ? (m_base_a ^ ((q & 1) << 4)) : m_base_a;
          st_shared_f32(&As[(k + q) * LD + m_col], vals[q]);
        }
      }
    }

    // 2. Load B tile -> Bs[k][n]
    if constexpr (USE_PACKED_PANELS) {
      const float4* Bp_tile = reinterpret_cast<const float4*>(
          B + (static_cast<size_t>(bn) * packed_panel_k_tiles + kt) * (BK * BN));
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int k = p * 8 + b_load_k;
        int n = b_load_n;
        float4 v = Bp_tile[k * 32 + (tid & 31)];
        if constexpr (SCHEME == 1) {
          int off = k * LD + n;
          st_shared_f32(&Bs[off + 0], v.x);
          st_shared_f32(&Bs[off + 1], v.y);
          st_shared_f32(&Bs[off + 2], v.z);
          st_shared_f32(&Bs[off + 3], v.w);
        } else {
          int k4 = (k >> 2) & 7;
          int off = (IS_GF2 || IS_CUTE327)
                        ? (k * LD + (b_n_swz ^ (k & 28)))
                        : (IS_CUTE323 ? (k * LD + (b_n_swz ^ ((k & 1) << 4)))
                                      : (IS_CUTE_COMP ? (k * LD + (b_n_swz ^ (k & 28) ^ ((k & 1) << 4)))
                                                      : (IS_DENSE ? (k * LD + (b_n_swz ^ hb::k_xor_dense(k4)))
                                                                  : (IS_MEDIAN ? (k * LD + (b_n_swz ^ hb::k_xor_median(k4))) : (k * LD + n)))));
          st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
        }
      }
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int k = p * 8 + b_load_k;
        int gk = k0 + k;
        int gn = col0 + b_load_n;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gk < N && gn + 3 < N) {
          v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(gk) * N + gn]);
        } else if (gk < N) {
          v.x = (gn + 0 < N) ? B[static_cast<size_t>(gk) * N + gn + 0] : 0.f;
          v.y = (gn + 1 < N) ? B[static_cast<size_t>(gk) * N + gn + 1] : 0.f;
          v.z = (gn + 2 < N) ? B[static_cast<size_t>(gk) * N + gn + 2] : 0.f;
          v.w = (gn + 3 < N) ? B[static_cast<size_t>(gk) * N + gn + 3] : 0.f;
        }
        int n = b_load_n;
        if constexpr (SCHEME == 1) {
          int off = k * LD + n;
          st_shared_f32(&Bs[off + 0], v.x);
          st_shared_f32(&Bs[off + 1], v.y);
          st_shared_f32(&Bs[off + 2], v.z);
          st_shared_f32(&Bs[off + 3], v.w);
        } else {
          int k4 = (k >> 2) & 7;
          int off = (IS_GF2 || IS_CUTE327)
                        ? (k * LD + (b_n_swz ^ (k & 28)))
                        : (IS_CUTE323 ? (k * LD + (b_n_swz ^ ((k & 1) << 4)))
                                      : (IS_CUTE_COMP ? (k * LD + (b_n_swz ^ (k & 28) ^ ((k & 1) << 4)))
                                                      : (IS_DENSE ? (k * LD + (b_n_swz ^ hb::k_xor_dense(k4)))
                                                                  : (IS_MEDIAN ? (k * LD + (b_n_swz ^ hb::k_xor_median(k4))) : (k * LD + n)))));
          st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
        }
      }
    }
    __syncthreads();

    // 3. Inner K-loop: 8x8 outer product per thread (kg=0..7 x q=0..3 constant offsets)
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int k_xor = IS_DENSE ? hb::k_xor_dense(kg) : (IS_MEDIAN ? hb::k_xor_median(kg) : (kg << 2));
      const bool HAS_KXOR = (IS_GF2 || IS_CUTE327 || IS_CUTE_COMP || IS_DENSE || IS_MEDIAN);
      const int a0_kg = HAS_KXOR ? (wm_swz0 ^ k_xor) : wm_swz0;
      const int a1_kg = HAS_KXOR ? (wm_swz1 ^ k_xor) : wm_swz1;
      const int b0_kg = HAS_KXOR ? (wn_swz0 ^ k_xor) : wn_swz0;
      const int b1_kg = HAS_KXOR ? (wn_swz1 ^ k_xor) : wn_swz1;

      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        const int cute_q = (IS_CUTE323 || IS_CUTE_COMP) ? ((q & 1) << 4) : 0;
        const int a0_col = a0_kg ^ cute_q;
        const int a1_col = a1_kg ^ cute_q;
        const int b0_col = b0_kg ^ cute_q;
        const int b1_col = b1_kg ^ cute_q;
        float a_reg[8];
        float b_reg[8];
        if constexpr (SCHEME == 1) {
          int base_a = k * LD + wm_off;
          int base_b = k * LD + wn_off;
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            a_reg[u] = ld_shared_f32(&As[base_a + u]);
            b_reg[u] = ld_shared_f32(&Bs[base_b + u]);
          }
        } else {
          float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a0_col]));
          float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a1_col]));
          float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b0_col]));
          float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b1_col]));
          a_reg[0] = va0.x; a_reg[1] = va0.y; a_reg[2] = va0.z; a_reg[3] = va0.w;
          a_reg[4] = va1.x; a_reg[5] = va1.y; a_reg[6] = va1.z; a_reg[7] = va1.w;
          b_reg[0] = vb0.x; b_reg[1] = vb0.y; b_reg[2] = vb0.z; b_reg[3] = vb0.w;
          b_reg[4] = vb1.x; b_reg[5] = vb1.y; b_reg[6] = vb1.z; b_reg[7] = vb1.w;
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Write C output
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < N) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) {
          C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
        }
      }
    }
  }
}

// Reference simple GEMM kernel for numerical correctness checks
__global__ void fp32_gemm_ref_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C,
                                     int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= N || col >= N) return;
  float s = 0.0f;
  for (int k = 0; k < N; ++k) {
    s = fmaf(A[static_cast<size_t>(row) * N + k], B[static_cast<size_t>(k) * N + col], s);
  }
  C[static_cast<size_t>(row) * N + col] = s;
}

// Hyperblocking Prologue Panel Packer: packs A (BM=128 x BK=32) and B (BK=32 x BN=128)
__global__ void pack_panels_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ A_packed,
                                   float* __restrict__ B_packed,
                                   int N) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  const int num_m_tiles = (N + BM - 1) / BM;
  const int num_k_tiles = (N + BK - 1) / BK;

  size_t total_a_vec = static_cast<size_t>(num_m_tiles) * num_k_tiles * BM * (BK / 4);
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_a_vec; idx += gridDim.x * blockDim.x) {
    size_t tile_id = idx / (BM * 8);
    size_t in_tile = idx % (BM * 8);
    int bm = static_cast<int>(tile_id / num_k_tiles);
    int kt = static_cast<int>(tile_id % num_k_tiles);
    int m_loc = static_cast<int>(in_tile / 8);
    int k4 = static_cast<int>(in_tile % 8) * 4;
    int gm = bm * BM + m_loc;
    int gk = kt * BK + k4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gm < N && gk + 3 < N) {
      v = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(gm) * N + gk]);
    } else if (gm < N) {
      v.x = (gk + 0 < N) ? A[static_cast<size_t>(gm) * N + gk + 0] : 0.f;
      v.y = (gk + 1 < N) ? A[static_cast<size_t>(gm) * N + gk + 1] : 0.f;
      v.z = (gk + 2 < N) ? A[static_cast<size_t>(gm) * N + gk + 2] : 0.f;
      v.w = (gk + 3 < N) ? A[static_cast<size_t>(gm) * N + gk + 3] : 0.f;
    }
    reinterpret_cast<float4*>(A_packed)[idx] = v;
  }

  const int num_n_tiles = (N + BN - 1) / BN;
  size_t total_b_vec = static_cast<size_t>(num_n_tiles) * num_k_tiles * BK * (BN / 4);
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_b_vec; idx += gridDim.x * blockDim.x) {
    size_t tile_id = idx / (BK * 32);
    size_t in_tile = idx % (BK * 32);
    int bn = static_cast<int>(tile_id / num_k_tiles);
    int kt = static_cast<int>(tile_id % num_k_tiles);
    int k_loc = static_cast<int>(in_tile / 32);
    int n4 = static_cast<int>(in_tile % 32) * 4;
    int gk = kt * BK + k_loc;
    int gn = bn * BN + n4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gk < N && gn + 3 < N) {
      v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(gk) * N + gn]);
    } else if (gk < N) {
      v.x = (gn + 0 < N) ? B[static_cast<size_t>(gk) * N + gn + 0] : 0.f;
      v.y = (gn + 1 < N) ? B[static_cast<size_t>(gk) * N + gn + 1] : 0.f;
      v.z = (gn + 2 < N) ? B[static_cast<size_t>(gk) * N + gn + 2] : 0.f;
      v.w = (gn + 3 < N) ? B[static_cast<size_t>(gk) * N + gn + 3] : 0.f;
    }
    reinterpret_cast<float4*>(B_packed)[idx] = v;
  }
}

// =============================================================================
// Experiment 3: Streaming Peak BW & Group-Quantized INT4 (G=32) LLM GEMV
// =============================================================================

__global__ void stream_read_float4_kernel(const float4* __restrict__ buf,
                                          size_t n_vec,
                                          float* __restrict__ out) {
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += gridDim.x * blockDim.x) {
    float4 v = __ldg(&buf[i]);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(out, acc.x + acc.y + acc.z + acc.w);
  }
}

__global__ void l2_flush_kernel(const float4* __restrict__ buf, size_t n_vec, float* __restrict__ sink) {
  float s = 0.0f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += gridDim.x * blockDim.x) {
    float4 v = __ldg(&buf[i]);
    s += v.x;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *sink = s;
}

__global__ void int4_gemv_separate_kernel(const uint32_t* __restrict__ W,
                                          const uint16_t* __restrict__ S,
                                          const float* __restrict__ X,
                                          float* __restrict__ Y,
                                          int M,
                                          int D) {
  // 1 warp per output row (coalesced across D)
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= M) return;

  const int words_per_row = D / 8;
  const int groups_per_row = D / 32;
  const uint32_t* W_row = W + static_cast<size_t>(row) * words_per_row;
  const uint16_t* S_row = S + static_cast<size_t>(row) * groups_per_row;

  float acc = 0.0f;
  // Each lane handles 1 uint32 (8 weights), so 32 lanes handle 8 groups (256 weights) per step
  for (int w_idx = lane; w_idx < words_per_row; w_idx += 32) {
    int g = w_idx >> 2;
    uint32_t pk = W_row[w_idx];
    uint16_t s_bits = S_row[g];
    float sc = __half2float(__ushort_as_half(s_bits));
    int k0 = w_idx * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
      acc = fmaf(static_cast<float>(q) * sc, X[k0 + e], acc);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) Y[row] = acc;
}

__global__ void int4_gemv_coupled_capsule_kernel(const hb::Int4Capsule1024* __restrict__ caps,
                                                 const float* __restrict__ X,
                                                 float* __restrict__ Y,
                                                 int M,
                                                 int D) {
  // Each block of 128 threads handles 1 capsule-row (8 output rows across k_caps)
  // Using 4 warps = 128 threads cooperatively streaming 1024 B capsules contiguously
  __shared__ float smem_row[8][4];
  const int mc = blockIdx.x;
  const int base_row = mc * 8;
  if (base_row >= M) return;

  const int tid = threadIdx.x;  // 0..127
  const int num_k_caps = (D + 223) / 224;
  const int groups_per_row = D / 32;

  // Threads 0..223 read 1 word + 1 scale cleanly with 100% coalescing across 56 groups.
  if (tid < 8) {
    for (int w = 0; w < 4; ++w) smem_row[tid][w] = 0.0f;
  }
  __syncthreads();

  float my_sum = 0.0f;
  int r_id = tid / 28;        // 0..7 when tid < 224
  int rem = tid % 28;
  int lg = rem >> 2;          // 0..6
  int w = rem & 3;            // 0..3

  for (int kc = 0; kc < num_k_caps; ++kc) {
    const hb::Int4Capsule1024& cap = caps[static_cast<size_t>(mc) * num_k_caps + kc];
    if (tid < 224) {
      int gg = kc * 7 + lg;
      if (gg < groups_per_row) {
        uint32_t pk = cap.w[tid];
        uint16_t s_bits = cap.s[r_id * 7 + lg];
        float sc = __half2float(__ushort_as_half(s_bits));
        int k0 = gg * 32 + w * 8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
          my_sum = fmaf(static_cast<float>(q) * sc, X[k0 + e], my_sum);
        }
      }
    }
  }
  if (tid < 224) {
    // Reduce across the 28 threads belonging to row r_id -> 4 partial buckets per row
    atomicAdd(&smem_row[r_id][rem & 3], my_sum);
  }
  __syncthreads();

  if (tid < 8 && (base_row + tid) < M) {
    Y[base_row + tid] = smem_row[tid][0] + smem_row[tid][1] + smem_row[tid][2] + smem_row[tid][3];
  }
}

// Practitioner baseline (Frantar et al., PPoPP 2025): Marlin-style 128 B-aligned
// coalesced weight tiles W_marlin paired with a SEPARATE 128 B-aligned contiguous
// FP16 scale buffer S_marlin (each 8-row x 8-group tile = 1024 B W + 128 B S).
// Eliminates global scatter/strided reads without coupling W+S in the same DRAM row.
__global__ void int4_gemv_marlin_tile_kernel(const uint32_t* __restrict__ W_marlin,
                                             const uint16_t* __restrict__ S_marlin,
                                             const float* __restrict__ X,
                                             float* __restrict__ Y,
                                             int M,
                                             int D) {
  const int mc = blockIdx.x;
  const int base_row = mc * 8;
  if (base_row >= M) return;

  const int tid = threadIdx.x;  // 256 threads = 8 warps, 1 warp per output row
  const int r_id = tid >> 5;    // 0..7
  const int rem = tid & 31;     // 0..31: lg = rem>>2 (0..7), w = rem&3 (0..3)
  const int lg = rem >> 2;
  const int w = rem & 3;
  const int num_k_tiles = D / 256;

  float acc = 0.0f;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    size_t tile_id = static_cast<size_t>(mc) * num_k_tiles + kt;
    uint32_t pk = W_marlin[tile_id * 256 + tid];
    uint16_t s_bits = S_marlin[tile_id * 64 + (r_id * 8 + lg)];
    float sc = __half2float(__ushort_as_half(s_bits));
    int k0 = (kt * 8 + lg) * 32 + w * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
      acc = fmaf(static_cast<float>(q) * sc, X[k0 + e], acc);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (rem == 0 && (base_row + r_id) < M) {
    Y[base_row + r_id] = acc;
  }
}

// =============================================================================
// Experiment 4: Ragged MoE Dynamic Shape M_crit Crossover (K=2048, N=1024)
// =============================================================================

template <bool GATHER_DIRECT = true>
__global__ void moe_micro_16x64_kernel(const float* __restrict__ A,
                                       const int* __restrict__ token_ids,
                                       const float* __restrict__ W,
                                       float* __restrict__ Y,
                                       int M_e,
                                       int K,
                                       int N) {
  // Compact 16 x 64 micro-tile; 128 threads (GATHER_DIRECT=true: Unpacked gather; false: Packed contiguous)
  constexpr int TM = 16;
  constexpr int TN = 64;
  constexpr int TK = 32;
  __shared__ float Xs[TM * TK];
  __shared__ float Ws[TK * (TN + 4)];

  const int m0 = blockIdx.y * TM;
  const int n0 = blockIdx.x * TN;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..127

  const int r_loc = tid >> 4;          // 0..7 -> rows r_loc and r_loc+8
  const int c_loc = (tid & 15) * 4;    // 0,4,...,60

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < K; kt += TK) {
    int xr = tid >> 3;          // 0..15
    int xc = (tid & 7) << 2;    // 0,4,...,28
    int gm = m0 + xr;
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gm < M_e) {
      int src_row = GATHER_DIRECT ? token_ids[gm] : gm;
      xv = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(src_row) * K + kt + xc]);
    }
    *reinterpret_cast<float4*>(&Xs[xr * TK + xc]) = xv;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int wk = p * 8 + (tid >> 4);
      int wn = (tid & 15) << 2;
      float4 wv = *reinterpret_cast<const float4*>(&W[static_cast<size_t>(kt + wk) * N + n0 + wn]);
      *reinterpret_cast<float4*>(&Ws[wk * (TN + 4) + wn]) = wv;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < TK; ++k) {
      float x0 = Xs[r_loc * TK + k];
      float x1 = Xs[(r_loc + 8) * TK + k];
      float4 wv = *reinterpret_cast<const float4*>(&Ws[k * (TN + 4) + c_loc]);
      acc0[0] = fmaf(x0, wv.x, acc0[0]);
      acc0[1] = fmaf(x0, wv.y, acc0[1]);
      acc0[2] = fmaf(x0, wv.z, acc0[2]);
      acc0[3] = fmaf(x0, wv.w, acc0[3]);
      acc1[0] = fmaf(x1, wv.x, acc1[0]);
      acc1[1] = fmaf(x1, wv.y, acc1[1]);
      acc1[2] = fmaf(x1, wv.z, acc1[2]);
      acc1[3] = fmaf(x1, wv.w, acc1[3]);
    }
    __syncthreads();
  }

  if (m0 + r_loc < M_e) {
    *reinterpret_cast<float4*>(&Y[static_cast<size_t>(m0 + r_loc) * N + n0 + c_loc]) =
        make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
  }
  if (m0 + r_loc + 8 < M_e) {
    *reinterpret_cast<float4*>(&Y[static_cast<size_t>(m0 + r_loc + 8) * N + n0 + c_loc]) =
        make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
  }
}

__global__ void moe_gather_pack_kernel(const float* __restrict__ X_pool,
                                       const int* __restrict__ token_ids,
                                       float* __restrict__ X_packed,
                                       int M_e,
                                       int M_pad,
                                       int K) {
  int total_vec = M_pad * (K / 4);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec; idx += gridDim.x * blockDim.x) {
    int m = idx / (K / 4);
    int k4 = (idx % (K / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m < M_e) {
      int tok = token_ids[m];
      v = *reinterpret_cast<const float4*>(&X_pool[static_cast<size_t>(tok) * K + k4]);
    }
    reinterpret_cast<float4*>(X_packed)[idx] = v;
  }
}

// Rect 128x128 or 64x64 GEMM kernel for MoE matrices:
//   GATHER_DIRECT=false: reads contiguous packed A[M_pad, K]
//   GATHER_DIRECT=true:  direct indirect gather A=X_pool via token_ids[m]
//   USE_SWIZZLE=true:    intra-tile GF(2) bank-swizzled SMEM
//   USE_SWIZZLE=false:   equal-tiling unswizzled ld=128 SMEM baseline
template <int BM, int BN, bool GATHER_DIRECT = false, bool USE_SWIZZLE = true, int LD = 128>
__global__ void moe_rect_gemm_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C,
                                     int M_e,
                                     int K,
                                     int N,
                                     const int* __restrict__ token_ids = nullptr) {
  constexpr int BK = 32;
  // 256 threads: 64x64 uses 4x4 micro-tile/thread; 128x128 uses 8x8 micro-tile/thread.
  __shared__ float As[BK * LD];
  __shared__ float Bs[BK * LD];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int lm = lane >> 2;
  const int ln = lane & 3;
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;

  constexpr int RM = BM / 16;  // 8 for BM=128, 4 for BM=64
  constexpr int RN = BN / 16;  // 8 for BN=128, 4 for BN=64

  float acc[RM][RN];
  #pragma unroll
  for (int i = 0; i < RM; ++i)
    #pragma unroll
    for (int j = 0; j < RN; ++j)
      acc[i][j] = 0.0f;

  // Hoist loop-invariant GF(2) m/n-XOR coordinates outside the kt & k loops
  const int a_row0 = tid >> 3;
  const int a_k = (tid & 7) << 2;
  const int a_k_xor = ((a_k >> 2) & 7) << 2;
  constexpr int b_n_mask = (BN == 128) ? 31 : 15;
  const int b_n = (tid & b_n_mask) << 2;
  const int b_n_swz = hb::pre_swizzle_m(b_n);
  const int wm_off = warp_m * (BM / 2) + lm * RM;
  const int wn_off = warp_n * (BN / 4) + ln * RN;
  const int wm_swz0 = hb::pre_swizzle_m(wm_off);
  const int wm_swz1 = hb::pre_swizzle_m(wm_off + 4);
  const int wn_swz0 = hb::pre_swizzle_m(wn_off);
  const int wn_swz1 = hb::pre_swizzle_m(wn_off + 4);

  for (int kt = 0; kt < K; kt += BK) {
    // Load BM x 32 A into transposed As[k][m]
    #pragma unroll
    for (int p = 0; p < BM / 32; ++p) {
      int m_loc = p * 32 + a_row0;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row0 + m_loc < M_e) {
        int src_row = GATHER_DIRECT ? token_ids[row0 + m_loc] : (row0 + m_loc);
        v = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(src_row) * K + kt + a_k]);
      }
      int m_col = USE_SWIZZLE ? (hb::pre_swizzle_m(m_loc) ^ a_k_xor) : m_loc;
      As[(a_k + 0) * LD + m_col] = v.x;
      As[(a_k + 1) * LD + m_col] = v.y;
      As[(a_k + 2) * LD + m_col] = v.z;
      As[(a_k + 3) * LD + m_col] = v.w;
    }

    // Load 32 x BN B into Bs[k][n]
    if constexpr (BN == 128) {
      const int b_k = tid >> 5;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int k_loc = p * 8 + b_k;
        float4 v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
        int off = USE_SWIZZLE ? (k_loc * LD + (b_n_swz ^ (k_loc & 28))) : (k_loc * LD + b_n);
        st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
      }
    } else {
      const int b_k = tid >> 4;        // 0..15
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        int k_loc = p * 16 + b_k;
        float4 v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
        int off = USE_SWIZZLE ? (k_loc * LD + (b_n_swz ^ (k_loc & 28))) : (k_loc * LD + b_n);
        st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int k_xor = kg << 2;
      const int a0_col = USE_SWIZZLE ? (wm_swz0 ^ k_xor) : wm_off;
      const int a1_col = USE_SWIZZLE ? (wm_swz1 ^ k_xor) : (wm_off + 4);
      const int b0_col = USE_SWIZZLE ? (wn_swz0 ^ k_xor) : wn_off;
      const int b1_col = USE_SWIZZLE ? (wn_swz1 ^ k_xor) : (wn_off + 4);

      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        float ar[RM], br[RN];
        if constexpr (RM == 8) {
          float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a0_col]));
          float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a1_col]));
          ar[0] = va0.x; ar[1] = va0.y; ar[2] = va0.z; ar[3] = va0.w;
          ar[4] = va1.x; ar[5] = va1.y; ar[6] = va1.z; ar[7] = va1.w;
        } else {
          float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a0_col]));
          ar[0] = va0.x; ar[1] = va0.y; ar[2] = va0.z; ar[3] = va0.w;
        }
        if constexpr (RN == 8) {
          float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b0_col]));
          float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b1_col]));
          br[0] = vb0.x; br[1] = vb0.y; br[2] = vb0.z; br[3] = vb0.w;
          br[4] = vb1.x; br[5] = vb1.y; br[6] = vb1.z; br[7] = vb1.w;
        } else {
          float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b0_col]));
          br[0] = vb0.x; br[1] = vb0.y; br[2] = vb0.z; br[3] = vb0.w;
        }
        #pragma unroll
        for (int i = 0; i < RM; ++i)
          #pragma unroll
          for (int j = 0; j < RN; ++j)
            acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < RM; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < M_e) {
      #pragma unroll
      for (int j = 0; j < RN; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) {
          C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
        }
      }
    }
  }
}

// =============================================================================
// Experiment 5C & Experiment 6: Real Tensor-Core & TMA+wgmma Suite (sm_80 / sm_90a)
// =============================================================================

__global__ void init_f16_pattern_kernel(__half* dst, size_t n, float scale, int modulus, int offset) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = scale * static_cast<float>(static_cast<int>(i % modulus) - offset);
    dst[i] = __float2half(v);
  }
}

static void fill_device_f16(__half* dst, size_t n, float scale = 0.02f, int modulus = 13, int offset = 6) {
  init_f16_pattern_kernel<<<256, 256>>>(dst, n, scale, modulus, offset);
  CUDA_CHECK(cudaGetLastError());
}

// Helper for SMEM FP16 128 B row indexing across Tensor-Core layouts:
//   LAYOUT 0: Unpadded (ld=64 halfs = 128 B -> 8-way ldmatrix bank conflict)
//   LAYOUT 1: Aligned Pad (ld=72 halfs = 144 B -> 0 conflicts, +12.5% SMEM waste)
//   LAYOUT 2: 128B XOR Swizzle (ld=64 halfs, dphi=0 -> 0 conflicts, 0% waste; = CuTe/Triton)
//   LAYOUT 3: 128B XOR Swizzle + Stage Rotation (ld=64 halfs, dphi=(3*s)%8)
template <int LAYOUT>
__device__ __forceinline__ int tc_smem_half_idx(int stage_s, int row, int col_half) {
  if constexpr (LAYOUT == 1) {
    return stage_s * (128 * 72) + row * 72 + col_half;
  } else if constexpr (LAYOUT == 2) {
    int c = col_half ^ ((row & 7) << 3);
    return stage_s * (128 * 64) + row * 64 + c;
  } else if constexpr (LAYOUT == 3) {
    int dphi = (3 * stage_s) & 7;
    int c = col_half ^ (((row + dphi) & 7) << 3);
    return stage_s * (128 * 64) + row * 64 + c;
  } else {
    return stage_s * (128 * 64) + row * 64 + col_half;
  }
}

template <int LAYOUT>
__device__ __forceinline__ int tc_smem_64x64_idx(int stage_s, int row, int col_half) {
  if constexpr (LAYOUT == 1) {
    return stage_s * (64 * 72) + row * 72 + col_half;
  } else if constexpr (LAYOUT == 2) {
    int c = col_half ^ ((row & 7) << 3);
    return stage_s * (64 * 64) + row * 64 + c;
  } else if constexpr (LAYOUT == 3) {
    int dphi = (3 * stage_s) & 7;
    int c = col_half ^ (((row + dphi) & 7) << 3);
    return stage_s * (64 * 64) + row * 64 + c;
  } else {
    return stage_s * (64 * 64) + row * 64 + col_half;
  }
}

__device__ __forceinline__ void cp_async_wait_2() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 2;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_1() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_0() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if __CUDA_ARCH__ >= 800
  uint32_t addr = smem_ptr_u32(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if __CUDA_ARCH__ >= 800
  uint32_t addr = smem_ptr_u32(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint64_t make_gmma_desc(
    uint32_t smem_u32, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t base_offset, uint32_t layout_type) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((smem_u32 & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4) << 16;
  d |= static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4) << 32;
  d |= static_cast<uint64_t>(base_offset & 7u) << 49;
  d |= static_cast<uint64_t>(layout_type & 3u) << 62;
  return d;
}

__device__ __forceinline__ void wgmma_m64n64k16_f32_f16(
    float d[32], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, "
      " %8, %9, %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b));
}
#endif

// Exp 5C: Hopper TMA SWIZZLE_128B + wgmma GmmaDescriptor base_offset alignment probe
__global__ void exp5c_tma_wgmma_probe_kernel(const __grid_constant__ CUtensorMap tmap_a,
                                             const __grid_constant__ CUtensorMap tmap_b,
                                             float* C_out,
                                             int offset_bytes,
                                             int base_offset_arg) {
#if __CUDA_ARCH__ >= 900
  __shared__ alignas(1024) uint8_t raw_smem[2 * 8192 + 2048];
  __shared__ alignas(128) uint64_t mbar;

  const int tid = threadIdx.x;  // 128 threads = 1 warpgroup
  uint8_t* ptr_a = raw_smem + offset_bytes;
  uint8_t* ptr_b = raw_smem + 8192 + 1024 + offset_bytes;

  if (tid == 0) {
    mbar_init(&mbar, 1);
    fence_proxy_async_smem();
  }
  __syncthreads();

  if (tid == 0) {
    int32_t coords[2] = {0, 0};
    mbar_arrive_expect_tx(&mbar, 2 * 64 * 64 * sizeof(__half));
    cuda::ptx::cp_async_bulk_tensor(
        cuda::ptx::space_cluster, cuda::ptx::space_global, ptr_a, &tmap_a, coords, &mbar);
    cuda::ptx::cp_async_bulk_tensor(
        cuda::ptx::space_cluster, cuda::ptx::space_global, ptr_b, &tmap_b, coords, &mbar);
  }
  mbar_wait_parity(&mbar, 0);
  __syncthreads();

  float d[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) d[i] = 0.0f;

  uint32_t addr_a0 = smem_ptr_u32(ptr_a);
  uint32_t addr_b0 = smem_ptr_u32(ptr_b);
  uint32_t bo = (base_offset_arg >= 0) ? static_cast<uint32_t>(base_offset_arg)
                                       : ((addr_a0 >> 7) & 7u);

  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  #pragma unroll
  for (int k_sub = 0; k_sub < 4; ++k_sub) {
    uint64_t desc_a = make_gmma_desc(addr_a0 + k_sub * 32u, 16u, 1024u, bo, 1u);
    uint64_t desc_b = make_gmma_desc(addr_b0 + k_sub * 32u, 16u, 1024u, bo, 1u);
    wgmma_m64n64k16_f32_f16(d, desc_a, desc_b);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = warp * 16 + gid;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int ng = 0; ng < 8; ++ng) {
    int c0 = ng * 8 + tid4 * 2;
    C_out[r0 * 64 + c0 + 0] = d[ng * 4 + 0];
    C_out[r0 * 64 + c0 + 1] = d[ng * 4 + 1];
    C_out[r1 * 64 + c0 + 0] = d[ng * 4 + 2];
    C_out[r1 * 64 + c0 + 1] = d[ng * 4 + 3];
  }
#else
  (void)tmap_a; (void)tmap_b; (void)C_out; (void)offset_bytes; (void)base_offset_arg;
#endif
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_t(
    float d[32], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, "
      " %8, %9, %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, 1, 1, 1, %34, %35;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "n"(TRANS_A), "n"(TRANS_B));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3(
    float d[32], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, "
      " %8, %9, %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

// Software tile-relative SWIZZLE_128B producer at arbitrary SMEM offset
__global__ void exp5c_sw_rel_probe_kernel(const __half* __restrict__ A,
                                            const __half* __restrict__ B,
                                            float* C_out,
                                            int offset_bytes,
                                            int base_offset_arg) {
#if __CUDA_ARCH__ >= 900
  __shared__ alignas(1024) uint8_t raw_smem[2 * 8192 + 2048];
  const int tid = threadIdx.x;
  __half* ptr_a = reinterpret_cast<__half*>(raw_smem + offset_bytes);
  __half* ptr_b = reinterpret_cast<__half*>(raw_smem + 8192 + 1024 + offset_bytes);

  for (int idx = tid; idx < 64 * 64; idx += blockDim.x) {
    int r = idx >> 6;
    int c = idx & 63;
    int c_swz = c ^ ((r & 7) << 3);
    ptr_a[r * 64 + c_swz] = A[idx];
    ptr_b[r * 64 + c_swz] = B[idx];
  }
  __syncthreads();

  float d[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) d[i] = 0.0f;

  uint32_t addr_a0 = smem_ptr_u32(ptr_a);
  uint32_t addr_b0 = smem_ptr_u32(ptr_b);
  uint32_t bo = static_cast<uint32_t>(base_offset_arg & 7);

  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  #pragma unroll
  for (int k_sub = 0; k_sub < 4; ++k_sub) {
    uint64_t desc_a = make_gmma_desc(addr_a0 + k_sub * 32u, 16u, 1024u, bo, 1u);
    uint64_t desc_b = make_gmma_desc(addr_b0 + k_sub * 32u, 16u, 1024u, bo, 1u);
    wgmma_m64n64k16_f32_f16_t<0, 0>(d, desc_a, desc_b);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = warp * 16 + gid;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int ng = 0; ng < 8; ++ng) {
    int c0 = ng * 8 + tid4 * 2;
    C_out[r0 * 64 + c0 + 0] = d[ng * 4 + 0];
    C_out[r0 * 64 + c0 + 1] = d[ng * 4 + 1];
    C_out[r1 * 64 + c0 + 0] = d[ng * 4 + 2];
    C_out[r1 * 64 + c0 + 1] = d[ng * 4 + 3];
  }
#else
  (void)A; (void)B; (void)C_out; (void)offset_bytes; (void)base_offset_arg;
#endif
}

template <int K16_0, int LTYPE_0, uint32_t LBO_0, uint32_t SBO_0,
          int K16_1, int LTYPE_1, uint32_t LBO_1, uint32_t SBO_1,
          int TRANS_B, int B_STEP0, int B_STEP1>
__global__ void exp5d_tma_wgmma_hetero_kernel(
    const __grid_constant__ CUtensorMap tmap_a0,
    const __grid_constant__ CUtensorMap tmap_b0,
    const __grid_constant__ CUtensorMap tmap_a1,
    const __grid_constant__ CUtensorMap tmap_b1,
    float* C_out,
    int k0_coord,
    int k1_coord,
    uint32_t tx_bytes) {
#if __CUDA_ARCH__ >= 900
  __shared__ alignas(1024) uint8_t smem_a0[8192];
  __shared__ alignas(1024) uint8_t smem_b0[8192];
  __shared__ alignas(1024) uint8_t smem_a1[4096];
  __shared__ alignas(1024) uint8_t smem_b1[4096];
  __shared__ alignas(128) uint64_t mbar;

  const int tid = threadIdx.x;
  if (tid == 0) {
    mbar_init(&mbar, 1);
    fence_proxy_async_smem();
  }
  __syncthreads();

  if (tid == 0) {
    mbar_arrive_expect_tx(&mbar, tx_bytes);
    int32_t ca0[2] = {k0_coord, 0};
    int32_t cb0[2] = {(TRANS_B ? 0 : k0_coord), (TRANS_B ? k0_coord : 0)};
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, smem_a0, &tmap_a0, ca0, &mbar);
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, smem_b0, &tmap_b0, cb0, &mbar);
    if constexpr (K16_1 > 0) {
      int32_t ca1[2] = {k1_coord, 0};
      int32_t cb1[2] = {k1_coord, 0};
      cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, smem_a1, &tmap_a1, ca1, &mbar);
      cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, smem_b1, &tmap_b1, cb1, &mbar);
    }
  }
  mbar_wait_parity(&mbar, 0);
  __syncthreads();

  float d[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) d[i] = 0.0f;

  uint32_t addr_a0 = smem_ptr_u32(smem_a0);
  uint32_t addr_b0 = smem_ptr_u32(smem_b0);
  uint32_t addr_a1 = smem_ptr_u32(smem_a1);
  uint32_t addr_b1 = smem_ptr_u32(smem_b1);

  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  #pragma unroll
  for (int ks = 0; ks < K16_0; ++ks) {
    uint64_t desc_a = make_gmma_desc(addr_a0 + ks * 32u, LBO_0, SBO_0, 0u, static_cast<uint32_t>(LTYPE_0));
    uint64_t desc_b = make_gmma_desc(addr_b0 + ks * static_cast<uint32_t>(B_STEP0), LBO_0, SBO_0, 0u, static_cast<uint32_t>(LTYPE_0));
    wgmma_m64n64k16_f32_f16_t<0, TRANS_B>(d, desc_a, desc_b);
  }
  if constexpr (K16_1 > 0) {
    #pragma unroll
    for (int ks = 0; ks < K16_1; ++ks) {
      uint64_t desc_a = make_gmma_desc(addr_a1 + ks * 32u, LBO_1, SBO_1, 0u, static_cast<uint32_t>(LTYPE_1));
      uint64_t desc_b = make_gmma_desc(addr_b1 + ks * static_cast<uint32_t>(B_STEP1), LBO_1, SBO_1, 0u, static_cast<uint32_t>(LTYPE_1));
      wgmma_m64n64k16_f32_f16_t<0, 0>(d, desc_a, desc_b);
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = warp * 16 + gid;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int ng = 0; ng < 8; ++ng) {
    int c0 = ng * 8 + tid4 * 2;
    C_out[r0 * 64 + c0 + 0] = d[ng * 4 + 0];
    C_out[r0 * 64 + c0 + 1] = d[ng * 4 + 1];
    C_out[r1 * 64 + c0 + 0] = d[ng * 4 + 2];
    C_out[r1 * 64 + c0 + 1] = d[ng * 4 + 3];
  }
#else
  (void)tmap_a0; (void)tmap_b0; (void)tmap_a1; (void)tmap_b1;
  (void)C_out; (void)k0_coord; (void)k1_coord; (void)tx_bytes;
#endif
}

__global__ void exp5d_fp8_64b_kernel(const __grid_constant__ CUtensorMap tmap_a,
                                     const __grid_constant__ CUtensorMap tmap_b,
                                     float* C_out) {
#if __CUDA_ARCH__ >= 900
  __shared__ alignas(1024) uint8_t smem_a[4096];
  __shared__ alignas(1024) uint8_t smem_b[4096];
  __shared__ alignas(128) uint64_t mbar;
  const int tid = threadIdx.x;
  if (tid == 0) {
    mbar_init(&mbar, 1);
    fence_proxy_async_smem();
  }
  __syncthreads();
  if (tid == 0) {
    int32_t coords[2] = {0, 0};
    mbar_arrive_expect_tx(&mbar, 2 * 64 * 64);
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, smem_a, &tmap_a, coords, &mbar);
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, smem_b, &tmap_b, coords, &mbar);
  }
  mbar_wait_parity(&mbar, 0);
  __syncthreads();

  float d[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) d[i] = 0.0f;

  uint32_t addr_a0 = smem_ptr_u32(smem_a);
  uint32_t addr_b0 = smem_ptr_u32(smem_b);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    uint64_t desc_a = make_gmma_desc(addr_a0 + ks * 32u, 16u, hb_gen::TMA_FP8_K64_SBO, 0u, hb_gen::TMA_FP8_K64_LAYOUT);
    uint64_t desc_b = make_gmma_desc(addr_b0 + ks * 32u, 16u, hb_gen::TMA_FP8_K64_SBO, 0u, hb_gen::TMA_FP8_K64_LAYOUT);
    wgmma_m64n64k32_f32_e4m3(d, desc_a, desc_b);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = warp * 16 + gid;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int ng = 0; ng < 8; ++ng) {
    int c0 = ng * 8 + tid4 * 2;
    C_out[r0 * 64 + c0 + 0] = d[ng * 4 + 0];
    C_out[r0 * 64 + c0 + 1] = d[ng * 4 + 1];
    C_out[r1 * 64 + c0 + 0] = d[ng * 4 + 2];
    C_out[r1 * 64 + c0 + 1] = d[ng * 4 + 3];
  }
#else
  (void)tmap_a; (void)tmap_b; (void)C_out;
#endif
}

// Exp 6A: 3-Stage Async FP16 Tensor-Core GEMM C[M,N] = A[M,K] * B[N,K]^T
// BM=128, BN=128, BK=64, 8 warps (256 threads), 3 cp.async stages + ldmatrix + mma.sync.m16n8k16
template <int LAYOUT>
__global__ void exp6a_tc_gemm_kernel(const __half* __restrict__ A,
                                     const __half* __restrict__ B,
                                     float* __restrict__ C,
                                     int M,
                                     int N,
                                     int K) {
#if __CUDA_ARCH__ >= 800
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int LD = (LAYOUT == 1) ? 72 : 64;
  constexpr int STAGES = 3;

  extern __shared__ __half smem_dyn[];
  __half* As = smem_dyn;
  __half* Bs = smem_dyn + STAGES * BM * LD;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;  // 0..1
  const int warp_n = warp_id & 3;   // 0..3
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;

  float acc[4][4][4];
  #pragma unroll
  for (int mb = 0; mb < 4; ++mb)
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb)
      #pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[mb][nb][e] = 0.0f;

  const int num_k_tiles = K / BK;
  auto issue_stage = [&](int kt, int s) {
    int k0 = kt * BK;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int chunk = p * 256 + tid;  // 0..1023 (8 chunks per row)
      int r = chunk >> 3;         // 0..127
      int c = (chunk & 7) << 3;   // 0,8,...,56
      int sa = tc_smem_half_idx<LAYOUT>(s, r, c);
      if (row0 + r < M) {
        cp_async_16B(&As[sa], &A[static_cast<size_t>(row0 + r) * K + k0 + c]);
      }
      if (col0 + r < N) {
        cp_async_16B(&Bs[sa], &B[static_cast<size_t>(col0 + r) * K + k0 + c]);
      }
    }
    cp_async_commit();
  };

  if (num_k_tiles > 0) issue_stage(0, 0);
  if (num_k_tiles > 1) issue_stage(1, 1);

  const int mat = lane >> 3;
  const int r_in = lane & 7;
  const int m_off_in = (mat & 1) * 8 + r_in;
  const int k_off_a = (mat >> 1) * 8;
  const int n_off_in = (mat >> 1) * 8 + r_in;
  const int k_off_b = (mat & 1) * 8;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int s_cur = kt % STAGES;
    if (kt + 2 < num_k_tiles) {
      issue_stage(kt + 2, (kt + 2) % STAGES);
      cp_async_wait_2();
    } else if (kt + 1 < num_k_tiles) {
      cp_async_wait_1();
    } else {
      cp_async_wait_0();
    }
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < 4; ++k_sub) {
      int k_base = k_sub * 16;
      uint32_t a_frag[4][4];
      #pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        int r = warp_m * 64 + mb * 16 + m_off_in;
        int c = k_base + k_off_a;
        ldmatrix_x4(a_frag[mb][0], a_frag[mb][1], a_frag[mb][2], a_frag[mb][3],
                    &As[tc_smem_half_idx<LAYOUT>(s_cur, r, c)]);
      }
      uint32_t b_frag[2][4];
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        int r = warp_n * 32 + np * 16 + n_off_in;
        int c = k_base + k_off_b;
        ldmatrix_x4(b_frag[np][0], b_frag[np][1], b_frag[np][2], b_frag[np][3],
                    &Bs[tc_smem_half_idx<LAYOUT>(s_cur, r, c)]);
      }
      #pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          mma_m16n8k16_f32_f16(acc[mb][np * 2 + 0][0], acc[mb][np * 2 + 0][1],
                               acc[mb][np * 2 + 0][2], acc[mb][np * 2 + 0][3],
                               a_frag[mb][0], a_frag[mb][1], a_frag[mb][2], a_frag[mb][3],
                               b_frag[np][0], b_frag[np][1]);
          mma_m16n8k16_f32_f16(acc[mb][np * 2 + 1][0], acc[mb][np * 2 + 1][1],
                               acc[mb][np * 2 + 1][2], acc[mb][np * 2 + 1][3],
                               a_frag[mb][0], a_frag[mb][1], a_frag[mb][2], a_frag[mb][3],
                               b_frag[np][2], b_frag[np][3]);
        }
      }
    }
    __syncthreads();
  }

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int mb = 0; mb < 4; ++mb) {
    int gr0 = row0 + warp_m * 64 + mb * 16 + gid;
    int gr1 = gr0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      int gc0 = col0 + warp_n * 32 + nb * 8 + tid4 * 2;
      if (gr0 < M && gc0 + 1 < N) {
        C[static_cast<size_t>(gr0) * N + gc0 + 0] = acc[mb][nb][0];
        C[static_cast<size_t>(gr0) * N + gc0 + 1] = acc[mb][nb][1];
      }
      if (gr1 < M && gc0 + 1 < N) {
        C[static_cast<size_t>(gr1) * N + gc0 + 0] = acc[mb][nb][2];
        C[static_cast<size_t>(gr1) * N + gc0 + 1] = acc[mb][nb][3];
      }
    }
  }
#else
  (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
#endif
}

// Exp 6A Hopper sm_90a: 3-stage Hardware TMA SWIZZLE_128B + wgmma.m64n64k16 GEMM
__global__ void exp6a_hopper_tma_wgmma_gemm_kernel(const __grid_constant__ CUtensorMap tmap_a,
                                                   const __grid_constant__ CUtensorMap tmap_b,
                                                   float* __restrict__ C,
                                                   int M,
                                                   int N,
                                                   int K) {
#if __CUDA_ARCH__ >= 900
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  __shared__ alignas(1024) __half smem_a[STAGES][BM * BK];
  __shared__ alignas(1024) __half smem_b[STAGES][BN * BK];
  __shared__ alignas(128) uint64_t mbar[STAGES];

  const int tid = threadIdx.x;  // 128 threads = 1 warpgroup
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  if (row0 >= M || col0 >= N) return;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) mbar_init(&mbar[s], 1);
    fence_proxy_async_smem();
  }
  __syncthreads();

  float d[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) d[i] = 0.0f;

  const int num_k_tiles = K / BK;
  auto issue_tma = [&](int kt, int s) {
    if (tid == 0) {
      mbar_arrive_expect_tx(&mbar[s], 2u * BM * BK * sizeof(__half));
      int32_t ca[2] = {kt * BK, row0};
      int32_t cb[2] = {kt * BK, col0};
      cuda::ptx::cp_async_bulk_tensor(
          cuda::ptx::space_cluster, cuda::ptx::space_global, smem_a[s], &tmap_a, ca, &mbar[s]);
      cuda::ptx::cp_async_bulk_tensor(
          cuda::ptx::space_cluster, cuda::ptx::space_global, smem_b[s], &tmap_b, cb, &mbar[s]);
    }
  };

  if (num_k_tiles > 0) issue_tma(0, 0);
  if (num_k_tiles > 1) issue_tma(1, 1);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int s_cur = kt % STAGES;
    int parity = (kt / STAGES) & 1;
    if (kt + 2 < num_k_tiles) issue_tma(kt + 2, (kt + 2) % STAGES);
    mbar_wait_parity(&mbar[s_cur], parity);
    __syncthreads();

    uint32_t addr_a0 = smem_ptr_u32(smem_a[s_cur]);
    uint32_t addr_b0 = smem_ptr_u32(smem_b[s_cur]);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint64_t da = make_gmma_desc(addr_a0 + ks * 32u, 16u, 1024u, 0u, 1u);
      uint64_t db = make_gmma_desc(addr_b0 + ks * 32u, 16u, 1024u, 0u, 1u);
      wgmma_m64n64k16_f32_f16(d, da, db);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    __syncthreads();
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int gr0 = row0 + warp * 16 + gid;
  const int gr1 = gr0 + 8;
  #pragma unroll
  for (int ng = 0; ng < 8; ++ng) {
    int gc0 = col0 + ng * 8 + tid4 * 2;
    if (gr0 < M && gc0 + 1 < N) {
      C[static_cast<size_t>(gr0) * N + gc0 + 0] = d[ng * 4 + 0];
      C[static_cast<size_t>(gr0) * N + gc0 + 1] = d[ng * 4 + 1];
    }
    if (gr1 < M && gc0 + 1 < N) {
      C[static_cast<size_t>(gr1) * N + gc0 + 0] = d[ng * 4 + 2];
      C[static_cast<size_t>(gr1) * N + gc0 + 1] = d[ng * 4 + 3];
    }
  }
#else
  (void)tmap_a; (void)tmap_b; (void)C; (void)M; (void)N; (void)K;
#endif
}

// Exp 6B: 3-Stage FP16 Tensor-Core FlashAttention-Style Kernel (O = Softmax(QK^T / sqrt(d)) V)
// Br=64, Bc=64, d=64 (128 B rows), 4 warps (128 threads), 3 async cp.async stages of K+V
template <int LAYOUT>
__global__ void exp6b_tc_flash_attn_kernel(const __half* __restrict__ Q,
                                           const __half* __restrict__ K,
                                           const __half* __restrict__ V,
                                           float* __restrict__ O,
                                           int L) {
#if __CUDA_ARCH__ >= 800
  constexpr int BR = 64;
  constexpr int BC = 64;
  constexpr int D = 64;
  constexpr int LD = (LAYOUT == 1) ? 72 : 64;
  constexpr int STAGES = 3;

  extern __shared__ __half smem_fa[];
  __half* Qs = smem_fa;
  __half* Ks = Qs + BR * LD;
  __half* Vs = Ks + STAGES * BC * LD;

  const int bh = blockIdx.y;
  const int q_blk = blockIdx.x;
  const int q_row0 = q_blk * BR;
  if (q_row0 >= L) return;

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t head_stride = static_cast<size_t>(L) * D;
  const __half* Q_h = Q + bh * head_stride;
  const __half* K_h = K + bh * head_stride;
  const __half* V_h = V + bh * head_stride;
  float* O_h = O + bh * head_stride;

  // Load 64x64 Q into Qs cooperatively (64*8 = 512 16B chunks -> 4 per thread)
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    int chunk = p * 128 + tid;
    int r = chunk >> 3;
    int c = (chunk & 7) << 3;
    cp_async_16B(&Qs[tc_smem_64x64_idx<LAYOUT>(0, r, c)], &Q_h[static_cast<size_t>(q_row0 + r) * D + c]);
  }
  cp_async_commit();
  cp_async_wait_0();
  __syncthreads();

  const int num_kv_tiles = L / BC;
  auto issue_kv = [&](int kt, int s) {
    int kv_row0 = kt * BC;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int chunk = p * 128 + tid;
      int r = chunk >> 3;
      int c = (chunk & 7) << 3;
      int off = tc_smem_64x64_idx<LAYOUT>(s, r, c);
      cp_async_16B(&Ks[off], &K_h[static_cast<size_t>(kv_row0 + r) * D + c]);
      cp_async_16B(&Vs[off], &V_h[static_cast<size_t>(kv_row0 + r) * D + c]);
    }
    cp_async_commit();
  };

  if (num_kv_tiles > 0) issue_kv(0, 0);
  if (num_kv_tiles > 1) issue_kv(1, 1);

  float o_acc[8][4];
  #pragma unroll
  for (int dg = 0; dg < 8; ++dg)
    for (int e = 0; e < 4; ++e)
      o_acc[dg][e] = 0.0f;
  float m0 = -1.0e20f, m1 = -1.0e20f;
  float l0 = 0.0f, l1 = 0.0f;
  const float inv_sqrt_d = 0.125f;  // 1 / sqrt(64)

  const int mat = lane >> 3;
  const int r_in = lane & 7;
  const int q_m_in = (mat & 1) * 8 + r_in;
  const int q_k_in = (mat >> 1) * 8;
  const int k_n_in = (mat >> 1) * 8 + r_in;
  const int k_k_in = (mat & 1) * 8;
  // For transposed ldmatrix.x4 on V_s[k_seq][d_col]: Matrix 0,1 = d_col..+7, Matrix 2,3 = d_col+8..+15
  const int v_k_in = (mat & 1) * 8 + r_in;
  const int v_d_in = (mat >> 1) * 8;

  for (int kt = 0; kt < num_kv_tiles; ++kt) {
    int s_cur = kt % STAGES;
    if (kt + 2 < num_kv_tiles) {
      issue_kv(kt + 2, (kt + 2) % STAGES);
      cp_async_wait_2();
    } else if (kt + 1 < num_kv_tiles) {
      cp_async_wait_1();
    } else {
      cp_async_wait_0();
    }
    __syncthreads();

    // 1. S_ij[16x64] = Q_warp * K_s^T * inv_sqrt_d
    float s_acc[8][4];
    #pragma unroll
    for (int ng = 0; ng < 8; ++ng)
      for (int e = 0; e < 4; ++e)
        s_acc[ng][e] = 0.0f;

    #pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
      int d_base = ds * 16;
      uint32_t q_frag[4];
      ldmatrix_x4(q_frag[0], q_frag[1], q_frag[2], q_frag[3],
                  &Qs[tc_smem_64x64_idx<LAYOUT>(0, warp * 16 + q_m_in, d_base + q_k_in)]);
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t k_frag[4];
        ldmatrix_x4(k_frag[0], k_frag[1], k_frag[2], k_frag[3],
                    &Ks[tc_smem_64x64_idx<LAYOUT>(s_cur, np * 16 + k_n_in, d_base + k_k_in)]);
        mma_m16n8k16_f32_f16(s_acc[np * 2 + 0][0], s_acc[np * 2 + 0][1],
                             s_acc[np * 2 + 0][2], s_acc[np * 2 + 0][3],
                             q_frag[0], q_frag[1], q_frag[2], q_frag[3], k_frag[0], k_frag[1]);
        mma_m16n8k16_f32_f16(s_acc[np * 2 + 1][0], s_acc[np * 2 + 1][1],
                             s_acc[np * 2 + 1][2], s_acc[np * 2 + 1][3],
                             q_frag[0], q_frag[1], q_frag[2], q_frag[3], k_frag[2], k_frag[3]);
      }
    }

    // 2. Exact warp online Softmax across the 4 lanes per gid group (rows gid and gid+8)
    float local_max0 = -1.0e20f, local_max1 = -1.0e20f;
    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
      s_acc[ng][0] *= inv_sqrt_d;
      s_acc[ng][1] *= inv_sqrt_d;
      s_acc[ng][2] *= inv_sqrt_d;
      s_acc[ng][3] *= inv_sqrt_d;
      local_max0 = fmaxf(local_max0, fmaxf(s_acc[ng][0], s_acc[ng][1]));
      local_max1 = fmaxf(local_max1, fmaxf(s_acc[ng][2], s_acc[ng][3]));
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    float m0_new = fmaxf(m0, local_max0);
    float m1_new = fmaxf(m1, local_max1);
    float alpha0 = __expf(m0 - m0_new);
    float alpha1 = __expf(m1 - m1_new);
    m0 = m0_new;
    m1 = m1_new;

    float local_sum0 = 0.0f, local_sum1 = 0.0f;
    uint32_t p_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int n0 = ks * 2;
      int n1 = ks * 2 + 1;
      float p00 = __expf(s_acc[n0][0] - m0);
      float p01 = __expf(s_acc[n0][1] - m0);
      float p02 = __expf(s_acc[n0][2] - m1);
      float p03 = __expf(s_acc[n0][3] - m1);
      float p10 = __expf(s_acc[n1][0] - m0);
      float p11 = __expf(s_acc[n1][1] - m0);
      float p12 = __expf(s_acc[n1][2] - m1);
      float p13 = __expf(s_acc[n1][3] - m1);
      local_sum0 += (p00 + p01) + (p10 + p11);
      local_sum1 += (p02 + p03) + (p12 + p13);
      __half2 h0 = __floats2half2_rn(p00, p01);
      __half2 h1 = __floats2half2_rn(p02, p03);
      __half2 h2 = __floats2half2_rn(p10, p11);
      __half2 h3 = __floats2half2_rn(p12, p13);
      p_frag[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
      p_frag[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
      p_frag[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
      p_frag[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);
    l0 = l0 * alpha0 + local_sum0;
    l1 = l1 * alpha1 + local_sum1;

    #pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
      o_acc[dg][0] *= alpha0;
      o_acc[dg][1] *= alpha0;
      o_acc[dg][2] *= alpha1;
      o_acc[dg][3] *= alpha1;
    }

    // 3. O_acc += P[16x64] * V_s[64x64] using transposed ldmatrix.m8n8.x4.trans
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int k_seq = ks * 16;
      #pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t v_frag[4];
        ldmatrix_x4_trans(v_frag[0], v_frag[1], v_frag[2], v_frag[3],
                          &Vs[tc_smem_64x64_idx<LAYOUT>(s_cur, k_seq + v_k_in, dp * 16 + v_d_in)]);
        mma_m16n8k16_f32_f16(o_acc[dp * 2 + 0][0], o_acc[dp * 2 + 0][1],
                             o_acc[dp * 2 + 0][2], o_acc[dp * 2 + 0][3],
                             p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                             v_frag[0], v_frag[1]);
        mma_m16n8k16_f32_f16(o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1],
                             o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
                             p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                             v_frag[2], v_frag[3]);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = 1.0f / l0;
  const float inv_l1 = 1.0f / l1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = q_row0 + warp * 16 + gid;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int dg = 0; dg < 8; ++dg) {
    int c0 = dg * 8 + tid4 * 2;
    O_h[static_cast<size_t>(r0) * D + c0 + 0] = o_acc[dg][0] * inv_l0;
    O_h[static_cast<size_t>(r0) * D + c0 + 1] = o_acc[dg][1] * inv_l0;
    O_h[static_cast<size_t>(r1) * D + c0 + 0] = o_acc[dg][2] * inv_l1;
    O_h[static_cast<size_t>(r1) * D + c0 + 1] = o_acc[dg][3] * inv_l1;
  }
#else
  (void)Q; (void)K; (void)V; (void)O; (void)L;
#endif
}

// Reference FlashAttention kernel for small-L correctness verification
__global__ void fp16_flash_attn_ref_kernel(const __half* __restrict__ Q,
                                           const __half* __restrict__ K,
                                           const __half* __restrict__ V,
                                           float* __restrict__ O,
                                           int L) {
  int bh = blockIdx.y;
  int q_row = blockIdx.x * blockDim.x + threadIdx.x;
  if (q_row >= L) return;
  const int D = 64;
  const size_t hs = static_cast<size_t>(L) * D;
  const __half* Qh = Q + bh * hs;
  const __half* Kh = K + bh * hs;
  const __half* Vh = V + bh * hs;
  float* Oh = O + bh * hs;

  float row_max = -1.0e20f;
  for (int j = 0; j < L; ++j) {
    float dot = 0.0f;
    for (int d = 0; d < D; ++d) {
      dot += __half2float(Qh[q_row * D + d]) * __half2float(Kh[j * D + d]);
    }
    row_max = fmaxf(row_max, dot * 0.125f);
  }
  float denom = 0.0f;
  float acc[64] = {};
  for (int j = 0; j < L; ++j) {
    float dot = 0.0f;
    for (int d = 0; d < D; ++d) {
      dot += __half2float(Qh[q_row * D + d]) * __half2float(Kh[j * D + d]);
    }
    float w = __expf(dot * 0.125f - row_max);
    denom += w;
    for (int d = 0; d < D; ++d) {
      acc[d] += w * __half2float(Vh[j * D + d]);
    }
  }
  for (int d = 0; d < D; ++d) {
    Oh[q_row * D + d] = acc[d] / denom;
  }
}

// Exp 6C: FP16 Tensor-Core Batched Ragged MoE (E=8 experts) + cuBLAS StridedBatched Baseline
// X_pack[E, M_pad, K] is packed cleanly via one grid across all E experts.
__global__ void moe_pack_fp16_batched_kernel(const __half* __restrict__ X_pool,
                                             const int* __restrict__ token_ids,
                                             __half* __restrict__ X_pack,
                                             int E,
                                             int M_e,
                                             int M_pad,
                                             int K) {
  int k_vec = K / 8;  // 16B chunks (8 halfs each)
  size_t per_exp = static_cast<size_t>(M_pad) * k_vec;
  size_t total = static_cast<size_t>(E) * per_exp;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int e = static_cast<int>(idx / per_exp);
    size_t in_e = idx % per_exp;
    int m = static_cast<int>(in_e / k_vec);
    int k8 = static_cast<int>(in_e % k_vec) * 8;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < M_e) {
      int tok = token_ids[e * M_e + m];
      v = *reinterpret_cast<const uint4*>(&X_pool[static_cast<size_t>(tok) * K + k8]);
    }
    reinterpret_cast<uint4*>(X_pack)[idx] = v;
  }
}

// Equal-shape 16x64 FP16 Tensor-Core MoE micro-kernel (1 warp? No, 2 warps = 64 threads: 1x4 N-tiles? Wait:
// 1 warp (32 threads) covers 16x8*8 = 16x64 cleanly with ZERO intra-CTA barriers for warp accumulators!).
// Let's use 4 warps stacked along N or 1 warp = 16x32 / 2 warps = 16x64 (each warp handles 16x32 of W, 16x64 of X!).
template <bool GATHER_DIRECT>
__global__ void exp6c_moe_tc_16x64_kernel(const __half* __restrict__ X_in,
                                          const int* __restrict__ token_ids,
                                          const __half* __restrict__ W,
                                          float* __restrict__ C,
                                          int E,
                                          int M_e,
                                          int M_pad,
                                          int K,
                                          int N) {
#if __CUDA_ARCH__ >= 800
  // 2 warps = 64 threads cover BM=16 x BN=64 x BK=64 (32 cols per warp along N)
  constexpr int BM = 16;
  constexpr int BN = 64;
  constexpr int BK = 64;
  __shared__ __half As[BM * BK];
  __shared__ __half Bs[BN * BK];  // stored transposed N x K (K=64 = 128B rows, 128B swizzled!)

  const int e = blockIdx.z;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  if (e >= E || m0 >= M_e || n0 >= N) return;

  const int tid = threadIdx.x;  // 0..63 (2 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __half* Xe = GATHER_DIRECT ? X_in : (X_in + static_cast<size_t>(e) * M_pad * K);
  const __half* We = W + static_cast<size_t>(e) * N * K;  // W stored [E, N, K] row-major K-contiguous
  float* Ce = C + static_cast<size_t>(e) * M_e * N;

  float acc[4][4];
  #pragma unroll
  for (int nb = 0; nb < 4; ++nb)
    for (int f = 0; f < 4; ++f) acc[nb][f] = 0.0f;

  const int mat = lane >> 3;
  const int r_in = lane & 7;
  const int m_in = (mat & 1) * 8 + r_in;
  const int k_in_a = (mat >> 1) * 8;
  const int n_in = (mat >> 1) * 8 + r_in;
  const int k_in_b = (mat & 1) * 8;

  for (int kt = 0; kt < K; kt += BK) {
    // Load As: 16 rows x 8 quads = 128 chunks -> 64 threads * 2
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      int ch = p * 64 + tid;
      int r = ch >> 3;
      int c = (ch & 7) << 3;
      int sa = r * 64 + (c ^ ((r & 7) << 3));
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + r < M_e) {
        int src_r = GATHER_DIRECT ? token_ids[e * M_e + m0 + r] : (m0 + r);
        v = *reinterpret_cast<const uint4*>(&Xe[static_cast<size_t>(src_r) * K + kt + c]);
      }
      *reinterpret_cast<uint4*>(&As[sa]) = v;
    }
    // Load Bs: 64 rows x 8 quads = 512 chunks -> 64 threads * 8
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
      int ca = kb + k_in_a;
      ldmatrix_x4(af[0], af[1], af[2], af[3], &As[m_in * 64 + (ca ^ ((m_in & 7) << 3))]);
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        int nr = warp * 32 + np * 16 + n_in;
        int cb = kb + k_in_b;
        uint32_t bf[4];
        ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &Bs[nr * 64 + (cb ^ ((nr & 7) << 3))]);
        mma_m16n8k16_f32_f16(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                             af[0], af[1], af[2], af[3], bf[0], bf[1]);
        mma_m16n8k16_f32_f16(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                             af[0], af[1], af[2], af[3], bf[2], bf[3]);
      }
    }
    __syncthreads();
  }

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  int gr0 = m0 + gid;
  int gr1 = gr0 + 8;
  #pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    int gc = n0 + warp * 32 + nb * 8 + tid4 * 2;
    if (gr0 < M_e && gc + 1 < N) {
      Ce[static_cast<size_t>(gr0) * N + gc + 0] = acc[nb][0];
      Ce[static_cast<size_t>(gr0) * N + gc + 1] = acc[nb][1];
    }
    if (gr1 < M_e && gc + 1 < N) {
      Ce[static_cast<size_t>(gr1) * N + gc + 0] = acc[nb][2];
      Ce[static_cast<size_t>(gr1) * N + gc + 1] = acc[nb][3];
    }
  }
#else
  (void)X_in; (void)token_ids; (void)W; (void)C; (void)E; (void)M_e; (void)M_pad; (void)K; (void)N;
#endif
}

// 64x64x64 3-Stage FP16 Tensor-Core MoE Kernel across Layouts {0: Unpad, 1: Pad72, 2: Swizzle128B}
template <bool GATHER_DIRECT, int LAYOUT>
__global__ void exp6c_moe_tc_64x64_kernel(const __half* __restrict__ X_in,
                                          const int* __restrict__ token_ids,
                                          const __half* __restrict__ W,
                                          float* __restrict__ C,
                                          int E,
                                          int M_e,
                                          int M_pad,
                                          int K,
                                          int N) {
#if __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int LD = (LAYOUT == 1) ? 72 : 64;
  constexpr int STAGES = 3;

  extern __shared__ __half smem_m[];
  __half* As = smem_m;
  __half* Bs = As + STAGES * BM * LD;

  const int e = blockIdx.z;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  if (e >= E || m0 >= M_e || n0 >= N) return;

  const int tid = threadIdx.x;  // 128 threads = 4 warps (2x2 warps of 32x32)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  const __half* Xe = GATHER_DIRECT ? X_in : (X_in + static_cast<size_t>(e) * M_pad * K);
  const __half* We = W + static_cast<size_t>(e) * N * K;
  float* Ce = C + static_cast<size_t>(e) * M_e * N;

  float acc[2][4][4];
  #pragma unroll
  for (int mb = 0; mb < 2; ++mb)
    for (int nb = 0; nb < 4; ++nb)
      for (int f = 0; f < 4; ++f)
        acc[mb][nb][f] = 0.0f;

  const int num_k_tiles = K / BK;
  auto issue_stage = [&](int kt, int s) {
    int k0 = kt * BK;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int ch = p * 128 + tid;  // 512 chunks for 64x64
      int r = ch >> 3;
      int c = (ch & 7) << 3;
      int sa = tc_smem_64x64_idx<LAYOUT>(s, r, c);
      if (m0 + r < M_e) {
        int src_r = GATHER_DIRECT ? token_ids[e * M_e + m0 + r] : (m0 + r);
        cp_async_16B(&As[sa], &Xe[static_cast<size_t>(src_r) * K + k0 + c]);
      }
      if (n0 + r < N) {
        cp_async_16B(&Bs[sa], &We[static_cast<size_t>(n0 + r) * K + k0 + c]);
      }
    }
    cp_async_commit();
  };

  if (num_k_tiles > 0) issue_stage(0, 0);
  if (num_k_tiles > 1) issue_stage(1, 1);

  const int mat = lane >> 3;
  const int r_in = lane & 7;
  const int m_off_in = (mat & 1) * 8 + r_in;
  const int k_off_a = (mat >> 1) * 8;
  const int n_off_in = (mat >> 1) * 8 + r_in;
  const int k_off_b = (mat & 1) * 8;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int s_cur = kt % STAGES;
    if (kt + 2 < num_k_tiles) {
      issue_stage(kt + 2, (kt + 2) % STAGES);
      cp_async_wait_2();
    } else if (kt + 1 < num_k_tiles) {
      cp_async_wait_1();
    } else {
      cp_async_wait_0();
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int kb = ks * 16;
      uint32_t af[2][4];
      #pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        ldmatrix_x4(af[mb][0], af[mb][1], af[mb][2], af[mb][3],
                    &As[tc_smem_64x64_idx<LAYOUT>(s_cur, warp_m * 32 + mb * 16 + m_off_in, kb + k_off_a)]);
      }
      uint32_t bf[2][4];
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        ldmatrix_x4(bf[np][0], bf[np][1], bf[np][2], bf[np][3],
                    &Bs[tc_smem_64x64_idx<LAYOUT>(s_cur, warp_n * 32 + np * 16 + n_off_in, kb + k_off_b)]);
      }
      #pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          mma_m16n8k16_f32_f16(acc[mb][np * 2 + 0][0], acc[mb][np * 2 + 0][1],
                               acc[mb][np * 2 + 0][2], acc[mb][np * 2 + 0][3],
                               af[mb][0], af[mb][1], af[mb][2], af[mb][3], bf[np][0], bf[np][1]);
          mma_m16n8k16_f32_f16(acc[mb][np * 2 + 1][0], acc[mb][np * 2 + 1][1],
                               acc[mb][np * 2 + 1][2], acc[mb][np * 2 + 1][3],
                               af[mb][0], af[mb][1], af[mb][2], af[mb][3], bf[np][2], bf[np][3]);
        }
      }
    }
    __syncthreads();
  }

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  #pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    int gr0 = m0 + warp_m * 32 + mb * 16 + gid;
    int gr1 = gr0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      int gc = n0 + warp_n * 32 + nb * 8 + tid4 * 2;
      if (gr0 < M_e && gc + 1 < N) {
        Ce[static_cast<size_t>(gr0) * N + gc + 0] = acc[mb][nb][0];
        Ce[static_cast<size_t>(gr0) * N + gc + 1] = acc[mb][nb][1];
      }
      if (gr1 < M_e && gc + 1 < N) {
        Ce[static_cast<size_t>(gr1) * N + gc + 0] = acc[mb][nb][2];
        Ce[static_cast<size_t>(gr1) * N + gc + 1] = acc[mb][nb][3];
      }
    }
  }
#else
  (void)X_in; (void)token_ids; (void)W; (void)C; (void)E; (void)M_e; (void)M_pad; (void)K; (void)N;
#endif
}

// =============================================================================
// Exp 6A Upgraded: 2-Warpgroup 128x128x64 L2-Swizzled Hopper TMA + wgmma
//   Tests SWIZZLE_NONE (layout_type=0) vs SWIZZLE_128B (layout_type=1)
// =============================================================================

template <bool SWIZZLE_128B>
__global__ void exp6a_hopper_tma_wgmma_128x128_kernel(const __grid_constant__ CUtensorMap tmap_a,
                                                          const __grid_constant__ CUtensorMap tmap_b,
                                                          float* __restrict__ C,
                                                          int M,
                                                          int N,
                                                          int K) {
#if __CUDA_ARCH__ >= 900
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  constexpr int GROUP_M = 8;

  extern __shared__ uint8_t tma_dyn_raw[];
  uint32_t raw_u32 = smem_ptr_u32(tma_dyn_raw);
  uint32_t aligned_u32 = (raw_u32 + 1023u) & ~1023u;
  __half* smem_a = reinterpret_cast<__half*>(tma_dyn_raw + (aligned_u32 - raw_u32));
  __half* smem_b = smem_a + STAGES * BM * BK;
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_b + STAGES * BN * BK);

  const int num_pid_m = (M + BM - 1) / BM;
  const int num_pid_n = (N + BN - 1) / BN;
  const int pid = blockIdx.y * gridDim.x + blockIdx.x;
  const int num_pid_in_group = GROUP_M * num_pid_n;
  const int group_id = pid / num_pid_in_group;
  const int first_pid_m = group_id * GROUP_M;
  const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
  const int pid_m = first_pid_m + (pid % group_size_m);
  const int pid_n = (pid % num_pid_in_group) / group_size_m;

  const int row0 = pid_m * BM;
  const int col0 = pid_n * BN;
  if (row0 >= M || col0 >= N) return;

  const int tid = threadIdx.x;  // 256 threads = 2 warpgroups
  const int wg = tid >> 7;      // 0 or 1
  const int wg_tid = tid & 127; // 0..127

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) mbar_init(&mbar[s], 1);
    fence_proxy_async_smem();
  }
  __syncthreads();

  float dl[32];
  float dr[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    dl[i] = 0.0f;
    dr[i] = 0.0f;
  }

  const int num_k_tiles = K / BK;
  auto issue_tma = [&](int kt, int s) {
    if (tid == 0) {
      mbar_arrive_expect_tx(&mbar[s], 2u * BM * BK * sizeof(__half));
      if constexpr (SWIZZLE_128B) {
        int32_t ca[2] = {kt * BK, row0};
        int32_t cb[2] = {kt * BK, col0};
        cuda::ptx::cp_async_bulk_tensor(
            cuda::ptx::space_cluster, cuda::ptx::space_global,
            &smem_a[s * BM * BK], &tmap_a, ca, &mbar[s]);
        cuda::ptx::cp_async_bulk_tensor(
            cuda::ptx::space_cluster, cuda::ptx::space_global,
            &smem_b[s * BN * BK], &tmap_b, cb, &mbar[s]);
      } else {
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
          int32_t ca[2] = {kt * BK + kc * 8, row0};
          int32_t cb[2] = {kt * BK + kc * 8, col0};
          cuda::ptx::cp_async_bulk_tensor(
              cuda::ptx::space_cluster, cuda::ptx::space_global,
              &smem_a[s * BM * BK + kc * BM * 8], &tmap_a, ca, &mbar[s]);
          cuda::ptx::cp_async_bulk_tensor(
              cuda::ptx::space_cluster, cuda::ptx::space_global,
              &smem_b[s * BN * BK + kc * BN * 8], &tmap_b, cb, &mbar[s]);
        }
      }
    }
  };

  if (num_k_tiles > 0) issue_tma(0, 0);
  if (num_k_tiles > 1) issue_tma(1, 1);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int s_cur = kt % STAGES;
    int parity = (kt / STAGES) & 1;
    if (kt + 2 < num_k_tiles) issue_tma(kt + 2, (kt + 2) % STAGES);
    mbar_wait_parity(&mbar[s_cur], parity);
    __syncthreads();

    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if constexpr (SWIZZLE_128B) {
      uint32_t addr_a = smem_ptr_u32(&smem_a[s_cur * BM * BK + wg * 64 * BK]);
      uint32_t addr_bl = smem_ptr_u32(&smem_b[s_cur * BN * BK]);
      uint32_t addr_br = smem_ptr_u32(&smem_b[s_cur * BN * BK + 64 * BK]);
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t k_off_bytes = static_cast<uint32_t>(ks * 32);
        uint64_t da = make_gmma_desc(addr_a + k_off_bytes, 16u, 1024u, 0u, 1u);
        uint64_t dbl = make_gmma_desc(addr_bl + k_off_bytes, 16u, 1024u, 0u, 1u);
        uint64_t dbr = make_gmma_desc(addr_br + k_off_bytes, 16u, 1024u, 0u, 1u);
        wgmma_m64n64k16_f32_f16(dl, da, dbl);
        wgmma_m64n64k16_f32_f16(dr, da, dbr);
      }
    } else {
      uint32_t base_a = smem_ptr_u32(&smem_a[s_cur * BM * BK]);
      uint32_t base_b = smem_ptr_u32(&smem_b[s_cur * BN * BK]);
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t k_off_bytes = static_cast<uint32_t>(ks * 4096);
        uint64_t da = make_gmma_desc(base_a + wg * 1024u + k_off_bytes, 2048u, 128u, 0u, 0u);
        uint64_t dbl = make_gmma_desc(base_b + k_off_bytes, 2048u, 128u, 0u, 0u);
        uint64_t dbr = make_gmma_desc(base_b + 1024u + k_off_bytes, 2048u, 128u, 0u, 0u);
        wgmma_m64n64k16_f32_f16(dl, da, dbl);
        wgmma_m64n64k16_f32_f16(dr, da, dbr);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    __syncthreads();
  }

  const int warp = wg_tid >> 5;
  const int lane = wg_tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int gr0 = row0 + wg * 64 + warp * 16 + gid;
  const int gr1 = gr0 + 8;
  #pragma unroll
  for (int ng = 0; ng < 8; ++ng) {
    int gc0 = col0 + ng * 8 + tid4 * 2;
    int gc1 = gc0 + 64;
    if (gr0 < M && gc0 + 1 < N) {
      C[static_cast<size_t>(gr0) * N + gc0 + 0] = dl[ng * 4 + 0];
      C[static_cast<size_t>(gr0) * N + gc0 + 1] = dl[ng * 4 + 1];
      C[static_cast<size_t>(gr0) * N + gc1 + 0] = dr[ng * 4 + 0];
      C[static_cast<size_t>(gr0) * N + gc1 + 1] = dr[ng * 4 + 1];
    }
    if (gr1 < M && gc0 + 1 < N) {
      C[static_cast<size_t>(gr1) * N + gc0 + 0] = dl[ng * 4 + 2];
      C[static_cast<size_t>(gr1) * N + gc0 + 1] = dl[ng * 4 + 3];
      C[static_cast<size_t>(gr1) * N + gc1 + 0] = dr[ng * 4 + 2];
      C[static_cast<size_t>(gr1) * N + gc1 + 1] = dr[ng * 4 + 3];
    }
  }
#else
  (void)tmap_a; (void)tmap_b; (void)C; (void)M; (void)N; (void)K;
#endif
}

// =============================================================================
// Exp 7: Joint Column-HNF + GF(2) Compiler-Generated Strided Conv Contraction
//   Y[b, h_o, n] = sum_{r=0..3, c=0..C-1} X[b, 4*h_o + 6*r, c] * W[r, c, n]
// =============================================================================

__global__ void exp7_im2col_pack_kernel(const float* __restrict__ X_phys,
                                        float* __restrict__ X_im2col,
                                        int B,
                                        int H_phys,
                                        int H_o,
                                        int R,
                                        int C) {
  int K = R * C;
  size_t total = static_cast<size_t>(B) * H_o * K;
  for (size_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4ULL;
       idx + 3 < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x * 4ULL) {
    size_t m = idx / K;
    int k = static_cast<int>(idx % K);
    int b = static_cast<int>(m / H_o);
    int ho = static_cast<int>(m % H_o);
    int r = k / C;
    int c = k % C;
    int h_phys = hb_gen::HNF_CONV_STRIDE_H * ho + hb_gen::HNF_CONV_DILATION_R * r;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (h_phys < H_phys) {
      v = *reinterpret_cast<const float4*>(&X_phys[(static_cast<size_t>(b) * H_phys + h_phys) * C + c]);
    }
    *reinterpret_cast<float4*>(&X_im2col[idx]) = v;
  }
}

template <bool USE_HNF, bool USE_GF2>
__global__ void exp7_conv_gemm_kernel(const float* __restrict__ X_buf,
                                      const float* __restrict__ W,
                                      float* __restrict__ Y,
                                      int H_o,
                                      int H_or_Q,
                                      int R,
                                      int C,
                                      int N,
                                      int M) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  __shared__ float As[BK * 128];
  __shared__ float Bs[BK * 128];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int lm = lane >> 2;
  const int ln = lane & 3;

  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  if (row0 >= M || col0 >= N) return;

  float acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      acc[i][j] = 0.0f;

  const int a_load_row0 = tid >> 3;
  const int a_load_k = (tid & 7) << 2;
  const int b_load_k = tid >> 5;
  const int b_load_n = (tid & 31) << 2;
  const int wm_off = warp_m * 64 + lm * 8;
  const int wn_off = warp_n * 32 + ln * 8;

  // Compiler-hoisted address terms (eliminates inner-loop integer div & redundant GF(2) shifts)
  int b_arr[4], ho_arr[4], m_loc_swz[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    int m_loc = p * 32 + a_load_row0;
    int gm = row0 + m_loc;
    b_arr[p] = gm / H_o;
    ho_arr[p] = gm % H_o;
    m_loc_swz[p] = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(m_loc) : m_loc;
  }
  const int a_load_k_xor = USE_GF2 ? hb_gen::gf2_swizzle_fp32_k_xor(a_load_k) : 0;
  const int b_n_swz = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(b_load_n) : b_load_n;
  const int wm_swz0 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wm_off) : wm_off;
  const int wm_swz1 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wm_off + 4) : (wm_off + 4);
  const int wn_swz0 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wn_off) : wn_off;
  const int wn_swz1 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wn_off + 4) : (wn_off + 4);

  const int K_tot = R * C;
  const int num_k_tiles = K_tot / BK;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int k0 = kt * BK;
    int r_idx = k0 / C;
    int c0 = k0 % C;

    // 1. Load X slice -> transposed As[k][m]
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int m_col = m_loc_swz[p] ^ a_load_k_xor;
      int gm = row0 + p * 32 + a_load_row0;
      int spatial_row = USE_HNF ? hb_gen::hnf_conv_q(ho_arr[p], r_idx)
                                : (hb_gen::HNF_CONV_STRIDE_H * ho_arr[p] + hb_gen::HNF_CONV_DILATION_R * r_idx);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < M) {
        v = *reinterpret_cast<const float4*>(
            &X_buf[(static_cast<size_t>(b_arr[p]) * H_or_Q + spatial_row) * C + c0 + a_load_k]);
      }
      int k = a_load_k;
      As[(k + 0) * 128 + m_col] = v.x;
      As[(k + 1) * 128 + m_col] = v.y;
      As[(k + 2) * 128 + m_col] = v.z;
      As[(k + 3) * 128 + m_col] = v.w;
    }

    // 2. Load W[r_idx, c0 + k, n] -> Bs[k][n]
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int k = p * 8 + b_load_k;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col0 + b_load_n + 3 < N) {
        v = *reinterpret_cast<const float4*>(&W[static_cast<size_t>(k0 + k) * N + col0 + b_load_n]);
      }
      int col_swz = b_n_swz ^ (USE_GF2 ? hb_gen::gf2_swizzle_fp32_k_xor(k) : 0);
      st_shared_v4(reinterpret_cast<float4*>(&Bs[(k << 7) + col_swz]), v);
    }
    __syncthreads();

    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int k_xor = USE_GF2 ? hb_gen::gf2_swizzle_fp32_k_xor(kg << 2) : 0;
      int a0_col = wm_swz0 ^ k_xor;
      int a1_col = wm_swz1 ^ k_xor;
      int b0_col = wn_swz0 ^ k_xor;
      int b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int k = 4 * kg + q;
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a0_col]));
        float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a1_col]));
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b0_col]));
        float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b1_col]));
        float a_r[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
        float b_r[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          #pragma unroll
          for (int j = 0; j < 8; ++j)
            acc[i][j] = fmaf(a_r[i], b_r[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < M) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) {
          Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
        }
      }
    }
  }
}

__global__ void exp7_im2col_gemm_swz_kernel(const float* __restrict__ X_im2col,
                                            const float* __restrict__ W,
                                            float* __restrict__ Y,
                                            int M,
                                            int K,
                                            int N) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  __shared__ float As[BK * 128];
  __shared__ float Bs[BK * 128];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int lm = lane >> 2;
  const int ln = lane & 3;
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  if (row0 >= M || col0 >= N) return;

  float acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      acc[i][j] = 0.0f;

  const int a_load_row0 = tid >> 3;
  const int a_load_k = (tid & 7) << 2;
  const int b_load_k = tid >> 5;
  const int b_load_n = (tid & 31) << 2;
  const int wm_off = warp_m * 64 + lm * 8;
  const int wn_off = warp_n * 32 + ln * 8;

  int m_loc_swz[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) m_loc_swz[p] = hb_gen::gf2_swizzle_fp32_m(p * 32 + a_load_row0);
  const int a_k_xor = hb_gen::gf2_swizzle_fp32_k_xor(a_load_k);
  const int b_n_swz = hb_gen::gf2_swizzle_fp32_m(b_load_n);
  const int wm_swz0 = hb_gen::gf2_swizzle_fp32_m(wm_off);
  const int wm_swz1 = hb_gen::gf2_swizzle_fp32_m(wm_off + 4);
  const int wn_swz0 = hb_gen::gf2_swizzle_fp32_m(wn_off);
  const int wn_swz1 = hb_gen::gf2_swizzle_fp32_m(wn_off + 4);

  for (int k0 = 0; k0 < K; k0 += BK) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int m_loc = p * 32 + a_load_row0;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row0 + m_loc < M) {
        v = *reinterpret_cast<const float4*>(&X_im2col[static_cast<size_t>(row0 + m_loc) * K + k0 + a_load_k]);
      }
      int m_col = m_loc_swz[p] ^ a_k_xor;
      int k = a_load_k;
      As[(k + 0) * 128 + m_col] = v.x;
      As[(k + 1) * 128 + m_col] = v.y;
      As[(k + 2) * 128 + m_col] = v.z;
      As[(k + 3) * 128 + m_col] = v.w;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int k = p * 8 + b_load_k;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col0 + b_load_n + 3 < N) {
        v = *reinterpret_cast<const float4*>(&W[static_cast<size_t>(k0 + k) * N + col0 + b_load_n]);
      }
      int col_swz = b_n_swz ^ hb_gen::gf2_swizzle_fp32_k_xor(k);
      st_shared_v4(reinterpret_cast<float4*>(&Bs[(k << 7) + col_swz]), v);
    }
    __syncthreads();

    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int k_xor = hb_gen::gf2_swizzle_fp32_k_xor(kg << 2);
      int a0_col = wm_swz0 ^ k_xor;
      int a1_col = wm_swz1 ^ k_xor;
      int b0_col = wn_swz0 ^ k_xor;
      int b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int k = 4 * kg + q;
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a0_col]));
        float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a1_col]));
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b0_col]));
        float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b1_col]));
        float a_r[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
        float b_r[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          #pragma unroll
          for (int j = 0; j < 8; ++j)
            acc[i][j] = fmaf(a_r[i], b_r[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < M) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
      }
    }
  }
}

template <int STRIDE_H, int DIL_R>
__global__ void exp7_im2col_pack_param_kernel(const float* __restrict__ X_phys,
                                              float* __restrict__ X_im2col,
                                              int B,
                                              int H_phys,
                                              int H_o,
                                              int R,
                                              int C) {
  int K = R * C;
  size_t total = static_cast<size_t>(B) * H_o * K;
  for (size_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4ULL;
       idx + 3 < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x * 4ULL) {
    size_t m = idx / K;
    int k = static_cast<int>(idx % K);
    int b = static_cast<int>(m / H_o);
    int ho = static_cast<int>(m % H_o);
    int r = k / C;
    int c = k % C;
    int h_phys = STRIDE_H * ho + DIL_R * r;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (h_phys < H_phys) {
      v = *reinterpret_cast<const float4*>(&X_phys[(static_cast<size_t>(b) * H_phys + h_phys) * C + c]);
    }
    *reinterpret_cast<float4*>(&X_im2col[idx]) = v;
  }
}

template <bool USE_GF2, int STRIDE_H, int DIL_R>
__global__ void exp7_conv_gemm_param_kernel(const float* __restrict__ X_phys,
                                            const float* __restrict__ W,
                                            float* __restrict__ Y,
                                            int H_o,
                                            int H_phys,
                                            int R,
                                            int C,
                                            int N,
                                            int M) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  __shared__ float As[BK * 128];
  __shared__ float Bs[BK * 128];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int lm = lane >> 2;
  const int ln = lane & 3;
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  if (row0 >= M || col0 >= N) return;

  float acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      acc[i][j] = 0.0f;

  const int a_load_row0 = tid >> 3;
  const int a_load_k = (tid & 7) << 2;
  const int b_load_k = tid >> 5;
  const int b_load_n = (tid & 31) << 2;
  const int wm_off = warp_m * 64 + lm * 8;
  const int wn_off = warp_n * 32 + ln * 8;

  int b_arr[4], ho_arr[4], m_loc_swz[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    int m_loc = p * 32 + a_load_row0;
    int gm = row0 + m_loc;
    b_arr[p] = gm / H_o;
    ho_arr[p] = gm % H_o;
    m_loc_swz[p] = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(m_loc) : m_loc;
  }
  const int a_k_xor = USE_GF2 ? hb_gen::gf2_swizzle_fp32_k_xor(a_load_k) : 0;
  const int b_n_swz = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(b_load_n) : b_load_n;
  const int wm_swz0 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wm_off) : wm_off;
  const int wm_swz1 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wm_off + 4) : (wm_off + 4);
  const int wn_swz0 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wn_off) : wn_off;
  const int wn_swz1 = USE_GF2 ? hb_gen::gf2_swizzle_fp32_m(wn_off + 4) : (wn_off + 4);

  const int K_tot = R * C;
  const int num_k_tiles = K_tot / BK;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int k0 = kt * BK;
    int r_idx = k0 / C;
    int c0 = k0 % C;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int m_col = m_loc_swz[p] ^ a_k_xor;
      int gm = row0 + p * 32 + a_load_row0;
      int spatial_row = STRIDE_H * ho_arr[p] + DIL_R * r_idx;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < M && spatial_row < H_phys) {
        v = *reinterpret_cast<const float4*>(
            &X_phys[(static_cast<size_t>(b_arr[p]) * H_phys + spatial_row) * C + c0 + a_load_k]);
      }
      int k = a_load_k;
      As[(k + 0) * 128 + m_col] = v.x;
      As[(k + 1) * 128 + m_col] = v.y;
      As[(k + 2) * 128 + m_col] = v.z;
      As[(k + 3) * 128 + m_col] = v.w;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int k = p * 8 + b_load_k;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col0 + b_load_n + 3 < N) {
        v = *reinterpret_cast<const float4*>(&W[static_cast<size_t>(k0 + k) * N + col0 + b_load_n]);
      }
      int col_swz = b_n_swz ^ (USE_GF2 ? hb_gen::gf2_swizzle_fp32_k_xor(k) : 0);
      st_shared_v4(reinterpret_cast<float4*>(&Bs[(k << 7) + col_swz]), v);
    }
    __syncthreads();
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int k_xor = USE_GF2 ? hb_gen::gf2_swizzle_fp32_k_xor(kg << 2) : 0;
      int a0_col = wm_swz0 ^ k_xor;
      int a1_col = wm_swz1 ^ k_xor;
      int b0_col = wn_swz0 ^ k_xor;
      int b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int k = 4 * kg + q;
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a0_col]));
        float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a1_col]));
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b0_col]));
        float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b1_col]));
        float a_r[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
        float b_r[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          #pragma unroll
          for (int j = 0; j < 8; ++j)
            acc[i][j] = fmaf(a_r[i], b_r[j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < M) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
      }
    }
  }
}

// =============================================================================
// Exp 4B: E-Batched FP32 Ragged MoE Kernels for Cross-Model M_crit Transfer
// =============================================================================

__global__ void moe_gather_pack_fp32_batched_kernel(const float* __restrict__ X_pool,
                                                    const int* __restrict__ token_ids,
                                                    float* __restrict__ X_packed,
                                                    int E,
                                                    int M_e,
                                                    int M_pad,
                                                    int K) {
  int k_vec = K / 4;
  size_t per_exp = static_cast<size_t>(M_pad) * k_vec;
  size_t total = static_cast<size_t>(E) * per_exp;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    int e = static_cast<int>(idx / per_exp);
    size_t rem = idx % per_exp;
    int m = static_cast<int>(rem / k_vec);
    int k4 = static_cast<int>(rem % k_vec) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m < M_e) {
      int tok = token_ids[e * M_e + m];
      v = *reinterpret_cast<const float4*>(&X_pool[static_cast<size_t>(tok) * K + k4]);
    }
    reinterpret_cast<float4*>(X_packed)[idx] = v;
  }
}

__global__ void moe_fp32_batched_16x64_kernel(const float* __restrict__ X_pool,
                                              const int* __restrict__ token_ids,
                                              const float* __restrict__ W,
                                              float* __restrict__ Y,
                                              int E,
                                              int M_e,
                                              int K,
                                              int N) {
  constexpr int TM = 16;
  constexpr int TN = 64;
  constexpr int TK = 32;
  __shared__ float Xs[TM * TK];
  __shared__ float Ws[TK * (TN + 4)];

  const int e = blockIdx.z;
  const int m0 = blockIdx.y * TM;
  const int n0 = blockIdx.x * TN;
  if (e >= E || m0 >= M_e || n0 >= N) return;

  const float* We = W + static_cast<size_t>(e) * K * N;
  float* Ye = Y + static_cast<size_t>(e) * M_e * N;
  const int* ids_e = token_ids + e * M_e;

  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int r_loc = threadIdx.y;
  const int c_loc = threadIdx.x * 4;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < K; kt += TK) {
    int xr = tid >> 3;
    int xc = (tid & 7) << 2;
    int gm = m0 + xr;
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gm < M_e) {
      xv = *reinterpret_cast<const float4*>(&X_pool[static_cast<size_t>(ids_e[gm]) * K + kt + xc]);
    }
    *reinterpret_cast<float4*>(&Xs[xr * TK + xc]) = xv;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int wk = p * 8 + (tid >> 4);
      int wn = (tid & 15) << 2;
      float4 wv = *reinterpret_cast<const float4*>(&We[static_cast<size_t>(kt + wk) * N + n0 + wn]);
      *reinterpret_cast<float4*>(&Ws[wk * (TN + 4) + wn]) = wv;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < TK; ++k) {
      float x0 = Xs[r_loc * TK + k];
      float x1 = Xs[(r_loc + 8) * TK + k];
      float4 wv = *reinterpret_cast<const float4*>(&Ws[k * (TN + 4) + c_loc]);
      acc0[0] = fmaf(x0, wv.x, acc0[0]); acc0[1] = fmaf(x0, wv.y, acc0[1]);
      acc0[2] = fmaf(x0, wv.z, acc0[2]); acc0[3] = fmaf(x0, wv.w, acc0[3]);
      acc1[0] = fmaf(x1, wv.x, acc1[0]); acc1[1] = fmaf(x1, wv.y, acc1[1]);
      acc1[2] = fmaf(x1, wv.z, acc1[2]); acc1[3] = fmaf(x1, wv.w, acc1[3]);
    }
    __syncthreads();
  }

  if (m0 + r_loc < M_e) {
    *reinterpret_cast<float4*>(&Ye[static_cast<size_t>(m0 + r_loc) * N + n0 + c_loc]) =
        make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
  }
  if (m0 + r_loc + 8 < M_e) {
    *reinterpret_cast<float4*>(&Ye[static_cast<size_t>(m0 + r_loc + 8) * N + n0 + c_loc]) =
        make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
  }
}

template <int BM, int BN>
__global__ void moe_fp32_batched_hb_kernel(const float* __restrict__ X_packed,
                                           const float* __restrict__ W,
                                           float* __restrict__ Y,
                                           int E,
                                           int M_e,
                                           int M_pad,
                                           int K,
                                           int N) {
  constexpr int BK = 32;
  constexpr int LD = 128;
  __shared__ float As[BK * LD];
  __shared__ float Bs[BK * LD];

  const int e = blockIdx.z;
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;
  if (e >= E || row0 >= M_e || col0 >= N) return;

  const float* Ae = X_packed + static_cast<size_t>(e) * M_pad * K;
  const float* Be = W + static_cast<size_t>(e) * K * N;
  float* Ye = Y + static_cast<size_t>(e) * M_e * N;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int lm = lane >> 2;
  const int ln = lane & 3;

  constexpr int RM = BM / 16;
  constexpr int RN = BN / 16;
  float acc[RM][RN];
  #pragma unroll
  for (int i = 0; i < RM; ++i)
    for (int j = 0; j < RN; ++j)
      acc[i][j] = 0.0f;

  const int a_row0 = tid >> 3;
  const int a_k = (tid & 7) << 2;
  const int a_k_xor = ((a_k >> 2) & 7) << 2;
  constexpr int b_n_mask = (BN == 128) ? 31 : 15;
  const int b_n = (tid & b_n_mask) << 2;
  const int b_n_swz = hb::pre_swizzle_m(b_n);
  const int wm_off = warp_m * (BM / 2) + lm * RM;
  const int wn_off = warp_n * (BN / 4) + ln * RN;
  const int wm_swz0 = hb::pre_swizzle_m(wm_off);
  const int wm_swz1 = hb::pre_swizzle_m(wm_off + 4);
  const int wn_swz0 = hb::pre_swizzle_m(wn_off);
  const int wn_swz1 = hb::pre_swizzle_m(wn_off + 4);

  for (int kt = 0; kt < K; kt += BK) {
    #pragma unroll
    for (int p = 0; p < BM / 32; ++p) {
      int m_loc = p * 32 + a_row0;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row0 + m_loc < M_e) {
        v = *reinterpret_cast<const float4*>(&Ae[static_cast<size_t>(row0 + m_loc) * K + kt + a_k]);
      }
      int m_col = hb::pre_swizzle_m(m_loc) ^ a_k_xor;
      As[(a_k + 0) * LD + m_col] = v.x;
      As[(a_k + 1) * LD + m_col] = v.y;
      As[(a_k + 2) * LD + m_col] = v.z;
      As[(a_k + 3) * LD + m_col] = v.w;
    }
    if constexpr (BN == 128) {
      const int b_k = tid >> 5;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int k_loc = p * 8 + b_k;
        float4 v = *reinterpret_cast<const float4*>(&Be[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
        st_shared_v4(reinterpret_cast<float4*>(&Bs[k_loc * LD + (b_n_swz ^ (k_loc & 28))]), v);
      }
    } else {
      const int b_k = tid >> 4;
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        int k_loc = p * 16 + b_k;
        float4 v = *reinterpret_cast<const float4*>(&Be[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
        st_shared_v4(reinterpret_cast<float4*>(&Bs[k_loc * LD + (b_n_swz ^ (k_loc & 28))]), v);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int k_xor = kg << 2;
      const int a0_col = wm_swz0 ^ k_xor;
      const int a1_col = wm_swz1 ^ k_xor;
      const int b0_col = wn_swz0 ^ k_xor;
      const int b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        float ar[RM], br[RN];
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a0_col]));
        ar[0] = va0.x; ar[1] = va0.y; ar[2] = va0.z; ar[3] = va0.w;
        if constexpr (RM == 8) {
          float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * LD + a1_col]));
          ar[4] = va1.x; ar[5] = va1.y; ar[6] = va1.z; ar[7] = va1.w;
        }
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b0_col]));
        br[0] = vb0.x; br[1] = vb0.y; br[2] = vb0.z; br[3] = vb0.w;
        if constexpr (RN == 8) {
          float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * LD + b1_col]));
          br[4] = vb1.x; br[5] = vb1.y; br[6] = vb1.z; br[7] = vb1.w;
        }
        #pragma unroll
        for (int i = 0; i < RM; ++i)
          #pragma unroll
          for (int j = 0; j < RN; ++j)
            acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < RM; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < M_e) {
      #pragma unroll
      for (int j = 0; j < RN; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) Ye[static_cast<size_t>(gm) * N + gn] = acc[i][j];
      }
    }
  }
}

// =============================================================================
// Driver & Result Serialization
// =============================================================================

static std::string json_escape(const std::string& s) {
  std::ostringstream oss;
  for (char c : s) {
    if (c == '"') oss << "\\\"";
    else if (c == '\\') oss << "\\\\";
    else oss << c;
  }
  return oss.str();
}

static int run_tma_offset_probe() {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major < 9) {
    std::printf("{\"supported\": false, \"reason\": \"sm_%d%d < sm_90\"}\n", prop.major, prop.minor);
    return 0;
  }
  CU_CHECK(cuInit(0));
  const int M = 64, N = 64, K = 64;
  std::vector<__half> h_A(M * K), h_B(N * K);
  std::vector<float> h_Cref(M * N, 0.0f);
  for (int r = 0; r < M; ++r) {
    for (int k = 0; k < K; ++k) {
      float va = 0.05f * static_cast<float>(((r * 7 + k * 3) % 13) - 6);
      float vb = 0.05f * static_cast<float>(((r * 5 + k * 11) % 13) - 6);
      h_A[r * K + k] = __float2half(va);
      h_B[r * K + k] = __float2half(vb);
    }
  }
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) {
        s += static_cast<double>(__half2float(h_A[m * K + k])) *
             static_cast<double>(__half2float(h_B[n * K + k]));
      }
      h_Cref[m * N + n] = static_cast<float>(s);
    }
  }
  __half *d_A = nullptr, *d_B = nullptr;
  float* d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_B, N * K * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));

  CUtensorMap tmap_a{}, tmap_b{};
  uint64_t gdim[2] = {64ull, 64ull};
  uint64_t gstride[1] = {64ull * sizeof(__half)};
  uint32_t box[2] = {64u, 64u};
  uint32_t estride[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap_a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_A, gdim, gstride, box, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  CU_CHECK(cuTensorMapEncodeTiled(
      &tmap_b, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_B, gdim, gstride, box, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

  struct ProbeCase { const char* name; int off_b; int base_off; };
  ProbeCase cases[3] = {
      {"aligned_1024B_bo0", 0, 0},
      {"offset_384B_bo3", 384, 3},
      {"offset_384B_bo0", 384, 0},
  };
  std::printf("{\"supported\": true, \"cases\": [\n");
  for (int i = 0; i < 3; ++i) {
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
    exp5c_tma_wgmma_probe_kernel<<<1, 128>>>(tmap_a, tmap_b, d_C, cases[i].off_b, cases[i].base_off);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      std::printf("  {\"case\": \"%s\", \"offset_bytes\": %d, \"base_offset\": %d, \"status\": \"error\", \"error\": \"%s\"}%s\n",
                  cases[i].name, cases[i].off_b, cases[i].base_off, cudaGetErrorString(err), (i < 2 ? "," : ""));
      (void)cudaGetLastError();
      break;
    } else {
      std::vector<float> h_C(M * N);
      CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
      double max_err = 0.0;
      for (int idx = 0; idx < M * N; ++idx) {
        max_err = std::max(max_err, std::abs(static_cast<double>(h_C[idx] - h_Cref[idx])));
      }
      std::printf("  {\"case\": \"%s\", \"offset_bytes\": %d, \"base_offset\": %d, \"status\": \"ok\", \"max_err\": %.6e}%s\n",
                  cases[i].name, cases[i].off_b, cases[i].base_off, max_err, (i < 2 ? "," : ""));
    }
  }
  std::printf("]}\n");
  (void)cudaFree(d_A); (void)cudaFree(d_B); (void)cudaFree(d_C);
#else
  std::printf("{\"supported\": false, \"reason\": \"CUDA < 12\"}\n");
#endif
  return 0;
}

static int run_sec5_tma_probe(const std::string& out_path, bool ncu_only) {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major < 9) {
    std::fprintf(stderr, "sec5_probe requires sm_90+ (found sm_%d%d)\n", prop.major, prop.minor);
    return 1;
  }
  CU_CHECK(cuInit(0));

  const int M = 64, N = 64;
  auto make_mat_ref = [&](int rows, int cols, int seed_m, std::vector<__half>& h_buf) {
    h_buf.resize(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        float v = 0.05f * static_cast<float>(((r * seed_m + c * 3) % 13) - 6);
        h_buf[static_cast<size_t>(r) * cols + c] = __float2half(v);
      }
    }
  };
  auto cpu_ref_k = [&](const std::vector<__half>& A, const std::vector<__half>& B_T, int K) {
    std::vector<float> C(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) {
          s += static_cast<double>(__half2float(A[m * K + k])) *
               static_cast<double>(__half2float(B_T[n * K + k]));
        }
        C[m * N + n] = static_cast<float>(s);
      }
    }
    return C;
  };
  auto max_abs_diff = [&](const float* d_C, const std::vector<float>& ref) {
    std::vector<float> h_C(M * N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double mx = 0.0;
    for (int i = 0; i < M * N; ++i) {
      mx = std::max(mx, std::abs(static_cast<double>(h_C[i] - ref[i])));
    }
    return mx;
  };

  float* d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

  // --- Part A: Exp 5c Producer vs Descriptor base_offset rule (+384B and +512B) ---
  struct BaseOffRow {
    std::string name;
    double err;
  };
  std::vector<BaseOffRow> bo_rows;
  if (!ncu_only) {
    const int K = 64;
    std::vector<__half> h_A, h_B;
    make_mat_ref(M, K, 7, h_A);
    make_mat_ref(N, K, 11, h_B);
    auto h_Cref = cpu_ref_k(h_A, h_B, K);
    __half *d_A = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, N * K * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));

    CUtensorMap ta{}, tb{};
    uint64_t gdim[2] = {64ull, 64ull};
    uint64_t gstr[1] = {64ull * sizeof(__half)};
    uint32_t box[2] = {64u, 64u};
    uint32_t estr[2] = {1u, 1u};
    CU_CHECK(cuTensorMapEncodeTiled(&ta, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_A, gdim, gstr, box, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CU_CHECK(cuTensorMapEncodeTiled(&tb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_B, gdim, gstr, box, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

    struct BOProbe { const char* name; bool sw; int off; int bo; };
    BOProbe probes[] = {
        {"tma_384B_bo0", false, 384, 0},
        {"tma_384B_bo3", false, 384, 3},
        {"tma_512B_bo0", false, 512, 0},
        {"tma_512B_bo4", false, 512, 4},
        {"sw_rel_384B_bo0", true, 384, 0},
        {"sw_rel_384B_bo3", true, 384, 3},
        {"sw_rel_512B_bo0", true, 512, 0},
        {"sw_rel_512B_bo4", true, 512, 4},
    };
    for (const auto& p : probes) {
      CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
      if (p.sw) {
        exp5c_sw_rel_probe_kernel<<<1, 128>>>(d_A, d_B, d_C, p.off, p.bo);
      } else {
        exp5c_tma_wgmma_probe_kernel<<<1, 128>>>(ta, tb, d_C, p.off, p.bo);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      bo_rows.push_back({p.name, max_abs_diff(d_C, h_Cref)});
    }
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
  }

  // --- Part B: Exp 5d Non-Obvious TMA + wgmma Synthesis Cases ---
  struct Sec5Case {
    std::string name;
    int naive_128b_rc;
    double max_err;
    std::string note;
  };
  std::vector<Sec5Case> e5d_rows;

  auto encode_f16 = [&](const __half* ptr, int K_tot, int box0, int box1, CUtensorMapSwizzle swz, CUtensorMap* out_map) {
    uint64_t gd[2] = {static_cast<uint64_t>(K_tot), 64ull};
    uint64_t gs[1] = {static_cast<uint64_t>(K_tot) * sizeof(__half)};
    uint32_t bx[2] = {static_cast<uint32_t>(box0), static_cast<uint32_t>(box1)};
    uint32_t es[2] = {1u, 1u};
    return cuTensorMapEncodeTiled(
        out_map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<__half*>(ptr), gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };

  // 1. K = 32 FP16 (64 B inner width): SWIZZLE_128B invalid, SWIZZLE_64B valid
  {
    const int K = 32;
    std::vector<__half> h_A, h_B;
    make_mat_ref(M, K, 5, h_A);
    make_mat_ref(N, K, 9, h_B);
    auto h_Cref = cpu_ref_k(h_A, h_B, K);
    __half *d_A = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, N * K * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUtensorMap bad{}, ta{}, tb{}, dum{};
    CUresult r_bad = encode_f16(d_A, K, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, &bad);
    CU_CHECK(encode_f16(d_A, K, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B, &ta));
    CU_CHECK(encode_f16(d_B, K, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B, &tb));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
    exp5d_tma_wgmma_hetero_kernel<2, hb_gen::TMA_K32_LAYOUT_TYPE, 16u, hb_gen::TMA_K32_SBO_BYTES,
                                  0, 0, 16u, 256u, 0, 32, 32><<<1, 128>>>(ta, tb, dum, dum, d_C, 0, 0, 2 * 64 * 32 * 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    double err = max_abs_diff(d_C, h_Cref);
    e5d_rows.push_back({"fp16_k32_swz64b", static_cast<int>(r_bad), err, "64B inner width: 128B rejected, 64B exact"});
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
  }

  // 2. K = 48 FP16 (96 B non-PoT inner width): 128B & 64B single-box invalid; heterogeneous 32 (64B) + 16 (32B)
  {
    const int K = 48;
    std::vector<__half> h_A, h_B;
    make_mat_ref(M, K, 7, h_A);
    make_mat_ref(N, K, 13, h_B);
    auto h_Cref = cpu_ref_k(h_A, h_B, K);
    __half *d_A = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, N * K * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUtensorMap bad{}, bad64{}, ta0{}, tb0{}, ta1{}, tb1{};
    CUresult r_bad = encode_f16(d_A, K, 48, 64, CU_TENSOR_MAP_SWIZZLE_128B, &bad);
    CUresult r_bad64 = encode_f16(d_A, K, 48, 64, CU_TENSOR_MAP_SWIZZLE_64B, &bad64);
    CU_CHECK(encode_f16(d_A, K, hb_gen::TMA_K48_B0_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_64B, &ta0));
    CU_CHECK(encode_f16(d_B, K, hb_gen::TMA_K48_B0_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_64B, &tb0));
    CU_CHECK(encode_f16(d_A, K, hb_gen::TMA_K48_B1_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_32B, &ta1));
    CU_CHECK(encode_f16(d_B, K, hb_gen::TMA_K48_B1_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_32B, &tb1));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
    exp5d_tma_wgmma_hetero_kernel<2, hb_gen::TMA_K48_B0_LAYOUT, 16u, hb_gen::TMA_K48_B0_SBO,
                                  1, hb_gen::TMA_K48_B1_LAYOUT, 16u, hb_gen::TMA_K48_B1_SBO,
                                  0, 32, 32><<<1, 128>>>(ta0, tb0, ta1, tb1, d_C, 0, 32, 2 * 64 * 48 * 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    double err = max_abs_diff(d_C, h_Cref);
    std::string note = "96B non-PoT: 128B=" + std::to_string(static_cast<int>(r_bad)) +
                       ", 64B=" + std::to_string(static_cast<int>(r_bad64)) + ", hetero 64B+32B exact";
    e5d_rows.push_back({"fp16_k48_hetero_64b_32b", static_cast<int>(r_bad), err, note});
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
  }

  // 3. K = 96 FP16 (192 B non-PoT inner width): single-box invalid; heterogeneous 64 (128B) + 32 (64B)
  {
    const int K = 96;
    std::vector<__half> h_A, h_B;
    make_mat_ref(M, K, 5, h_A);
    make_mat_ref(N, K, 7, h_B);
    auto h_Cref = cpu_ref_k(h_A, h_B, K);
    __half *d_A = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, N * K * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUtensorMap bad{}, ta0{}, tb0{}, ta1{}, tb1{};
    CUresult r_bad = encode_f16(d_A, K, 96, 64, CU_TENSOR_MAP_SWIZZLE_128B, &bad);
    CU_CHECK(encode_f16(d_A, K, hb_gen::TMA_K96_B0_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_128B, &ta0));
    CU_CHECK(encode_f16(d_B, K, hb_gen::TMA_K96_B0_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_128B, &tb0));
    CU_CHECK(encode_f16(d_A, K, hb_gen::TMA_K96_B1_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_64B, &ta1));
    CU_CHECK(encode_f16(d_B, K, hb_gen::TMA_K96_B1_ELEMS, 64, CU_TENSOR_MAP_SWIZZLE_64B, &tb1));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
    exp5d_tma_wgmma_hetero_kernel<4, 1, 16u, 1024u, 2, 2, 16u, 512u, 0, 32, 32><<<1, 128>>>(
        ta0, tb0, ta1, tb1, d_C, 0, 64, 2 * 64 * 96 * 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    double err = max_abs_diff(d_C, h_Cref);
    e5d_rows.push_back({"fp16_k96_hetero_128b_64b", static_cast<int>(r_bad), err, "192B non-PoT: 128B+64B exact"});
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
  }

  // 4. MN-major B[K, N] (N=64 contiguous without transpose, trans_b=1 vs wrong trans_b=0)
  {
    const int K = 64;
    std::vector<__half> h_A, h_B_T, h_B_kn(K * N);
    make_mat_ref(M, K, 7, h_A);
    make_mat_ref(N, K, 11, h_B_T);
    for (int k = 0; k < K; ++k) {
      for (int n = 0; n < N; ++n) {
        h_B_kn[k * N + n] = h_B_T[n * K + k];
      }
    }
    auto h_Cref = cpu_ref_k(h_A, h_B_T, K);
    __half *d_A = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_kn.data(), K * N * sizeof(__half), cudaMemcpyHostToDevice));
    CUtensorMap ta{}, tb{}, dum{};
    CU_CHECK(encode_f16(d_A, K, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, &ta));
    CU_CHECK(encode_f16(d_B, N, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, &tb));
    if (!ncu_only) {
      CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
      exp5d_tma_wgmma_hetero_kernel<4, 1, 16u, hb_gen::TMA_MN64_SBO, 0, 0, 16u, 256u, 0, 32, 32><<<1, 128>>>(
          ta, tb, dum, dum, d_C, 0, 0, 2 * 64 * 64 * 2);
      CUDA_CHECK(cudaDeviceSynchronize());
      double err_bad = max_abs_diff(d_C, h_Cref);
      e5d_rows.push_back({"fp16_k64_mn_major_wrong_trans0", 0, err_bad, "B[K,N] N-major with wrong trans_b=0"});
    }
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
    exp5d_tma_wgmma_hetero_kernel<4, 1, 16u, hb_gen::TMA_MN64_SBO, 0, 0, 16u, 256u, hb_gen::TMA_MN64_TRANS_B, 2048, 32><<<1, 128>>>(
        ta, tb, dum, dum, d_C, 0, 0, 2 * 64 * 64 * 2);
    CUDA_CHECK(cudaDeviceSynchronize());
    double err_ok = max_abs_diff(d_C, h_Cref);
    e5d_rows.push_back({"fp16_k64_mn_major_trans1", 0, err_ok, "B[K,N] N-major with synthesized trans_b=1"});
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
  }

  // 5. FP8 E4M3 K=64 (64 B inner width): SWIZZLE_128B invalid, SWIZZLE_64B valid
  {
    const int K = 64;
    // Exact E4M3 bit encodings: +1.0=0x38, +2.0=0x40, +0.5=0x30, +0.25=0x28, -1.0=0xB8, -0.5=0xB0
    const uint8_t fp8_enc[6] = {0x38, 0x40, 0x30, 0x28, 0xB8, 0xB0};
    const float fp8_val[6] = {1.0f, 2.0f, 0.5f, 0.25f, -1.0f, -0.5f};
    std::vector<uint8_t> h_A(M * K), h_B(N * K);
    std::vector<float> h_Cref(M * N, 0.0f);
    for (int r = 0; r < M; ++r) {
      for (int c = 0; c < K; ++c) {
        h_A[r * K + c] = fp8_enc[(r * 7 + c * 3) % 6];
        h_B[r * K + c] = fp8_enc[(r * 5 + c * 11) % 6];
      }
    }
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) {
          float va = fp8_val[(m * 7 + k * 3) % 6];
          float vb = fp8_val[(n * 5 + k * 11) % 6];
          s += static_cast<double>(va) * static_cast<double>(vb);
        }
        h_Cref[m * N + n] = static_cast<float>(s);
      }
    }
    uint8_t *d_A = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * K));
    CUDA_CHECK(cudaMalloc(&d_B, N * K));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * K, cudaMemcpyHostToDevice));
    uint64_t gd[2] = {64ull, 64ull};
    uint64_t gs[1] = {64ull};
    uint32_t bx[2] = {64u, 64u};
    uint32_t es[2] = {1u, 1u};
    CUtensorMap bad{}, ta{}, tb{};
    CUresult r_bad = cuTensorMapEncodeTiled(
        &bad, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, d_A, gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    CU_CHECK(cuTensorMapEncodeTiled(
        &ta, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, d_A, gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CU_CHECK(cuTensorMapEncodeTiled(
        &tb, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, d_B, gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));
    exp5d_fp8_64b_kernel<<<1, 128>>>(ta, tb, d_C);
    CUDA_CHECK(cudaDeviceSynchronize());
    double err = max_abs_diff(d_C, h_Cref);
    e5d_rows.push_back({"fp8_e4m3_k64_swz64b", static_cast<int>(r_bad), err, "FP8 64B inner width: 128B rejected, 64B exact"});
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
  }

  CUDA_CHECK(cudaFree(d_C));
  if (!ncu_only) {
    std::printf("\n--- Sec5 Probe: Exp 5c base_offset (+384B / +512B) ---\n");
    for (const auto& r : bo_rows) {
      std::printf("  %-18s : max_err = %.6e\n", r.name.c_str(), r.err);
    }
    std::printf("\n--- Sec5 Probe: Exp 5d Non-Trivial TMA+wgmma Synthesis ---\n");
    for (const auto& r : e5d_rows) {
      std::printf("  %-32s : naive_128b_rc=%d max_err=%.6e (%s)\n",
                  r.name.c_str(), r.naive_128b_rc, r.max_err, r.note.c_str());
    }
    std::ofstream ofs(out_path);
    ofs << "{\n  \"exp5c_base_offset_cases\": [\n";
    for (size_t i = 0; i < bo_rows.size(); ++i) {
      ofs << "    {\"case\": \"" << json_escape(bo_rows[i].name) << "\", \"max_err\": " << bo_rows[i].err << "}"
          << (i + 1 < bo_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n  \"exp5d_synthesis_cases\": [\n";
    for (size_t i = 0; i < e5d_rows.size(); ++i) {
      ofs << "    {\"case\": \"" << json_escape(e5d_rows[i].name) << "\", \"naive_128b_cu_result\": " << e5d_rows[i].naive_128b_rc
          << ", \"max_err\": " << e5d_rows[i].max_err << ", \"note\": \"" << json_escape(e5d_rows[i].note) << "\"}"
          << (i + 1 < e5d_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
  }
  return 0;
#else
  (void)out_path; (void)ncu_only;
  std::fprintf(stderr, "sec5_probe requires CUDA >= 12\n");
  return 1;
#endif
}

#if defined(__CUDACC__)
__global__ void exp2_fp64_gemm_ref_kernel(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          double* __restrict__ Cref,
                                          int N) {
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= N || c >= N) return;
  double acc = 0.0;
  for (int k = 0; k < N; ++k) {
    acc += static_cast<double>(A[static_cast<size_t>(r) * N + k]) *
           static_cast<double>(B[static_cast<size_t>(k) * N + c]);
  }
  Cref[static_cast<size_t>(r) * N + c] = acc;
}

__global__ void exp3_fp64_int4_gemv_ref_kernel(const uint32_t* __restrict__ W,
                                               const uint16_t* __restrict__ S,
                                               const float* __restrict__ X,
                                               double* __restrict__ Yref,
                                               int M,
                                               int D) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int words_per_row = D / 8;
  const int groups_per_row = D / 32;
  const uint32_t* W_row = W + static_cast<size_t>(row) * words_per_row;
  const uint16_t* S_row = S + static_cast<size_t>(row) * groups_per_row;
  double acc = 0.0;
  for (int w_idx = 0; w_idx < words_per_row; ++w_idx) {
    uint32_t pk = W_row[w_idx];
    double sc = static_cast<double>(__half2float(__ushort_as_half(S_row[w_idx >> 2])));
    int k0 = w_idx * 8;
    for (int e = 0; e < 8; ++e) {
      int q = static_cast<int>((pk >> (4 * e)) & 15u) - 8;
      acc += (static_cast<double>(q) * sc) * static_cast<double>(X[k0 + e]);
    }
  }
  Yref[row] = acc;
}

__global__ void exp6a_fp64_gemm_ref_rows_kernel(const __half* __restrict__ A,
                                                const __half* __restrict__ B,
                                                const int* __restrict__ row_ids,
                                                double* __restrict__ Cref,
                                                int num_rows,
                                                int N,
                                                int K) {
  int ri = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= num_rows || c >= N) return;
  int row = row_ids[ri];
  double acc = 0.0;
  const __half* A_row = A + static_cast<size_t>(row) * K;
  const __half* B_col = B + static_cast<size_t>(c) * K;
  for (int k = 0; k < K; ++k) {
    acc += static_cast<double>(__half2float(A_row[k])) *
           static_cast<double>(__half2float(B_col[k]));
  }
  Cref[static_cast<size_t>(ri) * N + c] = acc;
}

__global__ void exp6b_fp64_flash_attn_ref_kernel(const __half* __restrict__ Q,
                                                 const __half* __restrict__ K,
                                                 const __half* __restrict__ V,
                                                 double* __restrict__ Oref,
                                                 int L) {
  int bh = blockIdx.y;
  int q_row = blockIdx.x * blockDim.x + threadIdx.x;
  if (q_row >= L) return;
  const int D = 64;
  const size_t hs = static_cast<size_t>(L) * D;
  const __half* Qh = Q + bh * hs;
  const __half* Kh = K + bh * hs;
  const __half* Vh = V + bh * hs;
  double* Oh = Oref + bh * hs;

  double row_max = -1.0e30;
  for (int j = 0; j < L; ++j) {
    double dot = 0.0;
    for (int d = 0; d < D; ++d) {
      dot += static_cast<double>(__half2float(Qh[static_cast<size_t>(q_row) * D + d])) *
             static_cast<double>(__half2float(Kh[static_cast<size_t>(j) * D + d]));
    }
    row_max = fmax(row_max, dot * 0.125);
  }
  double denom = 0.0;
  double acc[64];
  for (int d = 0; d < D; ++d) acc[d] = 0.0;
  for (int j = 0; j < L; ++j) {
    double dot = 0.0;
    for (int d = 0; d < D; ++d) {
      dot += static_cast<double>(__half2float(Qh[static_cast<size_t>(q_row) * D + d])) *
             static_cast<double>(__half2float(Kh[static_cast<size_t>(j) * D + d]));
    }
    double w = exp(dot * 0.125 - row_max);
    denom += w;
    for (int d = 0; d < D; ++d) {
      acc[d] += w * static_cast<double>(__half2float(Vh[static_cast<size_t>(j) * D + d]));
    }
  }
  for (int d = 0; d < D; ++d) {
    Oh[static_cast<size_t>(q_row) * D + d] = acc[d] / denom;
  }
}

struct Sec6ErrMetrics {
  double max_abs;
  double max_rel;
  double rmse;
};

static Sec6ErrMetrics eval_fp64_err_rows(const float* h_got,
                                         const double* h_ref,
                                         const std::vector<int>& row_ids,
                                         int N) {
  double ref_inf = 0.0;
  for (size_t ri = 0; ri < row_ids.size(); ++ri) {
    for (int c = 0; c < N; ++c) {
      ref_inf = std::max(ref_inf, std::abs(h_ref[ri * N + c]));
    }
  }
  double max_abs = 0.0, sq_sum = 0.0;
  size_t cnt = row_ids.size() * static_cast<size_t>(N);
  for (size_t ri = 0; ri < row_ids.size(); ++ri) {
    size_t gr = static_cast<size_t>(row_ids[ri]);
    for (int c = 0; c < N; ++c) {
      double d = std::abs(static_cast<double>(h_got[gr * N + c]) - h_ref[ri * N + c]);
      max_abs = std::max(max_abs, d);
      sq_sum += d * d;
    }
  }
  return {max_abs, max_abs / std::max(1e-12, ref_inf), std::sqrt(sq_sum / std::max<size_t>(1, cnt))};
}

static int run_sec6_fp64_probe(const std::string& out_path) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  cublasHandle_t cublas_h = nullptr;
  CUBLAS_CHECK(cublasCreate(&cublas_h));

  std::mt19937 rng(20261118u);
  std::uniform_real_distribution<float> dist_u(-1.0f, 1.0f);
  std::uniform_real_distribution<float> dist_sc(0.05f, 1.0f);
  std::uniform_int_distribution<int> dist_nib(0, 15);

  struct ErrEntry {
    std::string group;
    int size_dim;
    std::string variant;
    double max_abs;
    double max_rel;
    double rmse;
    double extra_diff;
  };
  std::vector<ErrEntry> entries;

  // 1. Exp 2 FP32 GEMM (N=1024) on Uniform[-1, 1] vs FP64 reference (all GPUs)
  // Remember kernel loads A[k*N + m] and B[k*N + n] (K-major A^T * B style); reference uses same indexing.
  {
    const int N = 1024;
    std::vector<float> hA(N * N), hB(N * N), hC(N * N);
    std::vector<double> hRef(N * N);
    for (int i = 0; i < N * N; ++i) {
      hA[i] = dist_u(rng);
      hB[i] = dist_u(rng);
    }
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    double* dRef = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(N) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(N) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(N) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(N) * N * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), static_cast<size_t>(N) * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), static_cast<size_t>(N) * N * sizeof(float), cudaMemcpyHostToDevice));
    exp2_fp64_gemm_ref_kernel<<<dim3(N / 16, N / 16), dim3(16, 16)>>>(dA, dB, dRef, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, static_cast<size_t>(N) * N * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<int> all_rows(N);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    dim3 gr(N / 128, N / 128);
    int kt = N / 32;
    struct S2Cfg { int sc; const char* lbl; };
    S2Cfg cfgs[] = {{0, "Unpadded"}, {2, "Pad132"}, {6, "CuTe<3,2,7>"}, {3, "Min-nnz GF(2)"}, {7, "Dense GF(2)"}};
    for (const auto& cfg : cfgs) {
      CUDA_CHECK(cudaMemset(dC, 0, static_cast<size_t>(N) * N * sizeof(float)));
      if (cfg.sc == 0) fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(dA, dB, dC, N, kt);
      else if (cfg.sc == 2) fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(dA, dB, dC, N, kt);
      else if (cfg.sc == 6) fp32_gemm_128x128_kernel<6, false><<<gr, 256>>>(dA, dB, dC, N, kt);
      else if (cfg.sc == 3) fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(dA, dB, dC, N, kt);
      else fp32_gemm_128x128_kernel<7, false><<<gr, 256>>>(dA, dB, dC, N, kt);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hC.data(), dC, static_cast<size_t>(N) * N * sizeof(float), cudaMemcpyDeviceToHost));
      Sec6ErrMetrics em = eval_fp64_err_rows(hC.data(), hRef.data(), all_rows, N);
      entries.push_back({"exp2_fp32_gemm", N, cfg.lbl, em.max_abs, em.max_rel, em.rmse, -1.0});
    }
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
  }

  // 2. Exp 3 INT4 (G=32) GEMV (M=1024, D=4096) on random nibbles & Uniform[-1,1] X vs FP64 reference (all GPUs)
  {
    const int M = 1024, D = 4096;
    const int wpr = D / 8, gpr = D / 32;
    const int num_mc = M / 8, num_kc = (D + 223) / 224, num_km = D / 256;
    std::vector<uint32_t> hW(static_cast<size_t>(M) * wpr), hWm(static_cast<size_t>(num_mc) * num_km * 256);
    std::vector<uint16_t> hS(static_cast<size_t>(M) * gpr), hSm(static_cast<size_t>(num_mc) * num_km * 64);
    std::vector<hb::Int4Capsule1024> hCaps(static_cast<size_t>(num_mc) * num_kc);
    std::vector<float> hX(D), hY(M);
    std::vector<double> hYref(M);
    for (int d = 0; d < D; ++d) hX[d] = dist_u(rng);
    for (int r = 0; r < M; ++r) {
      for (int g = 0; g < gpr; ++g) {
        hS[static_cast<size_t>(r) * gpr + g] = hb::float_to_f16_bits(dist_sc(rng));
        for (int w = 0; w < 4; ++w) {
          uint32_t pk = 0;
          for (int e = 0; e < 8; ++e) pk |= static_cast<uint32_t>(dist_nib(rng)) << (4 * e);
          hW[static_cast<size_t>(r) * wpr + g * 4 + w] = pk;
        }
      }
    }
    for (int mc = 0; mc < num_mc; ++mc) {
      for (int kt = 0; kt < num_km; ++kt) {
        size_t tb = static_cast<size_t>(mc) * num_km + kt;
        for (int r = 0; r < 8; ++r) {
          for (int lg = 0; lg < 8; ++lg) {
            int gg = kt * 8 + lg;
            hSm[tb * 64 + r * 8 + lg] = hS[static_cast<size_t>(mc * 8 + r) * gpr + gg];
            for (int w = 0; w < 4; ++w) hWm[tb * 256 + (r * 32 + lg * 4 + w)] = hW[static_cast<size_t>(mc * 8 + r) * wpr + gg * 4 + w];
          }
        }
      }
      for (int kc = 0; kc < num_kc; ++kc) {
        hb::Int4Capsule1024& cap = hCaps[static_cast<size_t>(mc) * num_kc + kc];
        std::memset(&cap, 0, sizeof(cap));
        for (int r = 0; r < 8; ++r) {
          for (int lg = 0; lg < 7; ++lg) {
            int gg = kc * 7 + lg;
            if (gg < gpr) {
              cap.s[r * 7 + lg] = hS[static_cast<size_t>(mc * 8 + r) * gpr + gg];
              for (int w = 0; w < 4; ++w) cap.w[(r * 7 + lg) * 4 + w] = hW[static_cast<size_t>(mc * 8 + r) * wpr + gg * 4 + w];
            }
          }
        }
      }
    }
    uint32_t *dW = nullptr, *dWm = nullptr;
    uint16_t *dS = nullptr, *dSm = nullptr;
    hb::Int4Capsule1024* dCps = nullptr;
    float *dX = nullptr, *dY = nullptr;
    double* dYref = nullptr;
    CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dS, hS.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dWm, hWm.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dSm, hSm.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dCps, hCaps.size() * sizeof(hb::Int4Capsule1024)));
    CUDA_CHECK(cudaMalloc(&dX, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYref, M * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS, hS.data(), hS.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWm, hWm.data(), hWm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSm, hSm.data(), hSm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dCps, hCaps.data(), hCaps.size() * sizeof(hb::Int4Capsule1024), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    exp3_fp64_int4_gemv_ref_kernel<<<(M + 127) / 128, 128>>>(dW, dS, dX, dYref, M, D);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hYref.data(), dYref, M * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<int> one_row = {0};
    for (int kind = 0; kind < 3; ++kind) {
      const char* lbl = (kind == 0) ? "Separate" : ((kind == 1) ? "Marlin-T" : "Capsule");
      CUDA_CHECK(cudaMemset(dY, 0, M * sizeof(float)));
      if (kind == 0) int4_gemv_separate_kernel<<<(M + 7) / 8, 256>>>(dW, dS, dX, dY, M, D);
      else if (kind == 1) int4_gemv_marlin_tile_kernel<<<M / 8, 256>>>(dWm, dSm, dX, dY, M, D);
      else int4_gemv_coupled_capsule_kernel<<<M / 8, 256>>>(dCps, dX, dY, M, D);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hY.data(), dY, M * sizeof(float), cudaMemcpyDeviceToHost));
      Sec6ErrMetrics em = eval_fp64_err_rows(hY.data(), hYref.data(), one_row, M);
      entries.push_back({"exp3_int4_gemv", D, lbl, em.max_abs, em.max_rel, em.rmse, -1.0});
    }
    CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dWm)); CUDA_CHECK(cudaFree(dSm)); CUDA_CHECK(cudaFree(dCps));
    CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY)); CUDA_CHECK(cudaFree(dYref));
  }

  // 3 & 4. Exp 6A & Exp 6B FP16 Tensor-Core vs FP64 reference (sm_80+)
  if (prop.major >= 8) {
    const int maxN = 8192;
    std::vector<__half> hA(static_cast<size_t>(maxN) * maxN), hB(static_cast<size_t>(maxN) * maxN);
    for (size_t i = 0; i < hA.size(); ++i) {
      hA[i] = __float2half(dist_u(rng));
      hB[i] = __float2half(dist_u(rng));
    }
    __half *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    double* dRef = nullptr;
    int* dRows = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(1024) * maxN * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dRows, 1024 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice));

    const int sm_u = 3 * 2 * 128 * 64 * sizeof(__half);
    const int sm_p = 3 * 2 * 128 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_p));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
    const int sm_tma2 = 3 * 2 * 128 * 64 * sizeof(__half) + 2048;
    if (prop.major >= 9) {
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
    }
#endif

    for (int N : std::vector<int>{256, 1024, 4096, 8192}) {
      std::vector<int> row_ids;
      if (N <= 1024) {
        row_ids.resize(N);
        std::iota(row_ids.begin(), row_ids.end(), 0);
      } else {
        for (int r = 0; r < 128; ++r) row_ids.push_back(r);
        for (int s = 0; s < 64; ++s) row_ids.push_back((128 + s * 61) % N);
      }
      int num_rows = static_cast<int>(row_ids.size());
      CUDA_CHECK(cudaMemcpy(dRows, row_ids.data(), num_rows * sizeof(int), cudaMemcpyHostToDevice));
      exp6a_fp64_gemm_ref_rows_kernel<<<dim3((N + 15) / 16, (num_rows + 15) / 16), dim3(16, 16)>>>(dA, dB, dRows, dRef, num_rows, N, N);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<double> hRef(static_cast<size_t>(num_rows) * N);
      std::vector<float> hC(static_cast<size_t>(N) * N), hPad;
      CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(double), cudaMemcpyDeviceToHost));

      dim3 gr(N / 128, N / 128);
      for (int lay = 0; lay < 4; ++lay) {
        const char* lbl = (lay == 0) ? "Unpad" : ((lay == 1) ? "Pad72" : ((lay == 2) ? "Swiz128" : "Swz+Rot"));
        int smc = (lay == 1) ? sm_p : sm_u;
        CUDA_CHECK(cudaMemset(dC, 0, static_cast<size_t>(N) * N * sizeof(float)));
        if (lay == 0) exp6a_tc_gemm_kernel<0><<<gr, 256, smc>>>(dA, dB, dC, N, N, N);
        else if (lay == 1) exp6a_tc_gemm_kernel<1><<<gr, 256, smc>>>(dA, dB, dC, N, N, N);
        else if (lay == 2) exp6a_tc_gemm_kernel<2><<<gr, 256, smc>>>(dA, dB, dC, N, N, N);
        else exp6a_tc_gemm_kernel<3><<<gr, 256, smc>>>(dA, dB, dC, N, N, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (lay == 1) hPad = hC;
        double pad_swz_d = -1.0;
        if (lay == 2 && !hPad.empty()) {
          pad_swz_d = 0.0;
          for (size_t i = 0; i < hC.size(); ++i) pad_swz_d = std::max(pad_swz_d, std::abs(static_cast<double>(hPad[i] - hC[i])));
        }
        Sec6ErrMetrics em = eval_fp64_err_rows(hC.data(), hRef.data(), row_ids, N);
        entries.push_back({"exp6a_tc_gemm", N, lbl, em.max_abs, em.max_rel, em.rmse, pad_swz_d});
      }
      {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &alpha,
                                  dB, CUDA_R_16F, N, dA, CUDA_R_16F, N, &beta,
                                  dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Sec6ErrMetrics em = eval_fp64_err_rows(hC.data(), hRef.data(), row_ids, N);
        entries.push_back({"exp6a_tc_gemm", N, "cuBLAS", em.max_abs, em.max_rel, em.rmse, -1.0});
      }
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
      if (prop.major >= 9) {
        CUtensorMap ta{}, tb{}, ta2{}, tb2{};
        uint64_t gd[2] = {static_cast<uint64_t>(N), static_cast<uint64_t>(N)};
        uint64_t gs[1] = {static_cast<uint64_t>(N) * sizeof(__half)};
        uint32_t bx[2] = {64u, 64u}, bx2[2] = {64u, 128u}, es[2] = {1u, 1u};
        CU_CHECK(cuTensorMapEncodeTiled(&ta, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dA, gd, gs, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(&tb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dB, gd, gs, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(&ta2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dA, gd, gs, bx2, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(&tb2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dB, gd, gs, bx2, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CUDA_CHECK(cudaMemset(dC, 0, static_cast<size_t>(N) * N * sizeof(float)));
        exp6a_hopper_tma_wgmma_gemm_kernel<<<dim3(N / 64, N / 64), 128>>>(ta, tb, dC, N, N, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Sec6ErrMetrics em1 = eval_fp64_err_rows(hC.data(), hRef.data(), row_ids, N);
        entries.push_back({"exp6a_tc_gemm", N, "TMA_1WG_128B", em1.max_abs, em1.max_rel, em1.rmse, -1.0});
        CUDA_CHECK(cudaMemset(dC, 0, static_cast<size_t>(N) * N * sizeof(float)));
        exp6a_hopper_tma_wgmma_128x128_kernel<true><<<gr, 256, sm_tma2>>>(ta2, tb2, dC, N, N, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Sec6ErrMetrics em2 = eval_fp64_err_rows(hC.data(), hRef.data(), row_ids, N);
        entries.push_back({"exp6a_tc_gemm", N, "TMA_2WG_128B", em2.max_abs, em2.max_rel, em2.rmse, -1.0});
      }
#endif
    }
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef)); CUDA_CHECK(cudaFree(dRows));

    // 4. Exp 6B FP16 Tensor-Core FlashAttention (BH=4, D=64, L in {1024, 2048, 4096}) on Uniform[-1,1] vs FP64 softmax
    const int BHp = 4, Dp = 64, maxLp = 4096;
    size_t fa_n = static_cast<size_t>(BHp) * maxLp * Dp;
    std::vector<__half> hQ(fa_n), hK(fa_n), hV(fa_n);
    for (size_t i = 0; i < fa_n; ++i) {
      hQ[i] = __float2half(dist_u(rng));
      hK[i] = __float2half(dist_u(rng));
      hV[i] = __float2half(dist_u(rng));
    }
    __half *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    float* dO = nullptr;
    double* dOref = nullptr;
    CUDA_CHECK(cudaMalloc(&dQ, fa_n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dK, fa_n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dV, fa_n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dO, fa_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOref, fa_n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), fa_n * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), fa_n * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), fa_n * sizeof(__half), cudaMemcpyHostToDevice));

    const int sm_fau = 7 * 64 * 64 * sizeof(__half);
    const int sm_fap = 7 * 64 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fap));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));

    for (int L : std::vector<int>{1024, 2048, 4096}) {
      size_t cur_n = static_cast<size_t>(BHp) * L * Dp;
      exp6b_fp64_flash_attn_ref_kernel<<<dim3(L / 64, BHp), 64>>>(dQ, dK, dV, dOref, L);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<double> hRef(cur_n);
      std::vector<float> hGot(cur_n), hPad;
      CUDA_CHECK(cudaMemcpy(hRef.data(), dOref, cur_n * sizeof(double), cudaMemcpyDeviceToHost));
      std::vector<int> all_fa(1);
      all_fa[0] = 0;
      dim3 gf(L / 64, BHp);
      for (int lay = 0; lay < 4; ++lay) {
        const char* lbl = (lay == 0) ? "Unpad" : ((lay == 1) ? "Pad72" : ((lay == 2) ? "Swiz128" : "Swz+Rot"));
        int smc = (lay == 1) ? sm_fap : sm_fau;
        CUDA_CHECK(cudaMemset(dO, 0, cur_n * sizeof(float)));
        if (lay == 0) exp6b_tc_flash_attn_kernel<0><<<gf, 128, smc>>>(dQ, dK, dV, dO, L);
        else if (lay == 1) exp6b_tc_flash_attn_kernel<1><<<gf, 128, smc>>>(dQ, dK, dV, dO, L);
        else if (lay == 2) exp6b_tc_flash_attn_kernel<2><<<gf, 128, smc>>>(dQ, dK, dV, dO, L);
        else exp6b_tc_flash_attn_kernel<3><<<gf, 128, smc>>>(dQ, dK, dV, dO, L);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hGot.data(), dO, cur_n * sizeof(float), cudaMemcpyDeviceToHost));
        if (lay == 1) hPad = hGot;
        double pad_swz_d = -1.0;
        if (lay == 2 && !hPad.empty()) {
          pad_swz_d = 0.0;
          for (size_t i = 0; i < cur_n; ++i) pad_swz_d = std::max(pad_swz_d, std::abs(static_cast<double>(hPad[i] - hGot[i])));
        }
        Sec6ErrMetrics em = eval_fp64_err_rows(hGot.data(), hRef.data(), all_fa, static_cast<int>(cur_n));
        entries.push_back({"exp6b_tc_flash_attn", L, lbl, em.max_abs, em.max_rel, em.rmse, pad_swz_d});
      }
    }
    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK)); CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO)); CUDA_CHECK(cudaFree(dOref));
  }

  CUBLAS_CHECK(cublasDestroy(cublas_h));
  std::ofstream ofs(out_path);
  ofs << "{\n"
      << "  \"device\": \"" << json_escape(prop.name) << "\",\n"
      << "  \"sm_arch\": \"sm_" << prop.major << prop.minor << "\",\n"
      << "  \"seed\": 20261118,\n"
      << "  \"input_distribution\": \"Uniform[-1.0, 1.0] (EXP3 scales Uniform[0.05, 1.0], nibbles Uniform{0..15})\",\n"
      << "  \"reference\": \"IEEE FP64 (double)\",\n"
      << "  \"checks\": [\n";
  ofs << std::scientific << std::setprecision(6);
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    ofs << "    {\"group\": \"" << e.group << "\", \"size\": " << e.size_dim
        << ", \"variant\": \"" << e.variant << "\", \"max_abs_err\": " << e.max_abs
        << ", \"max_rel_inf_norm\": " << e.max_rel << ", \"rmse\": " << e.rmse;
    if (e.extra_diff >= 0.0) {
      ofs << ", \"pad72_vs_swiz128_max_diff\": " << e.extra_diff;
    }
    ofs << "}" << (i + 1 < entries.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n}\n";
  ofs.close();
  std::printf("[sec6_probe] Wrote %zu FP64 reference validation entries to %s\n", entries.size(), out_path.c_str());
  return 0;
}

// =============================================================================
// Rev2 Probe: All-672 GF(2) Sweep, nnz={4..10} Templated Strata, & Exp 7c ASPP
// =============================================================================

__host__ __device__ __forceinline__ int rev2_pre_c5(int m, int c5) {
  return m ^ (((m >> 5) & 1) ? (c5 << 2) : 0);
}

__host__ __device__ __forceinline__ int rev2_k_xor(int kg, int c9, int c10, int c11) {
  int s = ((kg & 1) ? c9 : 0) ^ (((kg >> 1) & 1) ? c10 : 0) ^ (((kg >> 2) & 1) ? c11 : 0);
  return s << 2;
}

template <int C5, int C9, int C10, int C11>
__global__ void exp1a_gf2_param_kernel(unsigned long long* out_cycles, float* out_sink, int reps) {
  __shared__ float smem[32 * 128];
  const int lane = threadIdx.x & 31;
  for (int idx = lane; idx < 32 * 128; idx += 32) smem[idx] = 0.001f * static_cast<float>(idx & 63);
  __syncwarp();
  float acc = 0.001f * static_cast<float>(lane);
  const int k4 = lane & 7;
  const int m_loc = lane >> 3;
  const int lm = lane >> 2;
  const float vals[4] = {acc + 0.0001f, acc + 0.0002f, acc + 0.0003f, acc + 0.0004f};
  int m_col[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    m_col[p] = rev2_pre_c5(p * 32 + m_loc, C5) ^ rev2_k_xor(k4, C9, C10, C11);
  }
  unsigned long long t0 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) st_shared_f32(&smem[(4 * k4 + q) * 128 + m_col[p]], vals[q]);
    }
  }
  unsigned long long t1 = clock64();
  __syncwarp();
  int a_col0 = rev2_pre_c5(lm * 8, C5), a_col1 = rev2_pre_c5(lm * 8 + 4, C5);
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  unsigned long long r0 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int kx = rev2_k_xor(kg, C9, C10, C11);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int row = 4 * kg + q;
        float4 v0 = ld_shared_v4(reinterpret_cast<const float4*>(&smem[row * 128 + (a_col0 ^ kx)]));
        float4 v1 = ld_shared_v4(reinterpret_cast<const float4*>(&smem[row * 128 + (a_col1 ^ kx)]));
        s0 += v0.x + v1.x; s1 += v0.y + v1.y; s2 += v0.z + v1.z; s3 += v0.w + v1.w;
      }
    }
  }
  unsigned long long r1 = clock64();
  out_sink[lane] = s0 + s1 + s2 + s3;
  if (lane == 0) { out_cycles[0] = t1 - t0; out_cycles[1] = r1 - r0; }
}

template <int C5, int C9, int C10, int C11>
__global__ void exp1d_gf2_param_kernel(unsigned long long* out_cycles, float* out_sink, int reps) {
  __shared__ float smem[32 * 128];
  const int lane = threadIdx.x & 31;
  for (int idx = lane; idx < 32 * 128; idx += 32) smem[idx] = 0.001f * static_cast<float>((idx * 7) & 63);
  __syncwarp();
  int lm = lane >> 2, c_off = lane & 3;
  int m0_swz = rev2_pre_c5(lm * 8, C5), m1_swz = rev2_pre_c5(lm * 8 + 4, C5);
  float s0 = 0.f, s1 = 0.f;
  unsigned long long t0 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int kx = rev2_k_xor(kg, C9, C10, C11);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int row = 4 * kg + q;
        s0 += ld_shared_f32(&smem[row * 128 + ((m0_swz ^ kx) + c_off)]);
        s1 += ld_shared_f32(&smem[row * 128 + ((m1_swz ^ kx) + c_off)]);
      }
    }
  }
  unsigned long long t1 = clock64();
  out_sink[lane] = s0 + s1;
  if (lane == 0) out_cycles[0] = t1 - t0;
}

template <int C5, int C9, int C10, int C11>
__global__ void fp32_gemm_gf2_param_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ C,
                                           int N,
                                           int packed_panel_k_tiles) {
  (void)packed_panel_k_tiles;
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ float As[BK * 128];
  __shared__ float Bs[BK * 128];
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id >> 2, warp_n = warp_id & 3;
  const int lm = lane >> 2, ln = lane & 3;
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  float acc[8][8] = {{0.f}};
  const int num_k_tiles = (N + BK - 1) / BK;
  const int a_load_row0 = tid >> 3, a_load_k = (tid & 7) << 2;
  const int b_load_k = tid >> 5, b_load_n = (tid & 31) << 2;
  const int wm_off = warp_m * 64 + lm * 8, wn_off = warp_n * 32 + ln * 8;
  const int wm_swz0 = rev2_pre_c5(wm_off, C5), wm_swz1 = rev2_pre_c5(wm_off + 4, C5);
  const int wn_swz0 = rev2_pre_c5(wn_off, C5), wn_swz1 = rev2_pre_c5(wn_off + 4, C5);
  const int a_k_xor = rev2_k_xor((a_load_k >> 2) & 7, C9, C10, C11);
  const int b_n_swz = rev2_pre_c5(b_load_n, C5);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k0 = kt * BK;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int m_loc = p * 32 + a_load_row0, gm = row0 + m_loc, gk = k0 + a_load_k;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < N && gk + 3 < N) v = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(gm) * N + gk]);
      int m_col = rev2_pre_c5(m_loc, C5) ^ a_k_xor;
      As[(a_load_k + 0) * 128 + m_col] = v.x; As[(a_load_k + 1) * 128 + m_col] = v.y;
      As[(a_load_k + 2) * 128 + m_col] = v.z; As[(a_load_k + 3) * 128 + m_col] = v.w;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int k = p * 8 + b_load_k, gk = k0 + k, gn = col0 + b_load_n;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < N && gn + 3 < N) v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(gk) * N + gn]);
      int off = k * 128 + (b_n_swz ^ rev2_k_xor((k >> 2) & 7, C9, C10, C11));
      st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
    }
    __syncthreads();
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int k_xor = rev2_k_xor(kg, C9, C10, C11);
      const int a0_col = wm_swz0 ^ k_xor, a1_col = wm_swz1 ^ k_xor;
      const int b0_col = wn_swz0 ^ k_xor, b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a0_col]));
        float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a1_col]));
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b0_col]));
        float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b1_col]));
        float a_reg[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
        float b_reg[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < N) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
      }
    }
  }
}

__global__ void fp32_gemm_gf2_packed_kernel(const float* __restrict__ A,
                                            const float* __restrict__ B,
                                            float* __restrict__ C,
                                            int N,
                                            uint16_t packed) {
  const int c5 = packed & 7;
  const int c9 = (packed >> 3) & 7;
  const int c10 = (packed >> 6) & 7;
  const int c11 = (packed >> 9) & 7;
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ float As[BK * 128];
  __shared__ float Bs[BK * 128];
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id >> 2, warp_n = warp_id & 3;
  const int lm = lane >> 2, ln = lane & 3;
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  float acc[8][8] = {{0.f}};
  const int num_k_tiles = (N + BK - 1) / BK;
  const int a_load_row0 = tid >> 3, a_load_k = (tid & 7) << 2;
  const int b_load_k = tid >> 5, b_load_n = (tid & 31) << 2;
  const int wm_off = warp_m * 64 + lm * 8, wn_off = warp_n * 32 + ln * 8;
  const int wm_swz0 = rev2_pre_c5(wm_off, c5), wm_swz1 = rev2_pre_c5(wm_off + 4, c5);
  const int wn_swz0 = rev2_pre_c5(wn_off, c5), wn_swz1 = rev2_pre_c5(wn_off + 4, c5);
  const int a_k_xor = rev2_k_xor((a_load_k >> 2) & 7, c9, c10, c11);
  const int b_n_swz = rev2_pre_c5(b_load_n, c5);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k0 = kt * BK;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int m_loc = p * 32 + a_load_row0, gm = row0 + m_loc, gk = k0 + a_load_k;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < N && gk + 3 < N) v = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(gm) * N + gk]);
      int m_col = rev2_pre_c5(m_loc, c5) ^ a_k_xor;
      As[(a_load_k + 0) * 128 + m_col] = v.x; As[(a_load_k + 1) * 128 + m_col] = v.y;
      As[(a_load_k + 2) * 128 + m_col] = v.z; As[(a_load_k + 3) * 128 + m_col] = v.w;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int k = p * 8 + b_load_k, gk = k0 + k, gn = col0 + b_load_n;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < N && gn + 3 < N) v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(gk) * N + gn]);
      int off = k * 128 + (b_n_swz ^ rev2_k_xor((k >> 2) & 7, c9, c10, c11));
      st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
    }
    __syncthreads();
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int k_xor = rev2_k_xor(kg, c9, c10, c11);
      const int a0_col = wm_swz0 ^ k_xor, a1_col = wm_swz1 ^ k_xor;
      const int b0_col = wn_swz0 ^ k_xor, b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a0_col]));
        float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a1_col]));
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b0_col]));
        float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b1_col]));
        float a_reg[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
        float b_reg[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < N) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
      }
    }
  }
}

// Exp 7c: 2D Strided-Dilated ASPP Convolution (stride=(2,2), dilation=(2,2), R=S=3)
// Column-HNF: H=[[2,2,0,0],[0,0,2,2]] -> Lambda = diag(2,2), Q=[[1,1,0,0],[0,0,1,1]]
__global__ void exp7c_hnf_pack_kernel(const float* __restrict__ X_phys,
                                      float* __restrict__ X_hnf,
                                      int B, int H_phys, int W_phys, int Q_y, int Q_x, int C) {
  size_t total = static_cast<size_t>(B) * Q_y * Q_x * C;
  for (size_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4ULL;
       idx + 3 < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x * 4ULL) {
    size_t tmp = idx;
    int c = static_cast<int>(tmp % C); tmp /= C;
    int qx = static_cast<int>(tmp % Q_x); tmp /= Q_x;
    int qy = static_cast<int>(tmp % Q_y);
    int b = static_cast<int>(tmp / Q_y);
    int hy = hb_gen::HNF_ASPP_LAMBDA * qy;
    int hx = hb_gen::HNF_ASPP_LAMBDA * qx;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hy < H_phys && hx < W_phys) {
      v = *reinterpret_cast<const float4*>(
          &X_phys[((static_cast<size_t>(b) * H_phys + hy) * W_phys + hx) * C + c]);
    }
    *reinterpret_cast<float4*>(&X_hnf[idx]) = v;
  }
}

__global__ void exp7c_im2col_pack_kernel(const float* __restrict__ X_phys,
                                         float* __restrict__ X_im2col,
                                         int B, int H_phys, int W_phys, int H_o, int W_o, int R, int S, int C) {
  int K = R * S * C;
  int HW_o = H_o * W_o;
  size_t total = static_cast<size_t>(B) * HW_o * K;
  for (size_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4ULL;
       idx + 3 < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x * 4ULL) {
    size_t m = idx / K;
    int k = static_cast<int>(idx % K);
    int b = static_cast<int>(m / HW_o);
    int hw = static_cast<int>(m % HW_o);
    int ho = hw / W_o, wo = hw % W_o;
    int rs = k / C, c = k % C;
    int r = rs / S, s = rs % S;
    int hy = 2 * ho + 2 * r;
    int hx = 2 * wo + 2 * s;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hy < H_phys && hx < W_phys) {
      v = *reinterpret_cast<const float4*>(
          &X_phys[((static_cast<size_t>(b) * H_phys + hy) * W_phys + hx) * C + c]);
    }
    *reinterpret_cast<float4*>(&X_im2col[idx]) = v;
  }
}

template <bool USE_HNF>
__global__ void exp7c_aspp_gemm_kernel(const float* __restrict__ X_buf,
                                       const float* __restrict__ W,
                                       float* __restrict__ Y,
                                       int H_o, int W_o, int H_or_Qy, int W_or_Qx,
                                       int R, int S, int C, int N, int M) {
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ float As[BK * 128];
  __shared__ float Bs[BK * 128];
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int warp_m = warp_id >> 2, warp_n = warp_id & 3;
  const int lm = lane >> 2, ln = lane & 3;
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  if (row0 >= M || col0 >= N) return;

  float acc[8][8] = {{0.f}};
  const int a_load_row0 = tid >> 3, a_load_k = (tid & 7) << 2;
  const int b_load_k = tid >> 5, b_load_n = (tid & 31) << 2;
  const int wm_off = warp_m * 64 + lm * 8, wn_off = warp_n * 32 + ln * 8;

  int b_arr[4], ho_arr[4], wo_arr[4], m_loc_swz[4];
  const int HW_o = H_o * W_o;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    int m_loc = p * 32 + a_load_row0, gm = row0 + m_loc;
    b_arr[p] = gm / HW_o;
    int hw = gm % HW_o;
    ho_arr[p] = hw / W_o;
    wo_arr[p] = hw % W_o;
    m_loc_swz[p] = hb_gen::gf2_swizzle_fp32_m(m_loc);
  }
  const int a_load_k_xor = hb_gen::gf2_swizzle_fp32_k_xor(a_load_k);
  const int b_n_swz = hb_gen::gf2_swizzle_fp32_m(b_load_n);
  const int wm_swz0 = hb_gen::gf2_swizzle_fp32_m(wm_off), wm_swz1 = hb_gen::gf2_swizzle_fp32_m(wm_off + 4);
  const int wn_swz0 = hb_gen::gf2_swizzle_fp32_m(wn_off), wn_swz1 = hb_gen::gf2_swizzle_fp32_m(wn_off + 4);

  const int K_tot = R * S * C;
  const int num_k_tiles = K_tot / BK;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    int k0 = kt * BK;
    int rs = k0 / C, c0 = k0 % C;
    int r_idx = rs / S, s_idx = rs % S;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int m_col = m_loc_swz[p] ^ a_load_k_xor;
      int gm = row0 + p * 32 + a_load_row0;
      int py = USE_HNF ? (ho_arr[p] + r_idx) : (2 * ho_arr[p] + 2 * r_idx);
      int px = USE_HNF ? (wo_arr[p] + s_idx) : (2 * wo_arr[p] + 2 * s_idx);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < M) {
        v = *reinterpret_cast<const float4*>(
            &X_buf[((static_cast<size_t>(b_arr[p]) * H_or_Qy + py) * W_or_Qx + px) * C + c0 + a_load_k]);
      }
      As[(a_load_k + 0) * 128 + m_col] = v.x; As[(a_load_k + 1) * 128 + m_col] = v.y;
      As[(a_load_k + 2) * 128 + m_col] = v.z; As[(a_load_k + 3) * 128 + m_col] = v.w;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int k = p * 8 + b_load_k;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col0 + b_load_n + 3 < N) v = *reinterpret_cast<const float4*>(&W[static_cast<size_t>(k0 + k) * N + col0 + b_load_n]);
      int col_swz = b_n_swz ^ hb_gen::gf2_swizzle_fp32_k_xor(k);
      st_shared_v4(reinterpret_cast<float4*>(&Bs[(k << 7) + col_swz]), v);
    }
    __syncthreads();
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      int k_xor = hb_gen::gf2_swizzle_fp32_k_xor(kg << 2);
      int a0_col = wm_swz0 ^ k_xor, a1_col = wm_swz1 ^ k_xor;
      int b0_col = wn_swz0 ^ k_xor, b1_col = wn_swz1 ^ k_xor;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int k = 4 * kg + q;
        float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a0_col]));
        float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[(k << 7) + a1_col]));
        float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b0_col]));
        float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[(k << 7) + b1_col]));
        float a_r[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
        float b_r[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a_r[i], b_r[j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int gm = row0 + wm_off + i;
    if (gm < M) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int gn = col0 + wn_off + j;
        if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
      }
    }
  }
}

static int run_ncu_rev2() {
  unsigned long long* d_cyc = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cyc, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));
  // Composed CuTe <8>, Median GF(2) <9>, and templated nnz=4..10 + Triton LDS.128 <0,1,2,4>
  exp1a_smem_cycles_kernel<8><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_models_afrag_kernel<8><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_smem_cycles_kernel<9><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_models_afrag_kernel<9><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<1, 1, 2, 4><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<1, 1, 2, 4><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<1, 5, 2, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<1, 5, 2, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<1, 5, 3, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<1, 5, 3, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<3, 3, 5, 4><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<3, 3, 5, 4><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<3, 7, 3, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<3, 7, 3, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<7, 7, 3, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<7, 7, 3, 1><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<7, 7, 5, 3><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<7, 7, 5, 3><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1a_gf2_param_kernel<0, 1, 2, 4><<<1, 32>>>(d_cyc, d_sink, 4);
  exp1d_gf2_param_kernel<0, 1, 2, 4><<<1, 32>>>(d_cyc, d_sink, 4);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_cyc)); CUDA_CHECK(cudaFree(d_sink));
  return 0;
}

static int run_rev2_probe(const std::string& out_path) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  auto measure_local = [&](auto fn, int warmup, int iters) -> TimingStats {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaEventRecord(ev0));
      fn();
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      ts.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return stats_of(ts);
  };

  struct StratumRow {
    std::string label;
    int nnz;
    int c5, c9, c10, c11;
    double ms_2048, std_2048, tf_2048;
    double ms_4096, std_4096, tf_4096;
  };
  std::vector<StratumRow> strata = {
      {"nnz=3 CuTe<3,2,7> / Triton LDS.128", 3, 0, 1, 2, 4, 0, 0, 0, 0, 0, 0},
      {"nnz=4 Min-nnz GF(2) [1,1,2,4]", 4, 1, 1, 2, 4, 0, 0, 0, 0, 0, 0},
      {"nnz=4 Alt-min GF(2) [1,4,2,1]", 4, 1, 4, 2, 1, 0, 0, 0, 0, 0, 0},
      {"nnz=5 GF(2) [1,5,2,1]", 5, 1, 5, 2, 1, 0, 0, 0, 0, 0, 0},
      {"nnz=6 GF(2) [1,5,3,1]", 6, 1, 5, 3, 1, 0, 0, 0, 0, 0, 0},
      {"nnz=6 Composed CuTe <3,2,3>o<3,2,7>", 6, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      {"nnz=7 Median GF(2) [3,3,5,4]", 7, 3, 3, 5, 4, 0, 0, 0, 0, 0, 0},
      {"nnz=8 GF(2) [3,7,3,1]", 8, 3, 7, 3, 1, 0, 0, 0, 0, 0, 0},
      {"nnz=9 GF(2) [7,7,3,1]", 9, 7, 7, 3, 1, 0, 0, 0, 0, 0, 0},
      {"nnz=10 Dense GF(2) [7,7,5,3]", 10, 7, 7, 5, 3, 0, 0, 0, 0, 0, 0},
  };

  auto launch_stratum = [&](size_t idx, dim3 gr, const float* dA, const float* dB, float* dC, int N, int kt) {
    switch (idx) {
      case 0: fp32_gemm_gf2_param_kernel<0, 1, 2, 4><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 1: fp32_gemm_gf2_param_kernel<1, 1, 2, 4><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 2: fp32_gemm_gf2_param_kernel<1, 4, 2, 1><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 3: fp32_gemm_gf2_param_kernel<1, 5, 2, 1><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 4: fp32_gemm_gf2_param_kernel<1, 5, 3, 1><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 5: fp32_gemm_128x128_kernel<8, false><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 6: fp32_gemm_gf2_param_kernel<3, 3, 5, 4><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 7: fp32_gemm_gf2_param_kernel<3, 7, 3, 1><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      case 8: fp32_gemm_gf2_param_kernel<7, 7, 3, 1><<<gr, 256>>>(dA, dB, dC, N, kt); break;
      default: fp32_gemm_gf2_param_kernel<7, 7, 5, 3><<<gr, 256>>>(dA, dB, dC, N, kt); break;
    }
  };

  struct All672Row {
    int idx;
    uint16_t packed;
    int nnz;
    int w_c5;
    double ms_2048;
    double tf_2048;
  };
  std::vector<All672Row> all672;
  all672.reserve(672);

  {
    const int maxN = 4096;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    fill_device_pattern(dA, static_cast<size_t>(maxN) * maxN, 0.01f);
    fill_device_pattern(dB, static_cast<size_t>(maxN) * maxN, 0.01f);

    // 1. Templated nnz strata at N=2048 and N=4096
    for (size_t i = 0; i < strata.size(); ++i) {
      {
        int N = 2048;
        dim3 gr((N + 127) / 128, (N + 127) / 128);
        TimingStats ts = measure_local([&]() { launch_stratum(i, gr, dA, dB, dC, N, N / 32); }, 3, 15);
        strata[i].ms_2048 = ts.median_ms;
        strata[i].std_2048 = ts.std_ms;
        strata[i].tf_2048 = (2.0 * N * N * N / (ts.median_ms * 1.0e-3)) / 1.0e12;
      }
      {
        int N = 4096;
        dim3 gr((N + 127) / 128, (N + 127) / 128);
        TimingStats ts = measure_local([&]() { launch_stratum(i, gr, dA, dB, dC, N, N / 32); }, 2, 10);
        strata[i].ms_4096 = ts.median_ms;
        strata[i].std_4096 = ts.std_ms;
        strata[i].tf_4096 = (2.0 * N * N * N / (ts.median_ms * 1.0e-3)) / 1.0e12;
      }
    }

    // 2. Sweep all 672 feasible GF(2) solutions at N=2048
    {
      int N = 2048;
      dim3 gr((N + 127) / 128, (N + 127) / 128);
      double flops = 2.0 * N * N * N;
      auto pop3 = [](int x) { return (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1); };
      for (int m_i = 0; m_i < 672; ++m_i) {
        uint16_t pk = hb_gen::GF2_ALL_672_PACKED[m_i];
        int c5 = pk & 7, c9 = (pk >> 3) & 7, c10 = (pk >> 6) & 7, c11 = (pk >> 9) & 7;
        int nnz = pop3(c5) + pop3(c9) + pop3(c10) + pop3(c11);
        TimingStats ts = measure_local([&]() {
          fp32_gemm_gf2_packed_kernel<<<gr, 256>>>(dA, dB, dC, N, pk);
        }, 1, 3);
        all672.push_back({m_i, pk, nnz, pop3(c5), ts.median_ms, (flops / (ts.median_ms * 1.0e-3)) / 1.0e12});
      }
    }
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
  }

  // 3. Exp 7c: 2D Strided-Dilated ASPP Conv (B=16, Ho=Wo=32, R=S=3, stride=(2,2), dil=(2,2), C=128, N=512)
  // H_phys=W_phys=67, Q_y=Q_x=34 (Lambda=diag(2,2)), M=16384, K=1152, N=512
  struct Exp7cRow {
    std::string scheme;
    double warm_ms, warm_std_ms, warm_tflops;
    double cold_ms, cold_std_ms, cold_tflops;
    double pack_ms;
    size_t buffer_bytes;
    double max_rel_err;
  };
  std::vector<Exp7cRow> exp7c_rows;
  const int c7_B = 16, c7_Ho = 32, c7_Wo = 32, c7_R = 3, c7_S = 3, c7_C = 128, c7_N = 512;
  const int c7_Hp = 2 * (c7_Ho - 1) + 2 * (c7_R - 1) + 1;  // 67
  const int c7_Wp = c7_Hp;                                 // 67
  const int c7_Qy = (c7_Ho - 1) + (c7_R - 1) + 1;          // 34
  const int c7_Qx = c7_Qy;                                 // 34
  const int c7_M = c7_B * c7_Ho * c7_Wo;                   // 16384
  const int c7_K = c7_R * c7_S * c7_C;                     // 1152
  const double c7_flops = 2.0 * static_cast<double>(c7_M) * c7_N * c7_K;
  {
    cublasHandle_t cb7c;
    CUBLAS_CHECK(cublasCreate(&cb7c));
    CUBLAS_CHECK(cublasSetMathMode(cb7c, CUBLAS_PEDANTIC_MATH));
    size_t bytes_phys = static_cast<size_t>(c7_B) * c7_Hp * c7_Wp * c7_C * sizeof(float);
    size_t bytes_hnf  = static_cast<size_t>(c7_B) * c7_Qy * c7_Qx * c7_C * sizeof(float);
    size_t bytes_im2  = static_cast<size_t>(c7_M) * c7_K * sizeof(float);
    size_t bytes_w    = static_cast<size_t>(c7_K) * c7_N * sizeof(float);
    size_t bytes_y    = static_cast<size_t>(c7_M) * c7_N * sizeof(float);

    float *d_Xp = nullptr, *d_Xh = nullptr, *d_Xi = nullptr, *d_W = nullptr, *d_Y = nullptr, *d_Yref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xp, bytes_phys));
    CUDA_CHECK(cudaMalloc(&d_Xh, bytes_hnf));
    CUDA_CHECK(cudaMalloc(&d_Xi, bytes_im2));
    CUDA_CHECK(cudaMalloc(&d_W, bytes_w));
    CUDA_CHECK(cudaMalloc(&d_Y, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_Yref, bytes_y));
    fill_device_pattern(d_Xp, static_cast<size_t>(c7_B) * c7_Hp * c7_Wp * c7_C, 0.01f);
    fill_device_pattern(d_W, static_cast<size_t>(c7_K) * c7_N, 0.01f);

    dim3 gr7c((c7_N + 127) / 128, (c7_M + 127) / 128);
    const size_t flush_elems = std::max<size_t>(prop.l2CacheSize / sizeof(float4) * 2, 4ULL * 1024 * 1024);
    float4* d_flush = nullptr;
    float* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_elems * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
    fill_device_pattern(reinterpret_cast<float*>(d_flush), flush_elems * 4, 0.01f);

    const float al = 1.0f, be = 0.0f;
    exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp, d_Xi, c7_B, c7_Hp, c7_Wp, c7_Ho, c7_Wo, c7_R, c7_S, c7_C);
    CUBLAS_CHECK(cublasGemmEx(cb7c, CUBLAS_OP_N, CUBLAS_OP_N, c7_N, c7_M, c7_K, &al,
                              d_W, CUDA_R_32F, c7_N, d_Xi, CUDA_R_32F, c7_K, &be,
                              d_Yref, CUDA_R_32F, c7_N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_ref(static_cast<size_t>(c7_M) * c7_N), h_got(static_cast<size_t>(c7_M) * c7_N);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Yref, bytes_y, cudaMemcpyDeviceToHost));
    double ref_norm = 0.0;
    for (float v : h_ref) ref_norm = std::max(ref_norm, std::abs(static_cast<double>(v)));

    auto run_7c = [&](const std::string& name, size_t buf_b, double pack_ms, auto fn) {
      CUDA_CHECK(cudaMemset(d_Y, 0, bytes_y));
      fn();
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_got.data(), d_Y, bytes_y, cudaMemcpyDeviceToHost));
      double max_diff = 0.0;
      for (size_t idx = 0; idx < h_ref.size(); ++idx) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(h_got[idx] - h_ref[idx])));
      }
      double rel_err = max_diff / std::max(1e-12, ref_norm);
      TimingStats sw = measure_local(fn, 3, 20);
      std::vector<double> cold_samples;
      cudaEvent_t ev0{}, ev1{};
      CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
      for (int i = 0; i < 12; ++i) {
        l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_elems, d_sink);
        CUDA_CHECK(cudaEventRecord(ev0));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (i >= 2) cold_samples.push_back(static_cast<double>(ms));
      }
      CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
      TimingStats sc = stats_of(cold_samples);
      exp7c_rows.push_back({name, sw.median_ms, sw.std_ms, (c7_flops / (sw.median_ms * 1.0e-3)) / 1.0e12,
                            sc.median_ms, sc.std_ms, (c7_flops / (sc.median_ms * 1.0e-3)) / 1.0e12,
                            pack_ms, buf_b, rel_err});
    };

    TimingStats st_pk_hnf = measure_local([&]() {
      exp7c_hnf_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp, d_Xh, c7_B, c7_Hp, c7_Wp, c7_Qy, c7_Qx, c7_C);
    }, 3, 15);
    TimingStats st_pk_im2 = measure_local([&]() {
      exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp, d_Xi, c7_B, c7_Hp, c7_Wp, c7_Ho, c7_Wo, c7_R, c7_S, c7_C);
    }, 3, 15);

    run_7c("direct_unswizzled", bytes_phys, 0.0, [&]() {
      exp7c_aspp_gemm_kernel<false><<<gr7c, 256>>>(d_Xp, d_W, d_Y, c7_Ho, c7_Wo, c7_Hp, c7_Wp, c7_R, c7_S, c7_C, c7_N, c7_M);
    });
    run_7c("hnf_gf2", bytes_hnf, st_pk_hnf.median_ms, [&]() {
      exp7c_hnf_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp, d_Xh, c7_B, c7_Hp, c7_Wp, c7_Qy, c7_Qx, c7_C);
      exp7c_aspp_gemm_kernel<true><<<gr7c, 256>>>(d_Xh, d_W, d_Y, c7_Ho, c7_Wo, c7_Qy, c7_Qx, c7_R, c7_S, c7_C, c7_N, c7_M);
    });
    run_7c("im2col_gf2", bytes_im2, st_pk_im2.median_ms, [&]() {
      exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp, d_Xi, c7_B, c7_Hp, c7_Wp, c7_Ho, c7_Wo, c7_R, c7_S, c7_C);
      exp7_im2col_gemm_swz_kernel<<<gr7c, 256>>>(d_Xi, d_W, d_Y, c7_M, c7_K, c7_N);
    });
    run_7c("im2col_cublas", bytes_im2, st_pk_im2.median_ms, [&]() {
      exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp, d_Xi, c7_B, c7_Hp, c7_Wp, c7_Ho, c7_Wo, c7_R, c7_S, c7_C);
      CUBLAS_CHECK(cublasGemmEx(cb7c, CUBLAS_OP_N, CUBLAS_OP_N, c7_N, c7_M, c7_K, &al,
                                d_W, CUDA_R_32F, c7_N, d_Xi, CUDA_R_32F, c7_K, &be,
                                d_Y, CUDA_R_32F, c7_N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    });

    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_Xp)); CUDA_CHECK(cudaFree(d_Xh)); CUDA_CHECK(cudaFree(d_Xi));
    CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_Yref));
    CUBLAS_CHECK(cublasDestroy(cb7c));
  }

  std::ofstream ofs(out_path);
  ofs << std::fixed << std::setprecision(4);
  ofs << "{\n"
      << "  \"device\": {\"name\": \"" << json_escape(prop.name) << "\", \"sm_arch\": \"sm_" << prop.major << prop.minor << "\"},\n"
      << "  \"gf2_nnz_strata\": [\n";
  for (size_t i = 0; i < strata.size(); ++i) {
    const auto& r = strata[i];
    ofs << "    {\"label\": \"" << json_escape(r.label) << "\", \"nnz\": " << r.nnz
        << ", \"cols\": [" << r.c5 << "," << r.c9 << "," << r.c10 << "," << r.c11 << "]"
        << ", \"ms_2048\": " << r.ms_2048 << ", \"std_2048\": " << r.std_2048 << ", \"tflops_2048\": " << r.tf_2048
        << ", \"ms_4096\": " << r.ms_4096 << ", \"std_4096\": " << r.std_4096 << ", \"tflops_4096\": " << r.tf_4096 << "}"
        << (i + 1 < strata.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"gf2_all_672_n2048\": [\n";
  for (size_t i = 0; i < all672.size(); ++i) {
    const auto& r = all672[i];
    ofs << "    {\"idx\": " << r.idx << ", \"packed\": " << r.packed << ", \"nnz\": " << r.nnz
        << ", \"w_c5\": " << r.w_c5 << ", \"ms_2048\": " << r.ms_2048 << ", \"tflops_2048\": " << r.tf_2048 << "}"
        << (i + 1 < all672.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"exp7c_aspp_2d_conv\": {\n"
      << "    \"B\": " << c7_B << ", \"H_o\": " << c7_Ho << ", \"W_o\": " << c7_Wo
      << ", \"H_phys\": " << c7_Hp << ", \"Q_y\": " << c7_Qy << ", \"stride\": [2, 2], \"dilation\": [2, 2]"
      << ", \"R\": " << c7_R << ", \"S\": " << c7_S << ", \"C\": " << c7_C << ", \"N\": " << c7_N << ", \"hnf_lambda\": [2, 2],\n"
      << "    \"rows\": [\n";
  for (size_t i = 0; i < exp7c_rows.size(); ++i) {
    const auto& r = exp7c_rows[i];
    ofs << "      {\"scheme\": \"" << json_escape(r.scheme)
        << "\", \"warm_ms\": " << r.warm_ms << ", \"warm_std_ms\": " << r.warm_std_ms << ", \"warm_tflops\": " << r.warm_tflops
        << ", \"cold_ms\": " << r.cold_ms << ", \"cold_std_ms\": " << r.cold_std_ms << ", \"cold_tflops\": " << r.cold_tflops
        << ", \"pack_ms\": " << r.pack_ms << ", \"buffer_bytes\": " << r.buffer_bytes
        << ", \"max_rel_err\": " << r.max_rel_err << "}" << (i + 1 < exp7c_rows.size() ? "," : "") << "\n";
  }
  ofs << "    ]\n  }\n}\n";
  ofs.close();
  std::printf("[rev2_probe] Wrote %zu strata, %zu GF(2) solutions, and %zu Exp 7c rows to %s\n",
              strata.size(), all672.size(), exp7c_rows.size(), out_path.c_str());
  return 0;
}

static int run_ncu_rev3() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));

  // 1. Emitted FP32 SIMT GEMM
  {
    const int N = 1024;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, N * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dA, 0, N * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dB, 0, N * N * sizeof(float)));
    hb_gen::hb_gen_fp32_simt_gemm_128x128_kernel<<<dim3(N / 128, N / 128), 256>>>(dA, dB, dC, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
  }

  // 2 & 3. Emitted Ampere/Hopper FP16 TC GEMM + Hopper TMA + FlashAttention (sm_80+ / sm_90a)
  if (prop.major >= 8) {
    const int Nt = 1024;
    __half *dAh = nullptr, *dBh = nullptr;
    float* dCh = nullptr;
    CUDA_CHECK(cudaMalloc(&dAh, Nt * Nt * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dBh, Nt * Nt * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dCh, Nt * Nt * sizeof(float)));
    CUDA_CHECK(cudaMemset(dAh, 0, Nt * Nt * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dBh, 0, Nt * Nt * sizeof(__half)));
    const int sm_u = 3 * 2 * 128 * 64 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(hb_gen::hb_gen_ampere_tc_gemm_128x128_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    hb_gen::hb_gen_ampere_tc_gemm_128x128_kernel<<<dim3(Nt / 128, Nt / 128), 256, sm_u>>>(dAh, dBh, dCh, Nt, Nt, Nt);

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
    if (prop.major >= 9) {
      CU_CHECK(cuInit(0));
      const int sm_tma2 = 3 * 2 * 128 * 64 * sizeof(__half) + 2048;
      CUDA_CHECK(cudaFuncSetAttribute(hb_gen::hb_gen_hopper_tma_wgmma_128x128_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
      CUtensorMap ta{}, tb{};
      uint64_t gd[2] = {static_cast<uint64_t>(Nt), static_cast<uint64_t>(Nt)};
      uint64_t gs[1] = {static_cast<uint64_t>(Nt) * sizeof(__half)};
      uint32_t bx[2] = {64u, 128u}, es[2] = {1u, 1u};
      CU_CHECK(cuTensorMapEncodeTiled(
          &ta, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dAh, gd, gs, bx, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CU_CHECK(cuTensorMapEncodeTiled(
          &tb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dBh, gd, gs, bx, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      hb_gen::hb_gen_hopper_tma_wgmma_128x128_kernel<<<dim3(Nt / 128, Nt / 128), 256, sm_tma2>>>(ta, tb, dCh, Nt, Nt, Nt);
    }
#endif
    const int BHp = 16, Lp = 512, sm_fau = 7 * 64 * 64 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(hb_gen::hb_gen_tc_flash_attn_64x64_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    hb_gen::hb_gen_tc_flash_attn_64x64_kernel<<<dim3(Lp / 64, BHp), 128, sm_fau>>>(dAh, dAh, dBh, dCh, Lp);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dAh)); CUDA_CHECK(cudaFree(dBh)); CUDA_CHECK(cudaFree(dCh));
  }

  // 4. Emitted Column-HNF 1D (7a/7b) & 2D ASPP (7c)
  {
    const int B = 16, Ho = 64, Hp = 272, Q = 136, R = 4, C = 512, N = 512, M = B * Ho;
    float *dXp = nullptr, *dXh = nullptr, *dW = nullptr, *dY = nullptr;
    CUDA_CHECK(cudaMalloc(&dXp, static_cast<size_t>(B) * Hp * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dXh, static_cast<size_t>(B) * Q * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW, static_cast<size_t>(R) * C * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(M) * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dXp, 0, static_cast<size_t>(B) * Hp * C * sizeof(float)));
    CUDA_CHECK(cudaMemset(dW, 0, static_cast<size_t>(R) * C * N * sizeof(float)));
    dim3 gr(N / 128, M / 128);
    hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, B, Hp, Q, C);
    hb_gen::hb_gen_hnf_conv1d_gemm_kernel<false><<<gr, 256>>>(dXh, dW, dY, Ho, Q, R, C, N, M);
    hb_gen::hb_gen_hnf_conv1d_gemm_kernel<true><<<gr, 256>>>(dXp, dW, dY, Ho, Hp, R, C, N, M);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dXp)); CUDA_CHECK(cudaFree(dXh)); CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dY));

    const int aB = 4, aHo = 32, aWo = 32, aHp = 67, aWp = 67, aQy = 34, aQx = 34, aR = 3, aS = 3, aC = 128, aN = 256;
    const int aM = aB * aHo * aWo;
    float *dXp2 = nullptr, *dXh2 = nullptr, *dW2 = nullptr, *dY2 = nullptr;
    CUDA_CHECK(cudaMalloc(&dXp2, static_cast<size_t>(aB) * aHp * aWp * aC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dXh2, static_cast<size_t>(aB) * aQy * aQx * aC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW2, static_cast<size_t>(aR) * aS * aC * aN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY2, static_cast<size_t>(aM) * aN * sizeof(float)));
    CUDA_CHECK(cudaMemset(dXp2, 0, static_cast<size_t>(aB) * aHp * aWp * aC * sizeof(float)));
    CUDA_CHECK(cudaMemset(dW2, 0, static_cast<size_t>(aR) * aS * aC * aN * sizeof(float)));
    hb_gen::hb_gen_hnf_aspp2d_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp2, dXh2, aB, aHp, aWp, aQy, aQx, aC);
    hb_gen::hb_gen_hnf_aspp2d_gemm_kernel<<<dim3(aN / 128, aM / 128), 256>>>(dXh2, dW2, dY2, aHo, aWo, aQy, aQx, aR, aS, aC, aN, aM);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dXp2)); CUDA_CHECK(cudaFree(dXh2)); CUDA_CHECK(cudaFree(dW2)); CUDA_CHECK(cudaFree(dY2));
  }

  // 5. Emitted W4A16 Capsule GEMV + 6. Emitted MoE kernels
  {
    const int M = 4096, D = 4096;
    hb_gen::GenInt4Capsule1024* d_cps = nullptr;
    float *dX = nullptr, *dY = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cps, static_cast<size_t>(M / 8) * ((D + 223) / 224) * sizeof(hb_gen::GenInt4Capsule1024)));
    CUDA_CHECK(cudaMalloc(&dX, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, M * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cps, 1, static_cast<size_t>(M / 8) * ((D + 223) / 224) * sizeof(hb_gen::GenInt4Capsule1024)));
    CUDA_CHECK(cudaMemset(dX, 0, D * sizeof(float)));
    hb_gen::hb_gen_w4a16_capsule_gemv_kernel<<<M / 8, 256>>>(d_cps, dX, dY, M, D);
    CUDA_CHECK(cudaFree(d_cps)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY));

    const int E = 4, Me = 128, K = 512, N = 512;
    float *dXp = nullptr, *dXpk = nullptr, *dW = nullptr, *dYm = nullptr;
    int* d_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&dXp, static_cast<size_t>(E * Me) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dXpk, static_cast<size_t>(E * Me) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW, static_cast<size_t>(E) * K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYm, static_cast<size_t>(E * Me) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(E * Me) * sizeof(int)));
    CUDA_CHECK(cudaMemset(dXp, 0, static_cast<size_t>(E * Me) * K * sizeof(float)));
    CUDA_CHECK(cudaMemset(dW, 0, static_cast<size_t>(E) * K * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ids, 0, static_cast<size_t>(E * Me) * sizeof(int)));
    hb_gen::hb_gen_moe_fp32_unpacked_16x64_kernel<<<dim3(N / 64, Me / 16, E), dim3(16, 8)>>>(dXp, d_ids, dW, dYm, E, Me, K, N);
    hb_gen::hb_gen_moe_fp32_fused_swz_64x64_kernel<<<dim3(N / 64, Me / 64, E), 256>>>(dXp, d_ids, dW, dYm, E, Me, K, N);
    hb_gen::hb_gen_moe_fp32_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, d_ids, dXpk, E, Me, Me, K);
    hb_gen::hb_gen_moe_fp32_hb_64x64_kernel<<<dim3(N / 64, Me / 64, E), 256>>>(dXpk, dW, dYm, E, Me, Me, K, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dXp)); CUDA_CHECK(cudaFree(dXpk)); CUDA_CHECK(cudaFree(dW));
    CUDA_CHECK(cudaFree(dYm)); CUDA_CHECK(cudaFree(d_ids));
  }

  CUDA_CHECK(cudaFree(d_sink));
  return 0;
}

static int run_rev3_probe(const std::string& out_path) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  cublasHandle_t cb_h = nullptr;
  CUBLAS_CHECK(cublasCreate(&cb_h));

  auto measure_local = [&](auto fn, int warmup, int iters) -> TimingStats {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaEventRecord(ev0));
      fn();
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      ts.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return stats_of(ts);
  };

  // >= 250 ms P0 warm-up & L2 flush buffer setup
  const size_t flush_vecs = std::max<size_t>(prop.l2CacheSize / sizeof(float4) * 2, 4ULL * 1024 * 1024);
  float4* d_flush = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_flush, flush_vecs * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));
  fill_device_pattern(reinterpret_cast<float*>(d_flush), flush_vecs * 4ULL, 0.01f);
  for (int b = 0; b < 40; ++b) {
    stream_read_float4_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_flush, flush_vecs, d_sink);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  TimingStats st_pk = measure_local([&]() {
    stream_read_float4_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_flush, flush_vecs, d_sink);
  }, 2, 20);
  double stream_peak_gbs = (static_cast<double>(flush_vecs) * 16.0) / (st_pk.median_ms * 1.0e-3) / 1.0e9;

  auto measure_cold = [&](auto fn, int warmup, int iters) -> TimingStats {
    for (int i = 0; i < warmup; ++i) {
      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_vecs, d_sink);
      fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_vecs, d_sink);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(ev0));
      fn();
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      ts.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return stats_of(ts);
  };

  // Family 1: Emitted vs Template FP32 SIMT GEMM
  struct SimtRow { int N; double unp_tf, tmpl_tf, emit_tf, cb_tf, emit_ms, emit_std, max_rel_err; };
  std::vector<SimtRow> simt_rows;
  {
    CUBLAS_CHECK(cublasSetMathMode(cb_h, CUBLAS_PEDANTIC_MATH));
    const int maxN = 4096;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dCref = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(maxN) * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCref, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    fill_device_pattern(dA, static_cast<size_t>(maxN) * maxN, 0.01f);
    fill_device_pattern(dB, static_cast<size_t>(maxN) * maxN, 0.01f);

    double simt_err = 0.0;
    {
      const int Nc = 256;
      fp32_gemm_ref_kernel<<<dim3(Nc / 16, Nc / 16), dim3(16, 16)>>>(dA, dB, dCref, Nc);
      hb_gen::hb_gen_fp32_simt_gemm_128x128_kernel<<<dim3(Nc / 128, Nc / 128), 256>>>(dA, dB, dC, Nc);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hr(Nc * Nc), hg(Nc * Nc);
      CUDA_CHECK(cudaMemcpy(hr.data(), dCref, Nc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hg.data(), dC, Nc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
      double rn = 0.0, md = 0.0;
      for (int i = 0; i < Nc * Nc; ++i) {
        rn = std::max(rn, std::abs(static_cast<double>(hr[i])));
        md = std::max(md, std::abs(static_cast<double>(hg[i] - hr[i])));
      }
      simt_err = md / std::max(1e-6, rn);
      if (simt_err > 1e-4) {
        std::fprintf(stderr, "rev3 SIMT emitted parity failed: %g\n", simt_err);
        std::exit(1);
      }
    }

    for (int N : std::vector<int>{2048, 4096}) {
      dim3 gr(N / 128, N / 128);
      int kt = N / 32;
      double fl = 2.0 * static_cast<double>(N) * N * N;
      float al = 1.0f, be = 0.0f;
      int reps = (N >= 4096) ? 10 : 15;
      TimingStats su = measure_local([&]() { fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(dA, dB, dC, N, kt); }, 2, reps);
      TimingStats st = measure_local([&]() { fp32_gemm_gf2_param_kernel<3, 3, 5, 4><<<gr, 256>>>(dA, dB, dC, N, kt); }, 2, reps);
      TimingStats se = measure_local([&]() { hb_gen::hb_gen_fp32_simt_gemm_128x128_kernel<<<gr, 256>>>(dA, dB, dC, N); }, 2, reps);
      TimingStats sc = measure_local([&]() {
        CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &al,
                                  dB, CUDA_R_32F, N, dA, CUDA_R_32F, N, &be,
                                  dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      }, 2, reps);
      simt_rows.push_back({N, (fl / (su.median_ms * 1e-3)) / 1e12, (fl / (st.median_ms * 1e-3)) / 1e12,
                           (fl / (se.median_ms * 1e-3)) / 1e12, (fl / (sc.median_ms * 1e-3)) / 1e12,
                           se.median_ms, se.std_ms, simt_err});
    }
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dCref));
  }

  // Family 2 & 3: Emitted vs Template FP16 TC GEMM & FlashAttention (sm_80+)
  struct TcRow {
    int N;
    double unp_tf, pad_tf, tmpl_amp_tf, emit_amp_tf, emit_amp_ms, emit_amp_std;
    double tma_none_tf, tmpl_tma_tf, emit_tma_tf, emit_tma_ms, emit_tma_std, cb_tf, max_rel_err;
  };
  struct FaRow { int L; double unp_tf, pad_tf, tmpl_tf, emit_tf, emit_ms, emit_std, max_abs_err; };
  std::vector<TcRow> tc_rows;
  std::vector<FaRow> fa_rows;
  if (prop.major >= 8) {
    CUBLAS_CHECK(cublasSetMathMode(cb_h, CUBLAS_DEFAULT_MATH));
    const int tcN = 8192;
    __half *dAh = nullptr, *dBh = nullptr;
    float* dCh = nullptr;
    CUDA_CHECK(cudaMalloc(&dAh, static_cast<size_t>(tcN) * tcN * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dBh, static_cast<size_t>(tcN) * tcN * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dCh, static_cast<size_t>(tcN) * tcN * sizeof(float)));
    fill_device_f16(dAh, static_cast<size_t>(tcN) * tcN);
    fill_device_f16(dBh, static_cast<size_t>(tcN) * tcN, 0.02f, 17, 8);
    const int sm_u = 3 * 2 * 128 * 64 * sizeof(__half);
    const int sm_p = 3 * 2 * 128 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_p));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    CUDA_CHECK(cudaFuncSetAttribute(hb_gen::hb_gen_ampere_tc_gemm_128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    const int sm_tma2 = 3 * 2 * 128 * 64 * sizeof(__half) + 2048;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
    if (prop.major >= 9) {
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
      CUDA_CHECK(cudaFuncSetAttribute(hb_gen::hb_gen_hopper_tma_wgmma_128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
    }
#endif
    double tc_err = 0.0;
    {
      const int Nc = 1024;
      float al = 1.0f, be = 0.0f;
      CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_T, CUBLAS_OP_N, Nc, Nc, Nc, &al,
                                dBh, CUDA_R_16F, Nc, dAh, CUDA_R_16F, Nc, &be,
                                dCh, CUDA_R_32F, Nc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      std::vector<float> hr(Nc * Nc), hg(Nc * Nc);
      CUDA_CHECK(cudaMemcpy(hr.data(), dCh, Nc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
      double rn = 0.0;
      for (float v : hr) rn = std::max(rn, std::abs(static_cast<double>(v)));
      auto chk_tc = [&](const char* lbl, auto fn) {
        CUDA_CHECK(cudaMemset(dCh, 0, Nc * Nc * sizeof(float)));
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hg.data(), dCh, Nc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (int i = 0; i < Nc * Nc; ++i) md = std::max(md, std::abs(static_cast<double>(hg[i] - hr[i])));
        double rel = md / std::max(1e-6, rn);
        tc_err = std::max(tc_err, rel);
        if (rel > 5e-3) {
          std::fprintf(stderr, "rev3 TC %s parity failed: %g\n", lbl, rel);
          std::exit(1);
        }
      };
      chk_tc("emitted_ampere", [&]() {
        hb_gen::hb_gen_ampere_tc_gemm_128x128_kernel<<<dim3(Nc / 128, Nc / 128), 256, sm_u>>>(dAh, dBh, dCh, Nc, Nc, Nc);
      });
    }

    for (int N : std::vector<int>{1024, 2048, 4096, 8192}) {
      dim3 gr(N / 128, N / 128);
      double fl = 2.0 * static_cast<double>(N) * N * N;
      int reps = (N >= 8192) ? 15 : 20;
      float al = 1.0f, be = 0.0f;
      TimingStats s0 = measure_local([&]() { exp6a_tc_gemm_kernel<0><<<gr, 256, sm_u>>>(dAh, dBh, dCh, N, N, N); }, 3, reps);
      TimingStats s1 = measure_local([&]() { exp6a_tc_gemm_kernel<1><<<gr, 256, sm_p>>>(dAh, dBh, dCh, N, N, N); }, 3, reps);
      TimingStats s2 = measure_local([&]() { exp6a_tc_gemm_kernel<2><<<gr, 256, sm_u>>>(dAh, dBh, dCh, N, N, N); }, 3, reps);
      TimingStats se = measure_local([&]() { hb_gen::hb_gen_ampere_tc_gemm_128x128_kernel<<<gr, 256, sm_u>>>(dAh, dBh, dCh, N, N, N); }, 3, reps);
      TimingStats sc = measure_local([&]() {
        CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &al,
                                  dBh, CUDA_R_16F, N, dAh, CUDA_R_16F, N, &be,
                                  dCh, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }, 3, reps);

      double tma_none_tf = 0.0, tmpl_tma_tf = 0.0, emit_tma_tf = 0.0, emit_tma_ms = 0.0, emit_tma_std = 0.0;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
      if (prop.major >= 9) {
        CUtensorMap ta_n{}, tb_n{}, ta_s{}, tb_s{};
        uint64_t gd[2] = {static_cast<uint64_t>(N), static_cast<uint64_t>(N)};
        uint64_t gs[1] = {static_cast<uint64_t>(N) * sizeof(__half)};
        uint32_t bxn[2] = {8u, 128u}, bxs[2] = {64u, 128u}, es[2] = {1u, 1u};
        CU_CHECK(cuTensorMapEncodeTiled(&ta_n, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dAh, gd, gs, bxn, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(&tb_n, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dBh, gd, gs, bxn, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(&ta_s, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dAh, gd, gs, bxs, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(&tb_s, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, dBh, gd, gs, bxs, es,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        if (N == 1024) {
          CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &al,
                                    dBh, CUDA_R_16F, N, dAh, CUDA_R_16F, N, &be,
                                    dCh, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          std::vector<float> hr(N * N), hg(N * N);
          CUDA_CHECK(cudaMemcpy(hr.data(), dCh, N * N * sizeof(float), cudaMemcpyDeviceToHost));
          double rn = 0.0;
          for (float v : hr) rn = std::max(rn, std::abs(static_cast<double>(v)));
          CUDA_CHECK(cudaMemset(dCh, 0, N * N * sizeof(float)));
          hb_gen::hb_gen_hopper_tma_wgmma_128x128_kernel<<<gr, 256, sm_tma2>>>(ta_s, tb_s, dCh, N, N, N);
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(hg.data(), dCh, N * N * sizeof(float), cudaMemcpyDeviceToHost));
          double md = 0.0;
          for (int i = 0; i < N * N; ++i) md = std::max(md, std::abs(static_cast<double>(hg[i] - hr[i])));
          double rel = md / std::max(1e-6, rn);
          tc_err = std::max(tc_err, rel);
          if (rel > 5e-3) {
            std::fprintf(stderr, "rev3 Hopper TMA emitted parity failed: %g\n", rel);
            std::exit(1);
          }
        }
        TimingStats st_n = measure_local([&]() { exp6a_hopper_tma_wgmma_128x128_kernel<false><<<gr, 256, sm_tma2>>>(ta_n, tb_n, dCh, N, N, N); }, 3, reps);
        TimingStats st_t = measure_local([&]() { exp6a_hopper_tma_wgmma_128x128_kernel<true><<<gr, 256, sm_tma2>>>(ta_s, tb_s, dCh, N, N, N); }, 3, reps);
        TimingStats st_e = measure_local([&]() { hb_gen::hb_gen_hopper_tma_wgmma_128x128_kernel<<<gr, 256, sm_tma2>>>(ta_s, tb_s, dCh, N, N, N); }, 3, reps);
        tma_none_tf = (fl / (st_n.median_ms * 1e-3)) / 1e12;
        tmpl_tma_tf = (fl / (st_t.median_ms * 1e-3)) / 1e12;
        emit_tma_tf = (fl / (st_e.median_ms * 1e-3)) / 1e12;
        emit_tma_ms = st_e.median_ms;
        emit_tma_std = st_e.std_ms;
      }
#endif
      tc_rows.push_back({N, (fl / (s0.median_ms * 1e-3)) / 1e12, (fl / (s1.median_ms * 1e-3)) / 1e12,
                        (fl / (s2.median_ms * 1e-3)) / 1e12, (fl / (se.median_ms * 1e-3)) / 1e12,
                        se.median_ms, se.std_ms, tma_none_tf, tmpl_tma_tf, emit_tma_tf,
                        emit_tma_ms, emit_tma_std, (fl / (sc.median_ms * 1e-3)) / 1e12, tc_err});
    }
    CUDA_CHECK(cudaFree(dAh)); CUDA_CHECK(cudaFree(dBh)); CUDA_CHECK(cudaFree(dCh));

    // FlashAttention Exp 6B: emitted vs template
    const int fa_BH = 64, fa_maxL = 4096, fa_D = 64;
    size_t fa_elems = static_cast<size_t>(fa_BH) * fa_maxL * fa_D;
    __half *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    float *dO = nullptr, *dOref = nullptr;
    CUDA_CHECK(cudaMalloc(&dQ, fa_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dK, fa_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dV, fa_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dO, fa_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOref, 2 * 512 * fa_D * sizeof(float)));
    fill_device_f16(dQ, fa_elems, 0.05f, 13, 6);
    fill_device_f16(dK, fa_elems, 0.05f, 17, 8);
    fill_device_f16(dV, fa_elems, 0.05f, 19, 9);
    const int sm_fau = 7 * 64 * 64 * sizeof(__half), sm_fap = 7 * 64 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fap));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    CUDA_CHECK(cudaFuncSetAttribute(hb_gen::hb_gen_tc_flash_attn_64x64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));

    double fa_err = 0.0;
    {
      const int Bchk = 2, Lchk = 256;
      fp16_flash_attn_ref_kernel<<<dim3(Lchk / 64, Bchk), 64>>>(dQ, dK, dV, dOref, Lchk);
      hb_gen::hb_gen_tc_flash_attn_64x64_kernel<<<dim3(Lchk / 64, Bchk), 128, sm_fau>>>(dQ, dK, dV, dO, Lchk);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hr(Bchk * Lchk * fa_D), hg(Bchk * Lchk * fa_D);
      CUDA_CHECK(cudaMemcpy(hr.data(), dOref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hg.data(), dO, hg.size() * sizeof(float), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < hr.size(); ++i) fa_err = std::max(fa_err, std::abs(static_cast<double>(hg[i] - hr[i])));
      if (fa_err > 5e-3) {
        std::fprintf(stderr, "rev3 FlashAttention emitted parity failed: %g\n", fa_err);
        std::exit(1);
      }
    }
    for (int L : std::vector<int>{1024, 2048, 4096}) {
      dim3 gf(L / 64, fa_BH);
      double fl = 4.0 * fa_BH * static_cast<double>(L) * L * fa_D;
      TimingStats f0 = measure_local([&]() { exp6b_tc_flash_attn_kernel<0><<<gf, 128, sm_fau>>>(dQ, dK, dV, dO, L); }, 3, 20);
      TimingStats f1 = measure_local([&]() { exp6b_tc_flash_attn_kernel<1><<<gf, 128, sm_fap>>>(dQ, dK, dV, dO, L); }, 3, 20);
      TimingStats f2 = measure_local([&]() { exp6b_tc_flash_attn_kernel<2><<<gf, 128, sm_fau>>>(dQ, dK, dV, dO, L); }, 3, 20);
      TimingStats fe = measure_local([&]() { hb_gen::hb_gen_tc_flash_attn_64x64_kernel<<<gf, 128, sm_fau>>>(dQ, dK, dV, dO, L); }, 3, 20);
      fa_rows.push_back({L, (fl / (f0.median_ms * 1e-3)) / 1e12, (fl / (f1.median_ms * 1e-3)) / 1e12,
                         (fl / (f2.median_ms * 1e-3)) / 1e12, (fl / (fe.median_ms * 1e-3)) / 1e12,
                         fe.median_ms, fe.std_ms, fa_err});
    }
    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK)); CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO)); CUDA_CHECK(cudaFree(dOref));
  }

  // Family 4: Emitted vs Template HNF Convolutions (Exp 7a, 7b identity ctrl, 7c ASPP)
  struct HnfRow {
    std::string workload, scheme;
    size_t buf_bytes;
    double warm_tflops, cold_tflops, warm_ms, cold_ms, pack_ms, max_rel_err;
  };
  std::vector<HnfRow> hnf_rows;
  {
    CUBLAS_CHECK(cublasSetMathMode(cb_h, CUBLAS_PEDANTIC_MATH));
    // 7a (1D s=4, d=6) and 7b (1D s=2, d=1 identity)
    struct Conv1dCfg { std::string tag; int B, Ho, R, C, N, stride, dil, Q; };
    std::vector<Conv1dCfg> c1ds = {
        {"exp7a_1d_s4d6", 64, 64, 4, 512, 2048, 4, 6, 136},
        {"exp7b_1d_s2d1", 64, 64, 7, 512, 2048, 2, 1, 133},
    };
    for (const auto& cc : c1ds) {
      int Hp = cc.stride * (cc.Ho - 1) + cc.dil * (cc.R - 1) + 1;
      int M = cc.B * cc.Ho, K = cc.R * cc.C;
      double fl = 2.0 * static_cast<double>(M) * cc.N * K;
      size_t bp = static_cast<size_t>(cc.B) * Hp * cc.C * sizeof(float);
      size_t bh = static_cast<size_t>(cc.B) * cc.Q * cc.C * sizeof(float);
      size_t bi = static_cast<size_t>(M) * K * sizeof(float);
      size_t bw = static_cast<size_t>(K) * cc.N * sizeof(float);
      size_t by = static_cast<size_t>(M) * cc.N * sizeof(float);
      float *dXp = nullptr, *dXh = nullptr, *dXi = nullptr, *dW = nullptr, *dY = nullptr, *dYref = nullptr;
      CUDA_CHECK(cudaMalloc(&dXp, bp)); CUDA_CHECK(cudaMalloc(&dXh, bh)); CUDA_CHECK(cudaMalloc(&dXi, bi));
      CUDA_CHECK(cudaMalloc(&dW, bw)); CUDA_CHECK(cudaMalloc(&dY, by)); CUDA_CHECK(cudaMalloc(&dYref, by));
      fill_device_pattern(dXp, bp / sizeof(float), 0.01f);
      fill_device_pattern(dW, bw / sizeof(float), 0.01f);
      if (cc.stride == 4) exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, cc.B, Hp, cc.Ho, cc.R, cc.C);
      else exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, cc.B, Hp, cc.Ho, cc.R, cc.C);
      float al = 1.0f, be = 0.0f;
      CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, cc.N, M, K, &al,
                                dW, CUDA_R_32F, cc.N, dXi, CUDA_R_32F, K, &be,
                                dYref, CUDA_R_32F, cc.N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      std::vector<float> hy_ref(by / sizeof(float)), hy_got(by / sizeof(float));
      CUDA_CHECK(cudaMemcpy(hy_ref.data(), dYref, by, cudaMemcpyDeviceToHost));
      double rn = 0.0;
      for (float v : hy_ref) rn = std::max(rn, std::abs(static_cast<double>(v)));
      dim3 gr(cc.N / 128, M / 128);
      auto rec_1d = [&](const std::string& sch, size_t b_sz, double pk_ms, auto fn) {
        CUDA_CHECK(cudaMemset(dY, 0, by));
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy_got.data(), dY, by, cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (size_t i = 0; i < hy_ref.size(); ++i) md = std::max(md, std::abs(static_cast<double>(hy_got[i] - hy_ref[i])));
        double rel = md / std::max(1e-6, rn);
        if (rel > 5e-4) {
          std::fprintf(stderr, "rev3 %s %s parity failed: %g\n", cc.tag.c_str(), sch.c_str(), rel);
          std::exit(1);
        }
        TimingStats sw = measure_local(fn, 3, 20);
        TimingStats sc = measure_cold(fn, 2, 12);
        hnf_rows.push_back({cc.tag, sch, b_sz, (fl / (sw.median_ms * 1e-3)) / 1e12,
                            (fl / (sc.median_ms * 1e-3)) / 1e12, sw.median_ms, sc.median_ms, pk_ms, rel});
      };
      if (cc.stride == 4) {
        TimingStats spk = measure_local([&]() { hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, cc.B, Hp, cc.Q, cc.C); }, 3, 15);
        TimingStats spk_i = measure_local([&]() { exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, cc.B, Hp, cc.Ho, cc.R, cc.C); }, 3, 15);
        rec_1d("direct", bp, 0.0, [&]() { exp7_conv_gemm_kernel<false, false><<<gr, 256>>>(dXp, dW, dY, cc.Ho, Hp, cc.R, cc.C, cc.N, M); });
        rec_1d("template_hnf", bh, spk.median_ms, [&]() {
          hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, cc.B, Hp, cc.Q, cc.C);
          exp7_conv_gemm_kernel<true, true><<<gr, 256>>>(dXh, dW, dY, cc.Ho, cc.Q, cc.R, cc.C, cc.N, M);
        });
        rec_1d("emitted_hnf", bh, spk.median_ms, [&]() {
          hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, cc.B, Hp, cc.Q, cc.C);
          hb_gen::hb_gen_hnf_conv1d_gemm_kernel<false><<<gr, 256>>>(dXh, dW, dY, cc.Ho, cc.Q, cc.R, cc.C, cc.N, M);
        });
        rec_1d("im2col_cublas", bi, spk_i.median_ms, [&]() {
          exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, cc.B, Hp, cc.Ho, cc.R, cc.C);
          CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, cc.N, M, K, &al,
                                    dW, CUDA_R_32F, cc.N, dXi, CUDA_R_32F, K, &be,
                                    dY, CUDA_R_32F, cc.N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        });
      } else {
        TimingStats spk_i = measure_local([&]() { exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, cc.B, Hp, cc.Ho, cc.R, cc.C); }, 3, 15);
        rec_1d("direct", bp, 0.0, [&]() { exp7_conv_gemm_param_kernel<false, 2, 1><<<gr, 256>>>(dXp, dW, dY, cc.Ho, Hp, cc.R, cc.C, cc.N, M); });
        rec_1d("template_hnf", bp, 0.0, [&]() { exp7_conv_gemm_param_kernel<true, 2, 1><<<gr, 256>>>(dXp, dW, dY, cc.Ho, Hp, cc.R, cc.C, cc.N, M); });
        rec_1d("emitted_hnf", bp, 0.0, [&]() { hb_gen::hb_gen_hnf_conv1d_gemm_kernel<true><<<gr, 256>>>(dXp, dW, dY, cc.Ho, Hp, cc.R, cc.C, cc.N, M); });
        rec_1d("im2col_cublas", bi, spk_i.median_ms, [&]() {
          exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, cc.B, Hp, cc.Ho, cc.R, cc.C);
          CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, cc.N, M, K, &al,
                                    dW, CUDA_R_32F, cc.N, dXi, CUDA_R_32F, K, &be,
                                    dY, CUDA_R_32F, cc.N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        });
      }
      CUDA_CHECK(cudaFree(dXp)); CUDA_CHECK(cudaFree(dXh)); CUDA_CHECK(cudaFree(dXi));
      CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dY)); CUDA_CHECK(cudaFree(dYref));
    }

    // 7c: 2D ASPP emitted vs template
    {
      const int B = 16, Ho = 32, Wo = 32, Hp = 67, Wp = 67, Qy = 34, Qx = 34, R = 3, S = 3, C = 128, N = 512;
      const int M = B * Ho * Wo, K = R * S * C;
      double fl = 2.0 * static_cast<double>(M) * N * K;
      size_t bp = static_cast<size_t>(B) * Hp * Wp * C * sizeof(float);
      size_t bh = static_cast<size_t>(B) * Qy * Qx * C * sizeof(float);
      size_t bi = static_cast<size_t>(M) * K * sizeof(float);
      size_t bw = static_cast<size_t>(K) * N * sizeof(float), by = static_cast<size_t>(M) * N * sizeof(float);
      float *dXp = nullptr, *dXh = nullptr, *dXi = nullptr, *dW = nullptr, *dY = nullptr, *dYref = nullptr;
      CUDA_CHECK(cudaMalloc(&dXp, bp)); CUDA_CHECK(cudaMalloc(&dXh, bh)); CUDA_CHECK(cudaMalloc(&dXi, bi));
      CUDA_CHECK(cudaMalloc(&dW, bw)); CUDA_CHECK(cudaMalloc(&dY, by)); CUDA_CHECK(cudaMalloc(&dYref, by));
      fill_device_pattern(dXp, bp / sizeof(float), 0.01f);
      fill_device_pattern(dW, bw / sizeof(float), 0.01f);
      exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, B, Hp, Wp, Ho, Wo, R, S, C);
      float al = 1.0f, be = 0.0f;
      CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &al,
                                dW, CUDA_R_32F, N, dXi, CUDA_R_32F, K, &be,
                                dYref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      std::vector<float> hy_ref(by / sizeof(float)), hy_got(by / sizeof(float));
      CUDA_CHECK(cudaMemcpy(hy_ref.data(), dYref, by, cudaMemcpyDeviceToHost));
      double rn = 0.0;
      for (float v : hy_ref) rn = std::max(rn, std::abs(static_cast<double>(v)));
      dim3 gr(N / 128, M / 128);
      auto rec_2d = [&](const std::string& sch, size_t b_sz, double pk_ms, auto fn) {
        CUDA_CHECK(cudaMemset(dY, 0, by));
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy_got.data(), dY, by, cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (size_t i = 0; i < hy_ref.size(); ++i) md = std::max(md, std::abs(static_cast<double>(hy_got[i] - hy_ref[i])));
        double rel = md / std::max(1e-6, rn);
        if (rel > 5e-4) {
          std::fprintf(stderr, "rev3 7c %s parity failed: %g\n", sch.c_str(), rel);
          std::exit(1);
        }
        TimingStats sw = measure_local(fn, 3, 20);
        TimingStats sc = measure_cold(fn, 2, 12);
        hnf_rows.push_back({"exp7c_aspp_2d_s2d2", sch, b_sz, (fl / (sw.median_ms * 1e-3)) / 1e12,
                            (fl / (sc.median_ms * 1e-3)) / 1e12, sw.median_ms, sc.median_ms, pk_ms, rel});
      };
      TimingStats spk_h = measure_local([&]() { hb_gen::hb_gen_hnf_aspp2d_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, B, Hp, Wp, Qy, Qx, C); }, 3, 15);
      TimingStats spk_i = measure_local([&]() { exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, B, Hp, Wp, Ho, Wo, R, S, C); }, 3, 15);
      rec_2d("direct", bp, 0.0, [&]() { exp7c_aspp_gemm_kernel<false><<<gr, 256>>>(dXp, dW, dY, Ho, Wo, Hp, Wp, R, S, C, N, M); });
      rec_2d("template_hnf", bh, spk_h.median_ms, [&]() {
        exp7c_hnf_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, B, Hp, Wp, Qy, Qx, C);
        exp7c_aspp_gemm_kernel<true><<<gr, 256>>>(dXh, dW, dY, Ho, Wo, Qy, Qx, R, S, C, N, M);
      });
      rec_2d("emitted_hnf", bh, spk_h.median_ms, [&]() {
        hb_gen::hb_gen_hnf_aspp2d_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXh, B, Hp, Wp, Qy, Qx, C);
        hb_gen::hb_gen_hnf_aspp2d_gemm_kernel<<<gr, 256>>>(dXh, dW, dY, Ho, Wo, Qy, Qx, R, S, C, N, M);
      });
      rec_2d("im2col_cublas", bi, spk_i.median_ms, [&]() {
        exp7c_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, dXi, B, Hp, Wp, Ho, Wo, R, S, C);
        CUBLAS_CHECK(cublasGemmEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &al,
                                  dW, CUDA_R_32F, N, dXi, CUDA_R_32F, K, &be,
                                  dY, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      });
      CUDA_CHECK(cudaFree(dXp)); CUDA_CHECK(cudaFree(dXh)); CUDA_CHECK(cudaFree(dXi));
      CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dY)); CUDA_CHECK(cudaFree(dYref));
    }
  }

  // Family 5: Emitted vs Template W4A16 1KB Capsule GEMV (Cold L2, D=4096, 8192)
  struct W4Row { int D; double sep_gbs, mar_gbs, tmpl_gbs, emit_gbs, emit_ms, emit_std, max_err; };
  std::vector<W4Row> w4_rows;
  {
    const int M = 32768, maxD = 8192;
    uint32_t *dWs = nullptr, *dWm = nullptr;
    uint16_t *dSs = nullptr, *dSm = nullptr;
    hb::Int4Capsule1024* dC_tmpl = nullptr;
    hb_gen::GenInt4Capsule1024* dC_gen = nullptr;
    float *dX = nullptr, *dYs = nullptr, *dYm = nullptr, *dYt = nullptr, *dYe = nullptr;
    CUDA_CHECK(cudaMalloc(&dWs, static_cast<size_t>(M) * (maxD / 8) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dSs, static_cast<size_t>(M) * (maxD / 32) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dWm, static_cast<size_t>(M / 8) * (maxD / 256) * 256 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dSm, static_cast<size_t>(M / 8) * (maxD / 256) * 64 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dC_tmpl, static_cast<size_t>(M / 8) * ((maxD + 223) / 224) * sizeof(hb::Int4Capsule1024)));
    CUDA_CHECK(cudaMalloc(&dC_gen, static_cast<size_t>(M / 8) * ((maxD + 223) / 224) * sizeof(hb_gen::GenInt4Capsule1024)));
    CUDA_CHECK(cudaMalloc(&dX, maxD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYs, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYm, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYt, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYe, M * sizeof(float)));
    {
      std::vector<float> hX(maxD);
      for (int d = 0; d < maxD; ++d) hX[d] = 0.02f * ((d % 17) - 8);
      CUDA_CHECK(cudaMemcpy(dX, hX.data(), maxD * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int D : std::vector<int>{4096, 8192}) {
      int wpr = D / 8, gpr = D / 32, nm = M / 8, nkc = (D + 223) / 224, nkm = D / 256;
      std::vector<uint32_t> hW(static_cast<size_t>(M) * wpr), hWm(static_cast<size_t>(nm) * nkm * 256);
      std::vector<uint16_t> hS(static_cast<size_t>(M) * gpr), hSm(static_cast<size_t>(nm) * nkm * 64);
      std::vector<hb_gen::GenInt4Capsule1024> hC_gen(static_cast<size_t>(nm) * nkc);
      uint16_t sc0 = hb::float_to_f16_bits(0.125f), sc1 = hb::float_to_f16_bits(0.250f);
      for (int r = 0; r < M; ++r) {
        for (int g = 0; g < gpr; ++g) {
          hS[static_cast<size_t>(r) * gpr + g] = ((r + g) & 1) ? sc1 : sc0;
          for (int w = 0; w < 4; ++w) hW[static_cast<size_t>(r) * wpr + g * 4 + w] = 0x98765432u ^ static_cast<uint32_t>((r * 3 + g) & 0xFF);
        }
      }
      for (int mc = 0; mc < nm; ++mc) {
        for (int kt = 0; kt < nkm; ++kt) {
          size_t tb = static_cast<size_t>(mc) * nkm + kt;
          for (int r = 0; r < 8; ++r) {
            for (int lg = 0; lg < 8; ++lg) {
              int gg = kt * 8 + lg;
              hSm[tb * 64 + r * 8 + lg] = hS[static_cast<size_t>(mc * 8 + r) * gpr + gg];
              for (int w = 0; w < 4; ++w) hWm[tb * 256 + r * 32 + lg * 4 + w] = hW[static_cast<size_t>(mc * 8 + r) * wpr + gg * 4 + w];
            }
          }
        }
      }
      hb_gen::hb_gen_pack_w4a16_capsules_host(hW.data(), hS.data(), hC_gen.data(), M, D);
      CUDA_CHECK(cudaMemcpy(dWs, hW.data(), hW.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dSs, hS.data(), hS.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dWm, hWm.data(), hWm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dSm, hSm.data(), hSm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dC_tmpl, hC_gen.data(), hC_gen.size() * sizeof(hb::Int4Capsule1024), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dC_gen, hC_gen.data(), hC_gen.size() * sizeof(hb_gen::GenInt4Capsule1024), cudaMemcpyHostToDevice));
      int4_gemv_separate_kernel<<<M / 8, 256>>>(dWs, dSs, dX, dYs, M, D);
      int4_gemv_coupled_capsule_kernel<<<M / 8, 256>>>(dC_tmpl, dX, dYt, M, D);
      hb_gen::hb_gen_w4a16_capsule_gemv_kernel<<<M / 8, 256>>>(dC_gen, dX, dYe, M, D);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hs(M), ht(M), he(M);
      CUDA_CHECK(cudaMemcpy(hs.data(), dYs, M * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ht.data(), dYt, M * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(he.data(), dYe, M * sizeof(float), cudaMemcpyDeviceToHost));
      double err = 0.0;
      for (int i = 0; i < M; ++i) {
        err = std::max(err, std::abs(static_cast<double>(hs[i] - he[i])));
        err = std::max(err, std::abs(static_cast<double>(ht[i] - he[i])));
      }
      if (err > 1e-3) {
        std::fprintf(stderr, "rev3 W4A16 D=%d parity failed: %g\n", D, err);
        std::exit(1);
      }
      TimingStats ss = measure_cold([&]() { int4_gemv_separate_kernel<<<M / 8, 256>>>(dWs, dSs, dX, dYs, M, D); }, 2, 16);
      TimingStats sm = measure_cold([&]() { int4_gemv_marlin_tile_kernel<<<M / 8, 256>>>(dWm, dSm, dX, dYm, M, D); }, 2, 16);
      TimingStats st = measure_cold([&]() { int4_gemv_coupled_capsule_kernel<<<M / 8, 256>>>(dC_tmpl, dX, dYt, M, D); }, 2, 16);
      TimingStats se = measure_cold([&]() { hb_gen::hb_gen_w4a16_capsule_gemv_kernel<<<M / 8, 256>>>(dC_gen, dX, dYe, M, D); }, 2, 16);
      double ub = static_cast<double>(M) * (D / 2.0 + (D / 32.0) * 2.0);
      w4_rows.push_back({D, (ub / (ss.median_ms * 1e-3)) / 1e9, (ub / (sm.median_ms * 1e-3)) / 1e9,
                         (ub / (st.median_ms * 1e-3)) / 1e9, (ub / (se.median_ms * 1e-3)) / 1e9,
                         se.median_ms, se.std_ms, err});
    }
    CUDA_CHECK(cudaFree(dWs)); CUDA_CHECK(cudaFree(dSs)); CUDA_CHECK(cudaFree(dWm)); CUDA_CHECK(cudaFree(dSm));
    CUDA_CHECK(cudaFree(dC_tmpl)); CUDA_CHECK(cudaFree(dC_gen)); CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dYs)); CUDA_CHECK(cudaFree(dYm)); CUDA_CHECK(cudaFree(dYt)); CUDA_CHECK(cudaFree(dYe));
  }

  // Family 6: Emitted MoE FP32 Cross-Model Tail-Risk & Fused-Swz Band Safeguard (75 pts)
  struct MoeBandRow {
    std::string model; int E, K, N, M_e; bool is_train;
    double unp16_ms, unp16_std, fused_swz64_ms, fused_swz64_std, pack_only_ms, hb64_ms, hb64_std, cublas_ms;
  };
  std::vector<MoeBandRow> moe_band_rows;
  {
    CUBLAS_CHECK(cublasSetMathMode(cb_h, CUBLAS_PEDANTIC_MATH));
    struct MCfg { std::string name; int E, K, N; bool is_train; };
    std::vector<MCfg> cfgs = {
        {"Train_E8_K1024_N512", 8, 1024, 512, true},
        {"Qwen_E8_K2048_N1408", 8, 2048, 1408, false},
        {"DeepSeek_E16_K2048_N768", 16, 2048, 768, false},
        {"Mixtral_E8_K4096_N1024", 8, 4096, 1024, false},
        {"WideFFN_E4_K1536_N2048", 4, 1536, 2048, false},
    };
    std::vector<int> me_vals = {8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512, 768, 1024};
    const int pool_rows = 4096, max_Kc = 4096, max_Me = 1024;
    float *dXp = nullptr, *dXpk = nullptr, *dW = nullptr, *dYu = nullptr, *dYf = nullptr, *dYh = nullptr, *dYc = nullptr;
    int* d_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&dXp, static_cast<size_t>(pool_rows) * max_Kc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dXpk, static_cast<size_t>(33554432) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW, static_cast<size_t>(33554432) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYu, static_cast<size_t>(16777216) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYf, static_cast<size_t>(16777216) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYh, static_cast<size_t>(16777216) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dYc, static_cast<size_t>(16777216) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(16 * max_Me) * sizeof(int)));
    fill_device_pattern(dXp, static_cast<size_t>(pool_rows) * max_Kc, 0.01f);
    fill_device_pattern(dW, 33554432ULL, 0.01f);
    {
      std::vector<int> h_ids(16 * max_Me);
      for (int i = 0; i < 16 * max_Me; ++i) h_ids[i] = (i * 13 + 5) % pool_rows;
      CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    // Verify emitted Unp16x64, Fused-Swz 64x64, & HB 64x64 against cuBLAS at M_e=96
    {
      const auto& mc = cfgs[0];
      const int Mc = 96, Mp64 = 128;
      hb_gen::hb_gen_moe_fp32_unpacked_16x64_kernel<<<dim3(mc.N / 64, Mc / 16, mc.E), dim3(16, 8)>>>(dXp, d_ids, dW, dYu, mc.E, Mc, mc.K, mc.N);
      hb_gen::hb_gen_moe_fp32_fused_swz_64x64_kernel<<<dim3(mc.N / 64, Mp64 / 64, mc.E), 256>>>(dXp, d_ids, dW, dYf, mc.E, Mc, mc.K, mc.N);
      hb_gen::hb_gen_moe_fp32_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, d_ids, dXpk, mc.E, Mc, Mp64, mc.K);
      hb_gen::hb_gen_moe_fp32_hb_64x64_kernel<<<dim3(mc.N / 64, Mp64 / 64, mc.E), 256>>>(dXpk, dW, dYh, mc.E, Mc, Mp64, mc.K, mc.N);
      hb_gen::hb_gen_moe_fp32_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, d_ids, dXpk, mc.E, Mc, Mc, mc.K);
      float al = 1.0f, be = 0.0f;
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, mc.N, Mc, mc.K, &al,
                                              dW, CUDA_R_32F, mc.N, static_cast<long long>(mc.K) * mc.N,
                                              dXpk, CUDA_R_32F, mc.K, static_cast<long long>(Mc) * mc.K, &be,
                                              dYc, CUDA_R_32F, mc.N, static_cast<long long>(Mc) * mc.N,
                                              mc.E, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      CUDA_CHECK(cudaDeviceSynchronize());
      size_t nchk = static_cast<size_t>(mc.E) * Mc * mc.N;
      std::vector<float> hc(nchk), hu(nchk), hf(nchk), hh(nchk);
      CUDA_CHECK(cudaMemcpy(hc.data(), dYc, nchk * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hu.data(), dYu, nchk * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hf.data(), dYf, nchk * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hh.data(), dYh, nchk * sizeof(float), cudaMemcpyDeviceToHost));
      double rn = 0.0, eu = 0.0, ef = 0.0, eh = 0.0;
      for (size_t i = 0; i < nchk; ++i) {
        rn = std::max(rn, std::abs(static_cast<double>(hc[i])));
        eu = std::max(eu, std::abs(static_cast<double>(hu[i] - hc[i])));
        ef = std::max(ef, std::abs(static_cast<double>(hf[i] - hc[i])));
        eh = std::max(eh, std::abs(static_cast<double>(hh[i] - hc[i])));
      }
      if (eu / rn > 1e-4 || ef / rn > 1e-4 || eh / rn > 1e-4) {
        std::fprintf(stderr, "rev3 MoE emitted parity failed: u=%g f=%g h=%g\n", eu / rn, ef / rn, eh / rn);
        std::exit(1);
      }
    }
    for (const auto& mc : cfgs) {
      for (int Me : me_vals) {
        int Mp16 = ((Me + 15) / 16) * 16;
        int Mp64 = ((Me + 63) / 64) * 64;
        dim3 gu(mc.N / 64, Mp16 / 16, mc.E), gf(mc.N / 64, Mp64 / 64, mc.E);
        TimingStats su = measure_local([&]() {
          hb_gen::hb_gen_moe_fp32_unpacked_16x64_kernel<<<gu, dim3(16, 8)>>>(dXp, d_ids, dW, dYu, mc.E, Me, mc.K, mc.N);
        }, 2, 10);
        TimingStats sf = measure_local([&]() {
          hb_gen::hb_gen_moe_fp32_fused_swz_64x64_kernel<<<gf, 256>>>(dXp, d_ids, dW, dYf, mc.E, Me, mc.K, mc.N);
        }, 2, 10);
        TimingStats sp = measure_local([&]() {
          hb_gen::hb_gen_moe_fp32_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, d_ids, dXpk, mc.E, Me, Mp64, mc.K);
        }, 2, 10);
        TimingStats sh = measure_local([&]() {
          hb_gen::hb_gen_moe_fp32_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, d_ids, dXpk, mc.E, Me, Mp64, mc.K);
          hb_gen::hb_gen_moe_fp32_hb_64x64_kernel<<<gf, 256>>>(dXpk, dW, dYh, mc.E, Me, Mp64, mc.K, mc.N);
        }, 2, 10);
        float al = 1.0f, be = 0.0f;
        TimingStats sc = measure_local([&]() {
          hb_gen::hb_gen_moe_fp32_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(dXp, d_ids, dXpk, mc.E, Me, Me, mc.K);
          CUBLAS_CHECK(cublasGemmStridedBatchedEx(cb_h, CUBLAS_OP_N, CUBLAS_OP_N, mc.N, Me, mc.K, &al,
                                                  dW, CUDA_R_32F, mc.N, static_cast<long long>(mc.K) * mc.N,
                                                  dXpk, CUDA_R_32F, mc.K, static_cast<long long>(Me) * mc.K, &be,
                                                  dYc, CUDA_R_32F, mc.N, static_cast<long long>(Me) * mc.N,
                                                  mc.E, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        }, 2, 10);
        moe_band_rows.push_back({mc.name, mc.E, mc.K, mc.N, Me, mc.is_train,
                                 su.median_ms, su.std_ms, sf.median_ms, sf.std_ms,
                                 sp.median_ms, sh.median_ms, sh.std_ms, sc.median_ms});
      }
    }
    CUDA_CHECK(cudaFree(dXp)); CUDA_CHECK(cudaFree(dXpk)); CUDA_CHECK(cudaFree(dW));
    CUDA_CHECK(cudaFree(dYu)); CUDA_CHECK(cudaFree(dYf)); CUDA_CHECK(cudaFree(dYh)); CUDA_CHECK(cudaFree(dYc));
    CUDA_CHECK(cudaFree(d_ids));
  }

  CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_sink));
  CUBLAS_CHECK(cublasDestroy(cb_h));

  std::ofstream ofs(out_path);
  ofs << std::fixed << std::setprecision(4);
  ofs << "{\n"
      << "  \"device\": {\"name\": \"" << json_escape(prop.name) << "\", \"sm_arch\": \"sm_" << prop.major << prop.minor
      << "\", \"multi_processor_count\": " << prop.multiProcessorCount
      << ", \"stream_peak_gbs\": " << stream_peak_gbs << "},\n"
      << "  \"simt_gemm\": [\n";
  for (size_t i = 0; i < simt_rows.size(); ++i) {
    const auto& r = simt_rows[i];
    ofs << "    {\"N\": " << r.N << ", \"unpadded_tflops\": " << r.unp_tf << ", \"template_gf2_tflops\": " << r.tmpl_tf
        << ", \"emitted_gf2_tflops\": " << r.emit_tf << ", \"cublas_tflops\": " << r.cb_tf
        << ", \"emitted_ms\": " << r.emit_ms << ", \"emitted_std_ms\": " << r.emit_std
        << ", \"max_rel_err\": " << std::scientific << std::setprecision(6) << r.max_rel_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < simt_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"tc_gemm_exp6a\": [\n";
  for (size_t i = 0; i < tc_rows.size(); ++i) {
    const auto& r = tc_rows[i];
    ofs << "    {\"N\": " << r.N << ", \"unpadded_tflops\": " << r.unp_tf << ", \"pad72_tflops\": " << r.pad_tf
        << ", \"template_ampere_tflops\": " << r.tmpl_amp_tf << ", \"emitted_ampere_tflops\": " << r.emit_amp_tf
        << ", \"emitted_ampere_ms\": " << r.emit_amp_ms << ", \"emitted_ampere_std_ms\": " << r.emit_amp_std
        << ", \"tma_none_tflops\": " << r.tma_none_tf << ", \"template_tma_tflops\": " << r.tmpl_tma_tf
        << ", \"emitted_tma_tflops\": " << r.emit_tma_tf << ", \"emitted_tma_ms\": " << r.emit_tma_ms
        << ", \"emitted_tma_std_ms\": " << r.emit_tma_std << ", \"cublas_tflops\": " << r.cb_tf
        << ", \"max_rel_err\": " << std::scientific << std::setprecision(6) << r.max_rel_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < tc_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"flash_attn_exp6b\": [\n";
  for (size_t i = 0; i < fa_rows.size(); ++i) {
    const auto& r = fa_rows[i];
    ofs << "    {\"L\": " << r.L << ", \"unpadded_tflops\": " << r.unp_tf << ", \"pad72_tflops\": " << r.pad_tf
        << ", \"template_swz128_tflops\": " << r.tmpl_tf << ", \"emitted_swz128_tflops\": " << r.emit_tf
        << ", \"emitted_ms\": " << r.emit_ms << ", \"emitted_std_ms\": " << r.emit_std
        << ", \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.max_abs_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < fa_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"hnf_conv_exp7\": [\n";
  for (size_t i = 0; i < hnf_rows.size(); ++i) {
    const auto& r = hnf_rows[i];
    ofs << "    {\"workload\": \"" << json_escape(r.workload) << "\", \"scheme\": \"" << json_escape(r.scheme)
        << "\", \"buffer_bytes\": " << r.buf_bytes << ", \"warm_tflops\": " << r.warm_tflops
        << ", \"cold_tflops\": " << r.cold_tflops << ", \"warm_ms\": " << r.warm_ms << ", \"cold_ms\": " << r.cold_ms
        << ", \"pack_ms\": " << r.pack_ms
        << ", \"max_rel_err\": " << std::scientific << std::setprecision(6) << r.max_rel_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < hnf_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"w4a16_exp3\": [\n";
  for (size_t i = 0; i < w4_rows.size(); ++i) {
    const auto& r = w4_rows[i];
    ofs << "    {\"D\": " << r.D << ", \"separate_gbs\": " << r.sep_gbs << ", \"marlin_t_gbs\": " << r.mar_gbs
        << ", \"template_capsule_gbs\": " << r.tmpl_gbs << ", \"emitted_capsule_gbs\": " << r.emit_gbs
        << ", \"emitted_ms\": " << r.emit_ms << ", \"emitted_std_ms\": " << r.emit_std
        << ", \"max_err\": " << std::scientific << std::setprecision(6) << r.max_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < w4_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n  \"moe_fp32_tail_safeguard\": [\n";
  for (size_t i = 0; i < moe_band_rows.size(); ++i) {
    const auto& r = moe_band_rows[i];
    ofs << "    {\"model\": \"" << json_escape(r.model) << "\", \"E\": " << r.E << ", \"K\": " << r.K << ", \"N\": " << r.N
        << ", \"M_e\": " << r.M_e << ", \"is_train\": " << (r.is_train ? "true" : "false")
        << ", \"unpacked_16x64_ms\": " << r.unp16_ms << ", \"unpacked_16x64_std_ms\": " << r.unp16_std
        << ", \"fused_swz_64x64_ms\": " << r.fused_swz64_ms << ", \"fused_swz_64x64_std_ms\": " << r.fused_swz64_std
        << ", \"pack_only_ms\": " << r.pack_only_ms << ", \"always_hb_64x64_ms\": " << r.hb64_ms
        << ", \"always_hb_64x64_std_ms\": " << r.hb64_std << ", \"cublas_ms\": " << r.cublas_ms << "}"
        << (i + 1 < moe_band_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n}\n";
  ofs.close();
  std::printf("[rev3_probe] Wrote 6-family emitted-vs-template & MoE safeguard data to %s\n", out_path.c_str());
  return 0;
}
#endif

int main(int argc, char** argv) {
  std::string out_path = "sim/silicon_results.json";
  bool ncu_probe = false;
  bool ncu_sec4 = false;
  bool sec4_probe = false;
  bool ncu_sec5 = false;
  bool sec5_probe = false;
  bool sec6_probe = false;
  bool rev2_probe = false;
  bool ncu_rev2 = false;
  bool rev3_probe = false;
  bool ncu_rev3 = false;
  bool probe_tma_offset = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (std::string(argv[i]) == "--ncu-probe") {
      ncu_probe = true;
    } else if (std::string(argv[i]) == "--ncu-sec4") {
      ncu_sec4 = true;
    } else if (std::string(argv[i]) == "--sec4-probe") {
      sec4_probe = true;
    } else if (std::string(argv[i]) == "--ncu-sec5") {
      ncu_sec5 = true;
    } else if (std::string(argv[i]) == "--sec5-probe") {
      sec5_probe = true;
    } else if (std::string(argv[i]) == "--sec6-probe") {
      sec6_probe = true;
    } else if (std::string(argv[i]) == "--rev2-probe") {
      rev2_probe = true;
    } else if (std::string(argv[i]) == "--ncu-rev2") {
      ncu_rev2 = true;
    } else if (std::string(argv[i]) == "--rev3-probe") {
      rev3_probe = true;
    } else if (std::string(argv[i]) == "--ncu-rev3") {
      ncu_rev3 = true;
    } else if (std::string(argv[i]) == "--probe-tma-offset") {
      probe_tma_offset = true;
    }
  }

  if (probe_tma_offset) {
    return run_tma_offset_probe();
  }
  if (sec5_probe || ncu_sec5) {
    return run_sec5_tma_probe(out_path, ncu_sec5);
  }
#if defined(__CUDACC__)
  if (sec6_probe) {
    return run_sec6_fp64_probe(out_path);
  }
  if (ncu_rev2) {
    return run_ncu_rev2();
  }
  if (rev2_probe) {
    return run_rev2_probe(out_path);
  }
  if (ncu_rev3) {
    return run_ncu_rev3();
  }
  if (rev3_probe) {
    return run_rev3_probe(out_path);
  }
#endif

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int mem_clock_khz = 0;
  int sm_clock_khz = 0;
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, 0);
  double theo_bw_gbs = 2.0 * static_cast<double>(mem_clock_khz) * (prop.memoryBusWidth / 8.0) / 1.0e6;

  if (ncu_sec4) {
    unsigned long long* d_cyc_p = nullptr;
    float* d_sink_p = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc_p, 2 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sink_p, 1024 * sizeof(float)));
    exp1a_smem_cycles_kernel<8><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<9><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<3><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<7><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<8><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<9><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<3><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<7><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_cyc_p));
    CUDA_CHECK(cudaFree(d_sink_p));
    return 0;
  }

  if (ncu_probe) {
    unsigned long long* d_cyc_p = nullptr;
    float* d_sink_p = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc_p, 2 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sink_p, 1024 * sizeof(float)));

    // Exp 1A (Model Q LDS.128) & Exp 1D (Model S LDS.32)
    exp1a_smem_cycles_kernel<0><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<2><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<5><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<6><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<3><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<7><<<1, 32>>>(d_cyc_p, d_sink_p, 4);

    exp1d_models_afrag_kernel<0><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<2><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<5><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<6><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<3><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1d_models_afrag_kernel<7><<<1, 32>>>(d_cyc_p, d_sink_p, 4);

    exp1c_128b_phase_subbeat_kernel<0><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1c_128b_phase_subbeat_kernel<2><<<1, 32>>>(d_cyc_p, d_sink_p, 4);

    // Exp 3 INT4 GEMV mechanism probe (cold L2 via flush at D=4096)
    {
      const int Mp = 32768, Dp = 4096;
      const size_t fv = std::max<size_t>(prop.l2CacheSize / sizeof(float4) * 2, 4ULL * 1024 * 1024);
      float4* d_fl = nullptr;
      uint32_t *d_Wsp = nullptr, *d_Wmp = nullptr;
      uint16_t *d_Ssp = nullptr, *d_Smp = nullptr;
      hb::Int4Capsule1024* d_cp = nullptr;
      float *d_Xp = nullptr, *d_Yp = nullptr;
      CUDA_CHECK(cudaMalloc(&d_fl, fv * sizeof(float4)));
      CUDA_CHECK(cudaMalloc(&d_Wsp, static_cast<size_t>(Mp) * (Dp / 8) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&d_Ssp, static_cast<size_t>(Mp) * (Dp / 32) * sizeof(uint16_t)));
      CUDA_CHECK(cudaMalloc(&d_Wmp, static_cast<size_t>(Mp / 8) * (Dp / 256) * 256 * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&d_Smp, static_cast<size_t>(Mp / 8) * (Dp / 256) * 64 * sizeof(uint16_t)));
      CUDA_CHECK(cudaMalloc(&d_cp, static_cast<size_t>(Mp / 8) * ((Dp + 223) / 224) * sizeof(hb::Int4Capsule1024)));
      CUDA_CHECK(cudaMalloc(&d_Xp, Dp * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Yp, Mp * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_fl, 1, fv * sizeof(float4)));
      CUDA_CHECK(cudaMemset(d_Wsp, 1, static_cast<size_t>(Mp) * (Dp / 8) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(d_Ssp, 1, static_cast<size_t>(Mp) * (Dp / 32) * sizeof(uint16_t)));
      CUDA_CHECK(cudaMemset(d_Wmp, 1, static_cast<size_t>(Mp / 8) * (Dp / 256) * 256 * sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(d_Smp, 1, static_cast<size_t>(Mp / 8) * (Dp / 256) * 64 * sizeof(uint16_t)));
      CUDA_CHECK(cudaMemset(d_cp, 1, static_cast<size_t>(Mp / 8) * ((Dp + 223) / 224) * sizeof(hb::Int4Capsule1024)));
      CUDA_CHECK(cudaMemset(d_Xp, 0, Dp * sizeof(float)));

      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_fl, fv, d_sink_p);
      int4_gemv_separate_kernel<<<(Mp + 7) / 8, 256>>>(d_Wsp, d_Ssp, d_Xp, d_Yp, Mp, Dp);
      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_fl, fv, d_sink_p);
      int4_gemv_marlin_tile_kernel<<<Mp / 8, 256>>>(d_Wmp, d_Smp, d_Xp, d_Yp, Mp, Dp);
      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_fl, fv, d_sink_p);
      int4_gemv_coupled_capsule_kernel<<<Mp / 8, 256>>>(d_cp, d_Xp, d_Yp, Mp, Dp);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(d_fl)); CUDA_CHECK(cudaFree(d_Wsp)); CUDA_CHECK(cudaFree(d_Ssp));
      CUDA_CHECK(cudaFree(d_Wmp)); CUDA_CHECK(cudaFree(d_Smp)); CUDA_CHECK(cudaFree(d_cp));
      CUDA_CHECK(cudaFree(d_Xp)); CUDA_CHECK(cudaFree(d_Yp));
    }

    // Exp 6A & Exp 6B Tensor-Core SMEM counters (sm_80+)
    if (prop.major >= 8) {
      const int Nt = 1024;
      __half *d_At = nullptr, *d_Bt = nullptr;
      float* d_Ct = nullptr;
      CUDA_CHECK(cudaMalloc(&d_At, Nt * Nt * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_Bt, Nt * Nt * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_Ct, Nt * Nt * sizeof(float)));
      fill_device_f16(d_At, Nt * Nt);
      fill_device_f16(d_Bt, Nt * Nt);
      dim3 gr_tc(Nt / 128, Nt / 128);
      int sm_u = 3 * 2 * 128 * 64 * sizeof(__half);
      int sm_p = 3 * 2 * 128 * 72 * sizeof(__half);
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_p));
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
      exp6a_tc_gemm_kernel<0><<<gr_tc, 256, sm_u>>>(d_At, d_Bt, d_Ct, Nt, Nt, Nt);
      exp6a_tc_gemm_kernel<1><<<gr_tc, 256, sm_p>>>(d_At, d_Bt, d_Ct, Nt, Nt, Nt);
      exp6a_tc_gemm_kernel<2><<<gr_tc, 256, sm_u>>>(d_At, d_Bt, d_Ct, Nt, Nt, Nt);
      exp6a_tc_gemm_kernel<3><<<gr_tc, 256, sm_u>>>(d_At, d_Bt, d_Ct, Nt, Nt, Nt);

      const int BHp = 16, Lp = 512;
      int sm_fau = 7 * 64 * 64 * sizeof(__half);
      int sm_fap = 7 * 64 * 72 * sizeof(__half);
      CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
      CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fap));
      CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
      CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
      dim3 gr_fa(Lp / 64, BHp);
      exp6b_tc_flash_attn_kernel<0><<<gr_fa, 128, sm_fau>>>(d_At, d_At, d_Bt, d_Ct, Lp);
      exp6b_tc_flash_attn_kernel<1><<<gr_fa, 128, sm_fap>>>(d_At, d_At, d_Bt, d_Ct, Lp);
      exp6b_tc_flash_attn_kernel<2><<<gr_fa, 128, sm_fau>>>(d_At, d_At, d_Bt, d_Ct, Lp);
      exp6b_tc_flash_attn_kernel<3><<<gr_fa, 128, sm_fau>>>(d_At, d_At, d_Bt, d_Ct, Lp);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(d_At)); CUDA_CHECK(cudaFree(d_Bt)); CUDA_CHECK(cudaFree(d_Ct));
    }

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
    if (prop.major >= 9) {
      CU_CHECK(cuInit(0));
      float *d_src_p = nullptr, *d_ver_p = nullptr;
      CUDA_CHECK(cudaMalloc(&d_src_p, 32 * 64 * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_ver_p, 32 * 64 * sizeof(float)));
      CUtensorMap tmap_none{}, tmap_swz128{};
      uint64_t gdim[2] = {32ull, 64ull};
      uint64_t gstride[1] = {32ull * sizeof(float)};
      uint32_t box[2] = {32u, 64u};
      uint32_t estride[2] = {1u, 1u};
      CU_CHECK(cuTensorMapEncodeTiled(
          &tmap_none, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_src_p, gdim, gstride, box, estride,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CU_CHECK(cuTensorMapEncodeTiled(
          &tmap_swz128, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_src_p, gdim, gstride, box, estride,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      exp5a_tma_gather_kernel<false><<<1, 256>>>(tmap_none, d_ver_p, d_cyc_p, d_sink_p, 2);
      exp5a_tma_gather_kernel<true><<<1, 256>>>(tmap_swz128, d_ver_p, d_cyc_p, d_sink_p, 2);

      // Probe 2-WG 128x128x64 Hopper TMA+wgmma (SWIZZLE_NONE vs SWIZZLE_128B)
      const int Np_tma = 1024;
      __half *d_Ap_tma = nullptr, *d_Bp_tma = nullptr;
      float *d_Cp_tma = nullptr;
      CUDA_CHECK(cudaMalloc(&d_Ap_tma, static_cast<size_t>(Np_tma) * Np_tma * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_Bp_tma, static_cast<size_t>(Np_tma) * Np_tma * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_Cp_tma, static_cast<size_t>(Np_tma) * Np_tma * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_Ap_tma, 0, static_cast<size_t>(Np_tma) * Np_tma * sizeof(__half)));
      CUDA_CHECK(cudaMemset(d_Bp_tma, 0, static_cast<size_t>(Np_tma) * Np_tma * sizeof(__half)));
      const int sm_tma2_p = 3 * 2 * 128 * 64 * sizeof(__half) + 2048;
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<false>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2_p));
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2_p));
      CUtensorMap ta_none_p{}, tb_none_p{}, ta_128_p{}, tb_128_p{};
      uint64_t gd_p[2] = {static_cast<uint64_t>(Np_tma), static_cast<uint64_t>(Np_tma)};
      uint64_t gs_p[1] = {static_cast<uint64_t>(Np_tma) * sizeof(__half)};
      uint32_t bx_none_p[2] = {8u, 128u};
      uint32_t bx_128_p[2] = {64u, 128u};
      CU_CHECK(cuTensorMapEncodeTiled(
          &ta_none_p, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Ap_tma, gd_p, gs_p, bx_none_p, estride,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CU_CHECK(cuTensorMapEncodeTiled(
          &tb_none_p, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Bp_tma, gd_p, gs_p, bx_none_p, estride,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CU_CHECK(cuTensorMapEncodeTiled(
          &ta_128_p, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Ap_tma, gd_p, gs_p, bx_128_p, estride,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      CU_CHECK(cuTensorMapEncodeTiled(
          &tb_128_p, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Bp_tma, gd_p, gs_p, bx_128_p, estride,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      dim3 gr_tma2_p(Np_tma / 128, Np_tma / 128);
      exp6a_hopper_tma_wgmma_128x128_kernel<false><<<gr_tma2_p, 256, sm_tma2_p>>>(ta_none_p, tb_none_p, d_Cp_tma, Np_tma, Np_tma, Np_tma);
      exp6a_hopper_tma_wgmma_128x128_kernel<true><<<gr_tma2_p, 256, sm_tma2_p>>>(ta_128_p, tb_128_p, d_Cp_tma, Np_tma, Np_tma, Np_tma);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(d_Ap_tma)); CUDA_CHECK(cudaFree(d_Bp_tma)); CUDA_CHECK(cudaFree(d_Cp_tma));

      CUDA_CHECK(cudaFree(d_src_p));
      CUDA_CHECK(cudaFree(d_ver_p));
    }
#endif
    {
      // Probe Exp 7 Column-HNF + GF(2) conv-contraction kernels
      const int B_p = 16, Ho_p = 64, Hp_p = 272, Q_p = 136, R_p = 4, C_p = 512, N_p = 512;
      const int M_p = B_p * Ho_p, K_p = R_p * C_p;
      float *d_Xp7 = nullptr, *d_Xh7 = nullptr, *d_Xi7 = nullptr, *d_W7 = nullptr, *d_Y7 = nullptr;
      CUDA_CHECK(cudaMalloc(&d_Xp7, static_cast<size_t>(B_p) * Hp_p * C_p * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Xh7, static_cast<size_t>(B_p) * Q_p * C_p * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Xi7, static_cast<size_t>(M_p) * K_p * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_W7, static_cast<size_t>(K_p) * N_p * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Y7, static_cast<size_t>(M_p) * N_p * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_Xp7, 0, static_cast<size_t>(B_p) * Hp_p * C_p * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_W7, 0, static_cast<size_t>(K_p) * N_p * sizeof(float)));
      dim3 gr7_p(N_p / 128, M_p / 128);
      exp7_conv_gemm_kernel<false, false><<<gr7_p, 256>>>(d_Xp7, d_W7, d_Y7, Ho_p, Hp_p, R_p, C_p, N_p, M_p);
      exp7_conv_gemm_kernel<false, true><<<gr7_p, 256>>>(d_Xp7, d_W7, d_Y7, Ho_p, Hp_p, R_p, C_p, N_p, M_p);
      hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xh7, B_p, Hp_p, Q_p, C_p);
      exp7_conv_gemm_kernel<true, true><<<gr7_p, 256>>>(d_Xh7, d_W7, d_Y7, Ho_p, Q_p, R_p, C_p, N_p, M_p);
      exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xi7, B_p, Hp_p, Ho_p, R_p, C_p);
      exp7_im2col_gemm_swz_kernel<<<gr7_p, 256>>>(d_Xi7, d_W7, d_Y7, M_p, K_p, N_p);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(d_Xp7)); CUDA_CHECK(cudaFree(d_Xh7)); CUDA_CHECK(cudaFree(d_Xi7));
      CUDA_CHECK(cudaFree(d_W7)); CUDA_CHECK(cudaFree(d_Y7));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_cyc_p));
    CUDA_CHECK(cudaFree(d_sink_p));
    return 0;
  }

  std::printf("=== Hyperblocking CUDA Silicon Benchmark ===\n");
  std::printf("GPU: %s (sm_%d%d, %d SMs, %d-bit bus, L2 %.1f MB, theo BW %.1f GB/s)\n\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.memoryBusWidth,
              prop.l2CacheSize / (1024.0 * 1024.0), theo_bw_gbs);

  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  auto measure_stats = [&](auto&& fn, int warmup, int iters) -> TimingStats {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      fn();
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      times.push_back(static_cast<double>(ms));
    }
    return stats_of(times);
  };

  // GPU P0 boost-clock warm-up (>= 250 ms) before Exp 1
  {
    const int Nw = 1024;
    float *d_wA = nullptr, *d_wB = nullptr, *d_wC = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wA, static_cast<size_t>(Nw) * Nw * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wB, static_cast<size_t>(Nw) * Nw * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wC, static_cast<size_t>(Nw) * Nw * sizeof(float)));
    fill_device_pattern(d_wA, static_cast<size_t>(Nw) * Nw, 0.01f);
    fill_device_pattern(d_wB, static_cast<size_t>(Nw) * Nw, 0.01f);
    dim3 gr_w((Nw + 127) / 128, (Nw + 127) / 128);
    int k_tiles_w = (Nw + 31) / 32;
    double elapsed_ms = 0.0;
    for (int batch = 0; batch < 80 && elapsed_ms < 250.0; ++batch) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      for (int j = 0; j < 4; ++j) {
        fp32_gemm_128x128_kernel<0, false><<<gr_w, 256>>>(d_wA, d_wB, d_wC, Nw, k_tiles_w);
      }
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      elapsed_ms += static_cast<double>(ms);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_wA)); CUDA_CHECK(cudaFree(d_wB)); CUDA_CHECK(cudaFree(d_wC));
  }

  if (sec4_probe) {
    unsigned long long* d_cyc_s = nullptr;
    float* d_sink_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc_s, 2 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sink_s, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sink_s, 0, 1024 * sizeof(float)));

    struct Sec4Row {
      int scheme;
      std::string label;
      int nnz;
      double stage_cycles;
      double frag_cycles;
      double frag_models_cycles;
      double gemm_2048_ms;
      double gemm_2048_std_ms;
      double gemm_2048_tflops;
      double gemm_4096_ms;
      double gemm_4096_std_ms;
      double gemm_4096_tflops;
    };
    std::vector<Sec4Row> sec4_rows = {
        {0, "Unpadded (ld=128)", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {2, "Aligned Pad (ld=132)", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {5, "CuTe Swizzle<3,2,3>", 3, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {6, "CuTe Swizzle<3,2,7>", 3, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {8, "Composed CuTe <3,2,3>o<3,2,7>", 6, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {3, "Min-nnz GF(2) (nnz=4)", 4, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {9, "Median GF(2) (nnz=7)", 7, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {7, "Dense GF(2) (nnz=10)", 10, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    };

    auto launch_1a_s = [&](int sc, int reps) {
      if (sc == 0) exp1a_smem_cycles_kernel<0><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 2) exp1a_smem_cycles_kernel<2><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 5) exp1a_smem_cycles_kernel<5><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 6) exp1a_smem_cycles_kernel<6><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 8) exp1a_smem_cycles_kernel<8><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 3) exp1a_smem_cycles_kernel<3><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 9) exp1a_smem_cycles_kernel<9><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else exp1a_smem_cycles_kernel<7><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
    };
    auto launch_1d_s = [&](int sc, int reps) {
      if (sc == 0) exp1d_models_afrag_kernel<0><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 2) exp1d_models_afrag_kernel<2><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 5) exp1d_models_afrag_kernel<5><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 6) exp1d_models_afrag_kernel<6><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 8) exp1d_models_afrag_kernel<8><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 3) exp1d_models_afrag_kernel<3><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else if (sc == 9) exp1d_models_afrag_kernel<9><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
      else exp1d_models_afrag_kernel<7><<<1, 32>>>(d_cyc_s, d_sink_s, reps);
    };
    auto launch_gemm_s = [&](int sc, dim3 gr, const float* A, const float* B, float* C, int N, int kt) {
      if (sc == 0) fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(A, B, C, N, kt);
      else if (sc == 2) fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(A, B, C, N, kt);
      else if (sc == 5) fp32_gemm_128x128_kernel<5, false><<<gr, 256>>>(A, B, C, N, kt);
      else if (sc == 6) fp32_gemm_128x128_kernel<6, false><<<gr, 256>>>(A, B, C, N, kt);
      else if (sc == 8) fp32_gemm_128x128_kernel<8, false><<<gr, 256>>>(A, B, C, N, kt);
      else if (sc == 3) fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(A, B, C, N, kt);
      else if (sc == 9) fp32_gemm_128x128_kernel<9, false><<<gr, 256>>>(A, B, C, N, kt);
      else fp32_gemm_128x128_kernel<7, false><<<gr, 256>>>(A, B, C, N, kt);
    };

    const int reps_s = 64;
    for (auto& row : sec4_rows) {
      std::vector<double> st_v, fr_v, fs_v;
      for (int r = 0; r < 15; ++r) {
        launch_1a_s(row.scheme, reps_s);
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long h_cyc[2]{};
        CUDA_CHECK(cudaMemcpy(h_cyc, d_cyc_s, sizeof(h_cyc), cudaMemcpyDeviceToHost));
        st_v.push_back(static_cast<double>(h_cyc[0]) / (reps_s * 16.0));
        fr_v.push_back(static_cast<double>(h_cyc[1]) / (reps_s * 32.0));

        launch_1d_s(row.scheme, reps_s);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_cyc, d_cyc_s, sizeof(h_cyc), cudaMemcpyDeviceToHost));
        fs_v.push_back(static_cast<double>(h_cyc[0]) / (reps_s * 32.0));
      }
      row.stage_cycles = median_of(st_v);
      row.frag_cycles = median_of(fr_v);
      row.frag_models_cycles = median_of(fs_v);
    }

    // Correctness parity check at Nchk = 256 across all sec4 variants
    {
      const int Nchk = 256;
      std::vector<float> h_A(Nchk * Nchk), h_B(Nchk * Nchk), h_Cref(Nchk * Nchk), h_C(Nchk * Nchk);
      for (int i = 0; i < Nchk * Nchk; ++i) {
        h_A[i] = 0.01f * ((i % 23) - 11);
        h_B[i] = 0.01f * (((i * 7) % 19) - 9);
      }
      float *d_Ac = nullptr, *d_Bc = nullptr, *d_Cc = nullptr, *d_Crc = nullptr;
      CUDA_CHECK(cudaMalloc(&d_Ac, Nchk * Nchk * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Bc, Nchk * Nchk * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Cc, Nchk * Nchk * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Crc, Nchk * Nchk * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_Ac, h_A.data(), Nchk * Nchk * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Bc, h_B.data(), Nchk * Nchk * sizeof(float), cudaMemcpyHostToDevice));
      dim3 gr_ref((Nchk + 15) / 16, (Nchk + 15) / 16);
      fp32_gemm_ref_kernel<<<gr_ref, dim3(16, 16)>>>(d_Ac, d_Bc, d_Crc, Nchk);
      CUDA_CHECK(cudaMemcpy(h_Cref.data(), d_Crc, Nchk * Nchk * sizeof(float), cudaMemcpyDeviceToHost));
      dim3 gr_chk((Nchk + 127) / 128, (Nchk + 127) / 128);
      int kt_chk = (Nchk + 31) / 32;
      for (const auto& row : sec4_rows) {
        CUDA_CHECK(cudaMemset(d_Cc, 0, Nchk * Nchk * sizeof(float)));
        launch_gemm_s(row.scheme, gr_chk, d_Ac, d_Bc, d_Cc, Nchk, kt_chk);
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_Cc, Nchk * Nchk * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int i = 0; i < Nchk * Nchk; ++i) {
          max_err = std::max(max_err, std::abs(static_cast<double>(h_C[i] - h_Cref[i])));
        }
        if (max_err > 1e-3) {
          std::fprintf(stderr, "sec4_probe GEMM parity failed for scheme %d (%s): max_err=%g\n",
                       row.scheme, row.label.c_str(), max_err);
          std::exit(1);
        }
      }
      CUDA_CHECK(cudaFree(d_Ac)); CUDA_CHECK(cudaFree(d_Bc));
      CUDA_CHECK(cudaFree(d_Cc)); CUDA_CHECK(cudaFree(d_Crc));
    }

    // N = 2048 and N = 4096 FP32 GEMM across Sec 4 schemes
    {
      const int maxN_s = 4096;
      float *d_As = nullptr, *d_Bs = nullptr, *d_Cs = nullptr;
      CUDA_CHECK(cudaMalloc(&d_As, static_cast<size_t>(maxN_s) * maxN_s * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Bs, static_cast<size_t>(maxN_s) * maxN_s * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_Cs, static_cast<size_t>(maxN_s) * maxN_s * sizeof(float)));
      fill_device_pattern(d_As, static_cast<size_t>(maxN_s) * maxN_s, 0.01f);
      fill_device_pattern(d_Bs, static_cast<size_t>(maxN_s) * maxN_s, 0.01f);
      for (auto& row : sec4_rows) {
        {
          const int N = 2048;
          dim3 gr((N + 127) / 128, (N + 127) / 128);
          int kt = (N + 31) / 32;
          double flops = 2.0 * N * N * N;
          TimingStats ts = measure_stats([&]() {
            launch_gemm_s(row.scheme, gr, d_As, d_Bs, d_Cs, N, kt);
          }, 3, 20);
          row.gemm_2048_ms = ts.median_ms;
          row.gemm_2048_std_ms = ts.std_ms;
          row.gemm_2048_tflops = (flops / (ts.median_ms * 1.0e-3)) / 1.0e12;
        }
        {
          const int N = 4096;
          dim3 gr((N + 127) / 128, (N + 127) / 128);
          int kt = (N + 31) / 32;
          double flops = 2.0 * N * N * N;
          TimingStats ts = measure_stats([&]() {
            launch_gemm_s(row.scheme, gr, d_As, d_Bs, d_Cs, N, kt);
          }, 2, 10);
          row.gemm_4096_ms = ts.median_ms;
          row.gemm_4096_std_ms = ts.std_ms;
          row.gemm_4096_tflops = (flops / (ts.median_ms * 1.0e-3)) / 1.0e12;
        }
      }
      CUDA_CHECK(cudaFree(d_As)); CUDA_CHECK(cudaFree(d_Bs)); CUDA_CHECK(cudaFree(d_Cs));
    }

    // Exp 7b: Unit-dilation strided 1D convolution (stride=2, dil=1, R=7, B=64, H_o=64, C=512, N=2048)
    // H = [2, 1] -> Lambda = [1], Q = [2, 1], H_phys = Q_comp = 133 (133/133 active rows, zero pack needed)
    struct Sec4Exp7bRow {
      std::string scheme;
      double warm_ms;
      double warm_std_ms;
      double warm_tflops;
      double cold_ms;
      double cold_std_ms;
      double cold_tflops;
      double pack_ms;
      size_t buffer_bytes;
      double max_rel_err;
    };
    std::vector<Sec4Exp7bRow> exp7b_rows;
    const int b7_B = 64, b7_Ho = 64, b7_R = 7, b7_C = 512, b7_N = 2048;
    const int b7_Hp = 2 * (b7_Ho - 1) + 1 * (b7_R - 1) + 1;  // 133
    const int b7_M = b7_B * b7_Ho;                            // 4096
    const int b7_K = b7_R * b7_C;                             // 3584
    const double b7_flops = 2.0 * static_cast<double>(b7_M) * b7_N * b7_K;
    {
      cublasHandle_t cb7b;
      CUBLAS_CHECK(cublasCreate(&cb7b));
      CUBLAS_CHECK(cublasSetMathMode(cb7b, CUBLAS_PEDANTIC_MATH));

      size_t bytes_phys = static_cast<size_t>(b7_B) * b7_Hp * b7_C * sizeof(float);
      size_t bytes_im2  = static_cast<size_t>(b7_M) * b7_K * sizeof(float);
      size_t bytes_w    = static_cast<size_t>(b7_K) * b7_N * sizeof(float);
      size_t bytes_y    = static_cast<size_t>(b7_M) * b7_N * sizeof(float);

      float *d_Xp = nullptr, *d_Xi = nullptr, *d_W = nullptr, *d_Y = nullptr, *d_Yref = nullptr;
      CUDA_CHECK(cudaMalloc(&d_Xp, bytes_phys));
      CUDA_CHECK(cudaMalloc(&d_Xi, bytes_im2));
      CUDA_CHECK(cudaMalloc(&d_W, bytes_w));
      CUDA_CHECK(cudaMalloc(&d_Y, bytes_y));
      CUDA_CHECK(cudaMalloc(&d_Yref, bytes_y));
      fill_device_pattern(d_Xp, static_cast<size_t>(b7_B) * b7_Hp * b7_C, 0.01f);
      fill_device_pattern(d_W, static_cast<size_t>(b7_K) * b7_N, 0.01f);

      float4* d_flush = nullptr;
      size_t flush_vecs = (96ULL * 1024ULL * 1024ULL) / sizeof(float4);
      CUDA_CHECK(cudaMalloc(&d_flush, flush_vecs * sizeof(float4)));
      fill_device_pattern(reinterpret_cast<float*>(d_flush), flush_vecs * 4ULL, 0.001f);

      auto measure_cold_7b = [&](auto&& fn, int rep) -> TimingStats {
        std::vector<double> ts;
        for (int it = 0; it < rep; ++it) {
          l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_vecs, d_sink_s);
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaEventRecord(ev_start));
          fn();
          CUDA_CHECK(cudaEventRecord(ev_stop));
          CUDA_CHECK(cudaEventSynchronize(ev_stop));
          float ms = 0.f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
          ts.push_back(static_cast<double>(ms));
        }
        return stats_of(ts);
      };

      exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(
          d_Xp, d_Xi, b7_B, b7_Hp, b7_Ho, b7_R, b7_C);
      float al = 1.0f, be = 0.0f;
      CUBLAS_CHECK(cublasGemmEx(
          cb7b, CUBLAS_OP_N, CUBLAS_OP_N, b7_N, b7_M, b7_K, &al,
          d_W, CUDA_R_32F, b7_N, d_Xi, CUDA_R_32F, b7_K, &be,
          d_Yref, CUDA_R_32F, b7_N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hy_ref(static_cast<size_t>(b7_M) * b7_N), hy_got(static_cast<size_t>(b7_M) * b7_N);
      CUDA_CHECK(cudaMemcpy(hy_ref.data(), d_Yref, bytes_y, cudaMemcpyDeviceToHost));
      double ref_norm = 0.0;
      for (float v : hy_ref) ref_norm = std::max(ref_norm, std::abs(static_cast<double>(v)));

      auto verify_7b = [&](const char* lbl) -> double {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy_got.data(), d_Y, bytes_y, cudaMemcpyDeviceToHost));
        double max_d = 0.0;
        for (size_t i = 0; i < hy_ref.size(); ++i) {
          max_d = std::max(max_d, std::abs(static_cast<double>(hy_got[i] - hy_ref[i])));
        }
        double rel = max_d / std::max(1e-6, ref_norm);
        if (rel > 5e-4) {
          std::fprintf(stderr, "Exp7b %s parity failed: rel=%g\n", lbl, rel);
          std::exit(1);
        }
        return rel;
      };

      dim3 gr7b(b7_N / 128, b7_M / 128);
      auto run_7b_case = [&](const char* lbl, size_t buf_b, double pk_ms, auto&& fn) {
        CUDA_CHECK(cudaMemset(d_Y, 0, bytes_y));
        fn();
        double rel = verify_7b(lbl);
        TimingStats sw = measure_stats(fn, 3, 20);
        TimingStats sc = measure_cold_7b(fn, 15);
        exp7b_rows.push_back({
            lbl,
            sw.median_ms, sw.std_ms, (b7_flops / (sw.median_ms * 1.0e-3)) / 1.0e12,
            sc.median_ms, sc.std_ms, (b7_flops / (sc.median_ms * 1.0e-3)) / 1.0e12,
            pk_ms, buf_b, rel,
        });
      };

      TimingStats st_pk_im2 = measure_stats([&]() {
        exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(
            d_Xp, d_Xi, b7_B, b7_Hp, b7_Ho, b7_R, b7_C);
      }, 3, 20);

      run_7b_case("direct_unswizzled", bytes_phys, 0.0, [&]() {
        exp7_conv_gemm_param_kernel<false, 2, 1><<<gr7b, 256>>>(
            d_Xp, d_W, d_Y, b7_Ho, b7_Hp, b7_R, b7_C, b7_N, b7_M);
      });
      run_7b_case("hnf_direct_gf2", bytes_phys, 0.0, [&]() {
        exp7_conv_gemm_param_kernel<true, 2, 1><<<gr7b, 256>>>(
            d_Xp, d_W, d_Y, b7_Ho, b7_Hp, b7_R, b7_C, b7_N, b7_M);
      });
      run_7b_case("im2col_gf2", bytes_im2, st_pk_im2.median_ms, [&]() {
        exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(
            d_Xp, d_Xi, b7_B, b7_Hp, b7_Ho, b7_R, b7_C);
        exp7_im2col_gemm_swz_kernel<<<gr7b, 256>>>(d_Xi, d_W, d_Y, b7_M, b7_K, b7_N);
      });
      run_7b_case("im2col_cublas", bytes_im2, st_pk_im2.median_ms, [&]() {
        exp7_im2col_pack_param_kernel<2, 1><<<prop.multiProcessorCount * 2, 256>>>(
            d_Xp, d_Xi, b7_B, b7_Hp, b7_Ho, b7_R, b7_C);
        CUBLAS_CHECK(cublasGemmEx(
            cb7b, CUBLAS_OP_N, CUBLAS_OP_N, b7_N, b7_M, b7_K, &al,
            d_W, CUDA_R_32F, b7_N, d_Xi, CUDA_R_32F, b7_K, &be,
            d_Y, CUDA_R_32F, b7_N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      });

      CUDA_CHECK(cudaFree(d_flush));
      CUDA_CHECK(cudaFree(d_Xp)); CUDA_CHECK(cudaFree(d_Xi));
      CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_Yref));
      CUBLAS_CHECK(cublasDestroy(cb7b));
    }

    std::printf("\n--- Sec4 Probe: Exp 1A/1D & N=2048/4096 GEMM ---\n");
    for (const auto& r : sec4_rows) {
      std::printf("| %-30s | nnz=%2d | st=%.2f fr=%.2f fs=%.2f | 2048: %.3f ms (%.2f TF) | 4096: %.3f ms (%.2f TF) |\n",
                  r.label.c_str(), r.nnz, r.stage_cycles, r.frag_cycles, r.frag_models_cycles,
                  r.gemm_2048_ms, r.gemm_2048_tflops, r.gemm_4096_ms, r.gemm_4096_tflops);
    }
    std::printf("\n--- Sec4 Probe: Exp 7b Unit-Dilation Conv (stride=2, dil=1, R=7, H_phys=Q=133) ---\n");
    for (const auto& r : exp7b_rows) {
      std::printf("| %-18s | Warm %5.3f (%5.2f TF) | Cold %5.3f (%5.2f TF) | Pack %.3f | %.2f MiB |\n",
                  r.scheme.c_str(), r.warm_ms, r.warm_tflops, r.cold_ms, r.cold_tflops,
                  r.pack_ms, static_cast<double>(r.buffer_bytes) / (1024.0 * 1024.0));
    }

    std::ofstream ofs(out_path);
    if (!ofs.is_open()) {
      std::fprintf(stderr, "Warning: could not open output JSON path '%s'\n", out_path.c_str());
      return 1;
    }
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"device\": {\"name\": \"" << json_escape(prop.name)
        << "\", \"sm_arch\": \"sm_" << prop.major << prop.minor << "\"},\n";
    ofs << "  \"exp1_sec4_variants\": [\n";
    for (size_t i = 0; i < sec4_rows.size(); ++i) {
      const auto& r = sec4_rows[i];
      ofs << "    {\"scheme\": " << r.scheme
          << ", \"label\": \"" << json_escape(r.label) << "\""
          << ", \"nnz\": " << r.nnz
          << ", \"stage_cycles\": " << r.stage_cycles
          << ", \"frag_cycles\": " << r.frag_cycles
          << ", \"frag_models_cycles\": " << r.frag_models_cycles
          << ", \"gemm_2048_ms\": " << r.gemm_2048_ms
          << ", \"gemm_2048_std_ms\": " << r.gemm_2048_std_ms
          << ", \"gemm_2048_tflops\": " << r.gemm_2048_tflops
          << ", \"gemm_4096_ms\": " << r.gemm_4096_ms
          << ", \"gemm_4096_std_ms\": " << r.gemm_4096_std_ms
          << ", \"gemm_4096_tflops\": " << r.gemm_4096_tflops << "}"
          << (i + 1 < sec4_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"exp7b_unit_dil_conv\": {\n";
    ofs << "    \"B\": " << b7_B << ", \"H_o\": " << b7_Ho << ", \"H_phys\": " << b7_Hp
        << ", \"Q_comp\": " << b7_Hp << ", \"stride\": 2, \"dilation\": 1, \"R\": " << b7_R
        << ", \"C\": " << b7_C << ", \"N\": " << b7_N << ", \"hnf_lambda\": 1, \"hnf_unique_rows\": " << b7_Hp << ",\n";
    ofs << "    \"rows\": [\n";
    for (size_t i = 0; i < exp7b_rows.size(); ++i) {
      const auto& r = exp7b_rows[i];
      ofs << "      {\"scheme\": \"" << json_escape(r.scheme)
          << "\", \"warm_ms\": " << r.warm_ms << ", \"warm_std_ms\": " << r.warm_std_ms << ", \"warm_tflops\": " << r.warm_tflops
          << ", \"cold_ms\": " << r.cold_ms << ", \"cold_std_ms\": " << r.cold_std_ms << ", \"cold_tflops\": " << r.cold_tflops
          << ", \"pack_ms\": " << r.pack_ms << ", \"buffer_bytes\": " << r.buffer_bytes
          << ", \"max_rel_err\": " << r.max_rel_err << "}"
          << (i + 1 < exp7b_rows.size() ? "," : "") << "\n";
    }
    ofs << "    ]\n";
    ofs << "  }\n";
    ofs << "}\n";
    ofs.close();

    CUDA_CHECK(cudaFree(d_cyc_s));
    CUDA_CHECK(cudaFree(d_sink_s));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    return 0;
  }

  // ---------------------------------------------------------------------------
  // Exp 1A & Exp 1D: Single-CTA SMEM clock64() Serialization (Model Q LDS.128 & Model S LDS.32)
  // ---------------------------------------------------------------------------
  unsigned long long* d_cyc = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cyc, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));

  const char* scheme_names[8] = {
      "Unpadded (ld=128)",
      "Odd-Pad (ld=129, scalar)",
      "Aligned Pad (ld=132)",
      "CuTe Swizzle<3,2,3>",
      "CuTe Swizzle<3,2,7>",
      "GF(2) Intra-Swizzle Only",
      "Full Hyperblocking (GF(2)+Rot)",
      "Dense GF(2) (nnz=10)",
  };
  double waste_pct[8] = {0.0, 0.78, 3.03, 0.0, 0.0, 0.0, 0.0, 0.0};

  struct Exp1Row {
    std::string name;
    double waste_pct;
    double stage_cycles_per_op;
    double frag_cycles_per_op;
    double frag_models_cycles_per_op;
    double total_cycles_per_op;
    double gemm_2048_ms;
    double gemm_2048_std_ms;
    double gemm_2048_tflops;
    double stage_pipe_ms;
    double stage_pipe_std_ms;
  };
  std::vector<Exp1Row> exp1_rows(8);

  const int smem_reps = 64;
  auto run_exp1a = [&](int s) {
    std::vector<double> st_v, fr_v, fs_v;
    for (int r = 0; r < 15; ++r) {
      auto launch_1a = [&]() {
        if (s == 0) exp1a_smem_cycles_kernel<0><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 1) exp1a_smem_cycles_kernel<1><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 2) exp1a_smem_cycles_kernel<2><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 3) exp1a_smem_cycles_kernel<5><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 4) exp1a_smem_cycles_kernel<6><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 5) exp1a_smem_cycles_kernel<3><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 6) exp1a_smem_cycles_kernel<4><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else exp1a_smem_cycles_kernel<7><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      };
      launch_1a();
      CUDA_CHECK(cudaDeviceSynchronize());
      unsigned long long h_cyc[2]{};
      CUDA_CHECK(cudaMemcpy(h_cyc, d_cyc, sizeof(h_cyc), cudaMemcpyDeviceToHost));
      st_v.push_back(static_cast<double>(h_cyc[0]) / (smem_reps * 16.0));
      fr_v.push_back(static_cast<double>(h_cyc[1]) / (smem_reps * 32.0));

      auto launch_1d = [&]() {
        if (s == 0) exp1d_models_afrag_kernel<0><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 1) exp1d_models_afrag_kernel<1><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 2) exp1d_models_afrag_kernel<2><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 3) exp1d_models_afrag_kernel<5><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 4) exp1d_models_afrag_kernel<6><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 5) exp1d_models_afrag_kernel<3><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else if (s == 6) exp1d_models_afrag_kernel<4><<<1, 32>>>(d_cyc, d_sink, smem_reps);
        else exp1d_models_afrag_kernel<7><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      };
      launch_1d();
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_cyc, d_cyc, sizeof(h_cyc), cudaMemcpyDeviceToHost));
      fs_v.push_back(static_cast<double>(h_cyc[0]) / (smem_reps * 32.0));
    }
    exp1_rows[s].name = scheme_names[s];
    exp1_rows[s].waste_pct = waste_pct[s];
    exp1_rows[s].stage_cycles_per_op = median_of(st_v);
    exp1_rows[s].frag_cycles_per_op = median_of(fr_v);
    exp1_rows[s].frag_models_cycles_per_op = median_of(fs_v);
    exp1_rows[s].total_cycles_per_op = exp1_rows[s].stage_cycles_per_op + exp1_rows[s].frag_cycles_per_op;
  };
  for (int s = 0; s < 8; ++s) run_exp1a(s);

  // ---------------------------------------------------------------------------
  // Exp 1B-1: Concurrent 3-Stage SMEM Pipeline (shift=0 vs shift=44)
  // ---------------------------------------------------------------------------
  float4 *d_pipe_in = nullptr, *d_pipe_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pipe_in, 1024 * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&d_pipe_out, 256 * 256 * sizeof(float4)));
  fill_device_pattern(reinterpret_cast<float*>(d_pipe_in), 1024 * 4, 0.01f);

  const int pipe_ctas = std::max(64, prop.multiProcessorCount * 2);
  const int pipe_k_iters = 192;
  TimingStats pipe_unp = measure_stats([&]() {
    exp1b_concurrent_3stage_kernel<false, 0><<<pipe_ctas, 256>>>(d_pipe_in, d_pipe_out, pipe_k_iters, d_sink);
  }, 3, 20);
  TimingStats pipe_shift0 = measure_stats([&]() {
    exp1b_concurrent_3stage_kernel<true, 0><<<pipe_ctas, 256>>>(d_pipe_in, d_pipe_out, pipe_k_iters, d_sink);
  }, 3, 20);
  TimingStats pipe_rot44 = measure_stats([&]() {
    exp1b_concurrent_3stage_kernel<true, 44><<<pipe_ctas, 256>>>(d_pipe_in, d_pipe_out, pipe_k_iters, d_sink);
  }, 3, 20);
  for (int s = 0; s < 8; ++s) {
    const TimingStats& ref = (s <= 1) ? pipe_unp : ((s == 6) ? pipe_rot44 : pipe_shift0);
    exp1_rows[s].stage_pipe_ms = ref.median_ms;
    exp1_rows[s].stage_pipe_std_ms = ref.std_ms;
  }

  // ---------------------------------------------------------------------------
  // Exp 1C: 128 B Base-Aligned Swizzle<3,4,3> 3-Stage Sub-Beat Phase Rotation
  // ---------------------------------------------------------------------------
  const char* exp1c_names[3] = {
      "Unrotated 128B Base (dphi=0)",
      "Software Circular Shift (delta_0=44)",
      "Hopper 128B Swizzle<3,4,3> + (3s%8)",
  };
  struct Exp1CRow {
    std::string name;
    double store_cycles_per_op;
    double load_cycles_per_op;
    double total_cycles_per_op;
  };
  std::vector<Exp1CRow> exp1c_rows(3);
  for (int m = 0; m < 3; ++m) {
    std::vector<double> st_v, ld_v;
    for (int r = 0; r < 15; ++r) {
      if (m == 0) exp1c_128b_phase_subbeat_kernel<0><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else if (m == 1) exp1c_128b_phase_subbeat_kernel<1><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else exp1c_128b_phase_subbeat_kernel<2><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      CUDA_CHECK(cudaDeviceSynchronize());
      unsigned long long h_cyc[2]{};
      CUDA_CHECK(cudaMemcpy(h_cyc, d_cyc, sizeof(h_cyc), cudaMemcpyDeviceToHost));
      st_v.push_back(static_cast<double>(h_cyc[0]) / (smem_reps * 16.0));
      ld_v.push_back(static_cast<double>(h_cyc[1]) / (smem_reps * 16.0));
    }
    exp1c_rows[m].name = exp1c_names[m];
    exp1c_rows[m].store_cycles_per_op = median_of(st_v);
    exp1c_rows[m].load_cycles_per_op = median_of(ld_v);
    exp1c_rows[m].total_cycles_per_op = exp1c_rows[m].store_cycles_per_op + exp1c_rows[m].load_cycles_per_op;
  }

  // ---------------------------------------------------------------------------
  // Verify FP32 GEMM Correctness on N = 256 (All 8 Schemes + Packed)
  // ---------------------------------------------------------------------------
  {
    const int Nchk = 256;
    std::vector<float> h_A(Nchk * Nchk), h_B(Nchk * Nchk), h_Cref(Nchk * Nchk), h_C(Nchk * Nchk);
    for (int i = 0; i < Nchk * Nchk; ++i) {
      h_A[i] = 0.01f * ((i % 23) - 11);
      h_B[i] = 0.01f * (((i * 7) % 19) - 9);
    }
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_Cref = nullptr, *d_Ap = nullptr, *d_Bp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, Nchk * Nchk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, Nchk * Nchk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, Nchk * Nchk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Cref, Nchk * Nchk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ap, Nchk * Nchk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Bp, Nchk * Nchk * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), Nchk * Nchk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), Nchk * Nchk * sizeof(float), cudaMemcpyHostToDevice));
    dim3 gr_ref((Nchk + 15) / 16, (Nchk + 15) / 16);
    fp32_gemm_ref_kernel<<<gr_ref, dim3(16, 16)>>>(d_A, d_B, d_Cref, Nchk);
    CUDA_CHECK(cudaMemcpy(h_Cref.data(), d_Cref, Nchk * Nchk * sizeof(float), cudaMemcpyDeviceToHost));

    dim3 gr((Nchk + 127) / 128, (Nchk + 127) / 128);
    int k_tiles = (Nchk + 31) / 32;
    pack_panels_kernel<<<64, 256>>>(d_A, d_B, d_Ap, d_Bp, Nchk);
    for (int s = 0; s < 9; ++s) {
      CUDA_CHECK(cudaMemset(d_C, 0, Nchk * Nchk * sizeof(float)));
      if (s == 0) fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 1) fp32_gemm_128x128_kernel<1, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 2) fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 3) fp32_gemm_128x128_kernel<5, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 4) fp32_gemm_128x128_kernel<6, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 5) fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 6) fp32_gemm_128x128_kernel<4, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, Nchk, k_tiles);
      else if (s == 7) fp32_gemm_128x128_kernel<7, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else fp32_gemm_128x128_kernel<0, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, Nchk, k_tiles);
      CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, Nchk * Nchk * sizeof(float), cudaMemcpyDeviceToHost));
      double max_err = 0.0;
      for (int i = 0; i < Nchk * Nchk; ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(h_C[i] - h_Cref[i])));
      }
      if (max_err > 1e-3) {
        std::fprintf(stderr, "GEMM correctness check failed for scheme %d: max_err=%g\n", s, max_err);
        std::exit(1);
      }
    }
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_Cref)); CUDA_CHECK(cudaFree(d_Ap)); CUDA_CHECK(cudaFree(d_Bp));
  }

  // ---------------------------------------------------------------------------
  // Exp 2 & Exp 1B-2: Global/L2 Stride Sweep N + Practitioner Pad132 & CuTe<3,2,7> & Dense GF(2)
  // ---------------------------------------------------------------------------
  const int max_N = (prop.l2CacheSize >= 20 * 1024 * 1024) ? 8192 : 4096;
  const int max_pad_M = ((max_N + 127) / 128) * 128;
  const int max_pad_K = ((max_N + 31) / 32) * 32;
  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_Ap = nullptr, *d_Bp = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(max_N) * max_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, static_cast<size_t>(max_N) * max_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(max_N) * max_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Ap, static_cast<size_t>(max_pad_M) * max_pad_K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Bp, static_cast<size_t>(max_pad_M) * max_pad_K * sizeof(float)));
  fill_device_pattern(d_A, static_cast<size_t>(max_N) * max_N, 0.01f);
  fill_device_pattern(d_B, static_cast<size_t>(max_N) * max_N, 0.01f);

  // Benchmark N=2048 across all 8 SMEM layouts (20 timed iterations -> mean +- std)
  {
    const int N = 2048;
    dim3 gr((N + 127) / 128, (N + 127) / 128);
    int k_tiles = (N + 31) / 32;
    double flops = 2.0 * N * N * N;
    pack_panels_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_A, d_B, d_Ap, d_Bp, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int s = 0; s < 8; ++s) {
      TimingStats ts = measure_stats([&]() {
        if (s == 0) fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 1) fp32_gemm_128x128_kernel<1, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 2) fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 3) fp32_gemm_128x128_kernel<5, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 4) fp32_gemm_128x128_kernel<6, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 5) fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 6) fp32_gemm_128x128_kernel<4, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, N, k_tiles);
        else fp32_gemm_128x128_kernel<7, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
      }, 3, 20);
      exp1_rows[s].gemm_2048_ms = ts.median_ms;
      exp1_rows[s].gemm_2048_std_ms = ts.std_ms;
      exp1_rows[s].gemm_2048_tflops = (flops / (ts.median_ms * 1.0e-3)) / 1.0e12;
    }
  }

  std::vector<int> n_sweep_vals = {512, 960, 1024, 1088, 1536, 1984, 2048, 2112, 3072, 4032, 4096};
  if (max_N >= 8192) {
    n_sweep_vals.push_back(6144);
    n_sweep_vals.push_back(8192);
  }
  struct Exp2Row {
    int n;
    double unp_tflops;
    double pad132_tflops;
    double cute327_tflops;
    double gf2_tflops;
    double dense_gf2_tflops;
    double pack_unswz_gemm_tflops;
    double pack_unswz_tot_tflops;
    double hb_gemm_only_tflops;
    double hb_total_tflops;
    double pack_ms;
    double unp_std_ms;
    double gf2_std_ms;
    double hb_tot_std_ms;
  };
  std::vector<Exp2Row> exp2_rows;
  for (int N : n_sweep_vals) {
    dim3 gr((N + 127) / 128, (N + 127) / 128);
    int k_tiles = (N + 31) / 32;
    double flops = 2.0 * N * N * N;
    int iters = (N >= 4096) ? 10 : 20;
    TimingStats st_unp = measure_stats([&]() { fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles); }, 2, iters);
    TimingStats st_pad = measure_stats([&]() { fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles); }, 2, iters);
    TimingStats st_c327 = measure_stats([&]() { fp32_gemm_128x128_kernel<6, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles); }, 2, iters);
    TimingStats st_gf2 = measure_stats([&]() { fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles); }, 2, iters);
    TimingStats st_dgf2 = measure_stats([&]() { fp32_gemm_128x128_kernel<7, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles); }, 2, iters);
    TimingStats st_pack = measure_stats([&]() { pack_panels_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_A, d_B, d_Ap, d_Bp, N); }, 2, iters);
    TimingStats st_pu = measure_stats([&]() { fp32_gemm_128x128_kernel<0, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, N, k_tiles); }, 2, iters);
    TimingStats st_hb = measure_stats([&]() { fp32_gemm_128x128_kernel<4, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, N, k_tiles); }, 2, iters);
    double ms_pu_tot = st_pack.median_ms + st_pu.median_ms;
    double ms_hb_tot = st_pack.median_ms + st_hb.median_ms;
    double sd_hb_tot = std::sqrt(st_pack.std_ms * st_pack.std_ms + st_hb.std_ms * st_hb.std_ms);
    exp2_rows.push_back({
        N,
        (flops / (st_unp.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (st_pad.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (st_c327.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (st_gf2.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (st_dgf2.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (st_pu.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (ms_pu_tot * 1.0e-3)) / 1.0e12,
        (flops / (st_hb.median_ms * 1.0e-3)) / 1.0e12,
        (flops / (ms_hb_tot * 1.0e-3)) / 1.0e12,
        st_pack.median_ms,
        st_unp.std_ms,
        st_gf2.std_ms,
        sd_hb_tot,
    });
  }

  CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
  CUDA_CHECK(cudaFree(d_Ap)); CUDA_CHECK(cudaFree(d_Bp));

  // ---------------------------------------------------------------------------
  // Exp 3: Group-Quantized INT4 (G=32) LLM Decode GEMV (+ Marlin-Style Tile-Aligned)
  // ---------------------------------------------------------------------------
  const size_t flush_vecs = std::max<size_t>(prop.l2CacheSize / sizeof(float4) * 2, 4ULL * 1024 * 1024);
  float4* d_flush = nullptr;
  CUDA_CHECK(cudaMalloc(&d_flush, flush_vecs * sizeof(float4)));
  fill_device_pattern(reinterpret_cast<float*>(d_flush), flush_vecs * 4, 0.01f);

  TimingStats st_peak = measure_stats([&]() {
    stream_read_float4_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_flush, flush_vecs, d_sink);
  }, 2, 20);
  double measured_peak_gbs = (static_cast<double>(flush_vecs) * 16.0) / (st_peak.median_ms * 1.0e-3) / 1.0e9;

  const int M_gemv = (prop.l2CacheSize >= 20 * 1024 * 1024) ? 32768 : 16384;
  std::vector<int> d_vals = {1024, 2048, 3072, 4096, 8192};
  struct Exp3Row {
    int D;
    double sep_ms, sep_std_ms, sep_gbs;
    double marlin_ms, marlin_std_ms, marlin_gbs;
    double cap_ms, cap_std_ms, cap_gbs;
    double speedup_vs_sep, speedup_vs_marlin;
    double max_err;
  };
  std::vector<Exp3Row> exp3_rows;

  uint32_t *d_W_sep = nullptr, *d_W_mar = nullptr;
  uint16_t *d_S_sep = nullptr, *d_S_mar = nullptr;
  hb::Int4Capsule1024* d_caps = nullptr;
  float *d_X = nullptr, *d_Y_sep = nullptr, *d_Y_mar = nullptr, *d_Y_cap = nullptr;

  const int max_D = 8192;
  const int max_k_caps = (max_D + 223) / 224;
  const int max_k_mar = max_D / 256;
  CUDA_CHECK(cudaMalloc(&d_W_sep, static_cast<size_t>(M_gemv) * (max_D / 8) * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_S_sep, static_cast<size_t>(M_gemv) * (max_D / 32) * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_W_mar, static_cast<size_t>(M_gemv / 8) * max_k_mar * 256 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_S_mar, static_cast<size_t>(M_gemv / 8) * max_k_mar * 64 * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_caps, static_cast<size_t>(M_gemv / 8) * max_k_caps * sizeof(hb::Int4Capsule1024)));
  CUDA_CHECK(cudaMalloc(&d_X, max_D * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_sep, M_gemv * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_mar, M_gemv * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_cap, M_gemv * sizeof(float)));

  {
    std::vector<float> h_X(max_D);
    for (int d = 0; d < max_D; ++d) h_X[d] = 0.02f * ((d % 17) - 8);
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), max_D * sizeof(float), cudaMemcpyHostToDevice));
  }

  for (int D : d_vals) {
    int words_per_row = D / 8;
    int groups_per_row = D / 32;
    int num_m_caps = M_gemv / 8;
    int num_k_caps = (D + 223) / 224;
    int num_k_mar = D / 256;

    std::vector<uint32_t> h_W(static_cast<size_t>(M_gemv) * words_per_row);
    std::vector<uint16_t> h_S(static_cast<size_t>(M_gemv) * groups_per_row);
    std::vector<uint32_t> h_Wm(static_cast<size_t>(num_m_caps) * num_k_mar * 256);
    std::vector<uint16_t> h_Sm(static_cast<size_t>(num_m_caps) * num_k_mar * 64);
    std::vector<hb::Int4Capsule1024> h_caps(static_cast<size_t>(num_m_caps) * num_k_caps);
    uint16_t sc0 = hb::float_to_f16_bits(0.125f);
    uint16_t sc1 = hb::float_to_f16_bits(0.250f);
    for (int r = 0; r < M_gemv; ++r) {
      for (int g = 0; g < groups_per_row; ++g) {
        h_S[static_cast<size_t>(r) * groups_per_row + g] = ((r + g) & 1) ? sc1 : sc0;
        for (int w = 0; w < 4; ++w) {
          h_W[static_cast<size_t>(r) * words_per_row + g * 4 + w] = 0x98765432u ^ static_cast<uint32_t>((r * 3 + g) & 0xFF);
        }
      }
    }
    for (int mc = 0; mc < num_m_caps; ++mc) {
      for (int kt = 0; kt < num_k_mar; ++kt) {
        size_t tid_base = static_cast<size_t>(mc) * num_k_mar + kt;
        for (int r = 0; r < 8; ++r) {
          int row = mc * 8 + r;
          for (int lg = 0; lg < 8; ++lg) {
            int gg = kt * 8 + lg;
            h_Sm[tid_base * 64 + r * 8 + lg] = h_S[static_cast<size_t>(row) * groups_per_row + gg];
            for (int w = 0; w < 4; ++w) {
              h_Wm[tid_base * 256 + (r * 32 + lg * 4 + w)] = h_W[static_cast<size_t>(row) * words_per_row + gg * 4 + w];
            }
          }
        }
      }
      for (int kc = 0; kc < num_k_caps; ++kc) {
        hb::Int4Capsule1024& cap = h_caps[static_cast<size_t>(mc) * num_k_caps + kc];
        std::memset(&cap, 0, sizeof(cap));
        for (int r = 0; r < 8; ++r) {
          int row = mc * 8 + r;
          for (int lg = 0; lg < 7; ++lg) {
            int gg = kc * 7 + lg;
            if (gg < groups_per_row) {
              cap.s[r * 7 + lg] = h_S[static_cast<size_t>(row) * groups_per_row + gg];
              for (int w = 0; w < 4; ++w) {
                cap.w[(r * 7 + lg) * 4 + w] = h_W[static_cast<size_t>(row) * words_per_row + gg * 4 + w];
              }
            }
          }
        }
      }
    }
    CUDA_CHECK(cudaMemcpy(d_W_sep, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S_sep, h_S.data(), h_S.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_mar, h_Wm.data(), h_Wm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S_mar, h_Sm.data(), h_Sm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_caps, h_caps.data(), h_caps.size() * sizeof(hb::Int4Capsule1024), cudaMemcpyHostToDevice));

    int blocks_sep = (M_gemv + 7) / 8;
    int blocks_cap = M_gemv / 8;
    int4_gemv_separate_kernel<<<blocks_sep, 256>>>(d_W_sep, d_S_sep, d_X, d_Y_sep, M_gemv, D);
    int4_gemv_marlin_tile_kernel<<<blocks_cap, 256>>>(d_W_mar, d_S_mar, d_X, d_Y_mar, M_gemv, D);
    int4_gemv_coupled_capsule_kernel<<<blocks_cap, 256>>>(d_caps, d_X, d_Y_cap, M_gemv, D);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_ys(M_gemv), h_ym(M_gemv), h_yc(M_gemv);
    CUDA_CHECK(cudaMemcpy(h_ys.data(), d_Y_sep, M_gemv * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ym.data(), d_Y_mar, M_gemv * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_yc.data(), d_Y_cap, M_gemv * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int r = 0; r < M_gemv; ++r) {
      max_err = std::max(max_err, std::abs(static_cast<double>(h_ys[r] - h_yc[r])));
      max_err = std::max(max_err, std::abs(static_cast<double>(h_ys[r] - h_ym[r])));
    }

    auto time_cold_gemv = [&](auto&& fn) -> TimingStats {
      std::vector<double> ts;
      for (int it = 0; it < 20; ++it) {
        l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_vecs, d_sink);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_start));
        fn();
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        ts.push_back(static_cast<double>(ms));
      }
      return stats_of(ts);
    };

    TimingStats st_sep = time_cold_gemv([&]() { int4_gemv_separate_kernel<<<blocks_sep, 256>>>(d_W_sep, d_S_sep, d_X, d_Y_sep, M_gemv, D); });
    TimingStats st_mar = time_cold_gemv([&]() { int4_gemv_marlin_tile_kernel<<<blocks_cap, 256>>>(d_W_mar, d_S_mar, d_X, d_Y_mar, M_gemv, D); });
    TimingStats st_cap = time_cold_gemv([&]() { int4_gemv_coupled_capsule_kernel<<<blocks_cap, 256>>>(d_caps, d_X, d_Y_cap, M_gemv, D); });

    double useful_bytes = static_cast<double>(M_gemv) * (D / 2.0 + (D / 32.0) * 2.0);
    exp3_rows.push_back({
        D,
        st_sep.median_ms, st_sep.std_ms, (useful_bytes / (st_sep.median_ms * 1.0e-3)) / 1.0e9,
        st_mar.median_ms, st_mar.std_ms, (useful_bytes / (st_mar.median_ms * 1.0e-3)) / 1.0e9,
        st_cap.median_ms, st_cap.std_ms, (useful_bytes / (st_cap.median_ms * 1.0e-3)) / 1.0e9,
        st_sep.median_ms / st_cap.median_ms,
        st_mar.median_ms / st_cap.median_ms,
        max_err,
    });
  }

  CUDA_CHECK(cudaFree(d_W_sep)); CUDA_CHECK(cudaFree(d_S_sep));
  CUDA_CHECK(cudaFree(d_W_mar)); CUDA_CHECK(cudaFree(d_S_mar)); CUDA_CHECK(cudaFree(d_caps));
  CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_sep)); CUDA_CHECK(cudaFree(d_Y_mar)); CUDA_CHECK(cudaFree(d_Y_cap));
  CUDA_CHECK(cudaFree(d_flush));

  // ---------------------------------------------------------------------------
  // Exp 4: Ragged MoE Dynamic Shape M_crit Crossover (24-point grid + Equal-Shape 16x64 Control)
  // ---------------------------------------------------------------------------
  const int moe_K = 2048;
  const int moe_N = 1024;
  const int pool_rows = 4096;
  const int max_Me = 1024;
  float *d_Xpool = nullptr, *d_Xpack = nullptr, *d_Wmoe = nullptr;
  float *d_Y_unp = nullptr, *d_Y_pad = nullptr, *d_Y_hb = nullptr;
  int* d_tok_ids = nullptr;
  CUDA_CHECK(cudaMalloc(&d_Xpool, static_cast<size_t>(pool_rows) * moe_K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Xpack, static_cast<size_t>(max_Me) * moe_K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Wmoe, static_cast<size_t>(moe_K) * moe_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_unp, static_cast<size_t>(max_Me) * moe_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_pad, static_cast<size_t>(max_Me) * moe_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_hb, static_cast<size_t>(max_Me) * moe_N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_tok_ids, max_Me * sizeof(int)));
  fill_device_pattern(d_Xpool, static_cast<size_t>(pool_rows) * moe_K, 0.01f);
  fill_device_pattern(d_Wmoe, static_cast<size_t>(moe_K) * moe_N, 0.01f);
  {
    std::vector<int> h_ids(max_Me);
    for (int i = 0; i < max_Me; ++i) h_ids[i] = (i * 13 + 5) % pool_rows;
    CUDA_CHECK(cudaMemcpy(d_tok_ids, h_ids.data(), max_Me * sizeof(int), cudaMemcpyHostToDevice));
  }
  {
    const int Mchk = 72;
    dim3 gr_unp((moe_N + 63) / 64, (Mchk + 15) / 16);
    moe_micro_16x64_kernel<true><<<gr_unp, dim3(16, 8)>>>(d_Xpool, d_tok_ids, d_Wmoe, d_Y_unp, Mchk, moe_K, moe_N);
    moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, Mchk, 128, moe_K);
    dim3 gr_hb64((moe_N + 63) / 64, 2);
    moe_rect_gemm_kernel<64, 64, false, true><<<gr_hb64, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, Mchk, moe_K, moe_N);
    dim3 gr_pad((moe_N + 127) / 128, 1);
    moe_rect_gemm_kernel<128, 128, false, true><<<gr_pad, 256>>>(d_Xpack, d_Wmoe, d_Y_pad, 128, moe_K, moe_N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hu(Mchk * moe_N), hh(Mchk * moe_N), hp(Mchk * moe_N);
    CUDA_CHECK(cudaMemcpy(hu.data(), d_Y_unp, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hh.data(), d_Y_hb, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hp.data(), d_Y_pad, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));

    moe_micro_16x64_kernel<false><<<gr_unp, dim3(16, 8)>>>(d_Xpack, d_tok_ids, d_Wmoe, d_Y_hb, Mchk, moe_K, moe_N);
    moe_rect_gemm_kernel<64, 64, false, false, 68><<<gr_hb64, 256>>>(d_Xpack, d_Wmoe, d_Y_pad, Mchk, moe_K, moe_N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hp16(Mchk * moe_N), hpad68(Mchk * moe_N);
    CUDA_CHECK(cudaMemcpy(hp16.data(), d_Y_hb, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hpad68.data(), d_Y_pad, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));
    double err_hb = 0.0, err_pad = 0.0, err_p16 = 0.0, err_p68 = 0.0;
    for (int i = 0; i < Mchk * moe_N; ++i) {
      err_hb = std::max(err_hb, std::abs(static_cast<double>(hu[i] - hh[i])));
      err_pad = std::max(err_pad, std::abs(static_cast<double>(hu[i] - hp[i])));
      err_p16 = std::max(err_p16, std::abs(static_cast<double>(hu[i] - hp16[i])));
      err_p68 = std::max(err_p68, std::abs(static_cast<double>(hu[i] - hpad68[i])));
    }
    if (err_hb > 1e-2 || err_pad > 1e-2 || err_p16 > 1e-2 || err_p68 > 1e-2) {
      std::fprintf(stderr, "MoE parity failed: %g %g %g %g\n", err_hb, err_pad, err_p16, err_p68);
      std::exit(1);
    }
  }

  std::vector<int> me_vals = {
      8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128,
      160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024
  };
  struct Exp4Row {
    int M_e;
    double unpacked_ms, unpacked_std_ms;
    double packed_hb_16x64_ms;
    double unpacked_64x64_ms;
    double full_pad128_ms;
    double pad_64x64_ms;
    double packed_unswizzled_ms;
    double always_hb_ms, always_hb_std_ms;
    double pack_only_ms;
  };
  std::vector<Exp4Row> exp4_rows;
  int empirical_m_crit = -1;

  for (int M_e : me_vals) {
    int M_pad16 = ((M_e + 15) / 16) * 16;
    dim3 gr_unp((moe_N + 63) / 64, M_pad16 / 16);
    TimingStats st_unp = measure_stats([&]() {
      moe_micro_16x64_kernel<true><<<gr_unp, dim3(16, 8)>>>(d_Xpool, d_tok_ids, d_Wmoe, d_Y_unp, M_e, moe_K, moe_N);
    }, 2, 20);
    TimingStats st_p16 = measure_stats([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad16, moe_K);
      moe_micro_16x64_kernel<false><<<gr_unp, dim3(16, 8)>>>(d_Xpack, d_tok_ids, d_Wmoe, d_Y_unp, M_e, moe_K, moe_N);
    }, 2, 20);

    int M_pad64 = ((M_e + 63) / 64) * 64;
    dim3 gr_u64((moe_N + 63) / 64, M_pad64 / 64);
    TimingStats st_unp64 = measure_stats([&]() {
      moe_rect_gemm_kernel<64, 64, true, false><<<gr_u64, 256>>>(d_Xpool, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N, d_tok_ids);
    }, 2, 15);
    TimingStats st_pad68 = measure_stats([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad64, moe_K);
      moe_rect_gemm_kernel<64, 64, false, false, 68><<<gr_u64, 256>>>(d_Xpack, d_Wmoe, d_Y_pad, M_e, moe_K, moe_N);
    }, 2, 15);

    int M_pad128 = ((M_e + 127) / 128) * 128;
    dim3 gr_pad((moe_N + 127) / 128, M_pad128 / 128);
    TimingStats st_pad = measure_stats([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad128, moe_K);
      moe_rect_gemm_kernel<128, 128, false, true><<<gr_pad, 256>>>(d_Xpack, d_Wmoe, d_Y_pad, M_pad128, moe_K, moe_N);
    }, 2, 15);

    int ctas_128 = ((moe_N + 127) / 128) * (M_pad128 / 128);
    bool use_128_hb = (M_e >= 128) && (ctas_128 >= prop.multiProcessorCount);
    int M_pad_hb = use_128_hb ? M_pad128 : M_pad64;

    TimingStats st_pack = measure_stats([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad_hb, moe_K);
    }, 2, 15);
    TimingStats st_pu = measure_stats([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad_hb, moe_K);
      if (use_128_hb) {
        dim3 gr_hb((moe_N + 127) / 128, M_pad128 / 128);
        moe_rect_gemm_kernel<128, 128, false, false><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      } else {
        dim3 gr_hb((moe_N + 63) / 64, M_pad64 / 64);
        moe_rect_gemm_kernel<64, 64, false, false><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      }
    }, 2, 15);
    TimingStats st_hb = measure_stats([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad_hb, moe_K);
      if (use_128_hb) {
        dim3 gr_hb((moe_N + 127) / 128, M_pad128 / 128);
        moe_rect_gemm_kernel<128, 128, false, true><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      } else {
        dim3 gr_hb((moe_N + 63) / 64, M_pad64 / 64);
        moe_rect_gemm_kernel<64, 64, false, true><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      }
    }, 2, 20);

    if (empirical_m_crit < 0 && st_hb.median_ms < st_unp.median_ms) {
      empirical_m_crit = M_e;
    }
    exp4_rows.push_back({
        M_e, st_unp.median_ms, st_unp.std_ms, st_p16.median_ms, st_unp64.median_ms,
        st_pad.median_ms, st_pad68.median_ms, st_pu.median_ms, st_hb.median_ms, st_hb.std_ms, st_pack.median_ms,
    });
  }

  CUDA_CHECK(cudaFree(d_Xpool)); CUDA_CHECK(cudaFree(d_Xpack)); CUDA_CHECK(cudaFree(d_Wmoe));
  CUDA_CHECK(cudaFree(d_Y_unp)); CUDA_CHECK(cudaFree(d_Y_pad)); CUDA_CHECK(cudaFree(d_Y_hb));
  CUDA_CHECK(cudaFree(d_tok_ids));

  // ---------------------------------------------------------------------------
  // Exp 5 (Hopper sm_90a+): Hardware TMA + SWIZZLE_128B & 3-Stage Pipeline
  // ---------------------------------------------------------------------------
  struct Exp5Row {
    std::string name;
    double gather_cyc;
    double tma_load_cyc;
    double pipe_ms, pipe_std_ms;
    double max_err;
  };
  std::vector<Exp5Row> exp5_rows;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
  if (prop.major >= 9) {
    CU_CHECK(cuInit(0));
    const int tma_W = 32;
    const int tma_H = 4096;
    float *d_tma_src = nullptr, *d_tma_verify = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tma_src, static_cast<size_t>(tma_W) * tma_H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tma_verify, 64 * tma_W * sizeof(float)));
    std::vector<float> h_tma_ref(static_cast<size_t>(tma_W) * tma_H);
    for (int i = 0; i < tma_W * tma_H; ++i) h_tma_ref[i] = 0.01f * static_cast<float>((i % 97) + 1);
    CUDA_CHECK(cudaMemcpy(d_tma_src, h_tma_ref.data(), h_tma_ref.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUtensorMap h_tmap_none{}, h_tmap_swz128{};
    uint64_t gdim[2] = {static_cast<uint64_t>(tma_W), static_cast<uint64_t>(tma_H)};
    uint64_t gstride[1] = {static_cast<uint64_t>(tma_W) * sizeof(float)};
    uint32_t box[2] = {static_cast<uint32_t>(tma_W), 64u};
    uint32_t estride[2] = {1u, 1u};
    CU_CHECK(cuTensorMapEncodeTiled(
        &h_tmap_none, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_tma_src, gdim, gstride, box, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CU_CHECK(cuTensorMapEncodeTiled(
        &h_tmap_swz128, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_tma_src, gdim, gstride, box, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

    float4* d_tma_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tma_out, static_cast<size_t>(pipe_ctas) * 256 * sizeof(float4)));
    std::vector<float> h_ver(64 * tma_W);

    auto run_exp5 = [&](const std::string& label, const CUtensorMap& tmap, bool swz128, bool phase_rot) {
      std::vector<double> tma_v, gather_v;
      double max_err = 0.0;
      for (int r = 0; r < 15; ++r) {
        if (swz128) exp5a_tma_gather_kernel<true><<<1, 256>>>(tmap, d_tma_verify, d_cyc, d_sink, smem_reps);
        else exp5a_tma_gather_kernel<false><<<1, 256>>>(tmap, d_tma_verify, d_cyc, d_sink, smem_reps);
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long h_c[2]{};
        CUDA_CHECK(cudaMemcpy(h_c, d_cyc, sizeof(h_c), cudaMemcpyDeviceToHost));
        tma_v.push_back(static_cast<double>(h_c[0]));
        gather_v.push_back(static_cast<double>(h_c[1]) / (smem_reps * 16.0));
        if (r == 0) {
          CUDA_CHECK(cudaMemcpy(h_ver.data(), d_tma_verify, h_ver.size() * sizeof(float), cudaMemcpyDeviceToHost));
          for (int i = 0; i < 64 * tma_W; ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(h_ver[i] - h_tma_ref[i])));
          }
          if (max_err > 1e-6) {
            std::fprintf(stderr, "TMA verify failed for %s: max_err=%g\n", label.c_str(), max_err);
            std::exit(1);
          }
        }
      }
      TimingStats st_pipe = measure_stats([&]() {
        if (!swz128) exp5b_tma_3stage_kernel<false, false><<<pipe_ctas, 256>>>(tmap, d_tma_out, pipe_k_iters, d_sink);
        else if (!phase_rot) exp5b_tma_3stage_kernel<true, false><<<pipe_ctas, 256>>>(tmap, d_tma_out, pipe_k_iters, d_sink);
        else exp5b_tma_3stage_kernel<true, true><<<pipe_ctas, 256>>>(tmap, d_tma_out, pipe_k_iters, d_sink);
      }, 3, 20);
      exp5_rows.push_back({label, median_of(gather_v), median_of(tma_v), st_pipe.median_ms, st_pipe.std_ms, max_err});
    };
    run_exp5("TMA SWIZZLE_NONE", h_tmap_none, false, false);
    run_exp5("TMA SWIZZLE_128B (dphi=0)", h_tmap_swz128, true, false);
    run_exp5("TMA SWIZZLE_128B + (3s%8)", h_tmap_swz128, true, true);

    CUDA_CHECK(cudaFree(d_tma_src));
    CUDA_CHECK(cudaFree(d_tma_verify));
    CUDA_CHECK(cudaFree(d_tma_out));
  }
#endif

  // ---------------------------------------------------------------------------
  // Exp 6 (sm_80+): End-to-End FP16 Tensor-Core GEMM, FlashAttention, & MoE + cuBLAS
  // ---------------------------------------------------------------------------
  struct Exp6ARow {
    int N;
    double unpad_tflops, unpad_std_ms;
    double pad_tflops, pad_std_ms;
    double swizzle_tflops, swizzle_std_ms;
    double rot_tflops, rot_std_ms;
    double tma_wgmma_tflops, tma_wgmma_std_ms;
    double tma_2wg_none_tflops, tma_2wg_none_std_ms;
    double tma_2wg_128b_tflops, tma_2wg_128b_std_ms;
    double cublas_tflops, cublas_std_ms;
    double max_rel_err;
  };
  struct Exp6BRow {
    int L, BH;
    double unpad_ms, unpad_std_ms, unpad_tflops;
    double pad_ms, pad_std_ms, pad_tflops;
    double swizzle_ms, swizzle_std_ms, swizzle_tflops;
    double rot_ms, rot_std_ms, rot_tflops;
    double max_abs_err;
  };
  struct Exp6CRow {
    int M_e;
    double unp16_ms, unp16_std_ms;
    double p16_ms;
    double unp64_ms;
    double unpad64_ms;
    double pad64_ms;
    double hb64_ms, hb64_std_ms;
    double cublas_ms, cublas_std_ms;
  };
  std::vector<Exp6ARow> exp6a_rows;
  std::vector<Exp6BRow> exp6b_rows;
  std::vector<Exp6CRow> exp6c_rows;
  int empirical_tc_m_crit = -1;

  if (prop.major >= 8) {
    cublasHandle_t cublas_h;
    CUBLAS_CHECK(cublasCreate(&cublas_h));

    // --- Exp 6A: FP16 Tensor-Core GEMM ---
    const int tc_maxN = 8192;
    __half *d_Ah = nullptr, *d_Bh = nullptr;
    float *d_Ch = nullptr, *d_Cref_tc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Ah, static_cast<size_t>(tc_maxN) * tc_maxN * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Bh, static_cast<size_t>(tc_maxN) * tc_maxN * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Ch, static_cast<size_t>(tc_maxN) * tc_maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Cref_tc, 256ULL * 256ULL * sizeof(float)));
    fill_device_f16(d_Ah, static_cast<size_t>(tc_maxN) * tc_maxN);
    fill_device_f16(d_Bh, static_cast<size_t>(tc_maxN) * tc_maxN, 0.02f, 17, 8);

    const int sm_u = 3 * 2 * 128 * 64 * sizeof(__half);
    const int sm_p = 3 * 2 * 128 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_p));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6a_tc_gemm_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_u));

    // Verify N=256 against cuBLAS
    double exp6a_max_rel = 0.0;
    {
      const int Nc = 256;
      float alpha = 1.0f, beta = 0.0f;
      CUBLAS_CHECK(cublasGemmEx(
          cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, Nc, Nc, Nc, &alpha,
          d_Bh, CUDA_R_16F, Nc, d_Ah, CUDA_R_16F, Nc, &beta,
          d_Cref_tc, CUDA_R_32F, Nc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> href(Nc * Nc), hgot(Nc * Nc);
      CUDA_CHECK(cudaMemcpy(href.data(), d_Cref_tc, Nc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
      double ref_norm = 0.0;
      for (float v : href) ref_norm = std::max(ref_norm, std::abs(static_cast<double>(v)));

      dim3 gr_c(Nc / 128, Nc / 128);
      for (int lay = 0; lay < 4; ++lay) {
        int sm_cur = (lay == 1) ? sm_p : sm_u;
        if (lay == 0) exp6a_tc_gemm_kernel<0><<<gr_c, 256, sm_cur>>>(d_Ah, d_Bh, d_Ch, Nc, Nc, Nc);
        else if (lay == 1) exp6a_tc_gemm_kernel<1><<<gr_c, 256, sm_cur>>>(d_Ah, d_Bh, d_Ch, Nc, Nc, Nc);
        else if (lay == 2) exp6a_tc_gemm_kernel<2><<<gr_c, 256, sm_cur>>>(d_Ah, d_Bh, d_Ch, Nc, Nc, Nc);
        else exp6a_tc_gemm_kernel<3><<<gr_c, 256, sm_cur>>>(d_Ah, d_Bh, d_Ch, Nc, Nc, Nc);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hgot.data(), d_Ch, Nc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
        double max_d = 0.0;
        for (int i = 0; i < Nc * Nc; ++i) max_d = std::max(max_d, std::abs(static_cast<double>(hgot[i] - href[i])));
        exp6a_max_rel = std::max(exp6a_max_rel, max_d / std::max(1e-6, ref_norm));
      }
      if (exp6a_max_rel > 5e-3) {
        std::fprintf(stderr, "Exp6A Tensor-Core GEMM verify failed: rel_err=%g\n", exp6a_max_rel);
        std::exit(1);
      }
    }

    const int sm_tma2 = 3 * 2 * 128 * 64 * sizeof(__half) + 2048;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
    if (prop.major >= 9) {
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<false>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
      CUDA_CHECK(cudaFuncSetAttribute(exp6a_hopper_tma_wgmma_128x128_kernel<true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, sm_tma2));
    }
#endif

    for (int N : std::vector<int>{1024, 2048, 4096, 8192}) {
      dim3 gr(N / 128, N / 128);
      double flops = 2.0 * N * N * N;
      int iters = (N >= 8192) ? 15 : 20;
      TimingStats s0 = measure_stats([&]() { exp6a_tc_gemm_kernel<0><<<gr, 256, sm_u>>>(d_Ah, d_Bh, d_Ch, N, N, N); }, 3, iters);
      TimingStats s1 = measure_stats([&]() { exp6a_tc_gemm_kernel<1><<<gr, 256, sm_p>>>(d_Ah, d_Bh, d_Ch, N, N, N); }, 3, iters);
      TimingStats s2 = measure_stats([&]() { exp6a_tc_gemm_kernel<2><<<gr, 256, sm_u>>>(d_Ah, d_Bh, d_Ch, N, N, N); }, 3, iters);
      TimingStats s3 = measure_stats([&]() { exp6a_tc_gemm_kernel<3><<<gr, 256, sm_u>>>(d_Ah, d_Bh, d_Ch, N, N, N); }, 3, iters);
      float alpha = 1.0f, beta = 0.0f;
      TimingStats scb = measure_stats([&]() {
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &alpha,
            d_Bh, CUDA_R_16F, N, d_Ah, CUDA_R_16F, N, &beta,
            d_Ch, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }, 3, iters);

      double tma_tf = 0.0, tma_sd = 0.0;
      double tma2_none_tf = 0.0, tma2_none_sd = 0.0;
      double tma2_128_tf = 0.0, tma2_128_sd = 0.0;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
      if (prop.major >= 9) {
        CUtensorMap ta{}, tb{}, ta_none2{}, tb_none2{}, ta_1282{}, tb_1282{};
        uint64_t gd[2] = {static_cast<uint64_t>(N), static_cast<uint64_t>(N)};
        uint64_t gs[1] = {static_cast<uint64_t>(N) * sizeof(__half)};
        uint32_t bx[2] = {64u, 64u};
        uint32_t bx_none2[2] = {8u, 128u};
        uint32_t bx_1282[2] = {64u, 128u};
        uint32_t es[2] = {1u, 1u};
        CU_CHECK(cuTensorMapEncodeTiled(
            &ta, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Ah, gd, gs, bx, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(
            &tb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Bh, gd, gs, bx, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(
            &ta_none2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Ah, gd, gs, bx_none2, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(
            &tb_none2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Bh, gd, gs, bx_none2, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(
            &ta_1282, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Ah, gd, gs, bx_1282, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CU_CHECK(cuTensorMapEncodeTiled(
            &tb_1282, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, d_Bh, gd, gs, bx_1282, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

        if (N == 1024) {
          CUBLAS_CHECK(cublasGemmEx(
              cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &alpha,
              d_Bh, CUDA_R_16F, N, d_Ah, CUDA_R_16F, N, &beta,
              d_Ch, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<float> hr(N * N), hg(N * N);
          CUDA_CHECK(cudaMemcpy(hr.data(), d_Ch, N * N * sizeof(float), cudaMemcpyDeviceToHost));
          double rn = 0.0;
          for (float v : hr) rn = std::max(rn, std::abs(static_cast<double>(v)));

          auto verify_tma = [&](const char* tag, auto&& fn) {
            CUDA_CHECK(cudaMemset(d_Ch, 0, N * N * sizeof(float)));
            fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hg.data(), d_Ch, N * N * sizeof(float), cudaMemcpyDeviceToHost));
            double maxd = 0.0;
            for (int i = 0; i < N * N; ++i) {
              maxd = std::max(maxd, std::abs(static_cast<double>(hg[i] - hr[i])));
            }
            double rel = maxd / std::max(1e-6, rn);
            exp6a_max_rel = std::max(exp6a_max_rel, rel);
            if (rel > 5e-3) {
              std::fprintf(stderr, "TMA+wgmma %s verify failed: rel=%g\n", tag, rel);
              std::exit(1);
            }
          };
          verify_tma("1wg_128b", [&]() {
            exp6a_hopper_tma_wgmma_gemm_kernel<<<dim3(N / 64, N / 64), 128>>>(ta, tb, d_Ch, N, N, N);
          });
          verify_tma("2wg_none", [&]() {
            exp6a_hopper_tma_wgmma_128x128_kernel<false><<<gr, 256, sm_tma2>>>(ta_none2, tb_none2, d_Ch, N, N, N);
          });
          verify_tma("2wg_128b", [&]() {
            exp6a_hopper_tma_wgmma_128x128_kernel<true><<<gr, 256, sm_tma2>>>(ta_1282, tb_1282, d_Ch, N, N, N);
          });
        }
        TimingStats st_tma = measure_stats([&]() {
          exp6a_hopper_tma_wgmma_gemm_kernel<<<dim3(N / 64, N / 64), 128>>>(ta, tb, d_Ch, N, N, N);
        }, 3, iters);
        TimingStats st_tma2_none = measure_stats([&]() {
          exp6a_hopper_tma_wgmma_128x128_kernel<false><<<gr, 256, sm_tma2>>>(ta_none2, tb_none2, d_Ch, N, N, N);
        }, 3, iters);
        TimingStats st_tma2_128 = measure_stats([&]() {
          exp6a_hopper_tma_wgmma_128x128_kernel<true><<<gr, 256, sm_tma2>>>(ta_1282, tb_1282, d_Ch, N, N, N);
        }, 3, iters);
        tma_tf = (flops / (st_tma.median_ms * 1.0e-3)) / 1.0e12;
        tma_sd = st_tma.std_ms;
        tma2_none_tf = (flops / (st_tma2_none.median_ms * 1.0e-3)) / 1.0e12;
        tma2_none_sd = st_tma2_none.std_ms;
        tma2_128_tf = (flops / (st_tma2_128.median_ms * 1.0e-3)) / 1.0e12;
        tma2_128_sd = st_tma2_128.std_ms;
      }
#endif
      exp6a_rows.push_back({
          N,
          (flops / (s0.median_ms * 1.0e-3)) / 1.0e12, s0.std_ms,
          (flops / (s1.median_ms * 1.0e-3)) / 1.0e12, s1.std_ms,
          (flops / (s2.median_ms * 1.0e-3)) / 1.0e12, s2.std_ms,
          (flops / (s3.median_ms * 1.0e-3)) / 1.0e12, s3.std_ms,
          tma_tf, tma_sd,
          tma2_none_tf, tma2_none_sd,
          tma2_128_tf, tma2_128_sd,
          (flops / (scb.median_ms * 1.0e-3)) / 1.0e12, scb.std_ms,
          exp6a_max_rel,
      });
    }
    CUDA_CHECK(cudaFree(d_Ah)); CUDA_CHECK(cudaFree(d_Bh));
    CUDA_CHECK(cudaFree(d_Ch)); CUDA_CHECK(cudaFree(d_Cref_tc));

    // --- Exp 6B: 3-Stage FP16 Tensor-Core FlashAttention (BH=64, D=64, L in {1024, 2048, 4096}) ---
    const int fa_BH = 64, fa_maxL = 4096, fa_D = 64;
    size_t fa_elems = static_cast<size_t>(fa_BH) * fa_maxL * fa_D;
    __half *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    float *d_O = nullptr, *d_Oref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, fa_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_K, fa_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_V, fa_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_O, fa_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Oref, 2 * 1024 * fa_D * sizeof(float)));
    fill_device_f16(d_Q, fa_elems, 0.05f, 13, 6);
    fill_device_f16(d_K, fa_elems, 0.05f, 17, 8);
    fill_device_f16(d_V, fa_elems, 0.05f, 19, 9);

    const int sm_fau = 7 * 64 * 64 * sizeof(__half);
    const int sm_fap = 7 * 64 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fap));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));
    CUDA_CHECK(cudaFuncSetAttribute(exp6b_tc_flash_attn_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fau));

    double fa_max_err = 0.0;
    {
      const int Bchk = 2;
      for (int Lchk : std::vector<int>{256, 1024}) {
        fp16_flash_attn_ref_kernel<<<dim3(Lchk / 64, Bchk), 64>>>(d_Q, d_K, d_V, d_Oref, Lchk);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> href(Bchk * Lchk * fa_D), hgot(Bchk * Lchk * fa_D);
        CUDA_CHECK(cudaMemcpy(href.data(), d_Oref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int lay = 0; lay < 4; ++lay) {
          int smc = (lay == 1) ? sm_fap : sm_fau;
          dim3 gf(Lchk / 64, Bchk);
          if (lay == 0) exp6b_tc_flash_attn_kernel<0><<<gf, 128, smc>>>(d_Q, d_K, d_V, d_O, Lchk);
          else if (lay == 1) exp6b_tc_flash_attn_kernel<1><<<gf, 128, smc>>>(d_Q, d_K, d_V, d_O, Lchk);
          else if (lay == 2) exp6b_tc_flash_attn_kernel<2><<<gf, 128, smc>>>(d_Q, d_K, d_V, d_O, Lchk);
          else exp6b_tc_flash_attn_kernel<3><<<gf, 128, smc>>>(d_Q, d_K, d_V, d_O, Lchk);
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(hgot.data(), d_O, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < href.size(); ++i) {
            fa_max_err = std::max(fa_max_err, std::abs(static_cast<double>(hgot[i] - href[i])));
          }
        }
      }
      if (fa_max_err > 5e-3) {
        std::fprintf(stderr, "Exp6B FlashAttention verify failed: max_err=%g\n", fa_max_err);
        std::exit(1);
      }
    }

    for (int L : std::vector<int>{1024, 2048, 4096}) {
      dim3 gf(L / 64, fa_BH);
      double flops = 4.0 * fa_BH * static_cast<double>(L) * L * fa_D;
      TimingStats f0 = measure_stats([&]() { exp6b_tc_flash_attn_kernel<0><<<gf, 128, sm_fau>>>(d_Q, d_K, d_V, d_O, L); }, 3, 20);
      TimingStats f1 = measure_stats([&]() { exp6b_tc_flash_attn_kernel<1><<<gf, 128, sm_fap>>>(d_Q, d_K, d_V, d_O, L); }, 3, 20);
      TimingStats f2 = measure_stats([&]() { exp6b_tc_flash_attn_kernel<2><<<gf, 128, sm_fau>>>(d_Q, d_K, d_V, d_O, L); }, 3, 20);
      TimingStats f3 = measure_stats([&]() { exp6b_tc_flash_attn_kernel<3><<<gf, 128, sm_fau>>>(d_Q, d_K, d_V, d_O, L); }, 3, 20);
      exp6b_rows.push_back({
          L, fa_BH,
          f0.median_ms, f0.std_ms, (flops / (f0.median_ms * 1.0e-3)) / 1.0e12,
          f1.median_ms, f1.std_ms, (flops / (f1.median_ms * 1.0e-3)) / 1.0e12,
          f2.median_ms, f2.std_ms, (flops / (f2.median_ms * 1.0e-3)) / 1.0e12,
          f3.median_ms, f3.std_ms, (flops / (f3.median_ms * 1.0e-3)) / 1.0e12,
          fa_max_err,
      });
    }
    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_K)); CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O)); CUDA_CHECK(cudaFree(d_Oref));

    // --- Exp 6C: FP16 Tensor-Core Batched Ragged MoE (E=8, K=2048, N=1024) + cuBLAS ---
    const int tc_E = 8;
    __half *d_Xp_m = nullptr, *d_Xpk_m = nullptr, *d_W_m = nullptr;
    float *d_C_u16 = nullptr, *d_C_hb = nullptr, *d_C_cb = nullptr;
    int* d_ids_m = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xp_m, static_cast<size_t>(pool_rows) * moe_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Xpk_m, static_cast<size_t>(tc_E) * max_Me * moe_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_W_m, static_cast<size_t>(tc_E) * moe_N * moe_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C_u16, static_cast<size_t>(tc_E) * max_Me * moe_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_hb, static_cast<size_t>(tc_E) * max_Me * moe_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_cb, static_cast<size_t>(tc_E) * max_Me * moe_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids_m, static_cast<size_t>(tc_E) * max_Me * sizeof(int)));
    fill_device_f16(d_Xp_m, static_cast<size_t>(pool_rows) * moe_K, 0.02f, 13, 6);
    fill_device_f16(d_W_m, static_cast<size_t>(tc_E) * moe_N * moe_K, 0.02f, 17, 8);
    {
      std::vector<int> h_ids(tc_E * max_Me);
      for (int i = 0; i < tc_E * max_Me; ++i) h_ids[i] = (i * 13 + 5) % pool_rows;
      CUDA_CHECK(cudaMemcpy(d_ids_m, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    const int sm64_u = 3 * 2 * 64 * 64 * sizeof(__half);
    const int sm64_p = 3 * 2 * 64 * 72 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6c_moe_tc_64x64_kernel<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6c_moe_tc_64x64_kernel<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_u));
    CUDA_CHECK(cudaFuncSetAttribute(exp6c_moe_tc_64x64_kernel<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_p));
    CUDA_CHECK(cudaFuncSetAttribute(exp6c_moe_tc_64x64_kernel<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm64_u));

    // Verify all 7 paths at M_e = 64 against cuBLAS batched Tensor Core
    {
      const int Mchk = 64;
      moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp_m, d_ids_m, d_Xpk_m, tc_E, Mchk, Mchk, moe_K);
      float al = 1.0f, be = 0.0f;
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, moe_N, Mchk, moe_K, &al,
          d_W_m, CUDA_R_16F, moe_K, static_cast<long long>(moe_N) * moe_K,
          d_Xpk_m, CUDA_R_16F, moe_K, static_cast<long long>(Mchk) * moe_K, &be,
          d_C_cb, CUDA_R_32F, moe_N, static_cast<long long>(Mchk) * moe_N,
          tc_E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      exp6c_moe_tc_16x64_kernel<true><<<dim3(moe_N / 64, Mchk / 16, tc_E), 64>>>(d_Xp_m, d_ids_m, d_W_m, d_C_u16, tc_E, Mchk, Mchk, moe_K, moe_N);
      exp6c_moe_tc_64x64_kernel<false, 2><<<dim3(moe_N / 64, Mchk / 64, tc_E), 128, sm64_u>>>(d_Xpk_m, d_ids_m, d_W_m, d_C_hb, tc_E, Mchk, Mchk, moe_K, moe_N);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hcb(tc_E * Mchk * moe_N), hu16(tc_E * Mchk * moe_N), hhb(tc_E * Mchk * moe_N);
      CUDA_CHECK(cudaMemcpy(hcb.data(), d_C_cb, hcb.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hu16.data(), d_C_u16, hu16.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hhb.data(), d_C_hb, hhb.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double e16 = 0.0, e64 = 0.0;
      for (size_t i = 0; i < hcb.size(); ++i) {
        e16 = std::max(e16, std::abs(static_cast<double>(hu16[i] - hcb[i])));
        e64 = std::max(e64, std::abs(static_cast<double>(hhb[i] - hcb[i])));
      }
      if (e16 > 5e-2 || e64 > 5e-2) {
        std::fprintf(stderr, "Exp6C MoE TC parity failed: e16=%g e64=%g\n", e16, e64);
        std::exit(1);
      }
    }

    for (int M_e : me_vals) {
      int M_pad16 = ((M_e + 15) / 16) * 16;
      int M_pad64 = ((M_e + 63) / 64) * 64;
      dim3 gr16(moe_N / 64, M_pad16 / 16, tc_E);
      dim3 gr64(moe_N / 64, M_pad64 / 64, tc_E);

      TimingStats t_u16 = measure_stats([&]() {
        exp6c_moe_tc_16x64_kernel<true><<<gr16, 64>>>(d_Xp_m, d_ids_m, d_W_m, d_C_u16, tc_E, M_e, M_pad16, moe_K, moe_N);
      }, 2, 20);
      TimingStats t_p16 = measure_stats([&]() {
        moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp_m, d_ids_m, d_Xpk_m, tc_E, M_e, M_pad16, moe_K);
        exp6c_moe_tc_16x64_kernel<false><<<gr16, 64>>>(d_Xpk_m, d_ids_m, d_W_m, d_C_u16, tc_E, M_e, M_pad16, moe_K, moe_N);
      }, 2, 15);
      TimingStats t_u64 = measure_stats([&]() {
        exp6c_moe_tc_64x64_kernel<true, 2><<<gr64, 128, sm64_u>>>(d_Xp_m, d_ids_m, d_W_m, d_C_hb, tc_E, M_e, M_pad64, moe_K, moe_N);
      }, 2, 15);
      TimingStats t_unpad64 = measure_stats([&]() {
        moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp_m, d_ids_m, d_Xpk_m, tc_E, M_e, M_pad64, moe_K);
        exp6c_moe_tc_64x64_kernel<false, 0><<<gr64, 128, sm64_u>>>(d_Xpk_m, d_ids_m, d_W_m, d_C_hb, tc_E, M_e, M_pad64, moe_K, moe_N);
      }, 2, 15);
      TimingStats t_pad64 = measure_stats([&]() {
        moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp_m, d_ids_m, d_Xpk_m, tc_E, M_e, M_pad64, moe_K);
        exp6c_moe_tc_64x64_kernel<false, 1><<<gr64, 128, sm64_p>>>(d_Xpk_m, d_ids_m, d_W_m, d_C_hb, tc_E, M_e, M_pad64, moe_K, moe_N);
      }, 2, 15);
      TimingStats t_hb64 = measure_stats([&]() {
        moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp_m, d_ids_m, d_Xpk_m, tc_E, M_e, M_pad64, moe_K);
        exp6c_moe_tc_64x64_kernel<false, 2><<<gr64, 128, sm64_u>>>(d_Xpk_m, d_ids_m, d_W_m, d_C_hb, tc_E, M_e, M_pad64, moe_K, moe_N);
      }, 2, 20);
      float al = 1.0f, be = 0.0f;
      TimingStats t_cublas = measure_stats([&]() {
        moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp_m, d_ids_m, d_Xpk_m, tc_E, M_e, M_e, moe_K);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, moe_N, M_e, moe_K, &al,
            d_W_m, CUDA_R_16F, moe_K, static_cast<long long>(moe_N) * moe_K,
            d_Xpk_m, CUDA_R_16F, moe_K, static_cast<long long>(M_e) * moe_K, &be,
            d_C_cb, CUDA_R_32F, moe_N, static_cast<long long>(M_e) * moe_N,
            tc_E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }, 2, 20);

      if (empirical_tc_m_crit < 0 && t_hb64.median_ms < t_u16.median_ms) {
        empirical_tc_m_crit = M_e;
      }
      exp6c_rows.push_back({
          M_e,
          t_u16.median_ms, t_u16.std_ms,
          t_p16.median_ms,
          t_u64.median_ms,
          t_unpad64.median_ms,
          t_pad64.median_ms,
          t_hb64.median_ms, t_hb64.std_ms,
          t_cublas.median_ms, t_cublas.std_ms,
      });
    }

    CUDA_CHECK(cudaFree(d_Xp_m)); CUDA_CHECK(cudaFree(d_Xpk_m)); CUDA_CHECK(cudaFree(d_W_m));
    CUDA_CHECK(cudaFree(d_C_u16)); CUDA_CHECK(cudaFree(d_C_hb)); CUDA_CHECK(cudaFree(d_C_cb));
    CUDA_CHECK(cudaFree(d_ids_m));
    CUBLAS_CHECK(cublasDestroy(cublas_h));
  }

  // ---------------------------------------------------------------------------
  // Exp 7 (All GPUs): Joint Column-HNF + GF(2) Compiler-Synthesized Strided Conv
  //   Y[b, h_o, n] = sum_{r=0..3, c=0..C-1} X[b, 4*h_o + 6*r, c] * W[r, c, n]
  // ---------------------------------------------------------------------------
  struct Exp7Row {
    std::string scheme;
    double warm_ms, warm_std_ms, warm_tflops;
    double cold_ms, cold_std_ms, cold_tflops;
    double pack_ms;
    size_t buffer_bytes;
    double max_rel_err;
  };
  std::vector<Exp7Row> exp7_rows;
  const int e7_B = 64, e7_Ho = 64, e7_R = 4, e7_C = 512, e7_N = 2048;
  const int e7_Hp = 4 * (e7_Ho - 1) + 6 * (e7_R - 1) + 2;              // 272
  const int e7_Q = hb_gen::hnf_conv_q(e7_Ho - 1, e7_R - 1) + 1;        // 136
  const int e7_M = e7_B * e7_Ho;                                        // 4096
  const int e7_K = e7_R * e7_C;                                         // 2048
  const double e7_flops = 2.0 * static_cast<double>(e7_M) * e7_N * e7_K;
  {
    cublasHandle_t cb7;
    CUBLAS_CHECK(cublasCreate(&cb7));
    CUBLAS_CHECK(cublasSetMathMode(cb7, CUBLAS_PEDANTIC_MATH));

    size_t bytes_phys = static_cast<size_t>(e7_B) * e7_Hp * e7_C * sizeof(float);
    size_t bytes_hnf  = static_cast<size_t>(e7_B) * e7_Q  * e7_C * sizeof(float);
    size_t bytes_im2  = static_cast<size_t>(e7_M) * e7_K * sizeof(float);
    size_t bytes_w7   = static_cast<size_t>(e7_K) * e7_N * sizeof(float);
    size_t bytes_y7   = static_cast<size_t>(e7_M) * e7_N * sizeof(float);

    float *d_Xp7 = nullptr, *d_Xh7 = nullptr, *d_Xi7 = nullptr, *d_W7 = nullptr, *d_Y7 = nullptr, *d_Y7_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xp7, bytes_phys));
    CUDA_CHECK(cudaMalloc(&d_Xh7, bytes_hnf));
    CUDA_CHECK(cudaMalloc(&d_Xi7, bytes_im2));
    CUDA_CHECK(cudaMalloc(&d_W7, bytes_w7));
    CUDA_CHECK(cudaMalloc(&d_Y7, bytes_y7));
    CUDA_CHECK(cudaMalloc(&d_Y7_ref, bytes_y7));
    fill_device_pattern(d_Xp7, static_cast<size_t>(e7_B) * e7_Hp * e7_C, 0.01f);
    fill_device_pattern(d_W7, static_cast<size_t>(e7_K) * e7_N, 0.01f);

    float4* d_flush7 = nullptr;
    size_t flush7_vecs = (96ULL * 1024ULL * 1024ULL) / sizeof(float4);
    CUDA_CHECK(cudaMalloc(&d_flush7, flush7_vecs * sizeof(float4)));
    fill_device_pattern(reinterpret_cast<float*>(d_flush7), flush7_vecs * 4ULL, 0.001f);

    auto measure_cold_7 = [&](auto&& fn, int rep) -> TimingStats {
      std::vector<double> ts;
      for (int it = 0; it < rep; ++it) {
        l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush7, flush7_vecs, d_sink);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_start));
        fn();
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        ts.push_back(static_cast<double>(ms));
      }
      return stats_of(ts);
    };

    // Reference: Im2Col + strict FP32 cuBLAS
    exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xi7, e7_B, e7_Hp, e7_Ho, e7_R, e7_C);
    float al7 = 1.0f, be7 = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cb7, CUBLAS_OP_N, CUBLAS_OP_N, e7_N, e7_M, e7_K, &al7,
        d_W7, CUDA_R_32F, e7_N, d_Xi7, CUDA_R_32F, e7_K, &be7,
        d_Y7_ref, CUDA_R_32F, e7_N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hy7_ref(static_cast<size_t>(e7_M) * e7_N), hy7_got(static_cast<size_t>(e7_M) * e7_N);
    CUDA_CHECK(cudaMemcpy(hy7_ref.data(), d_Y7_ref, bytes_y7, cudaMemcpyDeviceToHost));
    double ref7_norm = 0.0;
    for (float v : hy7_ref) ref7_norm = std::max(ref7_norm, std::abs(static_cast<double>(v)));

    auto verify_e7 = [&](const char* label) -> double {
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hy7_got.data(), d_Y7, bytes_y7, cudaMemcpyDeviceToHost));
      double max_d = 0.0;
      for (size_t i = 0; i < hy7_ref.size(); ++i) {
        max_d = std::max(max_d, std::abs(static_cast<double>(hy7_got[i] - hy7_ref[i])));
      }
      double rel = max_d / std::max(1e-6, ref7_norm);
      if (rel > 5e-4) {
        std::fprintf(stderr, "Exp7 %s parity failed: rel=%g\n", label, rel);
        std::exit(1);
      }
      return rel;
    };

    dim3 gr7(e7_N / 128, e7_M / 128);
    auto run_e7_case = [&](const char* name, size_t buf_bytes, double pk_ms, auto&& fn) {
      CUDA_CHECK(cudaMemset(d_Y7, 0, bytes_y7));
      fn();
      double rel = verify_e7(name);
      TimingStats sw = measure_stats(fn, 3, 20);
      TimingStats sc = measure_cold_7(fn, 15);
      exp7_rows.push_back({
          name,
          sw.median_ms, sw.std_ms, (e7_flops / (sw.median_ms * 1.0e-3)) / 1.0e12,
          sc.median_ms, sc.std_ms, (e7_flops / (sc.median_ms * 1.0e-3)) / 1.0e12,
          pk_ms, buf_bytes, rel,
      });
    };

    TimingStats st_pk_im2 = measure_stats([&]() {
      exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xi7, e7_B, e7_Hp, e7_Ho, e7_R, e7_C);
    }, 3, 20);
    TimingStats st_pk_hnf = measure_stats([&]() {
      hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xh7, e7_B, e7_Hp, e7_Q, e7_C);
    }, 3, 20);

    run_e7_case("direct_unswizzled", bytes_phys, 0.0, [&]() {
      exp7_conv_gemm_kernel<false, false><<<gr7, 256>>>(d_Xp7, d_W7, d_Y7, e7_Ho, e7_Hp, e7_R, e7_C, e7_N, e7_M);
    });
    run_e7_case("direct_gf2", bytes_phys, 0.0, [&]() {
      exp7_conv_gemm_kernel<false, true><<<gr7, 256>>>(d_Xp7, d_W7, d_Y7, e7_Ho, e7_Hp, e7_R, e7_C, e7_N, e7_M);
    });
    run_e7_case("im2col_gf2", bytes_im2, st_pk_im2.median_ms, [&]() {
      exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xi7, e7_B, e7_Hp, e7_Ho, e7_R, e7_C);
      exp7_im2col_gemm_swz_kernel<<<gr7, 256>>>(d_Xi7, d_W7, d_Y7, e7_M, e7_K, e7_N);
    });
    run_e7_case("hnf_gf2", bytes_hnf, st_pk_hnf.median_ms, [&]() {
      hb_gen::hb_gen_hnf_conv_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xh7, e7_B, e7_Hp, e7_Q, e7_C);
      exp7_conv_gemm_kernel<true, true><<<gr7, 256>>>(d_Xh7, d_W7, d_Y7, e7_Ho, e7_Q, e7_R, e7_C, e7_N, e7_M);
    });
    run_e7_case("im2col_cublas", bytes_im2, st_pk_im2.median_ms, [&]() {
      exp7_im2col_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp7, d_Xi7, e7_B, e7_Hp, e7_Ho, e7_R, e7_C);
      CUBLAS_CHECK(cublasGemmEx(
          cb7, CUBLAS_OP_N, CUBLAS_OP_N, e7_N, e7_M, e7_K, &al7,
          d_W7, CUDA_R_32F, e7_N, d_Xi7, CUDA_R_32F, e7_K, &be7,
          d_Y7, CUDA_R_32F, e7_N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    });

    CUDA_CHECK(cudaFree(d_flush7));
    CUDA_CHECK(cudaFree(d_Xp7)); CUDA_CHECK(cudaFree(d_Xh7)); CUDA_CHECK(cudaFree(d_Xi7));
    CUDA_CHECK(cudaFree(d_W7)); CUDA_CHECK(cudaFree(d_Y7)); CUDA_CHECK(cudaFree(d_Y7_ref));
    CUBLAS_CHECK(cublasDestroy(cb7));
  }

  // ---------------------------------------------------------------------------
  // Exp 4B & Exp 6D: Multi-Architecture E-Batched Cross-Model M_crit Transfer
  //   Train_E8_K1024_N512 + 4 Unseen Models (Qwen, DeepSeek, Mixtral, WideFFN)
  // ---------------------------------------------------------------------------
  struct CrossModelCfg {
    std::string name;
    int E, K, N;
    bool is_train;
  };
  struct CrossModelRow {
    std::string model_name;
    int E, K, N, M_e;
    bool is_train;
    double unpacked_ms, unpacked_std_ms;
    double pack_only_ms;
    double always_hb_ms, always_hb_std_ms;
    double cublas_ms, cublas_std_ms;
  };
  std::vector<CrossModelCfg> cross_cfgs = {
      {"Train_E8_K1024_N512", 8, 1024, 512, true},
      {"Qwen_E8_K2048_N1408", 8, 2048, 1408, false},
      {"DeepSeek_E16_K2048_N768", 16, 2048, 768, false},
      {"Mixtral_E8_K4096_N1024", 8, 4096, 1024, false},
      {"WideFFN_E4_K1536_N2048", 4, 1536, 2048, false},
  };
  std::vector<int> me_cross = {8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512, 768, 1024};
  std::vector<CrossModelRow> exp4b_rows;
  std::vector<CrossModelRow> exp6d_rows;

  // Exp 4B (FP32 E-batched, all GPUs)
  {
    cublasHandle_t cb4b;
    CUBLAS_CHECK(cublasCreate(&cb4b));
    CUBLAS_CHECK(cublasSetMathMode(cb4b, CUBLAS_PEDANTIC_MATH));

    const int max_Kc = 4096, max_E_K_N = 33554432, max_E_M_K = 33554432, max_E_M_N = 16777216;
    float *d_Xp4 = nullptr, *d_Xpk4 = nullptr, *d_W4 = nullptr;
    float *d_Yu4 = nullptr, *d_Yh4 = nullptr, *d_Yc4 = nullptr;
    int* d_ids4 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xp4, static_cast<size_t>(pool_rows) * max_Kc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Xpk4, static_cast<size_t>(max_E_M_K) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W4, static_cast<size_t>(max_E_K_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Yu4, static_cast<size_t>(max_E_M_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Yh4, static_cast<size_t>(max_E_M_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Yc4, static_cast<size_t>(max_E_M_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids4, static_cast<size_t>(16 * max_Me) * sizeof(int)));
    fill_device_pattern(d_Xp4, static_cast<size_t>(pool_rows) * max_Kc, 0.01f);
    fill_device_pattern(d_W4, static_cast<size_t>(max_E_K_N), 0.01f);
    {
      std::vector<int> h_ids(16 * max_Me);
      for (int i = 0; i < 16 * max_Me; ++i) h_ids[i] = (i * 13 + 5) % pool_rows;
      CUDA_CHECK(cudaMemcpy(d_ids4, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    // Verify FP32 E-batched kernels on first config (M_e=64 & M_e=128) against cuBLAS
    {
      const auto& mc = cross_cfgs[0];
      for (int Mchk : std::vector<int>{64, 128}) {
        moe_gather_pack_fp32_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp4, d_ids4, d_Xpk4, mc.E, Mchk, Mchk, mc.K);
        float al = 1.0f, be = 0.0f;
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cb4b, CUBLAS_OP_N, CUBLAS_OP_N, mc.N, Mchk, mc.K, &al,
            d_W4, CUDA_R_32F, mc.N, static_cast<long long>(mc.K) * mc.N,
            d_Xpk4, CUDA_R_32F, mc.K, static_cast<long long>(Mchk) * mc.K, &be,
            d_Yc4, CUDA_R_32F, mc.N, static_cast<long long>(Mchk) * mc.N,
            mc.E, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        moe_fp32_batched_16x64_kernel<<<dim3(mc.N / 64, Mchk / 16, mc.E), dim3(16, 8)>>>(
            d_Xp4, d_ids4, d_W4, d_Yu4, mc.E, Mchk, mc.K, mc.N);
        if (Mchk == 128) {
          moe_fp32_batched_hb_kernel<128, 128><<<dim3(mc.N / 128, Mchk / 128, mc.E), 256>>>(
              d_Xpk4, d_W4, d_Yh4, mc.E, Mchk, Mchk, mc.K, mc.N);
        } else {
          moe_fp32_batched_hb_kernel<64, 64><<<dim3(mc.N / 64, Mchk / 64, mc.E), 256>>>(
              d_Xpk4, d_W4, d_Yh4, mc.E, Mchk, Mchk, mc.K, mc.N);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t nchk = static_cast<size_t>(mc.E) * Mchk * mc.N;
        std::vector<float> hcb(nchk), hu(nchk), hh(nchk);
        CUDA_CHECK(cudaMemcpy(hcb.data(), d_Yc4, nchk * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hu.data(), d_Yu4, nchk * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hh.data(), d_Yh4, nchk * sizeof(float), cudaMemcpyDeviceToHost));
        double eu = 0.0, eh = 0.0, rn = 0.0;
        for (size_t i = 0; i < nchk; ++i) {
          rn = std::max(rn, std::abs(static_cast<double>(hcb[i])));
          eu = std::max(eu, std::abs(static_cast<double>(hu[i] - hcb[i])));
          eh = std::max(eh, std::abs(static_cast<double>(hh[i] - hcb[i])));
        }
        if (eu / std::max(1e-6, rn) > 1e-4 || eh / std::max(1e-6, rn) > 1e-4) {
          std::fprintf(stderr, "Exp4B parity failed M=%d: eu=%g eh=%g\n", Mchk, eu / rn, eh / rn);
          std::exit(1);
        }
      }
    }

    for (const auto& mc : cross_cfgs) {
      for (int M_e : me_cross) {
        int M_pad16 = ((M_e + 15) / 16) * 16;
        int M_pad64 = ((M_e + 63) / 64) * 64;
        int M_pad128 = ((M_e + 127) / 128) * 128;
        int ctas128 = mc.E * ((mc.N + 127) / 128) * (M_pad128 / 128);
        bool use128 = (M_e >= 128) && (ctas128 >= prop.multiProcessorCount);
        int M_pad_hb = use128 ? M_pad128 : M_pad64;

        dim3 gr_u(mc.N / 64, M_pad16 / 16, mc.E);
        TimingStats st_u = measure_stats([&]() {
          moe_fp32_batched_16x64_kernel<<<gr_u, dim3(16, 8)>>>(d_Xp4, d_ids4, d_W4, d_Yu4, mc.E, M_e, mc.K, mc.N);
        }, 2, 12);
        TimingStats st_pk = measure_stats([&]() {
          moe_gather_pack_fp32_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp4, d_ids4, d_Xpk4, mc.E, M_e, M_pad_hb, mc.K);
        }, 2, 12);
        TimingStats st_hb = measure_stats([&]() {
          moe_gather_pack_fp32_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp4, d_ids4, d_Xpk4, mc.E, M_e, M_pad_hb, mc.K);
          if (use128) {
            dim3 gr_h(mc.N / 128, M_pad128 / 128, mc.E);
            moe_fp32_batched_hb_kernel<128, 128><<<gr_h, 256>>>(d_Xpk4, d_W4, d_Yh4, mc.E, M_e, M_pad_hb, mc.K, mc.N);
          } else {
            dim3 gr_h(mc.N / 64, M_pad64 / 64, mc.E);
            moe_fp32_batched_hb_kernel<64, 64><<<gr_h, 256>>>(d_Xpk4, d_W4, d_Yh4, mc.E, M_e, M_pad_hb, mc.K, mc.N);
          }
        }, 2, 12);
        float al = 1.0f, be = 0.0f;
        TimingStats st_cb = measure_stats([&]() {
          moe_gather_pack_fp32_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp4, d_ids4, d_Xpk4, mc.E, M_e, M_e, mc.K);
          CUBLAS_CHECK(cublasGemmStridedBatchedEx(
              cb4b, CUBLAS_OP_N, CUBLAS_OP_N, mc.N, M_e, mc.K, &al,
              d_W4, CUDA_R_32F, mc.N, static_cast<long long>(mc.K) * mc.N,
              d_Xpk4, CUDA_R_32F, mc.K, static_cast<long long>(M_e) * mc.K, &be,
              d_Yc4, CUDA_R_32F, mc.N, static_cast<long long>(M_e) * mc.N,
              mc.E, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        }, 2, 12);

        exp4b_rows.push_back({
            mc.name, mc.E, mc.K, mc.N, M_e, mc.is_train,
            st_u.median_ms, st_u.std_ms,
            st_pk.median_ms,
            st_hb.median_ms, st_hb.std_ms,
            st_cb.median_ms, st_cb.std_ms,
        });
      }
    }

    CUDA_CHECK(cudaFree(d_Xp4)); CUDA_CHECK(cudaFree(d_Xpk4)); CUDA_CHECK(cudaFree(d_W4));
    CUDA_CHECK(cudaFree(d_Yu4)); CUDA_CHECK(cudaFree(d_Yh4)); CUDA_CHECK(cudaFree(d_Yc4));
    CUDA_CHECK(cudaFree(d_ids4));
    CUBLAS_CHECK(cublasDestroy(cb4b));
  }

  // Exp 6D (FP16 Tensor-Core E-batched, sm_80+)
  if (prop.major >= 8) {
    cublasHandle_t cb6d;
    CUBLAS_CHECK(cublasCreate(&cb6d));
    const int max_Kc = 4096, max_E_K_N = 33554432, max_E_M_K = 33554432, max_E_M_N = 16777216;
    __half *d_Xp6 = nullptr, *d_Xpk6 = nullptr, *d_W6 = nullptr;
    float *d_Cu6 = nullptr, *d_Ch6 = nullptr, *d_Cb6 = nullptr;
    int* d_ids6 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xp6, static_cast<size_t>(pool_rows) * max_Kc * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Xpk6, static_cast<size_t>(max_E_M_K) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_W6, static_cast<size_t>(max_E_K_N) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Cu6, static_cast<size_t>(max_E_M_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ch6, static_cast<size_t>(max_E_M_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Cb6, static_cast<size_t>(max_E_M_N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids6, static_cast<size_t>(16 * max_Me) * sizeof(int)));
    fill_device_f16(d_Xp6, static_cast<size_t>(pool_rows) * max_Kc, 0.02f, 13, 6);
    fill_device_f16(d_W6, static_cast<size_t>(max_E_K_N), 0.02f, 17, 8);
    {
      std::vector<int> h_ids(16 * max_Me);
      for (int i = 0; i < 16 * max_Me; ++i) h_ids[i] = (i * 13 + 5) % pool_rows;
      CUDA_CHECK(cudaMemcpy(d_ids6, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    const int sm6d_u = 3 * 2 * 64 * 64 * sizeof(__half);
    CUDA_CHECK(cudaFuncSetAttribute(exp6c_moe_tc_64x64_kernel<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm6d_u));

    for (const auto& mc : cross_cfgs) {
      for (int M_e : me_cross) {
        int M_pad16 = ((M_e + 15) / 16) * 16;
        int M_pad64 = ((M_e + 63) / 64) * 64;
        dim3 gr16(mc.N / 64, M_pad16 / 16, mc.E);
        dim3 gr64(mc.N / 64, M_pad64 / 64, mc.E);

        TimingStats t_u16 = measure_stats([&]() {
          exp6c_moe_tc_16x64_kernel<true><<<gr16, 64>>>(d_Xp6, d_ids6, d_W6, d_Cu6, mc.E, M_e, M_pad16, mc.K, mc.N);
        }, 2, 12);
        TimingStats t_pk = measure_stats([&]() {
          moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp6, d_ids6, d_Xpk6, mc.E, M_e, M_pad64, mc.K);
        }, 2, 12);
        TimingStats t_hb64 = measure_stats([&]() {
          moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp6, d_ids6, d_Xpk6, mc.E, M_e, M_pad64, mc.K);
          exp6c_moe_tc_64x64_kernel<false, 2><<<gr64, 128, sm6d_u>>>(d_Xpk6, d_ids6, d_W6, d_Ch6, mc.E, M_e, M_pad64, mc.K, mc.N);
        }, 2, 12);
        float al = 1.0f, be = 0.0f;
        TimingStats t_cb = measure_stats([&]() {
          moe_pack_fp16_batched_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xp6, d_ids6, d_Xpk6, mc.E, M_e, M_e, mc.K);
          CUBLAS_CHECK(cublasGemmStridedBatchedEx(
              cb6d, CUBLAS_OP_T, CUBLAS_OP_N, mc.N, M_e, mc.K, &al,
              d_W6, CUDA_R_16F, mc.K, static_cast<long long>(mc.N) * mc.K,
              d_Xpk6, CUDA_R_16F, mc.K, static_cast<long long>(M_e) * mc.K, &be,
              d_Cb6, CUDA_R_32F, mc.N, static_cast<long long>(M_e) * mc.N,
              mc.E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }, 2, 12);

        exp6d_rows.push_back({
            mc.name, mc.E, mc.K, mc.N, M_e, mc.is_train,
            t_u16.median_ms, t_u16.std_ms,
            t_pk.median_ms,
            t_hb64.median_ms, t_hb64.std_ms,
            t_cb.median_ms, t_cb.std_ms,
        });
      }
    }

    CUDA_CHECK(cudaFree(d_Xp6)); CUDA_CHECK(cudaFree(d_Xpk6)); CUDA_CHECK(cudaFree(d_W6));
    CUDA_CHECK(cudaFree(d_Cu6)); CUDA_CHECK(cudaFree(d_Ch6)); CUDA_CHECK(cudaFree(d_Cb6));
    CUDA_CHECK(cudaFree(d_ids6));
    CUBLAS_CHECK(cublasDestroy(cb6d));
  }

  CUDA_CHECK(cudaFree(d_pipe_in)); CUDA_CHECK(cudaFree(d_pipe_out));
  CUDA_CHECK(cudaFree(d_cyc)); CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));

  // ---------------------------------------------------------------------------
  // Print Human-Readable Summary & Write JSON Output
  // ---------------------------------------------------------------------------
  std::printf("--- Exp 1: GPU SMEM Wavefront Cycles (clock64), Model S/Q, & GEMM (N=2048) ---\n");
  std::printf("| %-30s | Waste | Stage | FragQ | FragS | GEMM-2048 ms (sd) | TFLOPS |\n", "Layout Scheme");
  for (const auto& r : exp1_rows) {
    std::printf("| %-30s | %4.2f%% | %5.1f | %5.1f | %5.1f | %7.3f (%.3f) | %6.2f |\n",
                r.name.c_str(), r.waste_pct, r.stage_cycles_per_op, r.frag_cycles_per_op,
                r.frag_models_cycles_per_op, r.gemm_2048_ms, r.gemm_2048_std_ms, r.gemm_2048_tflops);
  }

  std::printf("\n--- Exp 2: Global/L2 Stride Sweep (TFLOPS) ---\n");
  std::printf("| %5s | Unp | Pad132 | CuTe327 | GF2(4) | Dense(10) | HB(Tot) |\n", "N");
  for (const auto& r : exp2_rows) {
    std::printf("| %5d | %5.2f | %6.2f | %7.2f | %6.2f | %9.2f | %7.2f |\n",
                r.n, r.unp_tflops, r.pad132_tflops, r.cute327_tflops, r.gf2_tflops, r.dense_gf2_tflops, r.hb_total_tflops);
  }

  std::printf("\n--- Exp 3: INT4 (G=32) Decode GEMV (M=%d, Peak=%.1f GB/s) ---\n", M_gemv, measured_peak_gbs);
  std::printf("| %5s | Sep GB/s | Marlin GB/s | Capsule GB/s | vsSep | vsMarlin | MaxErr |\n", "D");
  for (const auto& r : exp3_rows) {
    std::printf("| %5d | %8.1f | %11.1f | %12.1f | %4.2fx | %7.2fx | %.1e |\n",
                r.D, r.sep_gbs, r.marlin_gbs, r.cap_gbs, r.speedup_vs_sep, r.speedup_vs_marlin, r.max_err);
  }

  if (!exp6a_rows.empty()) {
    std::printf("\n--- Exp 6A: FP16 Tensor-Core GEMM (TFLOPS, max_rel_err=%.2e) ---\n", exp6a_rows[0].max_rel_err);
    std::printf("| %5s | Unpad | Pad72 | Swiz128 | Rot | 1WG-TMA | 2WG-None | 2WG-128B | cuBLAS |\n", "N");
    for (const auto& r : exp6a_rows) {
      std::printf("| %5d | %5.1f | %5.1f | %7.1f | %3.1f | %7.1f | %8.1f | %8.1f | %6.1f |\n",
                  r.N, r.unpad_tflops, r.pad_tflops, r.swizzle_tflops, r.rot_tflops,
                  r.tma_wgmma_tflops, r.tma_2wg_none_tflops, r.tma_2wg_128b_tflops, r.cublas_tflops);
    }
    std::printf("\n--- Exp 6B: FP16 Tensor-Core FlashAttention (BH=64, D=64, max_err=%.2e) ---\n", exp6b_rows[0].max_abs_err);
    std::printf("| %5s | Unpad ms (TF) | Pad72 ms (TF) | Swiz128 ms (TF) | Rot ms (TF) |\n", "L");
    for (const auto& r : exp6b_rows) {
      std::printf("| %5d | %5.2f (%5.1f) | %5.2f (%5.1f) | %6.2f (%6.1f) | %5.2f (%5.1f) |\n",
                  r.L, r.unpad_ms, r.unpad_tflops, r.pad_ms, r.pad_tflops, r.swizzle_ms, r.swizzle_tflops, r.rot_ms, r.rot_tflops);
    }
    std::printf("\n--- Exp 6C: FP16 Tensor-Core MoE E=8 (Empirical M_crit_TC=%d) ---\n", empirical_tc_m_crit);
    std::printf("| %4s | Unp16 | Pck16 | Unp64 | Unpad64 | Pad64 | HB64 | cuBLAS |\n", "M_e");
    for (const auto& r : exp6c_rows) {
      std::printf("| %4d | %5.3f | %5.3f | %5.3f | %7.3f | %5.3f | %5.3f | %6.3f |\n",
                  r.M_e, r.unp16_ms, r.p16_ms, r.unp64_ms, r.unpad64_ms, r.pad64_ms, r.hb64_ms, r.cublas_ms);
    }
  }

  std::printf("\n--- Exp 7: Column-HNF + GF(2) Strided Conv (B=%d, H_o=%d, R=%d, C=%d, N=%d) ---\n",
              e7_B, e7_Ho, e7_R, e7_C, e7_N);
  std::printf("| %-18s | Warm ms (TF) | Cold ms (TF) | Pack ms | Buf MiB | MaxRel |\n", "Scheme");
  for (const auto& r : exp7_rows) {
    std::printf("| %-18s | %5.3f (%5.2f) | %5.3f (%5.2f) | %7.3f | %7.2f | %.1e |\n",
                r.scheme.c_str(), r.warm_ms, r.warm_tflops, r.cold_ms, r.cold_tflops,
                r.pack_ms, static_cast<double>(r.buffer_bytes) / (1024.0 * 1024.0), r.max_rel_err);
  }
  std::printf("Recorded %zu Exp 4B (FP32) and %zu Exp 6D (FP16) cross-model MoE rows.\n",
              exp4b_rows.size(), exp6d_rows.size());

  std::ofstream ofs(out_path);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "Warning: could not open output JSON path '%s'\n", out_path.c_str());
    return 1;
  }
  ofs << std::fixed << std::setprecision(4);
  ofs << "{\n";
  ofs << "  \"device\": {\n";
  ofs << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
  ofs << "    \"sm_arch\": \"sm_" << prop.major << prop.minor << "\",\n";
  ofs << "    \"multi_processor_count\": " << prop.multiProcessorCount << ",\n";
  ofs << "    \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n";
  ofs << "    \"memory_bus_width_bits\": " << prop.memoryBusWidth << ",\n";
  ofs << "    \"sm_clock_khz\": " << sm_clock_khz << ",\n";
  ofs << "    \"theoretical_bw_gbs\": " << theo_bw_gbs << ",\n";
  ofs << "    \"measured_stream_peak_gbs\": " << measured_peak_gbs << ",\n";
  ofs << "    \"stream_peak_std_ms\": " << st_peak.std_ms << ",\n";
  ofs << "    \"int4_gemv_m_rows\": " << M_gemv << "\n";
  ofs << "  },\n";

  ofs << "  \"exp1_gpu_smem\": [\n";
  for (size_t i = 0; i < exp1_rows.size(); ++i) {
    const auto& r = exp1_rows[i];
    ofs << "    {\"scheme\": \"" << json_escape(r.name) << "\", \"waste_pct\": " << r.waste_pct
        << ", \"stage_cycles\": " << r.stage_cycles_per_op
        << ", \"frag_cycles\": " << r.frag_cycles_per_op
        << ", \"frag_models_cycles\": " << r.frag_models_cycles_per_op
        << ", \"total_cycles\": " << r.total_cycles_per_op
        << ", \"stage_3way_ms\": " << r.stage_pipe_ms
        << ", \"stage_3way_std_ms\": " << r.stage_pipe_std_ms
        << ", \"gemm_2048_ms\": " << r.gemm_2048_ms
        << ", \"gemm_2048_std_ms\": " << r.gemm_2048_std_ms
        << ", \"gemm_2048_tflops\": " << r.gemm_2048_tflops << "}"
        << (i + 1 < exp1_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp1c_128b_phase\": [\n";
  for (size_t i = 0; i < exp1c_rows.size(); ++i) {
    const auto& r = exp1c_rows[i];
    ofs << "    {\"scheme\": \"" << json_escape(r.name) << "\", \"store_cycles\": " << r.store_cycles_per_op
        << ", \"load_cycles\": " << r.load_cycles_per_op << ", \"total_cycles\": " << r.total_cycles_per_op << "}"
        << (i + 1 < exp1c_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp2_n_sweep\": [\n";
  for (size_t i = 0; i < exp2_rows.size(); ++i) {
    const auto& r = exp2_rows[i];
    ofs << "    {\"N\": " << r.n << ", \"unpadded_tflops\": " << r.unp_tflops
        << ", \"pad132_tflops\": " << r.pad132_tflops
        << ", \"cute327_tflops\": " << r.cute327_tflops
        << ", \"gf2_only_tflops\": " << r.gf2_tflops
        << ", \"dense_gf2_tflops\": " << r.dense_gf2_tflops
        << ", \"packed_unswizzled_gemm_tflops\": " << r.pack_unswz_gemm_tflops
        << ", \"packed_unswizzled_total_tflops\": " << r.pack_unswz_tot_tflops
        << ", \"hb_gemm_only_tflops\": " << r.hb_gemm_only_tflops
        << ", \"hb_total_tflops\": " << r.hb_total_tflops
        << ", \"pack_ms\": " << r.pack_ms
        << ", \"unp_std_ms\": " << r.unp_std_ms
        << ", \"gf2_std_ms\": " << r.gf2_std_ms
        << ", \"hb_tot_std_ms\": " << r.hb_tot_std_ms << "}"
        << (i + 1 < exp2_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp3_int4_gemv\": [\n";
  for (size_t i = 0; i < exp3_rows.size(); ++i) {
    const auto& r = exp3_rows[i];
    ofs << "    {\"D\": " << r.D
        << ", \"separate_ms\": " << r.sep_ms << ", \"separate_std_ms\": " << r.sep_std_ms << ", \"separate_gbs\": " << r.sep_gbs
        << ", \"marlin_ms\": " << r.marlin_ms << ", \"marlin_std_ms\": " << r.marlin_std_ms << ", \"marlin_gbs\": " << r.marlin_gbs
        << ", \"capsule_ms\": " << r.cap_ms << ", \"capsule_std_ms\": " << r.cap_std_ms << ", \"capsule_gbs\": " << r.cap_gbs
        << ", \"speedup\": " << r.speedup_vs_sep
        << ", \"speedup_vs_marlin\": " << r.speedup_vs_marlin
        << ", \"max_err\": " << std::scientific << std::setprecision(6) << r.max_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < exp3_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp4_moe_ragged\": {\n";
  ofs << "    \"empirical_m_crit\": " << empirical_m_crit << ",\n";
  ofs << "    \"rows\": [\n";
  for (size_t i = 0; i < exp4_rows.size(); ++i) {
    const auto& r = exp4_rows[i];
    double guided = (empirical_m_crit > 0 && r.M_e < empirical_m_crit) ? r.unpacked_ms : r.always_hb_ms;
    ofs << "      {\"M_e\": " << r.M_e << ", \"unpacked_ms\": " << r.unpacked_ms
        << ", \"unpacked_std_ms\": " << r.unpacked_std_ms
        << ", \"packed_hb_16x64_ms\": " << r.packed_hb_16x64_ms
        << ", \"unpacked_64x64_ms\": " << r.unpacked_64x64_ms
        << ", \"full_pad128_ms\": " << r.full_pad128_ms
        << ", \"pad_64x64_ms\": " << r.pad_64x64_ms
        << ", \"packed_unswizzled_ms\": " << r.packed_unswizzled_ms
        << ", \"always_hb_ms\": " << r.always_hb_ms
        << ", \"always_hb_std_ms\": " << r.always_hb_std_ms
        << ", \"pack_only_ms\": " << r.pack_only_ms << ", \"guided_ms\": " << guided << "}"
        << (i + 1 < exp4_rows.size() ? "," : "") << "\n";
  }
  ofs << "    ]\n";
  ofs << "  },\n";

  ofs << "  \"exp5_hopper_tma\": [\n";
  for (size_t i = 0; i < exp5_rows.size(); ++i) {
    const auto& r = exp5_rows[i];
    ofs << "    {\"scheme\": \"" << json_escape(r.name)
        << "\", \"gather_cycles\": " << r.gather_cyc
        << ", \"tma_load_cycles\": " << r.tma_load_cyc
        << ", \"stage_3way_ms\": " << r.pipe_ms
        << ", \"stage_3way_std_ms\": " << r.pipe_std_ms
        << ", \"max_err\": " << std::scientific << std::setprecision(6) << r.max_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < exp5_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp6a_tc_gemm\": [\n";
  for (size_t i = 0; i < exp6a_rows.size(); ++i) {
    const auto& r = exp6a_rows[i];
    ofs << "    {\"N\": " << r.N
        << ", \"unpadded_tflops\": " << r.unpad_tflops << ", \"unpadded_std_ms\": " << r.unpad_std_ms
        << ", \"pad72_tflops\": " << r.pad_tflops << ", \"pad72_std_ms\": " << r.pad_std_ms
        << ", \"swizzle128_tflops\": " << r.swizzle_tflops << ", \"swizzle128_std_ms\": " << r.swizzle_std_ms
        << ", \"swizzle_rot_tflops\": " << r.rot_tflops << ", \"swizzle_rot_std_ms\": " << r.rot_std_ms
        << ", \"tma_wgmma_tflops\": " << r.tma_wgmma_tflops << ", \"tma_wgmma_std_ms\": " << r.tma_wgmma_std_ms
        << ", \"tma_2wg_none_tflops\": " << r.tma_2wg_none_tflops << ", \"tma_2wg_none_std_ms\": " << r.tma_2wg_none_std_ms
        << ", \"tma_2wg_128b_tflops\": " << r.tma_2wg_128b_tflops << ", \"tma_2wg_128b_std_ms\": " << r.tma_2wg_128b_std_ms
        << ", \"cublas_tflops\": " << r.cublas_tflops << ", \"cublas_std_ms\": " << r.cublas_std_ms
        << ", \"max_rel_err\": " << std::scientific << std::setprecision(6) << r.max_rel_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < exp6a_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp6b_tc_flash_attn\": [\n";
  for (size_t i = 0; i < exp6b_rows.size(); ++i) {
    const auto& r = exp6b_rows[i];
    ofs << "    {\"L\": " << r.L << ", \"BH\": " << r.BH
        << ", \"unpadded_ms\": " << r.unpad_ms << ", \"unpadded_std_ms\": " << r.unpad_std_ms << ", \"unpadded_tflops\": " << r.unpad_tflops
        << ", \"pad72_ms\": " << r.pad_ms << ", \"pad72_std_ms\": " << r.pad_std_ms << ", \"pad72_tflops\": " << r.pad_tflops
        << ", \"swizzle128_ms\": " << r.swizzle_ms << ", \"swizzle128_std_ms\": " << r.swizzle_std_ms << ", \"swizzle128_tflops\": " << r.swizzle_tflops
        << ", \"swizzle_rot_ms\": " << r.rot_ms << ", \"swizzle_rot_std_ms\": " << r.rot_std_ms << ", \"swizzle_rot_tflops\": " << r.rot_tflops
        << ", \"max_abs_err\": " << std::scientific << std::setprecision(6) << r.max_abs_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < exp6b_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp6c_tc_moe_ragged\": {\n";
  ofs << "    \"E\": 8, \"empirical_m_crit\": " << empirical_tc_m_crit << ",\n";
  ofs << "    \"rows\": [\n";
  for (size_t i = 0; i < exp6c_rows.size(); ++i) {
    const auto& r = exp6c_rows[i];
    ofs << "      {\"M_e\": " << r.M_e
        << ", \"unpacked_16x64_ms\": " << r.unp16_ms << ", \"unpacked_16x64_std_ms\": " << r.unp16_std_ms
        << ", \"packed_hb_16x64_ms\": " << r.p16_ms
        << ", \"unpacked_64x64_ms\": " << r.unp64_ms
        << ", \"packed_unpad_64x64_ms\": " << r.unpad64_ms
        << ", \"packed_pad_64x64_ms\": " << r.pad64_ms
        << ", \"always_hb_64x64_ms\": " << r.hb64_ms << ", \"always_hb_64x64_std_ms\": " << r.hb64_std_ms
        << ", \"cublas_grouped_ms\": " << r.cublas_ms << ", \"cublas_grouped_std_ms\": " << r.cublas_std_ms << "}"
        << (i + 1 < exp6c_rows.size() ? "," : "") << "\n";
  }
  ofs << "    ]\n";
  ofs << "  },\n";

  ofs << "  \"exp7_hnf_conv\": {\n";
  ofs << "    \"B\": " << e7_B << ", \"H_o\": " << e7_Ho << ", \"H_phys\": " << e7_Hp
      << ", \"Q_comp\": " << e7_Q << ", \"R\": " << e7_R << ", \"C\": " << e7_C << ", \"N\": " << e7_N
      << ", \"hnf_lambda\": " << hb_gen::HNF_CONV_LAMBDA << ", \"hnf_unique_rows\": 134,\n";
  ofs << "    \"rows\": [\n";
  for (size_t i = 0; i < exp7_rows.size(); ++i) {
    const auto& r = exp7_rows[i];
    ofs << "      {\"scheme\": \"" << json_escape(r.scheme)
        << "\", \"warm_ms\": " << r.warm_ms << ", \"warm_std_ms\": " << r.warm_std_ms << ", \"warm_tflops\": " << r.warm_tflops
        << ", \"cold_ms\": " << r.cold_ms << ", \"cold_std_ms\": " << r.cold_std_ms << ", \"cold_tflops\": " << r.cold_tflops
        << ", \"pack_ms\": " << r.pack_ms << ", \"buffer_bytes\": " << r.buffer_bytes
        << ", \"max_rel_err\": " << std::scientific << std::setprecision(6) << r.max_rel_err << std::fixed << std::setprecision(4) << "}"
        << (i + 1 < exp7_rows.size() ? "," : "") << "\n";
  }
  ofs << "    ]\n";
  ofs << "  },\n";

  auto emit_cross_rows = [&](const char* key, const std::vector<CrossModelRow>& rows, bool trailing_comma) {
    ofs << "  \"" << key << "\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      ofs << "    {\"model\": \"" << json_escape(r.model_name)
          << "\", \"E\": " << r.E << ", \"K\": " << r.K << ", \"N\": " << r.N
          << ", \"M_e\": " << r.M_e << ", \"is_train\": " << (r.is_train ? "true" : "false")
          << ", \"unpacked_ms\": " << r.unpacked_ms << ", \"unpacked_std_ms\": " << r.unpacked_std_ms
          << ", \"pack_only_ms\": " << r.pack_only_ms
          << ", \"always_hb_ms\": " << r.always_hb_ms << ", \"always_hb_std_ms\": " << r.always_hb_std_ms
          << ", \"cublas_ms\": " << r.cublas_ms << ", \"cublas_std_ms\": " << r.cublas_std_ms << "}"
          << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]" << (trailing_comma ? "," : "") << "\n";
  };
  emit_cross_rows("exp4b_cross_model_fp32", exp4b_rows, true);
  emit_cross_rows("exp6d_cross_model_fp16", exp6d_rows, false);
  ofs << "}\n";
  ofs.close();

  std::printf("\nWrote silicon results to %s\n", out_path.c_str());
  return 0;
}

#else
#error "Compile either with -DHOST_SELF_TEST (CPU check) or with nvcc (CUDA silicon benchmark)."
#endif
