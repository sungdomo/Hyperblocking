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
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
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

// =============================================================================
// Experiment 1A: Single-Warp clock64() SMEM Serialization Cycles (Table 3)
// =============================================================================
//   SCHEME 0: Unpadded (ld=128)
//   SCHEME 1: Odd-Pad (ld=129, scalar)
//   SCHEME 2: Aligned Pad (ld=132)
//   SCHEME 3: GF(2) Intra-Swizzle Only
//   SCHEME 4: Full Hyperblocking (GF(2)+Rot)
//   SCHEME 5: CuTe Swizzle<3,2,3> (ld=128)

template <int SCHEME>
__global__ void exp1a_smem_cycles_kernel(unsigned long long* out_cycles, float* out_sink, int reps) {
  __shared__ float smem[32 * 132];
  const int lane = threadIdx.x & 31;
  const int ld = (SCHEME == 1) ? 129 : ((SCHEME == 2) ? 132 : 128);
  constexpr bool IS_GF2 = (SCHEME == 3 || SCHEME == 4);
  constexpr bool IS_CUTE = (SCHEME == 5);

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
    else if constexpr (IS_CUTE) off = hb::smem_idx_cute323(k, m, ld);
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
    else if constexpr (IS_CUTE) m_col[p] = hb::pre_cute323_m(m);
    else m_col[p] = m;
  }

  // 1. Measure transposed A_stage stores: 16 back-to-back stores per iteration
  unsigned long long t0 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        int col_st = IS_CUTE ? (m_col[p] ^ ((q & 1) << 4)) : m_col[p];
        st_shared_f32(&smem[(4 * k4 + q) * ld + col_st], vals[q]);
      }
    }
  }
  __syncwarp();
  unsigned long long t1 = clock64();

  // Precompute loop-invariant base m-column for fragment loads
  const int m_base = 8 * lm;
  const int m_swz = IS_GF2 ? hb::pre_swizzle_m(m_base) : (IS_CUTE ? hb::pre_cute323_m(m_base) : m_base);

  // 2. Measure A_frag loads: 32 fragment loads across k=0..31 per iteration
  unsigned long long t2 = clock64();
  for (int it = 0; it < reps; ++it) {
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int col_kg = IS_GF2 ? (m_swz ^ (kg << 2)) : m_swz;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        const int col = IS_CUTE ? (col_kg ^ ((q & 1) << 4)) : col_kg;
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
  constexpr bool IS_CUTE = (SCHEME == 5);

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
  const int wm_swz0 = IS_GF2 ? hb::pre_swizzle_m(wm_off) : (IS_CUTE ? hb::pre_cute323_m(wm_off) : wm_off);
  const int wm_swz1 = IS_GF2 ? hb::pre_swizzle_m(wm_off + 4) : (IS_CUTE ? hb::pre_cute323_m(wm_off + 4) : (wm_off + 4));
  const int wn_swz0 = IS_GF2 ? hb::pre_swizzle_m(wn_off) : (IS_CUTE ? hb::pre_cute323_m(wn_off) : wn_off);
  const int wn_swz1 = IS_GF2 ? hb::pre_swizzle_m(wn_off + 4) : (IS_CUTE ? hb::pre_cute323_m(wn_off + 4) : (wn_off + 4));
  const int a_k_xor = ((a_load_k >> 2) & 7) << 2;
  const int b_n_swz = IS_GF2 ? hb::pre_swizzle_m(b_load_n) : (IS_CUTE ? hb::pre_cute323_m(b_load_n) : b_load_n);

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
        int m_base_a = IS_GF2 ? (hb::pre_swizzle_m(m_loc) ^ a_k_xor)
                              : (IS_CUTE ? hb::pre_cute323_m(m_loc) : m_loc);
        float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          int m_col = IS_CUTE ? (m_base_a ^ ((q & 1) << 4)) : m_base_a;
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
        int m_base_a = IS_GF2 ? (hb::pre_swizzle_m(m_loc) ^ a_k_xor)
                              : (IS_CUTE ? hb::pre_cute323_m(m_loc) : m_loc);
        float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          int m_col = IS_CUTE ? (m_base_a ^ ((q & 1) << 4)) : m_base_a;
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
          int off = IS_GF2 ? (k * LD + (b_n_swz ^ (k & 28)))
                           : (IS_CUTE ? (k * LD + (b_n_swz ^ ((k & 1) << 4))) : (k * LD + n));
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
          int off = IS_GF2 ? (k * LD + (b_n_swz ^ (k & 28)))
                           : (IS_CUTE ? (k * LD + (b_n_swz ^ ((k & 1) << 4))) : (k * LD + n));
          st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
        }
      }
    }
    __syncthreads();

    // 3. Inner K-loop: 8x8 outer product per thread (kg=0..7 x q=0..3 constant offsets)
    #pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int k_xor = kg << 2;
      const int a0_kg = IS_GF2 ? (wm_swz0 ^ k_xor) : wm_swz0;
      const int a1_kg = IS_GF2 ? (wm_swz1 ^ k_xor) : wm_swz1;
      const int b0_kg = IS_GF2 ? (wn_swz0 ^ k_xor) : wn_swz0;
      const int b1_kg = IS_GF2 ? (wn_swz1 ^ k_xor) : wn_swz1;

      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int k = 4 * kg + q;
        const int cute_q = IS_CUTE ? ((q & 1) << 4) : 0;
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

// =============================================================================
// Experiment 4: Ragged MoE Dynamic Shape M_crit Crossover (K=2048, N=1024)
// =============================================================================

__global__ void moe_unpacked_micro_kernel(const float* __restrict__ X_pool,
                                          const int* __restrict__ token_ids,
                                          const float* __restrict__ W,
                                          float* __restrict__ Y,
                                          int M_e,
                                          int K,
                                          int N) {
  // Compact 16 x 64 micro-tile without repacking; 128 threads = 16x8 or 4 warps
  // Thread (tx, ty) computes 2 rows x 4 cols -> blockDim(16, 8) computes (16 rows x 64 cols)
  constexpr int TM = 16;
  constexpr int TN = 64;
  constexpr int TK = 32;
  __shared__ float Xs[TM * TK];
  __shared__ float Ws[TK * (TN + 4)];

  const int m0 = blockIdx.y * TM;
  const int n0 = blockIdx.x * TN;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..127

  // Each thread computes 2 rows x 4 cols inside 16 x 64 -> Wait: 128 threads * 8 outputs = 1024 = 16*64!
  const int r_loc = tid >> 4;          // 0..7 -> rows r_loc and r_loc+8
  const int c_loc = (tid & 15) * 4;    // 0,4,...,60

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < K; kt += TK) {
    // Load X gather: 16 rows x 32 cols = 512 floats -> 128 threads * 4 floats
    int xr = tid >> 3;          // 0..15
    int xc = (tid & 7) << 2;    // 0,4,...,28
    int gm = m0 + xr;
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gm < M_e) {
      int tok = token_ids[gm];
      xv = *reinterpret_cast<const float4*>(&X_pool[static_cast<size_t>(tok) * K + kt + xc]);
    }
    *reinterpret_cast<float4*>(&Xs[xr * TK + xc]) = xv;

    // Load W: 32 rows x 64 cols = 2048 floats -> 128 threads * 4 * float4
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
template <int BM, int BN, bool GATHER_DIRECT = false, bool USE_SWIZZLE = true>
__global__ void moe_rect_gemm_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C,
                                     int M_e,
                                     int K,
                                     int N,
                                     const int* __restrict__ token_ids = nullptr) {
  constexpr int BK = 32;
  // 256 threads: 64x64 uses 4x4 micro-tile/thread; 128x128 uses 8x8 micro-tile/thread.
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
      As[(a_k + 0) * 128 + m_col] = v.x;
      As[(a_k + 1) * 128 + m_col] = v.y;
      As[(a_k + 2) * 128 + m_col] = v.z;
      As[(a_k + 3) * 128 + m_col] = v.w;
    }

    // Load 32 x BN B into Bs[k][n]
    if constexpr (BN == 128) {
      const int b_k = tid >> 5;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        int k_loc = p * 8 + b_k;
        float4 v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
        int off = USE_SWIZZLE ? (k_loc * 128 + (b_n_swz ^ (k_loc & 28))) : (k_loc * 128 + b_n);
        st_shared_v4(reinterpret_cast<float4*>(&Bs[off]), v);
      }
    } else {
      const int b_k = tid >> 4;        // 0..15
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        int k_loc = p * 16 + b_k;
        float4 v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(kt + k_loc) * N + col0 + b_n]);
        int off = USE_SWIZZLE ? (k_loc * 128 + (b_n_swz ^ (k_loc & 28))) : (k_loc * 128 + b_n);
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
          float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a0_col]));
          float4 va1 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a1_col]));
          ar[0] = va0.x; ar[1] = va0.y; ar[2] = va0.z; ar[3] = va0.w;
          ar[4] = va1.x; ar[5] = va1.y; ar[6] = va1.z; ar[7] = va1.w;
        } else {
          float4 va0 = ld_shared_v4(reinterpret_cast<const float4*>(&As[k * 128 + a0_col]));
          ar[0] = va0.x; ar[1] = va0.y; ar[2] = va0.z; ar[3] = va0.w;
        }
        if constexpr (RN == 8) {
          float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b0_col]));
          float4 vb1 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b1_col]));
          br[0] = vb0.x; br[1] = vb0.y; br[2] = vb0.z; br[3] = vb0.w;
          br[4] = vb1.x; br[5] = vb1.y; br[6] = vb1.z; br[7] = vb1.w;
        } else {
          float4 vb0 = ld_shared_v4(reinterpret_cast<const float4*>(&Bs[k * 128 + b0_col]));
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

int main(int argc, char** argv) {
  std::string out_path = "sim/silicon_results.json";
  bool ncu_probe = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (std::string(argv[i]) == "--ncu-probe") {
      ncu_probe = true;
    }
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int mem_clock_khz = 0;
  int sm_clock_khz = 0;
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, 0);
  double theo_bw_gbs = 2.0 * static_cast<double>(mem_clock_khz) * (prop.memoryBusWidth / 8.0) / 1.0e6;

  if (ncu_probe) {
    unsigned long long* d_cyc_p = nullptr;
    float* d_sink_p = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc_p, 2 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sink_p, 1024 * sizeof(float)));
    exp1a_smem_cycles_kernel<0><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<5><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1a_smem_cycles_kernel<3><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1c_128b_phase_subbeat_kernel<0><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
    exp1c_128b_phase_subbeat_kernel<2><<<1, 32>>>(d_cyc_p, d_sink_p, 4);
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
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(d_src_p));
      CUDA_CHECK(cudaFree(d_ver_p));
    }
#endif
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

  auto measure_ms = [&](auto&& fn, int warmup, int iters) -> double {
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
    return median_of(times);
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

  // ---------------------------------------------------------------------------
  // Exp 1A: Single-CTA SMEM clock64() Serialization Cycles (Table 2)
  // ---------------------------------------------------------------------------
  unsigned long long* d_cyc = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cyc, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));

  const char* scheme_names[6] = {
      "Unpadded (ld=128)",
      "Odd-Pad (ld=129, scalar)",
      "Aligned Pad (ld=132)",
      "CuTe Swizzle<3,2,3>",
      "GF(2) Intra-Swizzle Only",
      "Full Hyperblocking (GF(2)+Rot)",
  };
  double waste_pct[6] = {0.0, 0.78, 3.03, 0.0, 0.0, 0.0};

  struct Exp1Row {
    std::string name;
    double waste_pct;
    double stage_cycles_per_op;
    double frag_cycles_per_op;
    double total_cycles_per_op;
    double gemm_2048_ms;
    double gemm_2048_tflops;
    double stage_pipe_ms;
  };
  std::vector<Exp1Row> exp1_rows(6);

  const int smem_reps = 64;
  auto run_exp1a = [&](int s) {
    std::vector<double> st_v, fr_v;
    for (int r = 0; r < 7; ++r) {
      if (s == 0) exp1a_smem_cycles_kernel<0><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else if (s == 1) exp1a_smem_cycles_kernel<1><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else if (s == 2) exp1a_smem_cycles_kernel<2><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else if (s == 3) exp1a_smem_cycles_kernel<5><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else if (s == 4) exp1a_smem_cycles_kernel<3><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      else exp1a_smem_cycles_kernel<4><<<1, 32>>>(d_cyc, d_sink, smem_reps);
      CUDA_CHECK(cudaDeviceSynchronize());
      unsigned long long h_cyc[2]{};
      CUDA_CHECK(cudaMemcpy(h_cyc, d_cyc, sizeof(h_cyc), cudaMemcpyDeviceToHost));
      st_v.push_back(static_cast<double>(h_cyc[0]) / (smem_reps * 16.0));
      fr_v.push_back(static_cast<double>(h_cyc[1]) / (smem_reps * 32.0));
    }
    exp1_rows[s].name = scheme_names[s];
    exp1_rows[s].waste_pct = waste_pct[s];
    exp1_rows[s].stage_cycles_per_op = median_of(st_v);
    exp1_rows[s].frag_cycles_per_op = median_of(fr_v);
    exp1_rows[s].total_cycles_per_op = exp1_rows[s].stage_cycles_per_op + exp1_rows[s].frag_cycles_per_op;
  };
  for (int s = 0; s < 6; ++s) run_exp1a(s);

  // ---------------------------------------------------------------------------
  // Exp 1B-1: Concurrent 3-Stage SMEM Pipeline (shift=0 vs shift=44)
  // ---------------------------------------------------------------------------
  float4 *d_pipe_in = nullptr, *d_pipe_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pipe_in, 1024 * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&d_pipe_out, 256 * 256 * sizeof(float4)));
  fill_device_pattern(reinterpret_cast<float*>(d_pipe_in), 1024 * 4, 0.01f);

  const int pipe_ctas = std::max(64, prop.multiProcessorCount * 2);
  const int pipe_k_iters = 192;
  double pipe_shift0_ms = measure_ms([&]() {
    exp1b_concurrent_3stage_kernel<true, 0><<<pipe_ctas, 256>>>(d_pipe_in, d_pipe_out, pipe_k_iters, d_sink);
  }, 3, 15);
  double pipe_unp_ms = measure_ms([&]() {
    exp1b_concurrent_3stage_kernel<false, 0><<<pipe_ctas, 256>>>(d_pipe_in, d_pipe_out, pipe_k_iters, d_sink);
  }, 3, 15);
  double pipe_rot44_ms = measure_ms([&]() {
    exp1b_concurrent_3stage_kernel<true, 44><<<pipe_ctas, 256>>>(d_pipe_in, d_pipe_out, pipe_k_iters, d_sink);
  }, 3, 15);
  exp1_rows[0].stage_pipe_ms = pipe_unp_ms;
  exp1_rows[1].stage_pipe_ms = pipe_unp_ms;
  exp1_rows[2].stage_pipe_ms = pipe_shift0_ms;
  exp1_rows[3].stage_pipe_ms = pipe_shift0_ms;
  exp1_rows[4].stage_pipe_ms = pipe_shift0_ms;
  exp1_rows[5].stage_pipe_ms = pipe_rot44_ms;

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
    for (int r = 0; r < 7; ++r) {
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
  // Verify GEMM Correctness on N = 256 before benchmarking Exp 1B-2 & Exp 2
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
    for (int s = 0; s < 7; ++s) {
      CUDA_CHECK(cudaMemset(d_C, 0, Nchk * Nchk * sizeof(float)));
      if (s == 0) fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 1) fp32_gemm_128x128_kernel<1, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 2) fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 3) fp32_gemm_128x128_kernel<5, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 4) fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(d_A, d_B, d_C, Nchk, k_tiles);
      else if (s == 5) fp32_gemm_128x128_kernel<4, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, Nchk, k_tiles);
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
  // Exp 2 & Exp 1B-2: Global/L2 Stride Sweep N in [512..max_N] + Equal-Tiling Controls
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

  // Benchmark N=2048 across all 6 SMEM layouts
  {
    const int N = 2048;
    dim3 gr((N + 127) / 128, (N + 127) / 128);
    int k_tiles = (N + 31) / 32;
    double flops = 2.0 * N * N * N;
    pack_panels_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_A, d_B, d_Ap, d_Bp, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int s = 0; s < 6; ++s) {
      double ms = measure_ms([&]() {
        if (s == 0) fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 1) fp32_gemm_128x128_kernel<1, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 2) fp32_gemm_128x128_kernel<2, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 3) fp32_gemm_128x128_kernel<5, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else if (s == 4) fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
        else fp32_gemm_128x128_kernel<4, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, N, k_tiles);
      }, 3, 9);
      exp1_rows[s].gemm_2048_ms = ms;
      exp1_rows[s].gemm_2048_tflops = (flops / (ms * 1.0e-3)) / 1.0e12;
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
    double gf2_tflops;
    double pack_unswz_gemm_tflops;
    double pack_unswz_tot_tflops;
    double hb_gemm_only_tflops;
    double hb_total_tflops;
    double pack_ms;
  };
  std::vector<Exp2Row> exp2_rows;
  for (int N : n_sweep_vals) {
    dim3 gr((N + 127) / 128, (N + 127) / 128);
    int k_tiles = (N + 31) / 32;
    double flops = 2.0 * N * N * N;
    int iters = (N >= 3072) ? 3 : 5;
    double ms_unp = measure_ms([&]() {
      fp32_gemm_128x128_kernel<0, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
    }, 1, iters);
    double ms_gf2 = measure_ms([&]() {
      fp32_gemm_128x128_kernel<3, false><<<gr, 256>>>(d_A, d_B, d_C, N, k_tiles);
    }, 1, iters);
    double ms_pack = measure_ms([&]() {
      pack_panels_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_A, d_B, d_Ap, d_Bp, N);
    }, 1, iters);
    double ms_pu = measure_ms([&]() {
      fp32_gemm_128x128_kernel<0, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, N, k_tiles);
    }, 1, iters);
    double ms_hb = measure_ms([&]() {
      fp32_gemm_128x128_kernel<4, true><<<gr, 256>>>(d_Ap, d_Bp, d_C, N, k_tiles);
    }, 1, iters);
    double ms_pu_tot = ms_pack + ms_pu;
    double ms_hb_tot = ms_pack + ms_hb;
    exp2_rows.push_back({
        N,
        (flops / (ms_unp * 1.0e-3)) / 1.0e12,
        (flops / (ms_gf2 * 1.0e-3)) / 1.0e12,
        (flops / (ms_pu * 1.0e-3)) / 1.0e12,
        (flops / (ms_pu_tot * 1.0e-3)) / 1.0e12,
        (flops / (ms_hb * 1.0e-3)) / 1.0e12,
        (flops / (ms_hb_tot * 1.0e-3)) / 1.0e12,
        ms_pack,
    });
  }

  CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
  CUDA_CHECK(cudaFree(d_Ap)); CUDA_CHECK(cudaFree(d_Bp));

  // ---------------------------------------------------------------------------
  // Exp 3: Group-Quantized INT4 (G=32) LLM Decode GEMV & Streaming Peak BW
  // ---------------------------------------------------------------------------
  // At M_gemv=32768 (for >=20 MB L2 GPUs), D=4096 is 75.5 MB and D=8192 is 151 MB > 50 MB H100 L2
  const size_t flush_vecs = std::max<size_t>(prop.l2CacheSize / sizeof(float4) * 2, 4ULL * 1024 * 1024);
  float4* d_flush = nullptr;
  CUDA_CHECK(cudaMalloc(&d_flush, flush_vecs * sizeof(float4)));
  fill_device_pattern(reinterpret_cast<float*>(d_flush), flush_vecs * 4, 0.01f);

  double peak_read_ms = measure_ms([&]() {
    stream_read_float4_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_flush, flush_vecs, d_sink);
  }, 2, 10);
  double measured_peak_gbs = (static_cast<double>(flush_vecs) * 16.0) / (peak_read_ms * 1.0e-3) / 1.0e9;

  const int M_gemv = (prop.l2CacheSize >= 20 * 1024 * 1024) ? 32768 : 16384;
  std::vector<int> d_vals = {1024, 2048, 3072, 4096, 8192};
  struct Exp3Row {
    int D;
    double sep_ms;
    double sep_gbs;
    double cap_ms;
    double cap_gbs;
    double speedup;
    double max_err;
  };
  std::vector<Exp3Row> exp3_rows;

  uint32_t* d_W_sep = nullptr;
  uint16_t* d_S_sep = nullptr;
  hb::Int4Capsule1024* d_caps = nullptr;
  float *d_X = nullptr, *d_Y_sep = nullptr, *d_Y_cap = nullptr;

  const int max_D = 8192;
  const int max_k_caps = (max_D + 223) / 224;
  CUDA_CHECK(cudaMalloc(&d_W_sep, static_cast<size_t>(M_gemv) * (max_D / 8) * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_S_sep, static_cast<size_t>(M_gemv) * (max_D / 32) * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_caps, static_cast<size_t>(M_gemv / 8) * max_k_caps * sizeof(hb::Int4Capsule1024)));
  CUDA_CHECK(cudaMalloc(&d_X, max_D * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_sep, M_gemv * sizeof(float)));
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

    // Populate representative weights & scales on host for exact parity check
    std::vector<uint32_t> h_W(static_cast<size_t>(M_gemv) * words_per_row);
    std::vector<uint16_t> h_S(static_cast<size_t>(M_gemv) * groups_per_row);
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
    CUDA_CHECK(cudaMemcpy(d_caps, h_caps.data(), h_caps.size() * sizeof(hb::Int4Capsule1024), cudaMemcpyHostToDevice));

    int blocks_sep = (M_gemv + 7) / 8;  // 256 threads = 8 warps = 8 rows/block
    int blocks_cap = M_gemv / 8;        // 1 block of 256 threads per capsule-row
    int4_gemv_separate_kernel<<<blocks_sep, 256>>>(d_W_sep, d_S_sep, d_X, d_Y_sep, M_gemv, D);
    int4_gemv_coupled_capsule_kernel<<<blocks_cap, 256>>>(d_caps, d_X, d_Y_cap, M_gemv, D);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_ys(M_gemv), h_yc(M_gemv);
    CUDA_CHECK(cudaMemcpy(h_ys.data(), d_Y_sep, M_gemv * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_yc.data(), d_Y_cap, M_gemv * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int r = 0; r < M_gemv; ++r) max_err = std::max(max_err, std::abs(static_cast<double>(h_ys[r] - h_yc[r])));

    auto run_sep_cold = [&]() {
      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_vecs, d_sink);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(ev_start));
      int4_gemv_separate_kernel<<<blocks_sep, 256>>>(d_W_sep, d_S_sep, d_X, d_Y_sep, M_gemv, D);
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      return static_cast<double>(ms);
    };
    auto run_cap_cold = [&]() {
      l2_flush_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_flush, flush_vecs, d_sink);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(ev_start));
      int4_gemv_coupled_capsule_kernel<<<blocks_cap, 256>>>(d_caps, d_X, d_Y_cap, M_gemv, D);
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      return static_cast<double>(ms);
    };
    std::vector<double> sep_ts, cap_ts;
    for (int it = 0; it < 7; ++it) {
      sep_ts.push_back(run_sep_cold());
      cap_ts.push_back(run_cap_cold());
    }
    double sep_ms = median_of(sep_ts);
    double cap_ms = median_of(cap_ts);
    double useful_bytes = static_cast<double>(M_gemv) * (D / 2.0 + (D / 32.0) * 2.0);
    double sep_gbs = (useful_bytes / (sep_ms * 1.0e-3)) / 1.0e9;
    double cap_gbs = (useful_bytes / (cap_ms * 1.0e-3)) / 1.0e9;
    exp3_rows.push_back({D, sep_ms, sep_gbs, cap_ms, cap_gbs, sep_ms / cap_ms, max_err});
  }

  CUDA_CHECK(cudaFree(d_W_sep)); CUDA_CHECK(cudaFree(d_S_sep)); CUDA_CHECK(cudaFree(d_caps));
  CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_sep)); CUDA_CHECK(cudaFree(d_Y_cap));
  CUDA_CHECK(cudaFree(d_flush));

  // ---------------------------------------------------------------------------
  // Exp 4: Ragged MoE Dynamic Shape M_crit Crossover + Equal-Shape Controls (K=2048, N=1024)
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
  // Verify MoE kernels (including equal-shape Unpacked 64x64 and Packed-Unswizzled) at M_e=72
  {
    const int Mchk = 72;
    dim3 gr_unp((moe_N + 63) / 64, (Mchk + 15) / 16);
    moe_unpacked_micro_kernel<<<gr_unp, dim3(16, 8)>>>(d_Xpool, d_tok_ids, d_Wmoe, d_Y_unp, Mchk, moe_K, moe_N);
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
    // Equal-shape controls: Unpacked 64x64 direct gather & Packed-Unswizzled 64x64
    moe_rect_gemm_kernel<64, 64, true, false><<<gr_hb64, 256>>>(d_Xpool, d_Wmoe, d_Y_hb, Mchk, moe_K, moe_N, d_tok_ids);
    moe_rect_gemm_kernel<64, 64, false, false><<<gr_hb64, 256>>>(d_Xpack, d_Wmoe, d_Y_pad, Mchk, moe_K, moe_N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hu64(Mchk * moe_N), hpu(Mchk * moe_N);
    CUDA_CHECK(cudaMemcpy(hu64.data(), d_Y_hb, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hpu.data(), d_Y_pad, Mchk * moe_N * sizeof(float), cudaMemcpyDeviceToHost));
    double err_hb = 0.0, err_pad = 0.0, err_u64 = 0.0, err_pu = 0.0;
    for (int i = 0; i < Mchk * moe_N; ++i) {
      err_hb = std::max(err_hb, std::abs(static_cast<double>(hu[i] - hh[i])));
      err_pad = std::max(err_pad, std::abs(static_cast<double>(hu[i] - hp[i])));
      err_u64 = std::max(err_u64, std::abs(static_cast<double>(hu[i] - hu64[i])));
      err_pu = std::max(err_pu, std::abs(static_cast<double>(hu[i] - hpu[i])));
    }
    if (err_hb > 1e-2 || err_pad > 1e-2 || err_u64 > 1e-2 || err_pu > 1e-2) {
      std::fprintf(stderr, "MoE parity check failed: err_hb=%g err_pad=%g err_u64=%g err_pu=%g\n",
                   err_hb, err_pad, err_u64, err_pu);
      std::exit(1);
    }
  }

  std::vector<int> me_vals = {8, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256, 512};
  if (prop.multiProcessorCount >= 80) {
    me_vals.push_back(768);
    me_vals.push_back(1024);
  }
  struct Exp4Row {
    int M_e;
    double unpacked_ms;
    double unpacked_64x64_ms;
    double full_pad128_ms;
    double packed_unswizzled_ms;
    double always_hb_ms;
    double pack_only_ms;
  };
  std::vector<Exp4Row> exp4_rows;
  int empirical_m_crit = -1;

  for (int M_e : me_vals) {
    dim3 gr_unp((moe_N + 63) / 64, (M_e + 15) / 16);
    double ms_unp = measure_ms([&]() {
      moe_unpacked_micro_kernel<<<gr_unp, dim3(16, 8)>>>(d_Xpool, d_tok_ids, d_Wmoe, d_Y_unp, M_e, moe_K, moe_N);
    }, 2, 11);

    int M_pad64 = ((M_e + 63) / 64) * 64;
    dim3 gr_u64((moe_N + 63) / 64, M_pad64 / 64);
    double ms_unp64 = measure_ms([&]() {
      moe_rect_gemm_kernel<64, 64, true, false><<<gr_u64, 256>>>(d_Xpool, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N, d_tok_ids);
    }, 2, 11);

    int M_pad128 = ((M_e + 127) / 128) * 128;
    dim3 gr_pad((moe_N + 127) / 128, M_pad128 / 128);
    double ms_pad = measure_ms([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad128, moe_K);
      moe_rect_gemm_kernel<128, 128, false, true><<<gr_pad, 256>>>(d_Xpack, d_Wmoe, d_Y_pad, M_pad128, moe_K, moe_N);
    }, 2, 11);

    int ctas_128 = ((moe_N + 127) / 128) * (M_pad128 / 128);
    bool use_128_hb = (M_e >= 128) && (ctas_128 >= prop.multiProcessorCount);
    int M_pad_hb = use_128_hb ? M_pad128 : M_pad64;

    double ms_pack = measure_ms([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad_hb, moe_K);
    }, 2, 11);
    double ms_pu = measure_ms([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad_hb, moe_K);
      if (use_128_hb) {
        dim3 gr_hb((moe_N + 127) / 128, M_pad128 / 128);
        moe_rect_gemm_kernel<128, 128, false, false><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      } else {
        dim3 gr_hb((moe_N + 63) / 64, M_pad64 / 64);
        moe_rect_gemm_kernel<64, 64, false, false><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      }
    }, 2, 11);
    double ms_hb = measure_ms([&]() {
      moe_gather_pack_kernel<<<prop.multiProcessorCount * 2, 256>>>(d_Xpool, d_tok_ids, d_Xpack, M_e, M_pad_hb, moe_K);
      if (use_128_hb) {
        dim3 gr_hb((moe_N + 127) / 128, M_pad128 / 128);
        moe_rect_gemm_kernel<128, 128, false, true><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      } else {
        dim3 gr_hb((moe_N + 63) / 64, M_pad64 / 64);
        moe_rect_gemm_kernel<64, 64, false, true><<<gr_hb, 256>>>(d_Xpack, d_Wmoe, d_Y_hb, M_e, moe_K, moe_N);
      }
    }, 2, 11);

    if (empirical_m_crit < 0 && ms_hb < ms_unp) {
      empirical_m_crit = M_e;
    }
    exp4_rows.push_back({M_e, ms_unp, ms_unp64, ms_pad, ms_pu, ms_hb, ms_pack});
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
    double pipe_ms;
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
      for (int r = 0; r < 7; ++r) {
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
      double pipe_ms = measure_ms([&]() {
        if (!swz128) exp5b_tma_3stage_kernel<false, false><<<pipe_ctas, 256>>>(tmap, d_tma_out, pipe_k_iters, d_sink);
        else if (!phase_rot) exp5b_tma_3stage_kernel<true, false><<<pipe_ctas, 256>>>(tmap, d_tma_out, pipe_k_iters, d_sink);
        else exp5b_tma_3stage_kernel<true, true><<<pipe_ctas, 256>>>(tmap, d_tma_out, pipe_k_iters, d_sink);
      }, 3, 15);
      exp5_rows.push_back({label, median_of(gather_v), median_of(tma_v), pipe_ms, max_err});
    };
    run_exp5("TMA SWIZZLE_NONE", h_tmap_none, false, false);
    run_exp5("TMA SWIZZLE_128B (dphi=0)", h_tmap_swz128, true, false);
    run_exp5("TMA SWIZZLE_128B + (3s%8)", h_tmap_swz128, true, true);

    CUDA_CHECK(cudaFree(d_tma_src));
    CUDA_CHECK(cudaFree(d_tma_verify));
    CUDA_CHECK(cudaFree(d_tma_out));
  }
#endif

  CUDA_CHECK(cudaFree(d_pipe_in)); CUDA_CHECK(cudaFree(d_pipe_out));
  CUDA_CHECK(cudaFree(d_cyc)); CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));

  // ---------------------------------------------------------------------------
  // Print Human-Readable Summary & Write JSON Output
  // ---------------------------------------------------------------------------
  std::printf("--- Exp 1: GPU SMEM Wavefront Cycles (clock64), 3-Stage Contention, & GEMM (N=2048) ---\n");
  std::printf("| %-30s | Waste | Stage cyc | Frag cyc | 3-Stage ms | GEMM-2048 ms | TFLOPS |\n", "Layout Scheme");
  for (const auto& r : exp1_rows) {
    std::printf("| %-30s | %4.2f%% | %9.1f | %8.1f | %10.4f | %12.3f | %6.2f |\n",
                r.name.c_str(), r.waste_pct, r.stage_cycles_per_op, r.frag_cycles_per_op,
                r.stage_pipe_ms, r.gemm_2048_ms, r.gemm_2048_tflops);
  }

  std::printf("\n--- Exp 1C: 128 B Swizzle<3,4,3> 3-Stage Sub-Beat Phase Rotation (clock64) ---\n");
  std::printf("| %-36s | Store cyc | Load cyc | Total cyc |\n", "Sub-Beat Schedule");
  for (const auto& r : exp1c_rows) {
    std::printf("| %-36s | %9.2f | %8.2f | %9.2f |\n",
                r.name.c_str(), r.store_cycles_per_op, r.load_cycles_per_op, r.total_cycles_per_op);
  }

  std::printf("\n--- Exp 2: Global/L2 Stride Sweep N in [512..%d] + Equal-Tiling Control (TFLOPS) ---\n", max_N);
  std::printf("| %5s | Unpadded | GF2-Only | PackUnswz(K/Tot) | HB (GEMM) | HB (Pack+GEMM) | Pack ms |\n", "N");
  for (const auto& r : exp2_rows) {
    std::printf("| %5d | %8.2f | %8.2f | %7.2f / %6.2f | %9.2f | %14.2f | %7.3f |\n",
                r.n, r.unp_tflops, r.gf2_tflops, r.pack_unswz_gemm_tflops, r.pack_unswz_tot_tflops,
                r.hb_gemm_only_tflops, r.hb_total_tflops, r.pack_ms);
  }

  std::printf("\n--- Exp 3: INT4 (G=32) LLM Decode GEMV (M=%d, Streaming Peak=%.1f GB/s) ---\n",
              M_gemv, measured_peak_gbs);
  std::printf("| %5s | Sep W+S ms | Sep GB/s | Capsule ms | Capsule GB/s | Speedup | MaxErr |\n", "D");
  for (const auto& r : exp3_rows) {
    std::printf("| %5d | %10.3f | %8.1f | %10.3f | %12.1f | %6.2fx | %.2e |\n",
                r.D, r.sep_ms, r.sep_gbs, r.cap_ms, r.cap_gbs, r.speedup, r.max_err);
  }

  std::printf("\n--- Exp 4: Ragged MoE Dispatch M_e Sweep (K=%d, N=%d, Empirical M_crit=%d) ---\n",
              moe_K, moe_N, empirical_m_crit);
  std::printf("| %4s | Unp16 ms | Unp64 ms | Pad128 ms | PackUnsw ms | Always-HB ms | PackOnly ms | J*-Gui ms |\n", "M_e");
  for (const auto& r : exp4_rows) {
    double guided = (empirical_m_crit > 0 && r.M_e < empirical_m_crit) ? r.unpacked_ms : r.always_hb_ms;
    std::printf("| %4d | %8.4f | %8.4f | %9.4f | %11.4f | %12.4f | %11.4f | %9.4f |\n",
                r.M_e, r.unpacked_ms, r.unpacked_64x64_ms, r.full_pad128_ms, r.packed_unswizzled_ms,
                r.always_hb_ms, r.pack_only_ms, guided);
  }

  if (!exp5_rows.empty()) {
    std::printf("\n--- Exp 5 (Hopper sm_90a Hardware TMA): Gather Cycles & 3-Stage Pipeline ---\n");
    std::printf("| %-32s | Gather cyc | TMA cyc | 3-Stage ms | MaxErr |\n", "TMA Schedule");
    for (const auto& r : exp5_rows) {
      std::printf("| %-32s | %10.2f | %7.1f | %10.4f | %.2e |\n",
                  r.name.c_str(), r.gather_cyc, r.tma_load_cyc, r.pipe_ms, r.max_err);
    }
  }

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
  ofs << "    \"int4_gemv_m_rows\": " << M_gemv << "\n";
  ofs << "  },\n";

  ofs << "  \"exp1_gpu_smem\": [\n";
  for (size_t i = 0; i < exp1_rows.size(); ++i) {
    const auto& r = exp1_rows[i];
    ofs << "    {\"scheme\": \"" << json_escape(r.name) << "\", \"waste_pct\": " << r.waste_pct
        << ", \"stage_cycles\": " << r.stage_cycles_per_op << ", \"frag_cycles\": " << r.frag_cycles_per_op
        << ", \"total_cycles\": " << r.total_cycles_per_op << ", \"stage_3way_ms\": " << r.stage_pipe_ms
        << ", \"gemm_2048_ms\": " << r.gemm_2048_ms << ", \"gemm_2048_tflops\": " << r.gemm_2048_tflops << "}"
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
        << ", \"gf2_only_tflops\": " << r.gf2_tflops
        << ", \"packed_unswizzled_gemm_tflops\": " << r.pack_unswz_gemm_tflops
        << ", \"packed_unswizzled_total_tflops\": " << r.pack_unswz_tot_tflops
        << ", \"hb_gemm_only_tflops\": " << r.hb_gemm_only_tflops
        << ", \"hb_total_tflops\": " << r.hb_total_tflops << ", \"pack_ms\": " << r.pack_ms << "}"
        << (i + 1 < exp2_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";

  ofs << "  \"exp3_int4_gemv\": [\n";
  for (size_t i = 0; i < exp3_rows.size(); ++i) {
    const auto& r = exp3_rows[i];
    ofs << "    {\"D\": " << r.D << ", \"separate_ms\": " << r.sep_ms << ", \"separate_gbs\": " << r.sep_gbs
        << ", \"capsule_ms\": " << r.cap_ms << ", \"capsule_gbs\": " << r.cap_gbs
        << ", \"speedup\": " << r.speedup << ", \"max_err\": " << r.max_err << "}"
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
        << ", \"unpacked_64x64_ms\": " << r.unpacked_64x64_ms
        << ", \"full_pad128_ms\": " << r.full_pad128_ms
        << ", \"packed_unswizzled_ms\": " << r.packed_unswizzled_ms
        << ", \"always_hb_ms\": " << r.always_hb_ms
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
        << ", \"max_err\": " << r.max_err << "}"
        << (i + 1 < exp5_rows.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n";
  ofs << "}\n";
  ofs.close();

  std::printf("\nWrote silicon results to %s\n", out_path.c_str());
  return 0;
}

#else
#error "Compile either with -DHOST_SELF_TEST (CPU check) or with nvcc (CUDA silicon benchmark)."
#endif
