// Aleph-Alpha Kolibri 1.1 / Bienenelfe 1.1 (kolibri1) core HIP kernels on
// gfx1151: multi-quant embedding, RMSNorm, fused post-norm+residual, SwiGLU,
// F32/F16/BF16 GEMV & SGEMM, Kolibri sigmoid MoE router, NeoX RoPE, exact
// group-16 NVFP4 rounding, KV store, incremental block-mean keys, SWA GQA,
// 2-level Lightning Indexer (block & key scoring + deterministic GPU radix
// top-k), and sparse/dense GQA attention.

#include "kolibri_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "kolibri_gemv_tasks.hpp"

namespace {

constexpr uint32_t kBlock = 256;
constexpr uint32_t kMaxTok = KOLIBRI_GEMV_MAX_TOKENS;

struct BlockQ8_0 {
  __half d;
  int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");

struct BlockQ4_0 {
  __half d;
  uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block layout");

__device__ __forceinline__ float WarpSum(float v) {
#if defined(__gfx1151__)
  auto xor_lane = [](float x, int offset) -> float {
    const int b = __builtin_bit_cast(int, x);
    int r = b;
    switch (offset) {
      case 1:
        r = __builtin_amdgcn_update_dpp(0, b, 0x161, 0xF, 0xF, false);
        break;
      case 2:
        r = __builtin_amdgcn_update_dpp(0, b, 0x162, 0xF, 0xF, false);
        break;
      case 4:
        r = __builtin_amdgcn_update_dpp(0, b, 0x164, 0xF, 0xF, false);
        break;
      case 8:
        r = __builtin_amdgcn_update_dpp(0, b, 0x168, 0xF, 0xF, false);
        break;
      case 16:
        r = __builtin_amdgcn_permlanex16(b, b, 0x76543210, 0xfedcba98, false,
                                         false);
        break;
    }
    return __builtin_bit_cast(float, r);
  };
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += xor_lane(v, o);
  return v;
#else
  for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
#endif
}

__device__ __forceinline__ float BlockSum(float v, float* scratch) {
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  v = WarpSum(v);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float total = 0.0f;
  for (int i = 0; i < warps; ++i) total += scratch[i];
  return total;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

using Half4 = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;

__device__ __forceinline__ float4 LoadHalf4(const _Float16* p) {
  const Half4 h = *reinterpret_cast<const Half4*>(p);
  return float4{(float)h[0], (float)h[1], (float)h[2], (float)h[3]};
}

int Status() { return hipGetLastError() == hipSuccess ? 0 : 1; }

// ------------------------------------------------------------ NVFP4 rounding

// Exact match to ggml round-nvfp4.cu (nearest E4M3 scale, ties to even,
// saturated at 448; nearest E2M1 value, ties to even, saturated at 6).
__device__ __forceinline__ float RoundE4M3(float x) {
  int e;
  frexpf(x, &e);
  const int s = max(e - 4, -9);
  return fminf(ldexpf(rintf(ldexpf(x, -s)), s), 448.0f);
}

__device__ __forceinline__ float RoundE2M1(float x) {
  const float ax = fabsf(x);
  const float r = ax <= 0.25f ? 0.0f
                : ax <  0.75f ? 0.5f
                : ax <= 1.25f ? 1.0f
                : ax <  1.75f ? 1.5f
                : ax <= 2.5f  ? 2.0f
                : ax <  3.5f  ? 3.0f
                : ax <= 5.0f  ? 4.0f
                              : 6.0f;
  return copysignf(r, x);
}

__device__ __forceinline__ void RoundNvfp4Group16(float (&v)[16]) {
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
  const float scale = RoundE4M3(fmaxf(__fdiv_rn(amax, 6.0f), 0.001953125f));
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    v[j] = RoundE2M1(__fdiv_rn(v[j], scale)) * scale;
  }
}

// ---------------------------------------------------------------- embedding

__global__ void EmbedFloatKernel(int type, const void* table,
                                 const int32_t* tokens, uint32_t dim,
                                 float* out) {
  const uint32_t t = blockIdx.x;
  const uint64_t row = static_cast<uint64_t>(tokens[t]);
  float* dst = out + (uint64_t)t * dim;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    if (type == KOLIBRI_TYPE_F32) {
      dst[i] = static_cast<const float*>(table)[row * dim + i];
    } else if (type == KOLIBRI_TYPE_F16) {
      dst[i] = __half2float(static_cast<const __half*>(table)[row * dim + i]);
    } else {
      const uint16_t b = static_cast<const uint16_t*>(table)[row * dim + i];
      dst[i] = __uint_as_float(static_cast<uint32_t>(b) << 16);
    }
  }
}

__global__ void EmbedQ8_0Kernel(const BlockQ8_0* table, const int32_t* tokens,
                                uint32_t dim, float* out) {
  const uint32_t t = blockIdx.x;
  const BlockQ8_0* row = table + (uint64_t)tokens[t] * (dim / 32);
  float* dst = out + (uint64_t)t * dim;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const BlockQ8_0& b = row[i / 32];
    dst[i] = __half2float(b.d) * static_cast<float>(b.qs[i % 32]);
  }
}

__global__ void EmbedQ4_0Kernel(const BlockQ4_0* table, const int32_t* tokens,
                                uint32_t dim, float* out) {
  const uint32_t t = blockIdx.x;
  const BlockQ4_0* row = table + (uint64_t)tokens[t] * (dim / 32);
  float* dst = out + (uint64_t)t * dim;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const BlockQ4_0& b = row[i / 32];
    const uint32_t in_blk = i % 32;
    const uint8_t byte = b.qs[in_blk & 15u];
    const int q = (in_blk < 16u) ? static_cast<int>(byte & 0x0Fu)
                                 : static_cast<int>(byte >> 4u);
    dst[i] = __half2float(b.d) * static_cast<float>(q - 8);
  }
}

template <int kType>
__global__ void EmbedKQuantKernel(const uint8_t* table, const int32_t* tokens,
                                  uint32_t dim, float* out) {
  using namespace kolibri_gemv_tasks;
  constexpr uint32_t kBlkBytes =
      (kType == KOLIBRI_TYPE_Q4_K) ? 144u
      : (kType == KOLIBRI_TYPE_Q5_K) ? 176u
                                     : 210u;
  const uint32_t tok = blockIdx.x;
  const uint32_t n_sb = dim / 256u;
  const uint32_t total_tasks = n_sb * 8u;
  const uint8_t* row =
      table + static_cast<uint64_t>(tokens[tok]) * n_sb * kBlkBytes;
  float* dst = out + static_cast<uint64_t>(tok) * dim;

  for (uint32_t task = threadIdx.x; task < total_tasks; task += blockDim.x) {
    const uint32_t sb = task >> 3u;
    const int t = static_cast<int>(task & 7u);
    const uint8_t* blk = row + static_cast<uint64_t>(sb) * kBlkBytes;
    float w[32];
    uint32_t off;
    if constexpr (kType == KOLIBRI_TYPE_Q4_K) {
      DecodeQ45K<false>(blk, t, w);
      off = static_cast<uint32_t>(OffsetQ45K(t));
    } else if constexpr (kType == KOLIBRI_TYPE_Q5_K) {
      DecodeQ45K<true>(blk, t, w);
      off = static_cast<uint32_t>(OffsetQ45K(t));
    } else {
      DecodeQ6K32(blk, t, w);
      off = static_cast<uint32_t>(OffsetQ6K32(t));
    }
    float* d0 = dst + sb * 256u + off;
    float* d1 = d0 + 32u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      d0[i] = w[i];
      d1[i] = w[i + 16];
    }
  }
}

// --------------------------------------------------------------------- norm

__device__ void RmsNormRow(const float* xr, const float* weight, float* yr,
                           uint32_t dim, float eps, float* scratch) {
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
  ss = BlockSum(ss, scratch);
  const float scale = rsqrtf(ss / (float)dim + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i] * scale;
    yr[i] = weight ? v * weight[i] : v;
  }
}

__global__ void RmsNormKernel(const float* x, const float* weight, float* out,
                              uint32_t dim, uint32_t stride, float eps) {
  __shared__ float scratch[32];
  const float* xr = x + (uint64_t)blockIdx.x * stride;
  float* yr = out + (uint64_t)blockIdx.x * stride;
  RmsNormRow(xr, weight, yr, dim, eps, scratch);
}

__global__ void RmsNormAddKernel(const float* __restrict__ x,
                                 const float* __restrict__ weight,
                                 const float* __restrict__ res,
                                 float* __restrict__ out, uint32_t dim,
                                 float eps) {
  __shared__ float scratch[32];
  const uint64_t base = (uint64_t)blockIdx.x * dim;
  const float* xr = x + base;
  const float* rr = res + base;
  float* yr = out + base;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
  ss = BlockSum(ss, scratch);
  const float scale = rsqrtf(ss / (float)dim + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i] * scale;
    yr[i] = (weight ? v * weight[i] : v) + rr[i];
  }
}

// hidden = RMSNorm(x [+ sum of k_slots expert rows]) * post_w + hidden, then (optional) the next
// norm: norm_out = RMSNorm(hidden) * next_w. One block per row; the same reductions in the same
// order as SumSlotsAddKernel + RmsNormAddKernel + RmsNormKernel, so the result is bit-identical to
// that chain. x is not written. dim <= 4096.
__global__ void NormAddNormKernel(const float* __restrict__ x, const float* __restrict__ slots,
                                  const _Float16* __restrict__ slots_h,
                                  uint32_t k_slots, const float* __restrict__ post_w,
                                  float* __restrict__ hidden, const float* __restrict__ next_w,
                                  float* __restrict__ norm_out,
                                  _Float16* __restrict__ norm_out_h, uint32_t dim, float eps) {
  __shared__ float scratch[32];
  const uint64_t base = (uint64_t)blockIdx.x * dim;
  float v[16];
  float ss = 0.0f;
  uint32_t n_el = 0;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x, ++n_el) {
    float sv = x[base + i];
    if (slots != nullptr) {
      const float* sb = slots + (uint64_t)blockIdx.x * k_slots * dim + i;
      for (uint32_t j = 0; j < k_slots; ++j) sv += sb[(uint64_t)j * dim];
    } else if (slots_h != nullptr) {  // half-precision expert rows (prefill), same order of additions
      const _Float16* sb = slots_h + (uint64_t)blockIdx.x * k_slots * dim + i;
      for (uint32_t j = 0; j < k_slots; ++j) sv += static_cast<float>(sb[(uint64_t)j * dim]);
    }
    v[n_el] = sv;
    ss += sv * sv;
  }
  ss = BlockSum(ss, scratch);
  const float scale = rsqrtf(ss / (float)dim + eps);
  float ss2 = 0.0f;
  n_el = 0;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x, ++n_el) {
    const float t = v[n_el] * scale;
    const float hv = (post_w ? t * post_w[i] : t) + hidden[base + i];
    hidden[base + i] = hv;
    v[n_el] = hv;
    ss2 += hv * hv;
  }
  if (next_w == nullptr) return;
  ss2 = BlockSum(ss2, scratch);
  const float scale2 = rsqrtf(ss2 / (float)dim + eps);
  n_el = 0;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x, ++n_el) {
    const float t = v[n_el] * scale2;
    const float nv = next_w ? t * next_w[i] : t;
    norm_out[base + i] = nv;
    if (norm_out_h != nullptr) norm_out_h[base + i] = static_cast<_Float16>(nv);
  }
}

__global__ void ArgmaxKernel(const float* __restrict__ logits, uint32_t dim,
                             int32_t* __restrict__ out_ids) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const uint32_t r = blockIdx.x;
  const float* row = logits + (uint64_t)r * dim;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = row[i];
    if (v > best_v || (v == best_v && (int32_t)i < best_i)) {
      best_v = v;
      best_i = (int32_t)i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off);
    const int32_t oi = __shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = s_val[0];
    int32_t bi = s_idx[0];
    for (uint32_t w = 1; w < 8; ++w) {
      if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
        bv = s_val[w];
        bi = s_idx[w];
      }
    }
    out_ids[r] = bi;
  }
}

// --------------------------------------------------------------- elementwise

__global__ void AddKernel(const float* a, const float* b, float* out,
                          uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    out[i] = a[i] + b[i];
  }
}

__global__ void SumSlotsAddKernel(const float* y, float* dst, uint32_t k,
                                  uint32_t dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float s = dst[(uint64_t)t * dim + i];
  const float* base = y + (uint64_t)t * k * dim + i;
  for (uint32_t j = 0; j < k; ++j) s += base[(uint64_t)j * dim];
  dst[(uint64_t)t * dim + i] = s;
}

__global__ void SumSlotsAddF16Kernel(const _Float16* __restrict__ y_half,
                                     float* __restrict__ dst, uint32_t k,
                                     uint32_t dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float s = dst[(uint64_t)t * dim + i];
  const _Float16* base = y_half + (uint64_t)t * k * dim + i;
  for (uint32_t j = 0; j < k; ++j) {
    s += static_cast<float>(base[(uint64_t)j * dim]);
  }
  dst[(uint64_t)t * dim + i] = s;
}

__global__ void SwigluKernel(const float* gate, const float* up,
                             const float* route_w, float* y, uint32_t dim) {
  const uint32_t r = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const uint64_t at = (uint64_t)r * dim + i;
  const float g = gate[at];
  const float u = up[at];
  float v = (g / (1.0f + expf(-g))) * u;
  if (route_w) v *= route_w[r];
  y[at] = v;
}

__global__ void SwigluF16Kernel(const float* gate, const float* up,
                                const float* route_w, _Float16* y,
                                uint32_t dim) {
  const uint32_t r = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const uint64_t at = (uint64_t)r * dim + i;
  const float g = gate[at];
  const float u = up[at];
  float v = (g / (1.0f + expf(-g))) * u;
  if (route_w) v *= route_w[r];
  y[at] = static_cast<_Float16>(v);
}

__global__ void CastF32ToF16Kernel(const float* __restrict__ src,
                                   _Float16* __restrict__ dst, uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    dst[i] = static_cast<_Float16>(src[i]);
  }
}

// FP32 GEMM C[n][m] = A[n][k] * B[m][k]^T, 128 (tokens) x 64 (outputs) x 16 tiles, 8 x 4 outputs per
// thread (256 threads), plain FP32 FMAs in ascending k (no reduced precision); any n, m, k.
__global__ void __launch_bounds__(256)
    Sgemm64Kernel(const float* __restrict__ a, const float* __restrict__ b,
                  float* __restrict__ c, uint32_t n, uint32_t m, uint32_t k) {
  constexpr uint32_t BM = 128, BN = 64, BK = 16;
  __shared__ __attribute__((aligned(16))) float sa[BK][BM + 4];
  __shared__ __attribute__((aligned(16))) float sb[BK][BN + 4];
  const uint32_t tid = threadIdx.x;
  const uint32_t tx = tid & 15u, ty = tid >> 4u;  // 4 outputs (cols) x 8 tokens (rows)
  const uint32_t row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  const uint32_t lr = tid >> 2u, lk = (tid & 3u) * 4u;  // A: rows lr and lr + 64; B: row lr
  float acc[8][4] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += BK) {
    float va[2][4] = {}, vb[4] = {};
    const uint32_t ra0 = row0 + lr, ra1 = row0 + lr + 64u, rb = col0 + lr;
    if (k0 + lk + 3u < k && (k & 3u) == 0u) {
      if (ra0 < n) {
        const float4 t = *reinterpret_cast<const float4*>(a + (uint64_t)ra0 * k + k0 + lk);
        va[0][0] = t.x; va[0][1] = t.y; va[0][2] = t.z; va[0][3] = t.w;
      }
      if (ra1 < n) {
        const float4 t = *reinterpret_cast<const float4*>(a + (uint64_t)ra1 * k + k0 + lk);
        va[1][0] = t.x; va[1][1] = t.y; va[1][2] = t.z; va[1][3] = t.w;
      }
      if (rb < m) {
        const float4 t = *reinterpret_cast<const float4*>(b + (uint64_t)rb * k + k0 + lk);
        vb[0] = t.x; vb[1] = t.y; vb[2] = t.z; vb[3] = t.w;
      }
    } else {
      for (uint32_t i = 0; i < 4u; ++i) {
        if (k0 + lk + i < k) {
          if (ra0 < n) va[0][i] = a[(uint64_t)ra0 * k + k0 + lk + i];
          if (ra1 < n) va[1][i] = a[(uint64_t)ra1 * k + k0 + lk + i];
          if (rb < m) vb[i] = b[(uint64_t)rb * k + k0 + lk + i];
        }
      }
    }
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
      sa[lk + i][lr] = va[0][i];
      sa[lk + i][lr + 64u] = va[1][i];
      sb[lk + i][lr] = vb[i];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t kk = 0; kk < BK; ++kk) {
      const float4 a0 = *reinterpret_cast<const float4*>(&sa[kk][ty * 8u]);
      const float4 a1 = *reinterpret_cast<const float4*>(&sa[kk][ty * 8u + 4u]);
      const float4 b4 = *reinterpret_cast<const float4*>(&sb[kk][tx * 4u]);
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
      for (uint32_t i = 0; i < 8u; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    const uint32_t row = row0 + ty * 8u + i;
    if (row >= n) continue;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      const uint32_t col = col0 + tx * 4u + j;
      if (col < m) c[(uint64_t)row * m + col] = acc[i][j];
    }
  }
}

// Tiled FP32 GEMM C[n][m] = A[n][k] * B[m][k]^T (16x16x16 tiles), small shapes.
__global__ void SgemmNtKernel(const float* __restrict__ a,
                              const float* __restrict__ b,
                              float* __restrict__ c, uint32_t n, uint32_t m,
                              uint32_t k) {
  constexpr uint32_t kT = 16;
  __shared__ float sa[kT][kT + 1];
  __shared__ float sb[kT][kT + 1];
  const uint32_t tx = threadIdx.x;
  const uint32_t ty = threadIdx.y;
  const uint32_t row = blockIdx.y * kT + ty;
  const uint32_t col = blockIdx.x * kT + tx;
  float acc = 0.0f;
  for (uint32_t kk = 0; kk < k; kk += kT) {
    sa[ty][tx] =
        (row < n && kk + tx < k) ? a[(uint64_t)row * k + kk + tx] : 0.0f;
    const uint32_t brow = blockIdx.x * kT + ty;
    sb[ty][tx] =
        (brow < m && kk + tx < k) ? b[(uint64_t)brow * k + kk + tx] : 0.0f;
    __syncthreads();
#pragma unroll
    for (uint32_t p = 0; p < kT; ++p) {
      acc = fmaf(sa[ty][p], sb[tx][p], acc);
    }
    __syncthreads();
  }
  if (row < n && col < m) c[(uint64_t)row * m + col] = acc;
}

template <uint32_t kRowsPerBlock, uint32_t kMaxCols>
__global__ void __launch_bounds__(kBlock)
    GemvF32Vec4Kernel(const float* __restrict__ w, const float* __restrict__ x,
                      float* __restrict__ y, uint32_t m, uint32_t k,
                      uint32_t n) {
  constexpr uint32_t kWarpsPerRow = (kBlock / 32) / kRowsPerBlock;
  constexpr uint32_t kThreadsPerRow = kWarpsPerRow * 32;
  const uint32_t local_row = threadIdx.x / kThreadsPerRow;
  const uint32_t tid_in_row = threadIdx.x % kThreadsPerRow;
  const uint32_t row = blockIdx.x * kRowsPerBlock + local_row;
  const uint32_t k4 = k / 4;

  float acc[kMaxCols] = {};
  if (row < m) {
    const float4* wr =
        reinterpret_cast<const float4*>(w + (uint64_t)row * k);
    for (uint32_t i = tid_in_row; i < k4; i += kThreadsPerRow) {
      const float4 wv = wr[i];
#pragma unroll
      for (uint32_t t = 0; t < kMaxCols; ++t) {
        if (kMaxCols == 1 || t < n) {
          const float4 xv =
              reinterpret_cast<const float4*>(x + (uint64_t)t * k)[i];
          acc[t] = fmaf(wv.x, xv.x, acc[t]);
          acc[t] = fmaf(wv.y, xv.y, acc[t]);
          acc[t] = fmaf(wv.z, xv.z, acc[t]);
          acc[t] = fmaf(wv.w, xv.w, acc[t]);
        }
      }
    }
  }

  __shared__ float smem[kRowsPerBlock][kWarpsPerRow][kMaxCols];
  const uint32_t lane = tid_in_row & 31u;
  const uint32_t sub_warp = tid_in_row >> 5u;
#pragma unroll
  for (uint32_t t = 0; t < kMaxCols; ++t) {
    if (kMaxCols == 1 || t < n) {
      const float s = WarpSum(acc[t]);
      if (lane == 0) smem[local_row][sub_warp][t] = s;
    }
  }
  __syncthreads();
  if (tid_in_row == 0 && row < m) {
#pragma unroll
    for (uint32_t t = 0; t < kMaxCols; ++t) {
      if (kMaxCols == 1 || t < n) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t sw = 0; sw < kWarpsPerRow; ++sw) {
          sum += smem[local_row][sw][t];
        }
        y[(uint64_t)t * m + row] = sum;
      }
    }
  }
}

template <uint32_t R>
__global__ void GemvFloatKernel(int type, const void* w, const float* x,
                                float* y, uint32_t m, uint32_t k, uint32_t n) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t r0 =
      (blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize) * R;
  if (r0 >= m) return;
  float acc[R][kMaxTok] = {};
  for (uint32_t i = lane; i < k; i += warpSize) {
    float wv[R];
#pragma unroll
    for (uint32_t j = 0; j < R; ++j) {
      const uint32_t r = min(r0 + j, m - 1);
      if (type == KOLIBRI_TYPE_F32) {
        wv[j] = static_cast<const float*>(w)[(uint64_t)r * k + i];
      } else if (type == KOLIBRI_TYPE_F16) {
        wv[j] = __half2float(static_cast<const __half*>(w)[(uint64_t)r * k + i]);
      } else {
        const uint16_t b = static_cast<const uint16_t*>(w)[(uint64_t)r * k + i];
        wv[j] = __uint_as_float((uint32_t)b << 16);
      }
    }
    for (uint32_t t = 0; t < kMaxTok; ++t) {
      if (t >= n) break;
      const float xv = x[(uint64_t)t * k + i];
#pragma unroll
      for (uint32_t j = 0; j < R; ++j) acc[j][t] += wv[j] * xv;
    }
  }
#pragma unroll
  for (uint32_t j = 0; j < R; ++j) {
    for (uint32_t t = 0; t < kMaxTok; ++t) {
      if (t >= n) break;
      const float s = WarpSum(acc[j][t]);
      if (lane == 0 && r0 + j < m) y[(uint64_t)t * m + r0 + j] = s;
    }
  }
}

// ----------------------------------------------------------- Kolibri router

// One block of 128 threads (4 warps) per token:
//   selection[e] = logits[e] + bias[e]
//   pick top_k experts by selection[e] (ties broken by smaller index)
//   weight[k] = sigmoid(logits[ids[k]]) (unbiased; normalized if norm != 0)
__global__ void RouteSigmoidKernel(const float* __restrict__ logits,
                                   const float* __restrict__ bias,
                                   int32_t* __restrict__ ids,
                                   float* __restrict__ weights,
                                   uint32_t n_experts, uint32_t top_k,
                                   int norm) {
  extern __shared__ float smem[];  // [n_experts] selection scores
  __shared__ float s_val[4];
  __shared__ int32_t s_idx[4];
  __shared__ float s_w[64];

  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const float* lrow = logits + (uint64_t)t * n_experts;

  for (uint32_t e = tid; e < n_experts; e += blockDim.x) {
    smem[e] = lrow[e] + (bias ? bias[e] : 0.0f);
  }
  __syncthreads();

  int32_t* out_ids = ids + (uint64_t)t * top_k;
  float* out_w = weights + (uint64_t)t * top_k;

  for (uint32_t k = 0; k < top_k; ++k) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint32_t e = tid; e < n_experts; e += blockDim.x) {
      const float v = smem[e];
      if (v > best_v || (v == best_v && (int32_t)e < best_i)) {
        best_v = v;
        best_i = (int32_t)e;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off);
      const int32_t oi = __shfl_xor(best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = best_v;
      s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = s_val[0];
      int32_t bi = s_idx[0];
      for (uint32_t w = 1; w < 4; ++w) {
        if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
          bv = s_val[w];
          bi = s_idx[w];
        }
      }
      out_ids[k] = bi;
      s_w[k] = Sigmoid(lrow[bi]);
      smem[bi] = -INFINITY;
    }
    __syncthreads();
  }

  if (tid == 0) {
    if (norm) {
      float sum = 0.0f;
      for (uint32_t k = 0; k < top_k; ++k) sum += s_w[k];
      const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      for (uint32_t k = 0; k < top_k; ++k) out_w[k] = s_w[k] * inv;
    } else {
      for (uint32_t k = 0; k < top_k; ++k) out_w[k] = s_w[k];
    }
  }
}

// One warp per token (four tokens per 128-thread block): every lane keeps 16 expert
// scores in registers and the top-k is k rounds of a warp-wide argmax, so there is no
// shared memory and no block barrier. Same selection (ties: lowest index) and the same
// weights as RouteSigmoidKernel; n_experts <= 512, top_k <= 64.
__global__ void __launch_bounds__(128)
    RouteSigmoidWarpKernel(const float* __restrict__ logits,
                           const float* __restrict__ bias,
                           int32_t* __restrict__ ids,
                           float* __restrict__ weights, uint32_t n,
                           uint32_t n_experts, uint32_t top_k, int norm) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t t = blockIdx.x * 4u + (threadIdx.x >> 5u);
  if (t >= n) return;
  const float* lrow = logits + (uint64_t)t * n_experts;
  float v[16];
#pragma unroll
  for (uint32_t j = 0; j < 16u; ++j) {
    const uint32_t e = lane + 32u * j;
    v[j] = (e < n_experts) ? lrow[e] + (bias ? bias[e] : 0.0f) : -INFINITY;
  }
  float hold_lo = 0.0f, hold_hi = 0.0f, sum = 0.0f;
  int32_t* out_ids = ids + (uint64_t)t * top_k;
  for (uint32_t k = 0; k < top_k; ++k) {
    float best_v = v[0];
    int32_t best_i = static_cast<int32_t>(lane);
#pragma unroll
    for (uint32_t j = 1; j < 16u; ++j) {
      if (v[j] > best_v) {
        best_v = v[j];
        best_i = static_cast<int32_t>(lane + 32u * j);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off, 32);
      const int32_t oi = __shfl_xor(best_i, off, 32);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    const float w = Sigmoid(lrow[best_i]);
    sum += w;
    if (lane == 0) out_ids[k] = best_i;
    if (lane == (k & 31u)) {
      if (k < 32u) hold_lo = w; else hold_hi = w;
    }
    if (lane == (static_cast<uint32_t>(best_i) & 31u)) {
      const uint32_t j = static_cast<uint32_t>(best_i) >> 5u;
#pragma unroll
      for (uint32_t jj = 0; jj < 16u; ++jj) {
        if (jj == j) v[jj] = -INFINITY;
      }
    }
  }
  const float inv = norm ? ((sum > 0.0f) ? (1.0f / sum) : 0.0f) : 1.0f;
  float* out_w = weights + (uint64_t)t * top_k;
  if (lane < top_k) out_w[lane] = hold_lo * inv;
  if (lane + 32u < top_k) out_w[lane + 32u] = hold_hi * inv;
}

// ---------------------------------------------------------------- NeoX RoPE

// Per-token sin/cos table for half-split NeoX RoPE, computed once per chunk
// (FP64 theta -> FP32 sin/cos, bit-identical to the per-element values the
// legacy in-kernel computation produced).
__global__ void RopeSincosTableKernel(const int32_t* __restrict__ pos,
                                      uint32_t n, uint32_t head_dim,
                                      float base, float* __restrict__ table) {
  const uint32_t half = head_dim >> 1u;
  const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (uint64_t)n * half) return;
  const uint32_t t = static_cast<uint32_t>(gid / half);
  const uint32_t i = static_cast<uint32_t>(gid % half);
  const double theta =
      static_cast<double>(pos[t]) *
      pow(static_cast<double>(base),
          -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
  float* dst = table + gid * 2u;
  dst[0] = static_cast<float>(sin(theta));
  dst[1] = static_cast<float>(cos(theta));
}

// Applies a precomputed rope table to Q and K in a single launch (half-split
// NeoX rotation, pairs (i, i + head_dim/2)).
__global__ void RopeNeoxQKKernel(float* __restrict__ q, float* __restrict__ k,
                                 const float* __restrict__ table, uint32_t n,
                                 uint32_t q_heads, uint32_t k_heads,
                                 uint32_t head_dim) {
  const uint32_t half = head_dim >> 1u;
  const uint32_t total_heads = q_heads + k_heads;
  const uint32_t t = blockIdx.y;
  if (t >= n) return;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_heads * half) return;
  const uint32_t h = idx / half;
  const uint32_t i = idx % half;
  const float* ts = table + ((uint64_t)t * half + i) * 2u;
  const float s = ts[0];
  const float c = ts[1];
  float* row = (h < q_heads)
                   ? q + ((uint64_t)t * q_heads + h) * head_dim
                   : k + ((uint64_t)t * k_heads + (h - q_heads)) * head_dim;
  const float x0 = row[i];
  const float x1 = row[i + half];
  row[i] = x0 * c - x1 * s;
  row[i + half] = x0 * s + x1 * c;
}

// Per-head RMSNorm of Q and K followed by the half-split NeoX rotation (table == nullptr: no
// rotation, the NoPE layers), one 128-thread block per (token, head); bit-identical to
// rms_norm(q), rms_norm(k) and rope_neox_qk run one after the other (head_dim == 128).
__global__ void __launch_bounds__(128)
    QkNormRopeKernel(float* __restrict__ q, float* __restrict__ k,
                     const float* __restrict__ q_w, const float* __restrict__ k_w,
                     const float* __restrict__ table, uint32_t q_heads,
                     uint32_t k_heads, float eps, uint32_t dim) {
  __shared__ float scratch[32];
  __shared__ float row_s[128];
  const uint32_t t = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const bool is_q = h < q_heads;
  float* row = is_q ? q + ((uint64_t)t * q_heads + h) * 128u
                    : k + ((uint64_t)t * k_heads + (h - q_heads)) * 128u;
  const float* w = is_q ? q_w : k_w;
  const uint32_t i = threadIdx.x;
  const float xv = row[i];
  float ss = xv * xv;
  ss = BlockSum(ss, scratch);
  const float scale = rsqrtf(ss / (float)dim + eps);  // runtime dim: the same division as RmsNormKernel
  const float v = xv * scale;
  const float y = w ? v * w[i] : v;
  if (table == nullptr) {
    row[i] = y;
    return;
  }
  row_s[i] = y;
  __syncthreads();
  if (i < 64u) {
    const float* ts = table + ((uint64_t)t * 64u + i) * 2u;
    const float sn = ts[0];
    const float cs = ts[1];
    const float x0 = row_s[i];
    const float x1 = row_s[i + 64u];
    row[i] = x0 * cs - x1 * sn;
    row[i + 64u] = x0 * sn + x1 * cs;
  }
}

// --------------------------------------------------- NVFP4 & KV Cache Store

__global__ void RoundNvfp4Kernel(const float* __restrict__ src,
                                 float* __restrict__ dst, uint64_t n_groups) {
  const uint64_t g = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= n_groups) return;
  const float* x = src + g * 16u;
  float* y = dst + g * 16u;
  float v[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = x[j];
  RoundNvfp4Group16(v);
#pragma unroll
  for (int j = 0; j < 16; ++j) y[j] = v[j];
}

// One thread per group of 16 floats across K and V of [n][n_kv_head][head_dim].
__global__ void KvStoreF16Kernel(const float* __restrict__ k,
                                 const float* __restrict__ v,
                                 _Float16* __restrict__ k_cache,
                                 _Float16* __restrict__ v_cache, uint32_t ring,
                                 const int32_t* __restrict__ pos, uint32_t n,
                                 uint32_t row_elems, int round_nvfp4) {
  const uint32_t groups_per_row = row_elems >> 4u;
  const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t total_groups = (uint64_t)n * groups_per_row;
  if (gid >= total_groups) return;

  const uint32_t t = static_cast<uint32_t>(gid / groups_per_row);
  const uint32_t off = static_cast<uint32_t>(gid % groups_per_row) << 4u;
  const uint32_t slot = static_cast<uint32_t>(pos[t]) % ring;

  const float* ks = k + (uint64_t)t * row_elems + off;
  const float* vs = v + (uint64_t)t * row_elems + off;
  _Float16* kd = k_cache + (uint64_t)slot * row_elems + off;
  _Float16* vd = v_cache + (uint64_t)slot * row_elems + off;

  float kv[16];
  float vv[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    kv[j] = ks[j];
    vv[j] = vs[j];
  }
  if (round_nvfp4) {
    RoundNvfp4Group16(kv);
    RoundNvfp4Group16(vv);
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    kd[j] = static_cast<_Float16>(kv[j]);
    vd[j] = static_cast<_Float16>(vv[j]);
  }
}

// Compute k_blk_cache[b][0..head_dim) = round_nvfp4(mean_{j=0..bs-1}
// k_cache[b*bs + j][kv_head=0][0..head_dim)) for blocks [b_first, b_end).
// One thread per group of 16 elements in head_dim (e.g. 8 threads per block).
__global__ void UpdateBlockKeysKernel(const _Float16* __restrict__ k_cache,
                                      _Float16* __restrict__ k_blk_cache,
                                      uint32_t b_first, uint32_t n_blocks,
                                      uint32_t n_kv_head, uint32_t head_dim,
                                      uint32_t block_size) {
  const uint32_t groups_per_head = head_dim >> 4u;
  const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (uint64_t)n_blocks * groups_per_head) return;

  const uint32_t b = b_first + static_cast<uint32_t>(gid / groups_per_head);
  const uint32_t off = static_cast<uint32_t>(gid % groups_per_head) << 4u;
  const uint64_t kv_row_stride = (uint64_t)n_kv_head * head_dim;
  const float inv_bs = 1.0f / static_cast<float>(block_size);

  float v[16] = {};
  const uint32_t p0 = b * block_size;
  for (uint32_t j = 0; j < block_size; ++j) {
    const _Float16* src = k_cache + (uint64_t)(p0 + j) * kv_row_stride + off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      v[d] += static_cast<float>(src[d]);
    }
  }
#pragma unroll
  for (int d = 0; d < 16; ++d) v[d] *= inv_bs;
  RoundNvfp4Group16(v);

  _Float16* dst = k_blk_cache + (uint64_t)b * head_dim + off;
#pragma unroll
  for (int d = 0; d < 16; ++d) dst[d] = static_cast<_Float16>(v[d]);
}

// Batched SWA ring backup (restore=0) / restore (restore=1) across all SWA
// layers and slots t in [t_begin, t_end) in one launch.
__global__ void __launch_bounds__(128)
    SwaRingTransferKernel(uint16_t* __restrict__ swa_k,
                          uint16_t* __restrict__ swa_v,
                          uint16_t* __restrict__ backup_k,
                          uint16_t* __restrict__ backup_v, uint32_t ring,
                          uint32_t row_elems, uint32_t max_slots,
                          uint32_t pos_start, uint32_t t_begin, int restore) {
  const uint32_t s = blockIdx.x;
  const uint32_t t = t_begin + blockIdx.y;
  const uint32_t slot = (pos_start + t) % ring;
  const uint64_t ring_off = ((uint64_t)s * ring + slot) * row_elems;
  const uint64_t bak_off = ((uint64_t)s * max_slots + t) * row_elems;

  if ((row_elems & 7u) == 0u) {
    const uint32_t vec_elems = row_elems >> 3u;
    const uint32_t total_vec = vec_elems * 2u;
    for (uint32_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
      const bool is_v = (i >= vec_elems);
      const uint32_t vi = is_v ? (i - vec_elems) : i;
      uint4* r_ptr =
          reinterpret_cast<uint4*>((is_v ? swa_v : swa_k) + ring_off);
      uint4* b_ptr =
          reinterpret_cast<uint4*>((is_v ? backup_v : backup_k) + bak_off);
      if (restore) {
        r_ptr[vi] = b_ptr[vi];
      } else {
        b_ptr[vi] = r_ptr[vi];
      }
    }
  } else {
    const uint32_t total = row_elems * 2u;
    for (uint32_t i = threadIdx.x; i < total; i += blockDim.x) {
      const bool is_v = (i >= row_elems);
      const uint32_t ei = is_v ? (i - row_elems) : i;
      uint16_t* r_ptr = (is_v ? swa_v : swa_k) + ring_off;
      uint16_t* b_ptr = (is_v ? backup_v : backup_k) + bak_off;
      if (restore) {
        r_ptr[ei] = b_ptr[ei];
      } else {
        b_ptr[ei] = r_ptr[ei];
      }
    }
  }
}

// -------------------------------------------------- Sliding-Window GQA (128)

// LDS-tiled 12-warp GQA kernel for head_dim = 128, gqa_ratio = 12 (48 / 4).
// One block of 384 threads handles one (token t, kv_head kvh) across all 12
// Q heads in that KV group, loading TILE_K=16 K/V rows cooperatively into LDS.
constexpr uint32_t kGqaTileK = 24;  // 24 rows x 16 uint4 = 384 loads: one per thread of the 12-warp block

// Online-softmax update of one query head (one warp, 4 dims per lane) with the
// rows of an LDS tile; rows are taken four at a time so the four dot products
// and their warp sums overlap. kKeys: skip rows whose s_key < 0 (sparse path).
template <bool kKeys>
__device__ __forceinline__ void AttnRows(const _Float16 (*s_k)[128],
                                         const _Float16 (*s_v)[128],
                                         const int32_t* s_key, uint32_t rows,
                                         uint32_t lane, const float4& qv,
                                         float scale, float& m, float& d,
                                         float4& acc) {
  uint32_t r = 0;
  for (; r + 4u <= rows; r += 4u) {
    float dot[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      const float4 kv = LoadHalf4(&s_k[r + j][lane * 4u]);
      dot[j] = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      dot[j] = WarpSum(dot[j]) * scale;
      if (kKeys && s_key[r + j] < 0) dot[j] = -INFINITY;
    }
    const float m_new = fmaxf(fmaxf(m, fmaxf(dot[0], dot[1])), fmaxf(dot[2], dot[3]));
    if (m_new == -INFINITY) continue;
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    float p[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) p[j] = (dot[j] == -INFINITY) ? 0.0f : expf(dot[j] - m_new);
    d = d * alpha + ((p[0] + p[1]) + (p[2] + p[3]));
    float4 a = float4{acc.x * alpha, acc.y * alpha, acc.z * alpha, acc.w * alpha};
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      if (p[j] != 0.0f) {
        const float4 vv = LoadHalf4(&s_v[r + j][lane * 4u]);
        a.x = fmaf(p[j], vv.x, a.x);
        a.y = fmaf(p[j], vv.y, a.y);
        a.z = fmaf(p[j], vv.z, a.z);
        a.w = fmaf(p[j], vv.w, a.w);
      }
    }
    acc = a;
    m = m_new;
  }
  for (; r < rows; ++r) {
    if (kKeys && s_key[r] < 0) continue;
    const float4 kv = LoadHalf4(&s_k[r][lane * 4u]);
    const float4 vv = LoadHalf4(&s_v[r][lane * 4u]);
    float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    dot = WarpSum(dot) * scale;
    const float m_new = fmaxf(m, dot);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    const float pv = expf(dot - m_new);
    d = d * alpha + pv;
    m = m_new;
    acc.x = fmaf(acc.x, alpha, pv * vv.x);
    acc.y = fmaf(acc.y, alpha, pv * vv.y);
    acc.z = fmaf(acc.z, alpha, pv * vv.z);
    acc.w = fmaf(acc.w, alpha, pv * vv.w);
  }
}

template <uint32_t kGqaRatio>
__global__ void __launch_bounds__(32 * kGqaRatio)
    SwaGqa128Kernel(const float* __restrict__ q,
                    const _Float16* __restrict__ k_cache,
                    const _Float16* __restrict__ v_cache,
                    const float* __restrict__ k_cur,
                    const float* __restrict__ v_cur, uint32_t pos_start,
                    uint32_t ring, const int32_t* __restrict__ pos, float scale,
                    float* __restrict__ out, uint32_t n_head,
                    uint32_t n_kv_head, uint32_t window,
                    float* __restrict__ part, uint32_t nsplit) {
  __shared__ __attribute__((aligned(16))) _Float16 s_k[kGqaTileK][128];
  __shared__ __attribute__((aligned(16))) _Float16 s_v[kGqaTileK][128];

  const uint32_t kvh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const uint32_t h = kvh * kGqaRatio + warp;

  const uint32_t p = static_cast<uint32_t>(pos[t]);
  const uint32_t k_end = p + 1u;
  uint32_t k_start = (k_end > window) ? (k_end - window) : 0u;
  uint32_t k_hi = k_end;
  const uint32_t sp = blockIdx.z;
  if (nsplit > 1u) {  // split-KV decode: this block takes one slice of the window
    const uint32_t len = k_end - k_start;
    const uint32_t chunk =
        (((len + nsplit - 1u) / nsplit + kGqaTileK - 1u) / kGqaTileK) * kGqaTileK;
    const uint32_t lo = k_start + sp * chunk;
    k_hi = (lo < k_end) ? min(k_end, lo + chunk) : lo;
    k_start = lo;
  }

  const float4 qv = *reinterpret_cast<const float4*>(
      q + ((uint64_t)t * n_head + h) * 128u + lane * 4u);

  float m = -INFINITY;
  float d = 0.0f;
  float4 acc = float4{0.0f, 0.0f, 0.0f, 0.0f};

  constexpr uint32_t kVecsPerTile = kGqaTileK * 16u;  // uint4s (8 halfs each)
  const uint64_t kv_stride = (uint64_t)n_kv_head * 128u;
  const uint64_t kvh_off = (uint64_t)kvh * 128u;

  for (uint32_t k0 = k_start; k0 < k_hi; k0 += kGqaTileK) {
    const uint32_t rows = min(kGqaTileK, k_hi - k0);
    if (tid < kVecsPerTile) {
      const uint32_t r = tid >> 4u;
      const uint32_t c = tid & 15u;
      if (r < rows) {
        const uint32_t kp = k0 + r;
        if (k_cur != nullptr && kp >= pos_start) {
          const uint64_t off =
              (uint64_t)(kp - pos_start) * kv_stride + kvh_off + c * 8u;
          const float4 kf0 = *reinterpret_cast<const float4*>(k_cur + off);
          const float4 kf1 = *reinterpret_cast<const float4*>(k_cur + off + 4u);
          const float4 vf0 = *reinterpret_cast<const float4*>(v_cur + off);
          const float4 vf1 = *reinterpret_cast<const float4*>(v_cur + off + 4u);
          s_k[r][c * 8u + 0u] = static_cast<_Float16>(kf0.x);
          s_k[r][c * 8u + 1u] = static_cast<_Float16>(kf0.y);
          s_k[r][c * 8u + 2u] = static_cast<_Float16>(kf0.z);
          s_k[r][c * 8u + 3u] = static_cast<_Float16>(kf0.w);
          s_k[r][c * 8u + 4u] = static_cast<_Float16>(kf1.x);
          s_k[r][c * 8u + 5u] = static_cast<_Float16>(kf1.y);
          s_k[r][c * 8u + 6u] = static_cast<_Float16>(kf1.z);
          s_k[r][c * 8u + 7u] = static_cast<_Float16>(kf1.w);
          s_v[r][c * 8u + 0u] = static_cast<_Float16>(vf0.x);
          s_v[r][c * 8u + 1u] = static_cast<_Float16>(vf0.y);
          s_v[r][c * 8u + 2u] = static_cast<_Float16>(vf0.z);
          s_v[r][c * 8u + 3u] = static_cast<_Float16>(vf0.w);
          s_v[r][c * 8u + 4u] = static_cast<_Float16>(vf1.x);
          s_v[r][c * 8u + 5u] = static_cast<_Float16>(vf1.y);
          s_v[r][c * 8u + 6u] = static_cast<_Float16>(vf1.z);
          s_v[r][c * 8u + 7u] = static_cast<_Float16>(vf1.w);
        } else {
          const uint32_t slot = kp % ring;
          const uint64_t off = (uint64_t)slot * kv_stride + kvh_off + c * 8u;
          *reinterpret_cast<uint4*>(&s_k[r][c * 8u]) =
              *reinterpret_cast<const uint4*>(k_cache + off);
          *reinterpret_cast<uint4*>(&s_v[r][c * 8u]) =
              *reinterpret_cast<const uint4*>(v_cache + off);
        }
      }
    }
    __syncthreads();

    AttnRows<false>(s_k, s_v, nullptr, rows, lane, qv, scale, m, d, acc);
    __syncthreads();
  }

  if (nsplit > 1u) {
    float* pp = part + (((uint64_t)t * n_head + h) * nsplit + sp) * 132u;
    if (lane == 0) {
      pp[0] = m;
      pp[1] = d;
    }
    *reinterpret_cast<float4*>(pp + 4u + lane * 4u) = acc;
    return;
  }
  const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
  acc.x *= inv_d;
  acc.y *= inv_d;
  acc.z *= inv_d;
  acc.w *= inv_d;
  *reinterpret_cast<float4*>(out + ((uint64_t)t * n_head + h) * 128u +
                             lane * 4u) = acc;
}

// -------------------------------------------------- 2-Level Lightning Indexer


// Coarse block scorer: block caches q_route[t][12][128] in LDS (6 KB), then
// 8 warps score 8 blocks at a time (each warp reads k_blk[b] once and dots
// against all 12 routing heads).
constexpr uint32_t kScoreWarps = 8;
constexpr uint32_t kScoreColsPerBlock = 64;

__global__ void __launch_bounds__(32 * kScoreWarps)
    ScoreBlocks128Kernel(const float* __restrict__ q, uint32_t n_head,
                         const _Float16* __restrict__ k_blk_cache,
                         const int32_t* __restrict__ pos,
                         float* __restrict__ scores, uint32_t n_blk,
                         uint32_t n_route, uint32_t block_size, float scale) {
  __shared__ __attribute__((aligned(16))) float s_q[12][128];
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  // LDS fill: first n_route Q heads, NVFP4 group-16 rounded (replaces the
  // former separate extract_q_route pass; rows t are contiguous in memory).
  const uint32_t groups_per_head = 128u >> 4u;
  for (uint32_t g = tid; g < n_route * groups_per_head; g += blockDim.x) {
    const uint32_t h = g / groups_per_head;
    const uint32_t off = (g % groups_per_head) << 4u;
    const float* src = q + ((uint64_t)t * n_head + h) * 128u + off;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = src[j];
    RoundNvfp4Group16(v);
    float* dst = &s_q[0][0] + g * 16u;
#pragma unroll
    for (int j = 0; j < 16; ++j) dst[j] = v[j];
  }
  __syncthreads();

  const int32_t pt = pos[t];
  const uint32_t b_start = blockIdx.x * kScoreColsPerBlock;
  const uint32_t b_end = min(n_blk, b_start + kScoreColsPerBlock);
  float* s_out = scores + (uint64_t)t * n_blk;

  for (uint32_t b = b_start + warp; b < b_end; b += kScoreWarps) {
    const int32_t blk_last = static_cast<int32_t>((b + 1u) * block_size) - 1;
    if (blk_last > pt) {
      if (lane == 0) s_out[b] = -INFINITY;
      continue;
    }
    const float4 kv = LoadHalf4(k_blk_cache + (uint64_t)b * 128u + lane * 4u);
    float sum = 0.0f;
    for (uint32_t h = 0; h < n_route; ++h) {
      const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][lane * 4u]);
      float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
      dot = WarpSum(dot);
      sum += fmaxf(dot, 0.0f);
    }
    if (lane == 0) s_out[b] = sum * scale;
  }
}

// Fine key scorer: caches q_route[t][12][128] in LDS, maps each candidate c to
// key_pos (direct or via pool_blocks), filters to [n_sink, pos[t] - n_recent],
// and scores against k_cache[key_pos][kv_head=0][0..127].
__global__ void __launch_bounds__(32 * kScoreWarps)
    ScoreKeys128Kernel(const float* __restrict__ q, uint32_t n_head,
                       const _Float16* __restrict__ k_cache,
                       const int32_t* __restrict__ pool_blocks,
                       const int32_t* __restrict__ pos,
                       float* __restrict__ scores,
                       int32_t* __restrict__ cand_keys, uint32_t n_cand,
                       uint32_t n_kv_head, uint32_t n_route,
                       uint32_t block_size, uint32_t n_sink, uint32_t n_recent,
                       int use_pool, float scale) {
  __shared__ __attribute__((aligned(16))) float s_q[12][128];
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  // LDS fill: first n_route Q heads, NVFP4 group-16 rounded (replaces the
  // former separate extract_q_route pass; rows t are contiguous in memory).
  const uint32_t groups_per_head = 128u >> 4u;
  for (uint32_t g = tid; g < n_route * groups_per_head; g += blockDim.x) {
    const uint32_t h = g / groups_per_head;
    const uint32_t off = (g % groups_per_head) << 4u;
    const float* src = q + ((uint64_t)t * n_head + h) * 128u + off;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = src[j];
    RoundNvfp4Group16(v);
    float* dst = &s_q[0][0] + g * 16u;
#pragma unroll
    for (int j = 0; j < 16; ++j) dst[j] = v[j];
  }
  __syncthreads();

  const int32_t pt = pos[t];
  const int32_t max_cand_pos = pt - static_cast<int32_t>(n_recent);
  const int32_t min_cand_pos = static_cast<int32_t>(n_sink);
  const uint32_t n_pool_blocks = use_pool ? (n_cand / block_size) : 0u;
  const int32_t* pb_row =
      use_pool ? (pool_blocks + (uint64_t)t * n_pool_blocks) : nullptr;
  const uint64_t kv_stride = (uint64_t)n_kv_head * 128u;

  const uint32_t c_start = blockIdx.x * kScoreColsPerBlock;
  const uint32_t c_end = min(n_cand, c_start + kScoreColsPerBlock);
  float* s_out = scores + (uint64_t)t * n_cand;
  int32_t* k_out = cand_keys ? (cand_keys + (uint64_t)t * n_cand) : nullptr;

  // This lane's 4 dims of every routing head stay in registers for the whole loop.
  float4 qreg[12];
#pragma unroll
  for (uint32_t h = 0; h < 12u; ++h) {
    qreg[h] = (h < n_route) ? *reinterpret_cast<const float4*>(&s_q[h][lane * 4u])
                            : float4{0.0f, 0.0f, 0.0f, 0.0f};
  }

  for (uint32_t c = c_start + warp; c < c_end; c += kScoreWarps) {
    int32_t key_pos;
    if (use_pool) {
      const uint32_t pb = c / block_size;
      const uint32_t off = c % block_size;
      const int32_t blk = pb_row[pb];
      key_pos = (blk >= 0) ? (blk * static_cast<int32_t>(block_size) +
                              static_cast<int32_t>(off))
                           : -1;
    } else {
      key_pos = static_cast<int32_t>(c);
    }
    if (lane == 0 && k_out) k_out[c] = key_pos;

    if (key_pos < min_cand_pos || key_pos > max_cand_pos) {
      if (lane == 0) s_out[c] = -INFINITY;
      continue;
    }

    const float4 kv =
        LoadHalf4(k_cache + (uint64_t)key_pos * kv_stride + lane * 4u);
    // 12 independent dots (heads >= n_route have zero q rows and add nothing): the
    // warp reductions do not depend on each other, so they overlap.
    float dv[12];
#pragma unroll
    for (uint32_t h = 0; h < 12u; ++h) {
      dv[h] = qreg[h].x * kv.x + qreg[h].y * kv.y + qreg[h].z * kv.z + qreg[h].w * kv.w;
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < 12u; ++h) sum += fmaxf(WarpSum(dv[h]), 0.0f);
    if (lane == 0) s_out[c] = sum * scale;
  }
}

// Order-preserving float -> uint32 mapping (-0.0f normalized to +0.0f).
__device__ __forceinline__ uint32_t FloatToOrdered(float x) {
  uint32_t u = __float_as_uint(x);
  if (u == 0x80000000u) u = 0u;
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

// Deterministic 4-pass 256-bin radix top-k over one row of `count` floats.
// Excludes -INFINITY and NaN; breaks ties by ascending index; pads trailing
// slots with -1 if fewer than k finite scores exist.
__global__ void __launch_bounds__(256)
    TopkRadixKernel(const float* __restrict__ scores,
                    const int32_t* __restrict__ map_keys,
                    int32_t* __restrict__ out_idx, uint32_t count, uint32_t k,
                    uint32_t out_stride) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_remaining;
  __shared__ uint32_t s_found_all;
  __shared__ uint32_t s_emitted;
  __shared__ uint32_t s_warp_tot[8];

  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  const float* row = scores + (uint64_t)t * count;
  const int32_t* mrow = map_keys ? (map_keys + (uint64_t)t * count) : nullptr;
  int32_t* out_row = out_idx + (uint64_t)t * out_stride;

  if (tid == 0) {
    s_prefix = 0u;
    s_remaining = k;
    s_found_all = 0u;
    s_emitted = 0u;
  }
  __syncthreads();

  // 4 MSB-to-LSB 8-bit passes to locate exact k-th largest score threshold.
  for (int pass = 0; pass < 4; ++pass) {
    if (s_found_all) break;
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
    const uint32_t prefix = s_prefix;

    hist[tid] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < count; i += 256u) {
      const float s = row[i];
      if (!(s > -INFINITY)) continue;
      const uint32_t key = FloatToOrdered(s);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      uint32_t acc = 0u;
      const uint32_t rem = s_remaining;
      int chosen = -1;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (acc + c >= rem) {
          chosen = b;
          break;
        }
        acc += c;
      }
      if (chosen < 0) {
        s_found_all = 1u;
      } else {
        s_remaining = rem - acc;
        s_prefix = prefix | (static_cast<uint32_t>(chosen) << shift);
      }
    }
    __syncthreads();
  }

  auto emit_pass = [&](int mode, uint32_t thresh) {
    for (uint32_t base = 0; base < count && s_emitted < k; base += 256u) {
      const uint32_t i = base + tid;
      bool match = false;
      if (i < count) {
        const float s = row[i];
        if (s > -INFINITY) {
          if (mode == 0) {
            match = true;
          } else {
            const uint32_t key = FloatToOrdered(s);
            match = (mode == 1) ? (key > thresh) : (key == thresh);
          }
        }
      }
      const uint32_t ballot = static_cast<uint32_t>(__ballot(match));
      const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
      const uint32_t wtot = __popc(ballot);
      if (lane == 0) s_warp_tot[warp] = wtot;
      __syncthreads();

      uint32_t warp_base = 0u;
      uint32_t chunk_tot = 0u;
#pragma unroll
      for (uint32_t w = 0; w < 8u; ++w) {
        if (w < warp) warp_base += s_warp_tot[w];
        chunk_tot += s_warp_tot[w];
      }
      if (match) {
        const uint32_t pos_out = s_emitted + warp_base + lane_off;
        if (pos_out < k) {
          out_row[pos_out] = mrow ? mrow[i] : static_cast<int32_t>(i);
        }
      }
      __syncthreads();
      if (tid == 0) s_emitted = min(k, s_emitted + chunk_tot);
      __syncthreads();
    }
  };

  if (s_found_all) {
    emit_pass(0, 0u);
  } else {
    const uint32_t thresh = s_prefix;
    emit_pass(1, thresh);  // strictly greater than threshold
    if (s_emitted < k) {
      emit_pass(2, thresh);  // ties at threshold in ascending index order
    }
  }

  for (uint32_t j = s_emitted + tid; j < k; j += 256u) {
    out_row[j] = -1;
  }
}

__global__ void AppendAlwaysKeysKernel(int32_t* __restrict__ attend_keys,
                                       const int32_t* __restrict__ pos,
                                       uint32_t n, uint32_t top_k,
                                       uint32_t n_sink, uint32_t n_recent) {
  const uint32_t always = n_sink + n_recent;
  const uint32_t n_attend = top_k + always;
  const uint32_t t = blockIdx.y;
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n || j >= always) return;

  const int32_t pt = pos[t];
  int32_t* dst = attend_keys + (uint64_t)t * n_attend + top_k;
  if (j < n_sink) {
    const int32_t sj = static_cast<int32_t>(j);
    dst[j] = (sj <= pt) ? sj : -1;
  } else {
    const int32_t r = static_cast<int32_t>(j - n_sink);
    const int32_t pj = pt - static_cast<int32_t>(n_recent) + 1 + r;
    // Exclude [0, n_sink) so short prefixes never duplicate sink keys.
    dst[j] = (pj >= static_cast<int32_t>(n_sink) && pj <= pt) ? pj : -1;
  }
}

// --------------------------------------------------- Sparse / Dense GQA (128)

// LDS-tiled 12-warp GQA for head_dim = 128, gqa_ratio = 12 (48 / 4).
// dense_mode == 1: attends directly to keys [0 .. pos[t]].
// dense_mode == 0: attends to valid entries (>= 0) of attend_keys[t][0..n_attend).
template <uint32_t kGqaRatio>
__global__ void __launch_bounds__(32 * kGqaRatio)
    SparseGqa128Kernel(const float* __restrict__ q,
                       const _Float16* __restrict__ k_cache,
                       const _Float16* __restrict__ v_cache,
                       const int32_t* __restrict__ attend_keys,
                       uint32_t n_attend, const int32_t* __restrict__ pos,
                       float scale, float* __restrict__ out, uint32_t n_head,
                       uint32_t n_kv_head, int dense_mode,
                       float* __restrict__ part, uint32_t nsplit) {
  __shared__ __attribute__((aligned(16))) _Float16 s_k[kGqaTileK][128];
  __shared__ __attribute__((aligned(16))) _Float16 s_v[kGqaTileK][128];
  __shared__ int32_t s_key[kGqaTileK];

  const uint32_t kvh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const uint32_t h = kvh * kGqaRatio + warp;

  const uint32_t total =
      dense_mode ? (static_cast<uint32_t>(pos[t]) + 1u) : n_attend;
  const int32_t* arow =
      dense_mode ? nullptr : (attend_keys + (uint64_t)t * n_attend);
  uint32_t lo = 0u, hi = total;
  const uint32_t sp = blockIdx.z;
  if (nsplit > 1u) {  // split-KV decode: this block takes one slice of the keys
    const uint32_t chunk =
        (((total + nsplit - 1u) / nsplit + kGqaTileK - 1u) / kGqaTileK) * kGqaTileK;
    lo = sp * chunk;
    hi = (lo < total) ? min(total, lo + chunk) : lo;
  }

  const float4 qv = *reinterpret_cast<const float4*>(
      q + ((uint64_t)t * n_head + h) * 128u + lane * 4u);

  float m = -INFINITY;
  float d = 0.0f;
  float4 acc = float4{0.0f, 0.0f, 0.0f, 0.0f};

  constexpr uint32_t kVecsPerTile = kGqaTileK * 16u;
  const uint64_t kv_stride = (uint64_t)n_kv_head * 128u;
  const uint64_t kvh_off = (uint64_t)kvh * 128u;

  for (uint32_t base = lo; base < hi; base += kGqaTileK) {
    const uint32_t rows = min(kGqaTileK, hi - base);
    if (tid < kGqaTileK) {
      if (tid < rows) {
        s_key[tid] =
            dense_mode ? static_cast<int32_t>(base + tid) : arow[base + tid];
      } else {
        s_key[tid] = -1;
      }
    }
    __syncthreads();

    if (tid < kVecsPerTile) {
      const uint32_t r = tid >> 4u;
      const uint32_t c = tid & 15u;
      const int32_t kp = s_key[r];
      if (kp >= 0) {
        const uint64_t off = (uint64_t)kp * kv_stride + kvh_off + c * 8u;
        *reinterpret_cast<uint4*>(&s_k[r][c * 8u]) =
            *reinterpret_cast<const uint4*>(k_cache + off);
        *reinterpret_cast<uint4*>(&s_v[r][c * 8u]) =
            *reinterpret_cast<const uint4*>(v_cache + off);
      }
    }
    __syncthreads();

    AttnRows<true>(s_k, s_v, s_key, rows, lane, qv, scale, m, d, acc);
    __syncthreads();
  }

  if (nsplit > 1u) {
    float* pp = part + (((uint64_t)t * n_head + h) * nsplit + sp) * 132u;
    if (lane == 0) {
      pp[0] = m;
      pp[1] = d;
    }
    *reinterpret_cast<float4*>(pp + 4u + lane * 4u) = acc;
    return;
  }
  const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
  acc.x *= inv_d;
  acc.y *= inv_d;
  acc.z *= inv_d;
  acc.w *= inv_d;
  *reinterpret_cast<float4*>(out + ((uint64_t)t * n_head + h) * 128u +
                             lane * 4u) = acc;
}

// ------------------------------------------- SWA prefill attention on WMMA (gfx11)
//
// One block = one KV head x 16 consecutive tokens; wave w = Q head kvh*12 + w. The 16
// tokens of a head are the 16 columns of the WMMA operands, so the K / V tiles in LDS are
// shared by 16 tokens x 12 heads. S^T = K . Q^T (A = K rows, B = Q columns), then the
// online softmax runs per column in registers, O^T += V^T . P^T (A = V^T from a transposed
// LDS tile, B = P). Operand layout as in kolibri_f16_mm.hip.cpp: lane (row|col) = lane % 16,
// 16 halves per lane = its own 8 K values (offset 8 * (lane / 16)) followed by the other
// half-wave's 8 (permlanex16); accumulator element e of a lane is row 2e + lane / 16.
// Q and P are rounded to binary16 (accumulation in FP32), as in any FP16 flash attention.
typedef _Float16 SwaHalf16 __attribute__((ext_vector_type(16)));
typedef _Float16 SwaHalf8 __attribute__((ext_vector_type(8)));
typedef float SwaFloat8 __attribute__((ext_vector_type(8)));
typedef uint32_t SwaU32x4 __attribute__((ext_vector_type(4)));

constexpr uint32_t kSwaTok = 16;      // tokens per block (WMMA columns)
constexpr uint32_t kSwaStage = 32;    // keys per LDS stage
constexpr uint32_t kSwaKPitch = 136;  // halves per K row in LDS (128 + 8)
constexpr uint32_t kSwaVPitch = 40;   // halves per V^T row in LDS (32 + 8)

__device__ __forceinline__ uint32_t SwaOtherHalf(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, true);
}

__device__ __forceinline__ SwaHalf16 SwaFrag(const SwaU32x4& own) {
  uint32_t w[8] = {own[0], own[1], own[2], own[3], 0u, 0u, 0u, 0u};
#pragma unroll
  for (int i = 0; i < 4; ++i) w[4 + i] = SwaOtherHalf(w[i]);
  return __builtin_bit_cast(SwaHalf16, w);
}

__device__ __forceinline__ SwaU32x4 SwaPack8(float4 a, float4 b) {
  const SwaHalf8 h = {(_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                      (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
  return __builtin_bit_cast(SwaU32x4, h);
}

__global__ void __launch_bounds__(384)
    SwaWmmaKernel(const float* __restrict__ q,
                  const _Float16* __restrict__ k_cache,
                  const _Float16* __restrict__ v_cache,
                  const float* __restrict__ k_cur,
                  const float* __restrict__ v_cur, uint32_t pos_start,
                  uint32_t ring, const int32_t* __restrict__ pos, float scale,
                  float* __restrict__ out, _Float16* __restrict__ out_h, uint32_t n, uint32_t n_head,
                  uint32_t n_kv_head, uint32_t window) {
  __shared__ __attribute__((aligned(16))) _Float16 s_k[kSwaStage * kSwaKPitch];
  __shared__ __attribute__((aligned(16))) _Float16 s_vt[128 * kSwaVPitch];

  const uint32_t kvh = blockIdx.x;
  const uint32_t t0 = blockIdx.y * kSwaTok;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5u;
  const uint32_t h = lane >> 4u;
  const uint32_t col = lane & 15u;
  const uint32_t head = kvh * 12u + wave;
  const uint32_t tcol = t0 + col;
  const bool tok_ok = tcol < n;
  const int32_t p_c = tok_ok ? pos[tcol] : -1;
  const int32_t p_first = pos[t0];
  const int32_t p_last = pos[min(t0 + kSwaTok - 1u, n - 1u)];
  int32_t lo = p_first + 1 - static_cast<int32_t>(window);
  if (lo < 0) lo = 0;
  const int32_t hi = p_last;  // inclusive

  // Q^T operand (B), 8 k-steps of 16 dims, rounded to binary16.
  SwaHalf16 qf[8];
  {
    const float* qrow = q + ((uint64_t)(tok_ok ? tcol : 0u) * n_head + head) * 128u;
#pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) {
      const float4 a = *reinterpret_cast<const float4*>(qrow + 16u * s + 8u * h);
      const float4 b = *reinterpret_cast<const float4*>(qrow + 16u * s + 8u * h + 4u);
      qf[s] = SwaFrag(SwaPack8(a, b));
    }
  }

  float m = -INFINITY, l = 0.0f;
  SwaFloat8 o[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) o[t] = SwaFloat8{};

  for (int32_t kb = lo; kb <= hi; kb += static_cast<int32_t>(kSwaStage)) {
    __syncthreads();
    for (uint32_t idx = tid; idx < kSwaStage * 16u; idx += 384u) {
      const uint32_t j = idx >> 4u;
      const uint32_t c = idx & 15u;
      const int32_t kp = kb + static_cast<int32_t>(j);
      SwaU32x4 kk = SwaU32x4{0u, 0u, 0u, 0u};
      SwaU32x4 vv = SwaU32x4{0u, 0u, 0u, 0u};
      if (kp <= hi) {
        if (k_cur != nullptr && kp >= static_cast<int32_t>(pos_start)) {
          const uint64_t off =
              ((uint64_t)(kp - pos_start) * n_kv_head + kvh) * 128u + c * 8u;
          kk = SwaPack8(*reinterpret_cast<const float4*>(k_cur + off),
                        *reinterpret_cast<const float4*>(k_cur + off + 4u));
          vv = SwaPack8(*reinterpret_cast<const float4*>(v_cur + off),
                        *reinterpret_cast<const float4*>(v_cur + off + 4u));
        } else {
          const uint64_t off =
              ((uint64_t)(static_cast<uint32_t>(kp) % ring) * n_kv_head + kvh) * 128u + c * 8u;
          kk = *reinterpret_cast<const SwaU32x4*>(k_cache + off);
          vv = *reinterpret_cast<const SwaU32x4*>(v_cache + off);
        }
      }
      *reinterpret_cast<SwaU32x4*>(&s_k[j * kSwaKPitch + c * 8u]) = kk;
      const SwaHalf8 vh = __builtin_bit_cast(SwaHalf8, vv);
      // keys of a group of 16 sit parity-major: slot = (key & 1) * 8 + (key >> 1)
      const uint32_t slot = 16u * (j >> 4u) + (j & 1u) * 8u + ((j & 15u) >> 1u);
#pragma unroll
      for (uint32_t i = 0; i < 8u; ++i) s_vt[(c * 8u + i) * kSwaVPitch + slot] = vh[i];
    }
    __syncthreads();

#pragma unroll
    for (uint32_t gl = 0; gl < 2u; ++gl) {
      SwaFloat8 sacc = SwaFloat8{};
#pragma unroll
      for (uint32_t s = 0; s < 8u; ++s) {
        const SwaU32x4 own = *reinterpret_cast<const SwaU32x4*>(
            &s_k[(16u * gl + col) * kSwaKPitch + 16u * s + 8u * h]);
        sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(SwaFrag(own), qf[s], sacc);
      }
      float sv[8];
      float mx = -INFINITY;
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) {
        const int32_t key = kb + static_cast<int32_t>(16u * gl + 2u * e + h);
        const bool valid = tok_ok && key <= p_c &&
                           key >= p_c + 1 - static_cast<int32_t>(window);
        sv[e] = valid ? sacc[e] * scale : -INFINITY;
        mx = fmaxf(mx, sv[e]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
      const float m_new = fmaxf(m, mx);
      float alpha = 1.0f;
      float p[8];
      if (m_new == -INFINITY) {
#pragma unroll
        for (uint32_t e = 0; e < 8u; ++e) p[e] = 0.0f;
      } else {
        alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
#pragma unroll
        for (uint32_t e = 0; e < 8u; ++e) p[e] = (sv[e] == -INFINITY) ? 0.0f : expf(sv[e] - m_new);
      }
      float ps = 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) ps += p[e];
      l = l * alpha + ps;
      m = m_new;
#pragma unroll
      for (int t = 0; t < 8; ++t) o[t] *= alpha;
      const SwaU32x4 pown = SwaPack8(float4{p[0], p[1], p[2], p[3]}, float4{p[4], p[5], p[6], p[7]});
      const SwaHalf16 pf = SwaFrag(pown);
#pragma unroll
      for (uint32_t t = 0; t < 8u; ++t) {
        const SwaU32x4 own = *reinterpret_cast<const SwaU32x4*>(
            &s_vt[(16u * t + col) * kSwaVPitch + 16u * gl + 8u * h]);
        o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(SwaFrag(own), pf, o[t]);
      }
    }
  }

  const float ltot = l + __shfl_xor(l, 16, 32);
  const float inv = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
  if (tok_ok) {
    const uint64_t at = ((uint64_t)tcol * n_head + head) * 128u;
#pragma unroll
    for (uint32_t t = 0; t < 8u; ++t) {
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) {
        const float val = o[t][e] * inv;
        if (out_h != nullptr) out_h[at + 16u * t + 2u * e + h] = static_cast<_Float16>(val);
        else out[at + 16u * t + 2u * e + h] = val;
      }
    }
  }
}

// ---------------------------------- fine key scoring on WMMA, 16 tokens per block (prefill)
//
// Same scores as ScoreKeys128Kernel, computed per tile of 16 tokens (one wave per token)
// against 16-key blocks of K that are loaded once for the whole tile: S = Q_route . K^T
// with A = the token's 12 NVFP4-rounded routing heads (rows 12..15 zero), B = the K block
// (columns = its 16 keys); score = sum over heads of relu(S) = lane-local sum over the 8
// accumulator rows plus the other half-wave. Candidate layout is unchanged: with a pool the
// candidate of key block b is slot(b) * 16 + offset where slot is the block's position in
// the token's pool row (slotmap, built once per indexer layer); without a pool c = key.
// pool_blocks / slotmap / scores / cand_keys are relative to the first token of the launch.

__global__ void SlotMapKernel(const int32_t* __restrict__ pool,
                              uint16_t* __restrict__ slotmap, uint32_t n_pool_blocks,
                              uint32_t stride) {
  const uint32_t t = blockIdx.x;
  for (uint32_t s = threadIdx.x; s < n_pool_blocks; s += blockDim.x) {
    const int32_t blk = pool[(uint64_t)t * n_pool_blocks + s];
    if (blk >= 0) slotmap[(uint64_t)t * stride + blk] = static_cast<uint16_t>(s);
  }
}

__global__ void __launch_bounds__(512)
    ScoreKeysWmmaKernel(const float* __restrict__ q, uint32_t n_head,
                        const _Float16* __restrict__ k_cache,
                        const int32_t* __restrict__ pool_blocks,
                        const uint16_t* __restrict__ slotmap,
                        const int32_t* __restrict__ pos,
                        float* __restrict__ scores,
                        int32_t* __restrict__ cand_keys, uint32_t n,
                        uint32_t n_cand, uint32_t n_kv_head, uint32_t n_route,
                        uint32_t n_sink, uint32_t n_recent, int use_pool,
                        uint32_t n_blk, uint32_t n_pool_blocks,
                        uint32_t slot_stride, float scale) {
  extern __shared__ uint32_t s_mask[];  // use_pool: bits [16 * (blk & 1) + j] of word blk >> 1
  __shared__ __attribute__((aligned(16))) _Float16 s_k[16 * kSwaKPitch];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5u;
  const uint32_t h = lane >> 4u;
  const uint32_t col = lane & 15u;
  const uint32_t t0 = blockIdx.x * 16u;
  const uint32_t token = t0 + wave;
  const bool tok_ok = token < n;
  const uint32_t n_words = (n_blk + 1u) >> 1u;

  if (use_pool) {
    for (uint32_t i = tid; i < n_words; i += 512u) s_mask[i] = 0u;
    __syncthreads();
    for (uint32_t idx = tid; idx < 16u * n_pool_blocks; idx += 512u) {
      const uint32_t j = idx / n_pool_blocks;
      const uint32_t sl = idx - j * n_pool_blocks;
      const uint32_t tk = t0 + j;
      if (tk >= n) continue;
      const int32_t blk = pool_blocks[(uint64_t)tk * n_pool_blocks + sl];
      if (blk >= 0 && static_cast<uint32_t>(blk) < n_blk) {
        atomicOr(&s_mask[static_cast<uint32_t>(blk) >> 1u],
                 1u << (16u * (static_cast<uint32_t>(blk) & 1u) + j));
      } else {  // unused pool slot: its 16 candidates never qualify
        for (uint32_t c16 = 0; c16 < 16u; ++c16) {
          scores[(uint64_t)tk * n_cand + sl * 16u + c16] = -INFINITY;
          cand_keys[(uint64_t)tk * n_cand + sl * 16u + c16] = -1;
        }
      }
    }
  }

  // This wave's token: routing heads as WMMA rows (A), NVFP4 group-16 rounded.
  SwaHalf16 qa[8];
  {
    const float* qrow = q + ((uint64_t)(tok_ok ? token : 0u) * n_head + (col < n_route ? col : 0u)) * 128u;
#pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) {
      float4 a = *reinterpret_cast<const float4*>(qrow + 16u * s + 8u * h);
      float4 b = *reinterpret_cast<const float4*>(qrow + 16u * s + 8u * h + 4u);
      if (col >= n_route) {
        a = float4{0.0f, 0.0f, 0.0f, 0.0f};
        b = float4{0.0f, 0.0f, 0.0f, 0.0f};
      }
      float amax = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                         fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
      amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
      const float sc = RoundE4M3(fmaxf(__fdiv_rn(amax, 6.0f), 0.001953125f));
      a.x = RoundE2M1(__fdiv_rn(a.x, sc)) * sc;
      a.y = RoundE2M1(__fdiv_rn(a.y, sc)) * sc;
      a.z = RoundE2M1(__fdiv_rn(a.z, sc)) * sc;
      a.w = RoundE2M1(__fdiv_rn(a.w, sc)) * sc;
      b.x = RoundE2M1(__fdiv_rn(b.x, sc)) * sc;
      b.y = RoundE2M1(__fdiv_rn(b.y, sc)) * sc;
      b.z = RoundE2M1(__fdiv_rn(b.z, sc)) * sc;
      b.w = RoundE2M1(__fdiv_rn(b.w, sc)) * sc;
      qa[s] = SwaFrag(SwaPack8(a, b));
    }
  }
  __syncthreads();

  const int32_t pt = tok_ok ? pos[token] : -1;
  const int32_t p_last = pos[min(t0 + 15u, n - 1u)];
  const uint32_t b_end = min(n_blk, static_cast<uint32_t>(p_last / 16) + 1u);
  const uint64_t kv_stride = (uint64_t)n_kv_head * 128u;
  float* s_out = scores + (uint64_t)token * n_cand;
  int32_t* k_out = cand_keys + (uint64_t)token * n_cand;

  for (uint32_t b = 0; b < b_end; ++b) {
    const uint32_t mword = use_pool ? ((s_mask[b >> 1u] >> (16u * (b & 1u))) & 0xFFFFu) : 0xFFFFu;
    if (mword == 0u) continue;  // block-uniform
    __syncthreads();
    if (tid < 256u) {
      const uint32_t r = tid >> 4u;
      const uint32_t c = tid & 15u;
      *reinterpret_cast<SwaU32x4*>(&s_k[r * kSwaKPitch + c * 8u]) =
          *reinterpret_cast<const SwaU32x4*>(k_cache + (uint64_t)(b * 16u + r) * kv_stride + c * 8u);
    }
    __syncthreads();
    if (tok_ok && ((mword >> wave) & 1u) != 0u) {
      SwaFloat8 acc = SwaFloat8{};
#pragma unroll
      for (uint32_t s = 0; s < 8u; ++s) {
        const SwaU32x4 own = *reinterpret_cast<const SwaU32x4*>(
            &s_k[col * kSwaKPitch + 16u * s + 8u * h]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[s], SwaFrag(own), acc);
      }
      float sum = 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) sum += fmaxf(acc[e], 0.0f);
      sum += __shfl_xor(sum, 16, 32);
      const int32_t key_pos = static_cast<int32_t>(b * 16u + col);
      const float sc_out = (key_pos < static_cast<int32_t>(n_sink) ||
                            key_pos > pt - static_cast<int32_t>(n_recent))
                               ? -INFINITY
                               : sum * scale;
      if (lane < 16u) {
        const uint32_t slot = use_pool ? slotmap[(uint64_t)token * slot_stride + b] : b;
        const uint32_t c = slot * 16u + col;
        if (c < n_cand) {
          s_out[c] = sc_out;
          k_out[c] = key_pos;
        }
      }
    }
  }

  if (!use_pool && tok_ok) {  // candidates beyond the tile's last block never qualify
    for (uint32_t c = b_end * 16u + lane; c < n_cand; c += 32u) {
      s_out[c] = -INFINITY;
      k_out[c] = static_cast<int32_t>(c);
    }
  }
}

// ------------------------------------- sparse / dense GQA attention on WMMA (prefill, per token)
//
// One block = one KV head x one token, 4 waves. The 12 Q heads of the KV group are the WMMA
// columns (B), 16 gathered keys at a time are the rows (A): S = K . Q^T (8 k-steps of 16 dims),
// online softmax per column in registers, O^T += V^T . P^T with V^T transposed into a wave-private
// LDS tile. Wave w takes key groups w, w + 4, ...; the four partial (m, l, O) are merged through
// LDS. Layout conventions as in SwaWmmaKernel. attend_keys < 0 are holes; dense_mode attends to
// keys 0..pos[t].
constexpr uint32_t kSpWaves = 4;
constexpr uint32_t kSpVPitch = 24;  // halves per V^T row (16 key slots + 8)

__global__ void __launch_bounds__(32 * kSpWaves)
    SparseWmmaKernel(const float* __restrict__ q,
                     const _Float16* __restrict__ k_cache,
                     const _Float16* __restrict__ v_cache,
                     const int32_t* __restrict__ attend_keys, uint32_t n_attend,
                     const int32_t* __restrict__ pos, float scale,
                     float* __restrict__ out, _Float16* __restrict__ out_h, uint32_t n_head,
                     uint32_t n_kv_head, int dense_mode) {
  // the V^T tiles (main loop) and the per-wave partial outputs (merge) are never live together: one buffer
  constexpr uint32_t kVtBytes = kSpWaves * 128u * kSpVPitch * 2u;
  constexpr uint32_t kOutBytes = kSpWaves * 12u * 128u * 4u;
  static_assert(kOutBytes <= kVtBytes, "merge buffer must fit into the V^T buffer");
  __shared__ __attribute__((aligned(16))) unsigned char s_raw[kVtBytes];
  auto* s_vt = reinterpret_cast<_Float16(*)[128 * kSpVPitch]>(s_raw);
  __shared__ float s_m[kSpWaves][16];
  auto* s_o = reinterpret_cast<float(*)[12][128]>(s_raw);  // per-wave partials, summed in a fixed order (reproducible)
  __shared__ float s_l[kSpWaves][2][16];

  const uint32_t kvh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5u;
  const uint32_t h = lane >> 4u;
  const uint32_t col = lane & 15u;  // head within the group (columns >= 12 are padding)
  const uint32_t total = dense_mode ? static_cast<uint32_t>(pos[t]) + 1u : n_attend;
  const int32_t* arow = dense_mode ? nullptr : attend_keys + (uint64_t)t * n_attend;
  const uint64_t kv_stride = (uint64_t)n_kv_head * 128u;
  const uint64_t kvh_off = (uint64_t)kvh * 128u;

  // Q^T operand: head col of this KV group, binary16
  SwaHalf16 qf[8];
  {
    const uint32_t head = kvh * 12u + (col < 12u ? col : 0u);
    const float* qrow = q + ((uint64_t)t * n_head + head) * 128u;
#pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) {
      float4 a = *reinterpret_cast<const float4*>(qrow + 16u * s + 8u * h);
      float4 b = *reinterpret_cast<const float4*>(qrow + 16u * s + 8u * h + 4u);
      if (col >= 12u) {
        a = float4{0.0f, 0.0f, 0.0f, 0.0f};
        b = float4{0.0f, 0.0f, 0.0f, 0.0f};
      }
      qf[s] = SwaFrag(SwaPack8(a, b));
    }
  }

  float m = -INFINITY, l = 0.0f;
  SwaFloat8 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = SwaFloat8{};
  _Float16* vt = s_vt[wave];

  auto key_of = [&](uint32_t gg) -> int32_t {  // key of row (lane % 16) of group gg, -1 beyond the list
    const uint32_t idx = gg * 16u + col;
    return idx < total ? (dense_mode ? static_cast<int32_t>(idx) : arow[idx]) : -1;
  };
  int32_t kk_next = key_of(wave);
  for (uint32_t g = wave; g * 16u < total; g += kSpWaves) {
    const int32_t kk = kk_next;
    kk_next = key_of(g + kSpWaves);  // issued now, used by the next iteration
    const bool valid = kk >= 0;
    const uint32_t valid_bits = static_cast<uint32_t>(__ballot(valid && lane < 16u));
    const uint64_t k_row = (uint64_t)(valid ? kk : 0) * kv_stride + kvh_off;

    SwaFloat8 sacc = SwaFloat8{};
#pragma unroll
    for (uint32_t s2 = 0; s2 < 8u; ++s2) {
      const SwaU32x4 own =
          *reinterpret_cast<const SwaU32x4*>(k_cache + k_row + 16u * s2 + 8u * h);
      sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(SwaFrag(own), qf[s2], sacc);
    }

    // V rows -> V^T tile. Half-wave h takes the keys of parity h (key 2e + h, e = 0..7) of the group, lane
    // (col) takes 8 dims of each: the transposition happens in registers and every dim is written as one
    // 16-byte store (its 8 keys are adjacent slots 8h..8h+7 of the parity-major layout).
    {
      SwaU32x4 vrow[8];
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) {
        const int32_t kr = __shfl(kk, static_cast<int>(2u * e + h), 16);  // key 2e + h of the group
        vrow[e] = SwaU32x4{0u, 0u, 0u, 0u};
        if (kr >= 0)
          vrow[e] = *reinterpret_cast<const SwaU32x4*>(v_cache + (uint64_t)kr * kv_stride + kvh_off + col * 8u);
      }
#pragma unroll
      for (uint32_t i = 0; i < 8u; ++i) {
        SwaU32x4 w;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
          const uint32_t a0 = vrow[2u * j][i >> 1u], a1 = vrow[2u * j + 1u][i >> 1u];
          const uint32_t lo = (i & 1u) ? (a0 >> 16u) : (a0 & 0xFFFFu);
          const uint32_t hi = (i & 1u) ? (a1 >> 16u) : (a1 & 0xFFFFu);
          w[j] = lo | (hi << 16u);
        }
        *reinterpret_cast<SwaU32x4*>(&vt[(col * 8u + i) * kSpVPitch + 8u * h]) = w;
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    float sv[8];
    float mx = -INFINITY;
#pragma unroll
    for (uint32_t e = 0; e < 8u; ++e) {
      const uint32_t row = 2u * e + h;
      sv[e] = ((valid_bits >> row) & 1u) ? sacc[e] * scale : -INFINITY;
      mx = fmaxf(mx, sv[e]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float m_new = fmaxf(m, mx);
    float alpha = 1.0f;
    float p[8];
    if (m_new == -INFINITY) {
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) p[e] = 0.0f;
    } else {
      alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) p[e] = (sv[e] == -INFINITY) ? 0.0f : expf(sv[e] - m_new);
    }
    float ps = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < 8u; ++e) ps += p[e];
    l = l * alpha + ps;
    m = m_new;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] *= alpha;
    const SwaHalf16 pf = SwaFrag(SwaPack8(float4{p[0], p[1], p[2], p[3]}, float4{p[4], p[5], p[6], p[7]}));
#pragma unroll
    for (uint32_t d = 0; d < 8u; ++d) {
      const SwaU32x4 own = *reinterpret_cast<const SwaU32x4*>(&vt[(16u * d + col) * kSpVPitch + 8u * h]);
      o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(SwaFrag(own), pf, o[d]);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  }

  // merge the four waves: global max per head, then the scaled partials of every wave are written
  // to LDS and summed in the fixed order wave 0..3 (no atomics: the result is reproducible)
  if (lane < 16u) s_m[wave][lane] = m;
  __syncthreads();
  float big = -INFINITY;
#pragma unroll
  for (uint32_t w2 = 0; w2 < kSpWaves; ++w2) big = fmaxf(big, s_m[w2][col]);
  const float f = (m == -INFINITY || big == -INFINITY) ? 0.0f : expf(m - big);
  if (col < 12u) {
#pragma unroll
    for (uint32_t d = 0; d < 8u; ++d) {
#pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) s_o[wave][col][16u * d + 2u * e + h] = o[d][e] * f;
    }
  }
  s_l[wave][h][col] = l * f;
  __syncthreads();
  for (uint32_t i = tid; i < 12u * 128u; i += 32u * kSpWaves) {
    const uint32_t hd = i >> 7u;
    float acc_o = 0.0f, ls = 0.0f;
#pragma unroll
    for (uint32_t w2 = 0; w2 < kSpWaves; ++w2) {
      acc_o += s_o[w2][hd][i & 127u];
      ls += s_l[w2][0][hd] + s_l[w2][1][hd];
    }
    const float val = ls > 0.0f ? acc_o / ls : 0.0f;
    const uint64_t at = ((uint64_t)t * n_head + kvh * 12u + hd) * 128u + (i & 127u);
    if (out_h != nullptr) out_h[at] = static_cast<_Float16>(val);
    else out[at] = val;
  }
}

// Merge the split-KV partial softmaxes: part[t][h][split] = {m, d, pad, pad, acc[128]}.
__global__ void __launch_bounds__(128)
    AttnCombineKernel(const float* __restrict__ part, float* __restrict__ out,
                      uint32_t n_head, uint32_t nsplit) {
  const uint32_t h = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t i = threadIdx.x;
  const float* base = part + ((uint64_t)t * n_head + h) * nsplit * 132u;
  float M = -INFINITY;
  for (uint32_t s = 0; s < nsplit; ++s) M = fmaxf(M, base[s * 132u]);
  float L = 0.0f, a = 0.0f;
  for (uint32_t s = 0; s < nsplit; ++s) {
    const float ms = base[s * 132u];
    if (ms == -INFINITY) continue;
    const float w = expf(ms - M);
    L += base[s * 132u + 1u] * w;
    a += base[s * 132u + 4u + i] * w;
  }
  out[((uint64_t)t * n_head + h) * 128u + i] = (L > 0.0f) ? a / L : 0.0f;
}

uint32_t PickSplit(uint32_t n, uint32_t n_kv_head, uint32_t len,
                   const float* part) {
  if (part == nullptr || n == 0 || n > 16u || n_kv_head == 0) return 1u;
  const uint32_t want = 192u / (n_kv_head * n);
  const uint32_t by_len = len / 64u;
  const uint32_t s = min(min(want, by_len), 32u);
  return s < 2u ? 1u : s;
}

}  // namespace

// ------------------------------------------------------------------ C exports

extern "C" {

int kolibri_embed(int type, const void* table, const int32_t* tokens,
                  uint32_t n, uint32_t dim, float* out, hipStream_t stream) {
  if (n == 0) return 0;
  switch (type) {
    case KOLIBRI_TYPE_F32:
    case KOLIBRI_TYPE_F16:
    case KOLIBRI_TYPE_BF16:
      hipLaunchKernelGGL(EmbedFloatKernel, dim3(n), dim3(kBlock), 0, stream,
                         type, table, tokens, dim, out);
      return Status();
    case KOLIBRI_TYPE_Q8_0:
      if (dim % 32u != 0) return 1;
      hipLaunchKernelGGL(EmbedQ8_0Kernel, dim3(n), dim3(kBlock), 0, stream,
                         static_cast<const BlockQ8_0*>(table), tokens, dim,
                         out);
      return Status();
    case KOLIBRI_TYPE_Q4_0:
      if (dim % 32u != 0) return 1;
      hipLaunchKernelGGL(EmbedQ4_0Kernel, dim3(n), dim3(kBlock), 0, stream,
                         static_cast<const BlockQ4_0*>(table), tokens, dim,
                         out);
      return Status();
    case KOLIBRI_TYPE_Q4_K:
      if (dim % 256u != 0) return 1;
      hipLaunchKernelGGL((EmbedKQuantKernel<KOLIBRI_TYPE_Q4_K>), dim3(n),
                         dim3(128), 0, stream,
                         static_cast<const uint8_t*>(table), tokens, dim, out);
      return Status();
    case KOLIBRI_TYPE_Q5_K:
      if (dim % 256u != 0) return 1;
      hipLaunchKernelGGL((EmbedKQuantKernel<KOLIBRI_TYPE_Q5_K>), dim3(n),
                         dim3(128), 0, stream,
                         static_cast<const uint8_t*>(table), tokens, dim, out);
      return Status();
    case KOLIBRI_TYPE_Q6_K:
      if (dim % 256u != 0) return 1;
      hipLaunchKernelGGL((EmbedKQuantKernel<KOLIBRI_TYPE_Q6_K>), dim3(n),
                         dim3(128), 0, stream,
                         static_cast<const uint8_t*>(table), tokens, dim, out);
      return Status();
    default:
      return 1;
  }
}

int kolibri_rms_norm(const float* x, const float* weight, float* out,
                     uint32_t rows, uint32_t dim, uint32_t stride, float eps,
                     hipStream_t stream) {
  if (rows == 0) return 0;
  const uint32_t threads = dim <= 128u ? 128u : kBlock;
  hipLaunchKernelGGL(RmsNormKernel, dim3(rows), dim3(threads), 0, stream, x,
                     weight, out, dim, stride, eps);
  return Status();
}

int kolibri_rms_norm_add(const float* x, const float* weight, const float* res,
                         float* out, uint32_t rows, uint32_t dim, float eps,
                         hipStream_t stream) {
  if (rows == 0) return 0;
  hipLaunchKernelGGL(RmsNormAddKernel, dim3(rows), dim3(kBlock), 0, stream, x,
                     weight, res, out, dim, eps);
  return Status();
}

int kolibri_norm_add_norm(const float* x, const float* slots, uint32_t k_slots,
                          const float* post_w, float* hidden, const float* next_w,
                          float* norm_out, uint32_t rows, uint32_t dim, float eps,
                          hipStream_t stream) {
  if (rows == 0) return 0;
  if (dim == 0 || dim > 16u * kBlock || (next_w != nullptr && norm_out == nullptr)) return 1;
  hipLaunchKernelGGL(NormAddNormKernel, dim3(rows), dim3(kBlock), 0, stream, x, slots,
                     static_cast<const _Float16*>(nullptr), k_slots, post_w, hidden, next_w, norm_out,
                     static_cast<_Float16*>(nullptr), dim, eps);
  return Status();
}

int kolibri_norm_add_norm_h(const float* x, const uint16_t* slots_h, uint32_t k_slots,
                            const float* post_w, float* hidden, const float* next_w,
                            float* norm_out, uint16_t* norm_out_h, uint32_t rows, uint32_t dim,
                            float eps, hipStream_t stream) {
  if (rows == 0) return 0;
  if (dim == 0 || dim > 16u * kBlock || next_w == nullptr || norm_out == nullptr ||
      norm_out_h == nullptr) {
    return 1;
  }
  hipLaunchKernelGGL(NormAddNormKernel, dim3(rows), dim3(kBlock), 0, stream, x,
                     static_cast<const float*>(nullptr),
                     reinterpret_cast<const _Float16*>(slots_h), k_slots, post_w, hidden, next_w,
                     norm_out, reinterpret_cast<_Float16*>(norm_out_h), dim, eps);
  return Status();
}

int kolibri_argmax(const float* logits, uint32_t rows, uint32_t dim,
                   int32_t* out_ids, hipStream_t stream) {
  if (rows == 0 || dim == 0) return 0;
  hipLaunchKernelGGL(ArgmaxKernel, dim3(rows), dim3(kBlock), 0, stream, logits,
                     dim, out_ids);
  return Status();
}

int kolibri_add(const float* a, const float* b, float* out, uint64_t count,
                hipStream_t stream) {
  if (count == 0) return 0;
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<uint64_t>((count + kBlock - 1) / kBlock,
                                               65535ull));
  hipLaunchKernelGGL(AddKernel, dim3(blocks), dim3(kBlock), 0, stream, a, b,
                     out, count);
  return Status();
}

int kolibri_sum_slots_add(const float* y, float* dst, uint32_t n, uint32_t k,
                          uint32_t dim, hipStream_t stream) {
  if (n == 0 || k == 0 || dim == 0) return 0;
  dim3 grid((dim + kBlock - 1) / kBlock, n);
  hipLaunchKernelGGL(SumSlotsAddKernel, grid, dim3(kBlock), 0, stream, y, dst,
                     k, dim);
  return Status();
}

int kolibri_sum_slots_add_f16(const uint16_t* y_half, float* dst, uint32_t n,
                              uint32_t k, uint32_t dim, hipStream_t stream) {
  if (n == 0 || k == 0 || dim == 0) return 0;
  dim3 grid((dim + kBlock - 1) / kBlock, n);
  hipLaunchKernelGGL(SumSlotsAddF16Kernel, grid, dim3(kBlock), 0, stream,
                     reinterpret_cast<const _Float16*>(y_half), dst, k, dim);
  return Status();
}

int kolibri_swiglu(const float* gate, const float* up, const float* route_w,
                   float* y, uint32_t rows, uint32_t dim, hipStream_t stream) {
  if (rows == 0 || dim == 0) return 0;
  dim3 grid((dim + kBlock - 1) / kBlock, rows);
  hipLaunchKernelGGL(SwigluKernel, grid, dim3(kBlock), 0, stream, gate, up,
                     route_w, y, dim);
  return Status();
}

int kolibri_swiglu_f16(const float* gate, const float* up, const float* route_w,
                       uint16_t* y_half, uint32_t rows, uint32_t dim,
                       hipStream_t stream) {
  if (rows == 0 || dim == 0) return 0;
  dim3 grid((dim + kBlock - 1) / kBlock, rows);
  hipLaunchKernelGGL(SwigluF16Kernel, grid, dim3(kBlock), 0, stream, gate, up,
                     route_w, reinterpret_cast<_Float16*>(y_half), dim);
  return Status();
}

int kolibri_cast_f32_to_f16(const float* src, uint16_t* dst, uint64_t count,
                            hipStream_t stream) {
  if (count == 0) return 0;
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<uint64_t>((count + kBlock - 1) / kBlock,
                                               65535ull));
  hipLaunchKernelGGL(CastF32ToF16Kernel, dim3(blocks), dim3(kBlock), 0, stream,
                     src, reinterpret_cast<_Float16*>(dst), count);
  return Status();
}

int kolibri_sgemm_nt(const float* a, const float* b, float* c, uint32_t n,
                     uint32_t m, uint32_t k, hipStream_t stream) {
  if (n == 0 || m == 0 || k == 0) return 0;
  if (n >= 32u) {
    hipLaunchKernelGGL(Sgemm64Kernel, dim3((m + 63u) / 64u, (n + 127u) / 128u), dim3(256), 0,
                       stream, a, b, c, n, m, k);
    return Status();
  }
  dim3 grid((m + 15u) / 16u, (n + 15u) / 16u);
  dim3 block(16, 16);
  hipLaunchKernelGGL(SgemmNtKernel, grid, block, 0, stream, a, b, c, n, m, k);
  return Status();
}

int kolibri_gemv_float(int type, const void* w, const float* x, float* y,
                       uint32_t m, uint32_t k, uint32_t n, hipStream_t stream) {
  if (n == 0 || m == 0) return 0;
  if (n > kMaxTok) return 1;
  if (type == KOLIBRI_TYPE_F32 && (k & 3u) == 0 && n <= 16u) {
    // vectorized rows; the column count is a template parameter (1, 4, 8 or 16 columns)
    const float* wf = static_cast<const float*>(w);
#ifndef KOLIBRI_F32_FEW_ROWS
#define KOLIBRI_F32_FEW_ROWS 512u  // one row per block up to 512 rows: 384 blocks for the router instead of 96
#endif
    const bool few_rows = m <= KOLIBRI_F32_FEW_ROWS;
    const uint32_t blocks = few_rows ? m : (m + 3u) / 4u;
#define KOLIBRI_GEMV_F32_LAUNCH(ROWS, COLS)                                       \
  hipLaunchKernelGGL((GemvF32Vec4Kernel<ROWS, COLS>), dim3(blocks), dim3(kBlock), \
                     0, stream, wf, x, y, m, k, n)
    if (n == 1u) {
      if (few_rows) KOLIBRI_GEMV_F32_LAUNCH(1, 1); else KOLIBRI_GEMV_F32_LAUNCH(4, 1);
    } else if (n <= 4u) {
      if (few_rows) KOLIBRI_GEMV_F32_LAUNCH(1, 4); else KOLIBRI_GEMV_F32_LAUNCH(4, 4);
    } else if (n <= 8u) {
      if (few_rows) KOLIBRI_GEMV_F32_LAUNCH(1, 8); else KOLIBRI_GEMV_F32_LAUNCH(4, 8);
    } else {
      if (few_rows) KOLIBRI_GEMV_F32_LAUNCH(1, 16); else KOLIBRI_GEMV_F32_LAUNCH(4, 16);
    }
#undef KOLIBRI_GEMV_F32_LAUNCH
    return Status();
  }
  constexpr uint32_t kR = 4;
  const uint32_t rows_per_block = (kBlock / 32u) * kR;
  const uint32_t blocks = (m + rows_per_block - 1u) / rows_per_block;
  hipLaunchKernelGGL((GemvFloatKernel<kR>), dim3(blocks), dim3(kBlock), 0,
                     stream, type, w, x, y, m, k, n);
  return Status();
}

int kolibri_route_sigmoid(const float* logits, const float* bias, int32_t* ids,
                          float* weights, uint32_t n, uint32_t n_experts,
                          uint32_t top_k, int norm, hipStream_t stream) {
  if (n == 0) return 0;
  if (top_k == 0 || top_k > 64u || top_k > n_experts) return 1;
  if (n_experts <= 512u) {
    hipLaunchKernelGGL(RouteSigmoidWarpKernel, dim3((n + 3u) / 4u), dim3(128), 0,
                       stream, logits, bias, ids, weights, n, n_experts, top_k,
                       norm);
    return Status();
  }
  const size_t smem_bytes = static_cast<size_t>(n_experts) * sizeof(float);
  hipLaunchKernelGGL(RouteSigmoidKernel, dim3(n), dim3(128), smem_bytes, stream,
                     logits, bias, ids, weights, n_experts, top_k, norm);
  return Status();
}

int kolibri_rope_table(const int32_t* pos, uint32_t n, uint32_t head_dim,
                       float base, float* table, hipStream_t stream) {
  if (n == 0) return 0;
  if ((head_dim & 1u) != 0) return 1;
  const uint32_t half = head_dim >> 1u;
  const uint64_t total = (uint64_t)n * half;
  const uint32_t blocks =
      static_cast<uint32_t>((total + kBlock - 1u) / kBlock);
  hipLaunchKernelGGL(RopeSincosTableKernel, dim3(blocks), dim3(kBlock), 0,
                     stream, pos, n, head_dim, base, table);
  return Status();
}

int kolibri_rope_neox_qk(float* q, float* k, const float* table, uint32_t n,
                         uint32_t q_heads, uint32_t k_heads,
                         uint32_t head_dim, hipStream_t stream) {
  if (n == 0 || q_heads + k_heads == 0) return 0;
  if ((head_dim & 1u) != 0) return 1;
  const uint32_t total = (q_heads + k_heads) * (head_dim >> 1u);
  dim3 grid((total + kBlock - 1u) / kBlock, n);
  hipLaunchKernelGGL(RopeNeoxQKKernel, grid, dim3(kBlock), 0, stream, q, k,
                     table, n, q_heads, k_heads, head_dim);
  return Status();
}

int kolibri_qk_norm_rope(float* q, float* k, const float* q_w, const float* k_w,
                         const float* table, uint32_t n, uint32_t q_heads, uint32_t k_heads,
                         uint32_t head_dim, float eps, hipStream_t stream) {
  if (n == 0 || q_heads + k_heads == 0) return 0;
  if (head_dim != 128u || (k_heads != 0 && k == nullptr)) return 1;
  hipLaunchKernelGGL(QkNormRopeKernel, dim3(q_heads + k_heads, n), dim3(128), 0, stream, q, k,
                     q_w, k_w, table, q_heads, k_heads, eps, head_dim);
  return Status();
}

int kolibri_round_nvfp4(const float* src, float* dst, uint64_t count,
                        hipStream_t stream) {
  if (count == 0) return 0;
  if ((count & 15ull) != 0) return 1;
  const uint64_t n_groups = count >> 4u;
  const uint32_t blocks =
      static_cast<uint32_t>((n_groups + kBlock - 1u) / kBlock);
  hipLaunchKernelGGL(RoundNvfp4Kernel, dim3(blocks), dim3(kBlock), 0, stream,
                     src, dst, n_groups);
  return Status();
}

int kolibri_kv_store_f16(const float* k, const float* v, uint16_t* k_cache,
                         uint16_t* v_cache, uint32_t ring, const int32_t* pos,
                         uint32_t n, uint32_t n_kv_head, uint32_t head_dim,
                         int round_nvfp4, hipStream_t stream) {
  if (n == 0) return 0;
  const uint32_t row_elems = n_kv_head * head_dim;
  if ((row_elems & 15u) != 0 || ring == 0) return 1;
  const uint64_t total_groups = (uint64_t)n * (row_elems >> 4u);
  const uint32_t blocks =
      static_cast<uint32_t>((total_groups + kBlock - 1u) / kBlock);
  hipLaunchKernelGGL(KvStoreF16Kernel, dim3(blocks), dim3(kBlock), 0, stream, k,
                     v, reinterpret_cast<_Float16*>(k_cache),
                     reinterpret_cast<_Float16*>(v_cache), ring, pos, n,
                     row_elems, round_nvfp4);
  return Status();
}

int kolibri_update_block_keys(const uint16_t* k_cache, uint16_t* k_blk_cache,
                              uint32_t pos_start, uint32_t n,
                              uint32_t n_kv_head, uint32_t head_dim,
                              uint32_t block_size, hipStream_t stream) {
  if (n == 0 || block_size == 0) return 0;
  if ((head_dim & 15u) != 0) return 1;
  const uint32_t b_first = pos_start / block_size;
  const uint32_t b_end = (pos_start + n) / block_size;
  if (b_end <= b_first) return 0;
  const uint32_t n_blocks = b_end - b_first;
  const uint64_t total_groups = (uint64_t)n_blocks * (head_dim >> 4u);
  const uint32_t blocks =
      static_cast<uint32_t>((total_groups + kBlock - 1u) / kBlock);
  hipLaunchKernelGGL(UpdateBlockKeysKernel, dim3(blocks), dim3(kBlock), 0,
                     stream, reinterpret_cast<const _Float16*>(k_cache),
                     reinterpret_cast<_Float16*>(k_blk_cache), b_first,
                     n_blocks, n_kv_head, head_dim, block_size);
  return Status();
}

int kolibri_swa_ring_transfer(uint16_t* swa_k, uint16_t* swa_v,
                              uint16_t* backup_k, uint16_t* backup_v,
                              uint32_t n_swa_layers, uint32_t ring,
                              uint32_t row_elems, uint32_t max_slots,
                              uint32_t pos_start, uint32_t t_begin,
                              uint32_t t_end, int restore,
                              hipStream_t stream) {
  if (n_swa_layers == 0 || row_elems == 0 || t_end <= t_begin) return 0;
  if (ring == 0 || t_end > max_slots) return 1;
  dim3 grid(n_swa_layers, t_end - t_begin);
  hipLaunchKernelGGL(SwaRingTransferKernel, grid, dim3(128), 0, stream, swa_k,
                     swa_v, backup_k, backup_v, ring, row_elems, max_slots,
                     pos_start, t_begin, restore);
  return Status();
}

int kolibri_swa_attention2(const float* q, const uint16_t* k_cache,
                           const uint16_t* v_cache, const float* k_cur,
                           const float* v_cur, uint32_t pos_start,
                           uint32_t ring, const int32_t* pos, float scale,
                           float* out, uint32_t n, uint32_t n_head,
                           uint32_t n_kv_head, uint32_t head_dim,
                           uint32_t window, float* part, hipStream_t stream) {
  if (n == 0) return 0;
  if (head_dim != 128u || n_kv_head == 0 || n_head % n_kv_head != 0) return 1;
  const uint32_t ratio = n_head / n_kv_head;
  if (ratio != 12u) return 1;
  if (n > 16u && window >= 1u) {  // prefill chunk: WMMA tiles of 16 tokens x 12 heads
    hipLaunchKernelGGL(SwaWmmaKernel, dim3(n_kv_head, (n + kSwaTok - 1u) / kSwaTok),
                       dim3(384), 0, stream, q,
                       reinterpret_cast<const _Float16*>(k_cache),
                       reinterpret_cast<const _Float16*>(v_cache), k_cur, v_cur,
                       pos_start, ring, pos, scale, out, static_cast<_Float16*>(nullptr), n,
                       n_head, n_kv_head, window);
    return Status();
  }
  const uint32_t nsplit = PickSplit(n, n_kv_head, window, part);
  dim3 grid(n_kv_head, n, nsplit);
  hipLaunchKernelGGL((SwaGqa128Kernel<12>), grid, dim3(32 * 12), 0, stream, q,
                     reinterpret_cast<const _Float16*>(k_cache),
                     reinterpret_cast<const _Float16*>(v_cache), k_cur, v_cur,
                     pos_start, ring, pos, scale, out, n_head, n_kv_head,
                     window, part, nsplit);
  if (nsplit > 1u) {
    hipLaunchKernelGGL(AttnCombineKernel, dim3(n_head, n), dim3(128), 0,
                       stream, part, out, n_head, nsplit);
  }
  return Status();
}

int kolibri_swa_attention_h(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                            const float* k_cur, const float* v_cur, uint32_t pos_start,
                            uint32_t ring, const int32_t* pos, float scale, uint16_t* out_h,
                            uint32_t n, uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                            uint32_t window, hipStream_t stream) {
  if (n <= 16u || head_dim != 128u || n_kv_head == 0 || n_head % n_kv_head != 0 ||
      n_head / n_kv_head != 12u || window < 1u) {
    return 1;
  }
  hipLaunchKernelGGL(SwaWmmaKernel, dim3(n_kv_head, (n + kSwaTok - 1u) / kSwaTok), dim3(384), 0,
                     stream, q, reinterpret_cast<const _Float16*>(k_cache),
                     reinterpret_cast<const _Float16*>(v_cache), k_cur, v_cur, pos_start, ring,
                     pos, scale, static_cast<float*>(nullptr), reinterpret_cast<_Float16*>(out_h), n,
                     n_head, n_kv_head, window);
  return Status();
}

int kolibri_sparse_gqa_attention_h(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   const int32_t* attend_keys, uint32_t n_attend, const int32_t* pos,
                                   float scale, uint16_t* out_h, uint32_t n, uint32_t n_head,
                                   uint32_t n_kv_head, uint32_t head_dim, int dense_mode,
                                   hipStream_t stream) {
  if (n <= 16u || head_dim != 128u || n_kv_head == 0 || n_head % n_kv_head != 0 ||
      n_head / n_kv_head != 12u) {
    return 1;
  }
  hipLaunchKernelGGL(SparseWmmaKernel, dim3(n_kv_head, n), dim3(32 * kSpWaves), 0, stream, q,
                     reinterpret_cast<const _Float16*>(k_cache),
                     reinterpret_cast<const _Float16*>(v_cache), attend_keys, n_attend, pos, scale,
                     static_cast<float*>(nullptr), reinterpret_cast<_Float16*>(out_h), n_head,
                     n_kv_head, dense_mode);
  return Status();
}

int kolibri_swa_attention(const float* q, const uint16_t* k_cache,
                          const uint16_t* v_cache, const float* k_cur,
                          const float* v_cur, uint32_t pos_start, uint32_t ring,
                          const int32_t* pos, float scale, float* out,
                          uint32_t n, uint32_t n_head, uint32_t n_kv_head,
                          uint32_t head_dim, uint32_t window,
                          hipStream_t stream) {
  return kolibri_swa_attention2(q, k_cache, v_cache, k_cur, v_cur, pos_start,
                                ring, pos, scale, out, n, n_head, n_kv_head,
                                head_dim, window, nullptr, stream);
}


int kolibri_score_blocks(const float* q, uint32_t n_head,
                         const uint16_t* k_blk_cache, const int32_t* pos,
                         float* scores, uint32_t n, uint32_t n_blk,
                         uint32_t n_route, uint32_t head_dim,
                         uint32_t block_size, hipStream_t stream) {
  if (n == 0 || n_blk == 0) return 0;
  if (head_dim != 128u || n_route == 0 || n_route > 12u) return 1;
  const float scale = 1.0f / (static_cast<float>(n_route) * sqrtf(128.0f));
  dim3 grid((n_blk + kScoreColsPerBlock - 1u) / kScoreColsPerBlock, n);
  hipLaunchKernelGGL(ScoreBlocks128Kernel, grid, dim3(32 * kScoreWarps), 0,
                     stream, q, n_head,
                     reinterpret_cast<const _Float16*>(k_blk_cache), pos,
                     scores, n_blk, n_route, block_size, scale);
  return Status();
}

int kolibri_score_keys(const float* q, uint32_t n_head,
                       const uint16_t* k_cache, const int32_t* pool_blocks,
                       const int32_t* pos, float* scores, int32_t* cand_keys,
                       uint32_t n, uint32_t n_cand, uint32_t n_kv_head,
                       uint32_t n_route, uint32_t head_dim,
                       uint32_t block_size, uint32_t n_sink, uint32_t n_recent,
                       int use_pool, hipStream_t stream) {
  if (n == 0 || n_cand == 0) return 0;
  if (head_dim != 128u || n_route == 0 || n_route > 12u) return 1;
  if (use_pool && (pool_blocks == nullptr || block_size == 0 ||
                   n_cand % block_size != 0)) {
    return 1;
  }
  const float scale = 1.0f / (static_cast<float>(n_route) * sqrtf(128.0f));
  dim3 grid((n_cand + kScoreColsPerBlock - 1u) / kScoreColsPerBlock, n);
  hipLaunchKernelGGL(ScoreKeys128Kernel, grid, dim3(32 * kScoreWarps), 0,
                     stream, q, n_head,
                     reinterpret_cast<const _Float16*>(k_cache), pool_blocks,
                     pos, scores, cand_keys, n_cand, n_kv_head, n_route,
                     block_size, n_sink, n_recent, use_pool, scale);
  return Status();
}

int kolibri_slotmap_build(const int32_t* pool_blocks, uint16_t* slotmap, uint32_t n,
                          uint32_t n_pool_blocks, uint32_t stride, hipStream_t stream) {
  if (n == 0) return 0;
  if (n_pool_blocks == 0 || n_pool_blocks > 65535u) return 1;
  hipLaunchKernelGGL(SlotMapKernel, dim3(n), dim3(256), 0, stream, pool_blocks, slotmap,
                     n_pool_blocks, stride);
  return Status();
}

int kolibri_score_keys_wmma(const float* q, uint32_t n_head, const uint16_t* k_cache,
                            const int32_t* pool_blocks, const uint16_t* slotmap,
                            const int32_t* pos, float* scores, int32_t* cand_keys,
                            uint32_t n, uint32_t n_cand, uint32_t n_kv_head,
                            uint32_t n_route, uint32_t head_dim, uint32_t block_size,
                            uint32_t n_sink, uint32_t n_recent, int use_pool,
                            uint32_t n_blk, uint32_t slot_stride, hipStream_t stream) {
  if (n == 0 || n_cand == 0) return 0;
  if (head_dim != 128u || block_size != 16u || n_route == 0 || n_route > 12u ||
      cand_keys == nullptr) {
    return 1;
  }
  if (use_pool && (pool_blocks == nullptr || slotmap == nullptr || n_cand % 16u != 0)) return 1;
  if (n_blk > 32768u) return 1;
  const float scale = 1.0f / (static_cast<float>(n_route) * sqrtf(128.0f));
  const size_t smem = use_pool ? static_cast<size_t>((n_blk + 1u) >> 1u) * sizeof(uint32_t) : 0u;
  hipLaunchKernelGGL(ScoreKeysWmmaKernel, dim3((n + 15u) / 16u), dim3(512), smem, stream, q,
                     n_head, reinterpret_cast<const _Float16*>(k_cache), pool_blocks, slotmap,
                     pos, scores, cand_keys, n, n_cand, n_kv_head, n_route, n_sink, n_recent,
                     use_pool, n_blk, use_pool ? n_cand / 16u : 0u, slot_stride, scale);
  return Status();
}

int kolibri_topk_radix(const float* scores, const int32_t* map_keys,
                       int32_t* out_idx, uint32_t n, uint32_t count,
                       uint32_t k, uint32_t out_stride, hipStream_t stream) {
  if (n == 0 || k == 0) return 0;
  const uint32_t stride = out_stride ? out_stride : k;
  if (stride < k) return 1;
  hipLaunchKernelGGL(TopkRadixKernel, dim3(n), dim3(256), 0, stream, scores,
                     map_keys, out_idx, count, k, stride);
  return Status();
}

int kolibri_append_always_keys(int32_t* attend_keys, const int32_t* pos,
                               uint32_t n, uint32_t top_k, uint32_t n_sink,
                               uint32_t n_recent, hipStream_t stream) {
  if (n == 0) return 0;
  const uint32_t always = n_sink + n_recent;
  dim3 grid((always + kBlock - 1u) / kBlock, n);
  hipLaunchKernelGGL(AppendAlwaysKeysKernel, grid, dim3(kBlock), 0, stream,
                     attend_keys, pos, n, top_k, n_sink, n_recent);
  return Status();
}

int kolibri_sparse_gqa_attention2(const float* q, const uint16_t* k_cache,
                                  const uint16_t* v_cache,
                                  const int32_t* attend_keys, uint32_t n_attend,
                                  const int32_t* pos, float scale, float* out,
                                  uint32_t n, uint32_t n_head,
                                  uint32_t n_kv_head, uint32_t head_dim,
                                  int dense_mode, float* part,
                                  hipStream_t stream) {
  if (n == 0) return 0;
  if (head_dim != 128u || n_kv_head == 0 || n_head % n_kv_head != 0) return 1;
  const uint32_t ratio = n_head / n_kv_head;
  if (ratio != 12u) return 1;
  if (n > 16u) {  // prefill chunk: WMMA per token (12 heads as columns, gathered keys as rows)
    hipLaunchKernelGGL(SparseWmmaKernel, dim3(n_kv_head, n), dim3(32 * kSpWaves), 0,
                       stream, q, reinterpret_cast<const _Float16*>(k_cache),
                       reinterpret_cast<const _Float16*>(v_cache), attend_keys,
                       n_attend, pos, scale, out, static_cast<_Float16*>(nullptr), n_head,
                       n_kv_head, dense_mode);
    return Status();
  }
  const uint32_t nsplit = PickSplit(n, n_kv_head, n_attend, part);
  dim3 grid(n_kv_head, n, nsplit);
  hipLaunchKernelGGL((SparseGqa128Kernel<12>), grid, dim3(32 * 12), 0, stream,
                     q, reinterpret_cast<const _Float16*>(k_cache),
                     reinterpret_cast<const _Float16*>(v_cache), attend_keys,
                     n_attend, pos, scale, out, n_head, n_kv_head, dense_mode,
                     part, nsplit);
  if (nsplit > 1u) {
    hipLaunchKernelGGL(AttnCombineKernel, dim3(n_head, n), dim3(128), 0,
                       stream, part, out, n_head, nsplit);
  }
  return Status();
}

int kolibri_sparse_gqa_attention(const float* q, const uint16_t* k_cache,
                                 const uint16_t* v_cache,
                                 const int32_t* attend_keys, uint32_t n_attend,
                                 const int32_t* pos, float scale, float* out,
                                 uint32_t n, uint32_t n_head,
                                 uint32_t n_kv_head, uint32_t head_dim,
                                 int dense_mode, hipStream_t stream) {
  return kolibri_sparse_gqa_attention2(q, k_cache, v_cache, attend_keys,
                                       n_attend, pos, scale, out, n, n_head,
                                       n_kv_head, head_dim, dense_mode,
                                       nullptr, stream);
}

}  // extern "C"
