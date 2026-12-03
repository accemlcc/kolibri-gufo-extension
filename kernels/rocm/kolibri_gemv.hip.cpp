/* Decode projections (1 to 16 tokens) for dense and routed Q8_0, Q4_K, Q5_K,
 * Q6_K and Q4_0 weights on gfx1151 with FP32 activations.
 * Adapted from hy4-gufo-extension / ds41-gufo-extension (UPSTREAM.md);
 * SwiGLU clamp follows bailingmoe3 (min(silu(gate), limit) * clamp(up, +-limit)). */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#include "kolibri_gemv_tasks.hpp"
#include "kolibri_kernels.h"

#ifndef KOLIBRI_EXPERT_SLICES
#define KOLIBRI_EXPERT_SLICES 2
#endif

namespace {

using namespace kolibri_gemv_tasks;

constexpr int kWave = 32;
constexpr int kWaves = 8;

__device__ __forceinline__ float BailingSwiglu(float g, float u, float limit) {
  float gs = g / (1.0f + expf(-g));
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    gs = fminf(gs, limit);
  }
  return gs * u;
}

template <int kType>
struct Format;

template <>
struct Format<12> {  // Q4_K
  static constexpr int kBlockBytes = 144;
  static constexpr int kTasks = 8;
  using Raw = RawQ45K;
  using SplitRaw = Raw;
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    return LoadQ45K<false>(b, t);
  }
  static __device__ __forceinline__ Raw LoadSplit(const uint8_t* b, int t) {
    return Load(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const Raw& r, int t,
                                                     float (&w)[32]) {
    DecodeQ45K<false>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const Raw& r, int t,
                                                float (&w)[32]) {
    DecodeQ45K<false>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ45K<false>(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return DotQ45K(acc, w, t, x);
  }
};

template <>
struct Format<13> {  // Q5_K
  static constexpr int kBlockBytes = 176;
  static constexpr int kTasks = 8;
  using Raw = RawQ45K;
  using SplitRaw = Raw;
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    return LoadQ45K<true>(b, t);
  }
  static __device__ __forceinline__ Raw LoadSplit(const uint8_t* b, int t) {
    return Load(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const Raw& r, int t,
                                                     float (&w)[32]) {
    DecodeQ45K<true>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const Raw& r, int t,
                                                float (&w)[32]) {
    DecodeQ45K<true>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ45K<true>(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return DotQ45K(acc, w, t, x);
  }
};

template <>
struct Format<14> {  // Q6_K
  static constexpr int kBlockBytes = 210;
  static constexpr int kTasks = 8;
  using SplitRaw = RawQ6K32;
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    return LoadQ6K32(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& r, int t,
                                                     float (&w)[32]) {
    DecodeQ6K32(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ6K32(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    const float* xv = x + OffsetQ6K32(t);
    acc = Accumulate<16>(acc, w, xv);
    return Accumulate<16>(acc, w + 16, xv + 32);
  }
};

struct RawQ8_0 {
  uint32_t r[9];
};

template <>
struct Format<8> {  // Q8_0, eight 34-byte blocks per 256 values
  static constexpr int kBlockBytes = 272;
  static constexpr int kTasks = 8;
  struct SplitRaw : RawQ8_0 {};
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    const auto* words =
        reinterpret_cast<const uint32_t*>(b + 34 * t - (t & 1 ? 2 : 0));
    SplitRaw r;
#pragma unroll
    for (int i = 0; i < 9; ++i) r.r[i] = words[i];
    return r;
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& raw, int t,
                                                     float (&w)[32]) {
    const bool odd = (t & 1) != 0;
    const float d = HalfBits(odd ? raw.r[0] >> 16 : raw.r[0]);
    uint32_t qs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qs[i] = odd ? raw.r[i + 1]
                  : __builtin_amdgcn_alignbyte(raw.r[i + 1], raw.r[i], 2);
    }
    const auto* q = reinterpret_cast<const int8_t*>(qs);
#pragma unroll
    for (int i = 0; i < 32; ++i) w[i] = d * static_cast<float>(q[i]);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ8_0(b + 34 * t, (t & 1) != 0, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return Accumulate<32>(acc, w, x + 32 * t);
  }
};

struct RawQ4_0 {
  uint32_t r[5];
};

template <>
struct Format<2> {  // Q4_0, eight 18-byte blocks per 256 values
  static constexpr int kBlockBytes = 144;
  static constexpr int kTasks = 8;
  struct SplitRaw : RawQ4_0 {};
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    const auto* words =
        reinterpret_cast<const uint32_t*>(b + 18 * t - (t & 1 ? 2 : 0));
    SplitRaw r;
#pragma unroll
    for (int i = 0; i < 5; ++i) r.r[i] = words[i];
    return r;
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& raw, int t,
                                                     float (&w)[32]) {
    const bool odd = (t & 1) != 0;
    const float d = HalfBits(odd ? raw.r[0] >> 16 : raw.r[0]);
    uint32_t qs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qs[i] = odd ? raw.r[i + 1]
                  : __builtin_amdgcn_alignbyte(raw.r[i + 1], raw.r[i], 2);
    }
    const auto* q = reinterpret_cast<const uint8_t*>(qs);
    const float bias = -8.0f * d;
    Dequant16(q, 0, nullptr, 0, 0, d, bias, w);
    Dequant16(q, 4, nullptr, 0, 0, d, bias, w + 16);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ4_0(b + 18 * t, (t & 1) != 0, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return Accumulate<32>(acc, w, x + 32 * t);
  }
};

template <int kType, int S, bool kSwiGLU, int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    gemv_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_up,
                float limit, const float* __restrict__ x, uint64_t x_stride,
                float* __restrict__ y, uint32_t y_stride, uint32_t m,
                uint32_t k, uint32_t rows_per_x, const uint8_t* __restrict__ w2,
                float* __restrict__ y2, uint32_t m1, uint32_t n,
                const float* __restrict__ add) {
  using F = Format<kType>;
  constexpr int kRowsPerWave = kWave / F::kTasks;
  constexpr int kGroups = kWaves / S;
  __shared__ float partial[S > 1 ? kCols : 1][kWaves][kWave];
  __shared__ float partial_up[S > 1 && kSwiGLU ? kCols : 1][kWaves][kWave];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int group = wave / S;
  const int slice = wave % S;
  const int t = lane % F::kTasks;
  const uint32_t row =
      (blockIdx.x * kGroups + group) * kRowsPerWave + lane / F::kTasks;
  const uint32_t blocks_per_row = k / 256;
  float acc[kCols] = {};
  float acc_up[kCols] = {};
  const bool second = row >= m1;
  if (row < m) {
    const uint64_t offset =
        (uint64_t)(second ? row - m1 : row) * blocks_per_row * F::kBlockBytes;
    const uint8_t* base = (second ? w2 : w) + offset;
    const float* xr = x + (uint64_t)(row / rows_per_x) * k;
    if constexpr (kCols > 1 && requires { typename F::Raw; }) {
      const uint8_t* base_up = kSwiGLU ? w_up + offset : nullptr;
      typename F::Raw next{}, next_up{};
      if (slice < (int)blocks_per_row) {
        next = F::Load(base + (uint64_t)slice * F::kBlockBytes, t);
        if constexpr (kSwiGLU)
          next_up = F::Load(base_up + (uint64_t)slice * F::kBlockBytes, t);
      }
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        const typename F::Raw raw = next, raw_up = next_up;
        if (blk + S < blocks_per_row) {
          next = F::Load(base + (uint64_t)(blk + S) * F::kBlockBytes, t);
          if constexpr (kSwiGLU)
            next_up =
                F::Load(base_up + (uint64_t)(blk + S) * F::kBlockBytes, t);
        }
        float wv[32];
        F::Decode(raw, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::Decode(raw_up, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
    } else {
#pragma unroll 2
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        float wv[32];
        F::Decode(base + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (kCols == 1 || c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::Decode(w_up + offset + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (kCols == 1 || c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int offset = F::kTasks / 2; offset > 0; offset >>= 1) {
      acc[c] += __shfl_xor(acc[c], offset, kWave);
      if constexpr (kSwiGLU) acc_up[c] += __shfl_xor(acc_up[c], offset, kWave);
    }
  }
  if constexpr (S > 1) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      partial[c][wave][lane] = acc[c];
      if constexpr (kSwiGLU) partial_up[c][wave][lane] = acc_up[c];
    }
    __syncthreads();
    if (slice != 0) return;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
#pragma unroll
      for (int s = 1; s < S; ++s) {
        acc[c] += partial[c][wave + s][lane];
        if constexpr (kSwiGLU) acc_up[c] += partial_up[c][wave + s][lane];
      }
    }
  }
  if (t != 0 || row >= m) return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols > 1 && c >= (int)n) break;
    if constexpr (kSwiGLU) {
      y[(uint64_t)c * y_stride + row] = BailingSwiglu(acc[c], acc_up[c], limit);
    } else if (second) {
      y2[(uint64_t)c * (m - m1) + row - m1] = acc[c];
    } else {
      const uint64_t at = (uint64_t)c * y_stride + row;
      y[at] = add ? acc[c] + add[at] : acc[c];
    }
  }
}

template <int kType, int S, bool kSwiGLU, int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    split_gemv_kernel(const uint8_t* __restrict__ w,
                      const uint8_t* __restrict__ w_up, float limit,
                      const float* __restrict__ x, uint64_t x_stride,
                      float* __restrict__ y, uint32_t y_stride, uint32_t m,
                      uint32_t k, uint32_t rows_per_x,
                      const uint8_t* __restrict__ w2, float* __restrict__ y2,
                      uint32_t m1, uint32_t n, float* __restrict__ part,
                      uint32_t* __restrict__ counter,
                      const float* __restrict__ add) {
  using F = Format<kType>;
  static_assert(F::kTasks == kWaves, "one wave per task");
  constexpr int kMats = kSwiGLU ? 2 : 1;
  __shared__ float red[kWaves / 2][kMats][kCols][kWave];
  const int lane = threadIdx.x % kWave;
  const int t = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const uint32_t tile = blockIdx.x / S;
  const uint32_t slice = blockIdx.x % S;
  const uint32_t row0 = tile * kWave;
  const uint32_t row = min(row0 + lane, m - 1);
  const uint32_t blocks_per_row = k / 256;
  const bool second = row0 >= m1;
  const uint64_t offset =
      (uint64_t)(second ? row - m1 : row) * blocks_per_row * F::kBlockBytes;
  const uint8_t* base[kMats];
  base[0] = (second ? w2 : w) + offset;
  if constexpr (kSwiGLU) base[kMats - 1] = w_up + offset;
  const float* xr = x + (uint64_t)(row0 / rows_per_x) * k;
  float acc[kMats][kCols] = {};
  typename F::SplitRaw next[kMats] = {};
  if (slice < blocks_per_row) {
#pragma unroll
    for (int i = 0; i < kMats; ++i)
      next[i] = F::LoadSplit(base[i] + (uint64_t)slice * F::kBlockBytes, t);
  }
  for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
    typename F::SplitRaw raw[kMats];
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
      raw[i] = next[i];
      if (blk + S < blocks_per_row)
        next[i] =
            F::LoadSplit(base[i] + (uint64_t)(blk + S) * F::kBlockBytes, t);
    }
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
      float wv[32];
      F::DecodeSplit(raw[i], t, wv);
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        if (c < (int)n)
          acc[i][c] = F::Dot(acc[i][c], wv, t, xr + c * x_stride + blk * 256);
    }
  }
#pragma unroll
  for (int offset = kWaves / 2; offset > 0; offset >>= 1) {
    if (t >= offset && t < 2 * offset)
#pragma unroll
      for (int i = 0; i < kMats; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          red[t - offset][i][c][lane] = acc[i][c];
    __syncthreads();
    if (t < offset)
#pragma unroll
      for (int i = 0; i < kMats; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c) acc[i][c] += red[t][i][c][lane];
    __syncthreads();
  }
  if (t != 0) return;
  const bool valid = row0 + lane < m;
#pragma unroll
  for (int i = 0; i < kMats; ++i)
#pragma unroll
    for (int c = 0; c < kCols; ++c)
      if (c < (int)n && valid)
        part[(((uint64_t)i * S + slice) * kCols + c) * m + row0 + lane] =
            acc[i][c];
  __threadfence();
  uint32_t done = 0;
  if (lane == 0) done = atomicAdd(&counter[tile], 1u);
  if (__shfl(done, 0, kWave) != S - 1) return;
  __threadfence();
  if (lane == 0) counter[tile] = 0;
  if (!valid) return;
  for (int c = 0; c < kCols; ++c) {
    if (c >= (int)n) break;
    float total[kMats];
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
#pragma unroll
      for (int s = 0; s < S; ++s) {
        const float v = __hip_atomic_load(
            &part[(((uint64_t)i * S + s) * kCols + c) * m + row0 + lane],
            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        total[i] = s ? total[i] + v : v;
      }
    }
    if constexpr (kSwiGLU) {
      y[(uint64_t)c * y_stride + row0 + lane] =
          BailingSwiglu(total[0], total[1], limit);
    } else if (second) {
      y2[(uint64_t)c * (m - m1) + row0 + lane - m1] = total[0];
    } else {
      const uint64_t at = (uint64_t)c * y_stride + row0 + lane;
      y[at] = add ? total[0] + add[at] : total[0];
    }
  }
}

template <int kType, int S, bool kSwiGLU, int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    expert_gemv_kernel(const uint8_t* __restrict__ w,
                       const uint8_t* __restrict__ w_up, uint64_t expert_bytes,
                       float limit, const float* __restrict__ x,
                       uint32_t slots_per_x, const int32_t* __restrict__ ids,
                       const float* __restrict__ route_w, float* __restrict__ y,
                       uint32_t m, uint32_t k, uint32_t n_slots) {
  using F = Format<kType>;
  constexpr int kRowsPerWave = kWave / F::kTasks;
  constexpr int kGroups = kWaves / S;
  __shared__ float partial[S > 1 ? kCols : 1][kWaves][kWave];
  __shared__ float partial_up[S > 1 && kSwiGLU ? kCols : 1][kWaves][kWave];
  const uint32_t slot0 = blockIdx.y;
  const int32_t expert = ids[slot0];
  uint32_t slot[kCols];
  int cols = 1;
  slot[0] = slot0;
  if constexpr (kCols > 1) {
    __shared__ uint32_t match[kWaves];
    const uint32_t j = threadIdx.x;
    const bool hit = j < n_slots && ids[j] == expert;
    const uint32_t mask = __ballot(hit);
    if (threadIdx.x % kWave == 0) match[threadIdx.x / kWave] = mask;
    __syncthreads();
    for (uint32_t wv = 0; wv * kWave < slot0; ++wv) {
      const uint32_t below =
          slot0 >= (wv + 1) * kWave ? ~0u : (1u << (slot0 % kWave)) - 1u;
      if (match[wv] & below) return;
    }
    cols = 0;
    for (uint32_t wv = slot0 / kWave; wv < kWaves; ++wv) {
      uint32_t bits = match[wv];
      if (wv == slot0 / kWave) bits &= ~0u << (slot0 % kWave);
      while (bits && cols < kCols) {
        const int b = __builtin_ctz(bits);
        bits &= bits - 1;
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (c == cols) slot[c] = wv * kWave + b;
        ++cols;
      }
    }
  }
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int group = wave / S;
  const int sl = wave % S;
  const int t = lane % F::kTasks;
  const uint32_t row =
      (blockIdx.x * kGroups + group) * kRowsPerWave + lane / F::kTasks;
  const uint32_t blocks_per_row = k / 256;
  float acc[kCols] = {};
  float acc_up[kCols] = {};
  if (row < m) {
    const uint64_t offset = (uint64_t)expert * expert_bytes +
                            (uint64_t)row * blocks_per_row * F::kBlockBytes;
    const uint8_t* base = w + offset;
    const float* xr[kCols];
#pragma unroll
    for (int c = 0; c < kCols; ++c)
      xr[c] = x + (uint64_t)(slot[c < cols ? c : 0] / slots_per_x) * k;
#pragma unroll 2
    for (uint32_t blk = sl; blk < blocks_per_row; blk += S) {
      float wv[32];
      F::Decode(base + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        if (c < cols) acc[c] = F::Dot(acc[c], wv, t, xr[c] + blk * 256);
      if constexpr (kSwiGLU) {
        F::Decode(w_up + offset + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (c < cols) acc_up[c] = F::Dot(acc_up[c], wv, t, xr[c] + blk * 256);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int offset = F::kTasks / 2; offset > 0; offset >>= 1) {
      acc[c] += __shfl_xor(acc[c], offset, kWave);
      if constexpr (kSwiGLU) acc_up[c] += __shfl_xor(acc_up[c], offset, kWave);
    }
  }
  if constexpr (S > 1) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      partial[c][wave][lane] = acc[c];
      if constexpr (kSwiGLU) partial_up[c][wave][lane] = acc_up[c];
    }
    __syncthreads();
    if (sl != 0) return;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
#pragma unroll
      for (int s = 1; s < S; ++s) {
        acc[c] += partial[c][wave + s][lane];
        if constexpr (kSwiGLU) acc_up[c] += partial_up[c][wave + s][lane];
      }
    }
  }
  if (t != 0 || row >= m) return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (c >= cols) continue;
    float v = acc[c];
    if constexpr (kSwiGLU) {
      v = BailingSwiglu(acc[c], acc_up[c], limit);
      if (route_w) v *= route_w[slot[c]];
    }
    y[(uint64_t)slot[c] * m + row] = v;
  }
}

constexpr int kExpertSlices = KOLIBRI_EXPERT_SLICES;

template <int kType, int kCols>
void launch_experts(const void* w, const void* w_up, uint64_t expert_bytes,
                    float limit, const float* x, uint32_t slots_per_x,
                    const int32_t* ids, const float* route_w, float* y,
                    uint32_t m, uint32_t k, uint32_t n_slots,
                    hipStream_t stream) {
  constexpr int S = kExpertSlices;
  constexpr uint32_t kRows = (kWave / Format<kType>::kTasks) * (kWaves / S);
  const dim3 grid((m + kRows - 1) / kRows, n_slots);
  const auto* wg = static_cast<const uint8_t*>(w);
  const auto* wu = static_cast<const uint8_t*>(w_up);
  if (w_up) {
    expert_gemv_kernel<kType, S, true, kCols>
        <<<grid, kWave * kWaves, 0, stream>>>(wg, wu, expert_bytes, limit, x,
                                              slots_per_x, ids, route_w, y, m,
                                              k, n_slots);
  } else {
    expert_gemv_kernel<kType, S, false, kCols>
        <<<grid, kWave * kWaves, 0, stream>>>(wg, nullptr, expert_bytes, 0.0f,
                                              x, slots_per_x, ids, nullptr, y,
                                              m, k, n_slots);
  }
}

template <int kType>
void dispatch_experts(const void* w, const void* w_up, uint64_t expert_bytes,
                      float limit, const float* x, uint32_t slots_per_x,
                      const int32_t* ids, const float* route_w, float* y,
                      uint32_t m, uint32_t k, uint32_t n_slots,
                      uint32_t max_cols, hipStream_t stream) {
#define KOLIBRI_EXPERTS(C)                                                     \
  launch_experts<kType, C>(w, w_up, expert_bytes, limit, x, slots_per_x, ids, \
                           route_w, y, m, k, n_slots, stream)
  if (max_cols == 1)
    KOLIBRI_EXPERTS(1);
  else if (max_cols == 2)
    KOLIBRI_EXPERTS(2);
  else if (max_cols <= 4)
    KOLIBRI_EXPERTS(4);
  else if (max_cols <= 8)
    KOLIBRI_EXPERTS(8);
  else
    KOLIBRI_EXPERTS(16);
#undef KOLIBRI_EXPERTS
}

constexpr uint64_t kSplitPartFloats = 16ull * 8 * 16384;
constexpr uint64_t kSplitCounters = kSplitPartFloats / 32;
struct SplitScratch {
  float* part = nullptr;
  uint32_t* counter = nullptr;
};

struct Second {
  const void* w;
  float* y;
  uint32_t m1;
};

struct Tokens {
  uint32_t n;
  uint64_t x_stride;
  uint32_t y_stride;
  const float* add = nullptr;
};

template <int kType, int S, int kCols>
void launch(const void* w, const void* w_up, float limit, const float* x,
            float* y, uint32_t m, uint32_t k, uint32_t rows_per_x,
            Second second, Tokens tokens, SplitScratch scratch,
            hipStream_t stream) {
  constexpr uint32_t kRows = (kWave / Format<kType>::kTasks) * (kWaves / S);
  const uint32_t blocks = (m + kRows - 1) / kRows;
  const auto* w2 = static_cast<const uint8_t*>(second.w);
  if constexpr (kCols > 1) {
    const bool split = w_up ? kCols >= 6 : kCols >= (kType == 12 ? 2 : 4);
    if (split && second.m1 % kWave == 0 &&
        (rows_per_x == m || rows_per_x % kWave == 0) &&
        (uint64_t)m * S * kCols * (w_up ? 2 : 1) <= kSplitPartFloats &&
        scratch.part) {
      const auto* wu = static_cast<const uint8_t*>(w_up);
      const auto* wg = static_cast<const uint8_t*>(w);
      const uint32_t grid = (m + kWave - 1) / kWave * S;
      if (w_up) {
        split_gemv_kernel<kType, S, true, kCols>
            <<<grid, kWave * kWaves, 0, stream>>>(
                wg, wu, limit, x, tokens.x_stride, y, tokens.y_stride, m, k,
                rows_per_x, w2, second.y, second.m1, tokens.n, scratch.part,
                scratch.counter, tokens.add);
      } else {
        split_gemv_kernel<kType, S, false, kCols>
            <<<grid, kWave * kWaves, 0, stream>>>(
                wg, nullptr, 0.0f, x, tokens.x_stride, y, tokens.y_stride, m, k,
                rows_per_x, w2, second.y, second.m1, tokens.n, scratch.part,
                scratch.counter, tokens.add);
      }
      return;
    }
  }
  if (w_up) {
    gemv_kernel<kType, S, true, kCols><<<blocks, kWave * kWaves, 0, stream>>>(
        static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
        limit, x, tokens.x_stride, y, tokens.y_stride, m, k, rows_per_x, w2,
        second.y, second.m1, tokens.n, tokens.add);
  } else {
    gemv_kernel<kType, S, false, kCols><<<blocks, kWave * kWaves, 0, stream>>>(
        static_cast<const uint8_t*>(w), nullptr, 0.0f, x, tokens.x_stride, y,
        tokens.y_stride, m, k, rows_per_x, w2, second.y, second.m1, tokens.n,
        tokens.add);
  }
}

template <int kType>
int dispatch(const void* w, const void* w_up, float limit, const float* x,
             float* y, uint32_t m, uint32_t k, uint32_t rows_per_x,
             Second second, Tokens tokens, SplitScratch scratch,
             hipStream_t stream) {
  constexpr int kS = 8;
  if (tokens.n == 1)
    launch<kType, kS, 1>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                         tokens, scratch, stream);
  else if (tokens.n == 2)
    launch<kType, kS, 2>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                         tokens, scratch, stream);
  else if (tokens.n <= 4)
    launch<kType, kS, 4>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                         tokens, scratch, stream);
  else if (tokens.n <= 8)
    launch<kType, kS, 8>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                         tokens, scratch, stream);
  else if (tokens.n <= 16)
    launch<kType, kS, 16>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                          tokens, scratch, stream);
  else
    return 1;
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) return 0;
  fprintf(stderr, "ling32: gemv launch failed: %s\n", hipGetErrorString(err));
  return 1;
}

int run(int type, const void* w, const void* w_up, float limit, const float* x,
        float* y, uint32_t m, uint32_t k, Second second, Tokens tokens,
        void* scratch, hipStream_t stream) {
  if (k % 256 != 0 || m == 0 || tokens.n == 0 ||
      tokens.n > KOLIBRI_GEMV_MAX_TOKENS)
    return 1;
  if (!second.w) second.m1 = m;
  SplitScratch split;
  if (scratch) {
    split.part = static_cast<float*>(scratch);
    split.counter = reinterpret_cast<uint32_t*>(split.part + kSplitPartFloats);
  }
  switch (type) {
    case KOLIBRI_TYPE_Q4_0:
      return dispatch<2>(w, w_up, limit, x, y, m, k, m, second, tokens,
                         split, stream);
    case KOLIBRI_TYPE_Q8_0:
      return dispatch<8>(w, w_up, limit, x, y, m, k, m, second, tokens,
                         split, stream);
    case KOLIBRI_TYPE_Q4_K:
      return dispatch<12>(w, w_up, limit, x, y, m, k, m, second,
                          tokens, split, stream);
    case KOLIBRI_TYPE_Q5_K:
      return dispatch<13>(w, w_up, limit, x, y, m, k, m, second,
                          tokens, split, stream);
    case KOLIBRI_TYPE_Q6_K:
      return dispatch<14>(w, w_up, limit, x, y, m, k, m, second,
                          tokens, split, stream);
    default:
      return 1;
  }
}

}  // namespace

extern "C" uint64_t kolibri_gemv_scratch_bytes(void) {
  return kSplitPartFloats * sizeof(float) + kSplitCounters * sizeof(uint32_t);
}

extern "C" int kolibri_gemv(int type, const void* w, const float* x, float* y,
                           uint32_t m, uint32_t k, uint32_t n, void* scratch,
                           hipStream_t stream) {
  return run(type, w, nullptr, 0.0f, x, y, m, k, Second{nullptr, nullptr, 0},
             Tokens{n, k, m}, scratch, stream);
}

extern "C" int kolibri_gemv_add(int type, const void* w, const float* x,
                               const float* add, float* y, uint32_t m,
                               uint32_t k, uint32_t n, void* scratch,
                               hipStream_t stream) {
  return run(type, w, nullptr, 0.0f, x, y, m, k, Second{nullptr, nullptr, 0},
             Tokens{n, k, m, add}, scratch, stream);
}

extern "C" int kolibri_gemv_pair(int type, const void* w1, float* y1,
                                uint32_t m1, const void* w2, float* y2,
                                uint32_t m2, const float* x, uint32_t k,
                                uint32_t n, void* scratch, hipStream_t stream) {
  if (!w2 || m2 == 0) return 1;
  return run(type, w1, nullptr, 0.0f, x, y1, m1 + m2, k, Second{w2, y2, m1},
             Tokens{n, k, m1}, scratch, stream);
}

extern "C" int kolibri_gemv_swiglu(int type, const void* gate, const void* up,
                                  const float* x, float* y, uint32_t m,
                                  uint32_t k, float limit, uint32_t n,
                                  void* scratch, hipStream_t stream) {
  if (!up) return 1;
  return run(type, gate, up, limit, x, y, m, k, Second{nullptr, nullptr, 0},
             Tokens{n, k, m}, scratch, stream);
}

extern "C" int kolibri_gemv_experts(int type, const void* w, const void* w_up,
                                   uint64_t expert_bytes, const float* x,
                                   uint32_t slots_per_x, const int32_t* ids,
                                   const float* route_w, float limit, float* y,
                                   uint32_t m, uint32_t k, uint32_t n_slots,
                                   uint32_t max_cols, hipStream_t stream) {
  if (k % 256 != 0 || m == 0 || n_slots == 0 || slots_per_x == 0 ||
      max_cols == 0 || max_cols > KOLIBRI_GEMV_MAX_TOKENS ||
      (max_cols > 1 && n_slots > kWave * kWaves))
    return 1;
  switch (type) {
    case KOLIBRI_TYPE_Q4_0:
      dispatch_experts<2>(w, w_up, expert_bytes, limit, x, slots_per_x, ids,
                          route_w, y, m, k, n_slots, max_cols, stream);
      break;
    case KOLIBRI_TYPE_Q8_0:
      dispatch_experts<8>(w, w_up, expert_bytes, limit, x, slots_per_x, ids,
                          route_w, y, m, k, n_slots, max_cols, stream);
      break;
    case KOLIBRI_TYPE_Q4_K:
      dispatch_experts<12>(w, w_up, expert_bytes, limit, x, slots_per_x, ids,
                           route_w, y, m, k, n_slots, max_cols, stream);
      break;
    case KOLIBRI_TYPE_Q5_K:
      dispatch_experts<13>(w, w_up, expert_bytes, limit, x, slots_per_x, ids,
                           route_w, y, m, k, n_slots, max_cols, stream);
      break;
    case KOLIBRI_TYPE_Q6_K:
      dispatch_experts<14>(w, w_up, expert_bytes, limit, x, slots_per_x, ids,
                           route_w, y, m, k, n_slots, max_cols, stream);
      break;
    default:
      return 1;
  }
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) return 0;
  fprintf(stderr, "ling32: expert gemv launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}
