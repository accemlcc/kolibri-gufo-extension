// Device helpers for decode GEMVs (kolibri_gemv.hip.cpp): one lane's unit of
// quantized weights dequantized once and contracted with FP32 activations in
// a fixed FMA order. Adapted from hy4-gufo-extension / ds41-gufo-extension
// (UPSTREAM.md), with Q5_K and Q4_0 enabled for Ling-3.2-air.
#ifndef KOLIBRI_GEMV_TASKS_HPP_
#define KOLIBRI_GEMV_TASKS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace kolibri_gemv_tasks {

__device__ __forceinline__ float Half(const std::uint8_t* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ float HalfBits(std::uint32_t bits) {
  const auto h = static_cast<unsigned short>(bits & 0xFFFFU);
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ void ScaleMin(std::uint32_t w0, std::uint32_t w1,
                                         std::uint32_t w2, int j, float* sc,
                                         float* m) {
  const std::uint32_t shift = 8U * static_cast<std::uint32_t>(j & 3);
  const std::uint32_t a = (w0 >> shift) & 0xFFU;
  const std::uint32_t b = (w1 >> shift) & 0xFFU;
  const std::uint32_t c = (w2 >> shift) & 0xFFU;
  const bool low = j < 4;
  *sc = static_cast<float>(low ? (a & 63U) : ((c & 0xFU) | ((a >> 6) << 4)));
  *m = static_cast<float>(low ? (b & 63U) : ((c >> 4) | ((b >> 6) << 4)));
}

__device__ __forceinline__ void DequantWord(std::uint32_t v, float scale,
                                            float offset, float* out) {
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    out[b] = __builtin_fmaf(scale, static_cast<float>((v >> (8 * b)) & 0xFFU),
                            offset);
  }
}

__device__ __forceinline__ void Dequant16(const std::uint8_t* q, int shift,
                                          const std::uint8_t* high, int hshift,
                                          int hmask, float scale, float offset,
                                          float* out) {
  std::uint32_t qw[4];
  __builtin_memcpy(qw, q, 16);
  std::uint32_t hw[4] = {};
  if (high != nullptr) {
    __builtin_memcpy(hw, high, 16);
  }
  const std::uint32_t mask = static_cast<std::uint32_t>(hmask) * 0x01010101U;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint32_t v = (qw[i] >> shift) & 0x0F0F0F0FU;
    if (high != nullptr) {
      v |= ((hw[i] >> hshift) & mask) << 4U;
    }
    DequantWord(v, scale, offset, out + 4 * i);
  }
}

template <int N>
__device__ __forceinline__ float Accumulate(float acc, const float* w,
                                            const float* x) {
#pragma unroll
  for (int i = 0; i < N; i += 4) {
    const float4 f = *reinterpret_cast<const float4*>(x + i);
    acc = __builtin_fmaf(w[i], f.x, acc);
    acc = __builtin_fmaf(w[i + 1], f.y, acc);
    acc = __builtin_fmaf(w[i + 2], f.z, acc);
    acc = __builtin_fmaf(w[i + 3], f.w, acc);
  }
  return acc;
}

struct RawQ45K {
  uint4 header, q, h;
};

template <bool kFiveBit>
__device__ __forceinline__ RawQ45K LoadQ45K(const std::uint8_t* block, int t) {
  const int p = t >> 1;
  const int h = t & 1;
  const int qs = kFiveBit ? 48 : 16;
  RawQ45K raw{};
  raw.header = *reinterpret_cast<const uint4*>(block);
  raw.q = *reinterpret_cast<const uint4*>(block + qs + 32 * p + 16 * h);
  if constexpr (kFiveBit) {
    raw.h = *reinterpret_cast<const uint4*>(block + 16 + 16 * h);
  }
  return raw;
}

template <bool kFiveBit>
__device__ __forceinline__ void DecodeQ45K(const RawQ45K& raw, int t,
                                           float (&w)[32]) {
  const int p = t >> 1;
  const uint4 header = raw.header;
  const float d = HalfBits(header.x);
  const float dmin = HalfBits(header.x >> 16);
  float sc0, m0, sc1, m1;
  ScaleMin(header.y, header.z, header.w, 2 * p, &sc0, &m0);
  ScaleMin(header.y, header.z, header.w, 2 * p + 1, &sc1, &m1);
  const auto* q = reinterpret_cast<const std::uint8_t*>(&raw.q);
  const std::uint8_t* qh =
      kFiveBit ? reinterpret_cast<const std::uint8_t*>(&raw.h) : nullptr;
  Dequant16(q, 0, qh, 2 * p, 1, d * sc0, -(dmin * m0), w);
  Dequant16(q, 4, qh, 2 * p + 1, 1, d * sc1, -(dmin * m1), w + 16);
}

template <bool kFiveBit>
__device__ __forceinline__ void DecodeQ45K(const std::uint8_t* block, int t,
                                           float (&w)[32]) {
  DecodeQ45K<kFiveBit>(LoadQ45K<kFiveBit>(block, t), t, w);
}

__device__ __forceinline__ int OffsetQ45K(int t) {
  return 64 * (t >> 1) + 16 * (t & 1);
}

__device__ __forceinline__ float DotQ45K(float acc, const float (&w)[32], int t,
                                         const float* x) {
  const float* xv = x + OffsetQ45K(t);
  acc = Accumulate<16>(acc, w, xv);
  return Accumulate<16>(acc, w + 16, xv + 32);
}

struct RawQ6K32 {
  uint4 a, b, h;
  float d;
  std::int8_t s0, s1;
};

__device__ __forceinline__ RawQ6K32 LoadQ6K32(const std::uint8_t* block,
                                              int t) {
  const int p = t >> 1;
  const int r = t & 1;
  const int n = p >> 1;
  const int h = p & 1;
  const auto* sc =
      reinterpret_cast<const std::int8_t*>(block + 192) + 8 * n + h + 4 * r;
  RawQ6K32 raw;
  raw.d = Half(block + 208);
  raw.s0 = sc[0];
  raw.s1 = sc[2];
  raw.a = *reinterpret_cast<const uint4*>(block + 64 * n + 16 * h);
  raw.b = *reinterpret_cast<const uint4*>(block + 64 * n + 32 + 16 * h);
  raw.h = *reinterpret_cast<const uint4*>(block + 128 + 32 * n + 16 * h);
  return raw;
}

__device__ __forceinline__ void DecodeQ6K32(const RawQ6K32& raw, int t,
                                            float (&w)[32]) {
  const int r = t & 1;
  const auto* ql_a = reinterpret_cast<const std::uint8_t*>(&raw.a);
  const auto* ql_b = reinterpret_cast<const std::uint8_t*>(&raw.b);
  const auto* qh = reinterpret_cast<const std::uint8_t*>(&raw.h);
  const float s0 = raw.d * static_cast<float>(raw.s0);
  const float s1 = raw.d * static_cast<float>(raw.s1);
  Dequant16(ql_a, 4 * r, qh, 4 * r, 3, s0, -32.0F * s0, w);
  Dequant16(ql_b, 4 * r, qh, 4 * r + 2, 3, s1, -32.0F * s1, w + 16);
}

__device__ __forceinline__ void DecodeQ6K32(const std::uint8_t* block, int t,
                                            float (&w)[32]) {
  DecodeQ6K32(LoadQ6K32(block, t), t, w);
}

__device__ __forceinline__ int OffsetQ6K32(int t) {
  return 128 * (t >> 2) + 16 * ((t >> 1) & 1) + 64 * (t & 1);
}

__device__ __forceinline__ void DecodeQ8_0(const std::uint8_t* block, bool odd,
                                           float (&w)[32]) {
  const auto* words =
      reinterpret_cast<const std::uint32_t*>(block - (odd ? 2 : 0));
  std::uint32_t r[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    r[i] = words[i];
  }
  const float d = HalfBits(odd ? r[0] >> 16 : r[0]);
  std::uint32_t qs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qs[i] = odd ? r[i + 1] : __builtin_amdgcn_alignbyte(r[i + 1], r[i], 2);
  }
  const auto* q = reinterpret_cast<const std::int8_t*>(qs);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    w[i] = d * static_cast<float>(q[i]);
  }
}

/// Q4_0 block (18 bytes: 2-byte FP16 scale d + 16 nibble bytes; low nibbles
/// are values 0..15, high nibbles are 16..31, offset -8).
__device__ __forceinline__ void DecodeQ4_0(const std::uint8_t* block, bool odd,
                                           float (&w)[32]) {
  const auto* words =
      reinterpret_cast<const std::uint32_t*>(block - (odd ? 2 : 0));
  std::uint32_t r[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    r[i] = words[i];
  }
  const float d = HalfBits(odd ? r[0] >> 16 : r[0]);
  std::uint32_t qs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qs[i] = odd ? r[i + 1] : __builtin_amdgcn_alignbyte(r[i + 1], r[i], 2);
  }
  const auto* q = reinterpret_cast<const std::uint8_t*>(qs);
  const float bias = -8.0F * d;
  Dequant16(q, 0, nullptr, 0, 0, d, bias, w);
  Dequant16(q, 4, nullptr, 0, 0, d, bias, w + 16);
}

}  // namespace kolibri_gemv_tasks

#endif  // KOLIBRI_GEMV_TASKS_HPP_
