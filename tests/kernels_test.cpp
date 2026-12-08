// Double-precision host reference verification for Kolibri 1.1 HIP kernels on
// gfx1151, with no model file required.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "kernels/rocm/kolibri_kernels.h"

namespace {

int g_failures = 0;

void Fail(const char* test, const char* msg) {
  std::fprintf(stderr, "FAIL [%s]: %s\n", test, msg);
  ++g_failures;
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t n = 0;

  explicit DevBuf(std::size_t count) : n(count) {
    if (hipMalloc(&ptr, std::max<std::size_t>(count, 1) * sizeof(T)) !=
        hipSuccess) {
      std::fprintf(stderr, "hipMalloc failed\n");
      std::exit(1);
    }
  }
  ~DevBuf() {
    if (ptr) (void)hipFree(ptr);
  }
  void Upload(const std::vector<T>& h) {
    if (hipMemcpy(ptr, h.data(), n * sizeof(T), hipMemcpyHostToDevice) !=
        hipSuccess) {
      std::fprintf(stderr, "hipMemcpy H2D failed\n");
      std::exit(1);
    }
  }
  std::vector<T> Download() const {
    std::vector<T> h(n);
    if (hipMemcpy(h.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost) !=
        hipSuccess) {
      std::fprintf(stderr, "hipMemcpy D2H failed\n");
      std::exit(1);
    }
    return h;
  }
};

uint16_t F32ToF16Bits(float x) {
  _Float16 h = static_cast<_Float16>(x);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

float F16BitsToF32(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

// Exact CPU reference matching ggml round-nvfp4.cu
float CpuRoundE4M3(float x) {
  int e = 0;
  std::frexp(x, &e);
  const int s = std::max(e - 4, -9);
  return std::fmin(std::ldexp(std::rint(std::ldexp(x, -s)), s), 448.0f);
}

float CpuRoundE2M1(float x) {
  const float ax = std::fabs(x);
  const float r = ax <= 0.25f ? 0.0f
                : ax <  0.75f ? 0.5f
                : ax <= 1.25f ? 1.0f
                : ax <  1.75f ? 1.5f
                : ax <= 2.5f  ? 2.0f
                : ax <  3.5f  ? 3.0f
                : ax <= 5.0f  ? 4.0f
                              : 6.0f;
  return std::copysign(r, x);
}

void CpuRoundNvfp4(const float* src, float* dst, std::size_t n) {
  for (std::size_t g = 0; g < n; g += 16) {
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) amax = std::fmax(amax, std::fabs(src[g + j]));
    const float scale = CpuRoundE4M3(std::fmax(amax / 6.0f, 0.001953125f));
    for (int j = 0; j < 16; ++j) {
      dst[g + j] = CpuRoundE2M1(src[g + j] / scale) * scale;
    }
  }
}

void TestRoundNvfp4() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
  constexpr std::size_t kN = 4096;
  std::vector<float> h_in(kN);
  for (std::size_t i = 0; i < kN; ++i) h_in[i] = dist(rng);
  for (int j = 0; j < 16; ++j) h_in[j] = 0.0f;
  for (int j = 0; j < 16; ++j) h_in[16 + j] = 1e-6f * (j - 8);
  for (int j = 0; j < 16; ++j) h_in[32 + j] = 1000.0f * (j % 2 ? 1.0f : -1.0f);
  h_in[48] = 6.0f;
  h_in[49] = 0.25f;
  h_in[50] = 0.75f;
  h_in[51] = 1.25f;
  h_in[52] = 1.75f;
  h_in[53] = 2.5f;
  h_in[54] = 3.5f;
  h_in[55] = 5.0f;

  std::vector<float> ref(kN);
  CpuRoundNvfp4(h_in.data(), ref.data(), kN);

  DevBuf<float> d_in(kN), d_out(kN);
  d_in.Upload(h_in);
  if (kolibri_round_nvfp4(d_in.ptr, d_out.ptr, kN, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("RoundNvfp4", "kernel launch failed");
    return;
  }
  const auto got = d_out.Download();
  for (std::size_t i = 0; i < kN; ++i) {
    if (got[i] != ref[i]) {
      std::fprintf(stderr, "FAIL [RoundNvfp4]: i=%zu got=%.8g ref=%.8g\n", i,
                   got[i], ref[i]);
      ++g_failures;
      return;
    }
  }
  std::printf("PASS RoundNvfp4 (bit-exact across %zu values)\n", kN);
}

void TestRmsNormAdd() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  constexpr uint32_t kRows = 7, kDim = 2560;
  constexpr float kEps = 1e-6f;

  std::vector<float> h_x(kRows * kDim), h_w(kDim), h_res(kRows * kDim);
  for (auto& v : h_x) v = dist(rng);
  for (auto& v : h_w) v = dist(rng);
  for (auto& v : h_res) v = dist(rng);

  DevBuf<float> d_x(h_x.size()), d_w(kDim), d_res(h_res.size()),
      d_out(h_x.size());
  d_x.Upload(h_x);
  d_w.Upload(h_w);
  d_res.Upload(h_res);
  if (kolibri_rms_norm_add(d_x.ptr, d_w.ptr, d_res.ptr, d_out.ptr, kRows, kDim,
                           kEps, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("RmsNormAdd", "kernel launch failed");
    return;
  }
  const auto got = d_out.Download();
  double max_err = 0.0;
  for (uint32_t r = 0; r < kRows; ++r) {
    double ss = 0.0;
    for (uint32_t i = 0; i < kDim; ++i) {
      double v = h_x[r * kDim + i];
      ss += v * v;
    }
    double scale = 1.0 / std::sqrt(ss / kDim + kEps);
    for (uint32_t i = 0; i < kDim; ++i) {
      double expected =
          h_x[r * kDim + i] * scale * h_w[i] + h_res[r * kDim + i];
      max_err = std::max(max_err, std::fabs(got[r * kDim + i] - expected));
    }
  }
  if (max_err > 1e-4) {
    Fail("RmsNormAdd", "max_err > 1e-4");
    return;
  }
  std::printf("PASS RmsNormAdd (max_err=%.2e)\n", max_err);
}

void TestRouteSigmoid() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  constexpr uint32_t kN = 5, kExp = 384, kTopK = 6;

  std::vector<float> h_logits(kN * kExp), h_bias(kExp);
  for (auto& v : h_logits) v = dist(rng);
  for (auto& v : h_bias) v = dist(rng);
  h_logits[5] = 2.0f;
  h_bias[5] = 5.0f;
  h_logits[200] = 3.0f;
  h_bias[200] = 4.0f;

  DevBuf<float> d_logits(h_logits.size()), d_bias(kExp), d_w(kN * kTopK);
  DevBuf<int32_t> d_ids(kN * kTopK);
  d_logits.Upload(h_logits);
  d_bias.Upload(h_bias);
  if (kolibri_route_sigmoid(d_logits.ptr, d_bias.ptr, d_ids.ptr, d_w.ptr, kN,
                            kExp, kTopK, /*norm=*/0, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("RouteSigmoid", "kernel launch failed");
    return;
  }
  const auto ids = d_ids.Download();
  const auto w = d_w.Download();

  for (uint32_t t = 0; t < kN; ++t) {
    std::vector<int32_t> order(kExp);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return (h_logits[t * kExp + a] + h_bias[a]) >
             (h_logits[t * kExp + b] + h_bias[b]);
    });
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (ids[t * kTopK + k] != order[k]) {
        Fail("RouteSigmoid", "selected expert ID mismatch");
        return;
      }
      double exp_w = 1.0 / (1.0 + std::exp(-static_cast<double>(
                                      h_logits[t * kExp + order[k]])));
      if (std::fabs(w[t * kTopK + k] - exp_w) > 1e-6) {
        Fail("RouteSigmoid", "weight mismatch");
        return;
      }
    }
  }
  std::printf("PASS RouteSigmoid (384 experts top-6 with bias & tie-break)\n");
}

void TestRopeNeox() {
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  constexpr uint32_t kN = 3, kHeads = 4, kDim = 128;
  constexpr float kBase = 10000.0f;

  std::vector<float> h_x(kN * kHeads * kDim);
  for (auto& v : h_x) v = dist(rng);
  std::vector<int32_t> h_pos = {0, 17, 1025};
  std::vector<float> ref = h_x;

  for (uint32_t t = 0; t < kN; ++t) {
    for (uint32_t h = 0; h < kHeads; ++h) {
      float* row = ref.data() + (t * kHeads + h) * kDim;
      for (uint32_t i = 0; i < kDim / 2; ++i) {
        double theta = static_cast<double>(h_pos[t]) *
                       std::pow(static_cast<double>(kBase),
                                -2.0 * static_cast<double>(i) / kDim);
        float c = static_cast<float>(std::cos(theta));
        float s = static_cast<float>(std::sin(theta));
        float x0 = row[i], x1 = row[i + kDim / 2];
        row[i] = x0 * c - x1 * s;
        row[i + kDim / 2] = x0 * s + x1 * c;
      }
    }
  }

  DevBuf<float> d_x(h_x.size());
  DevBuf<int32_t> d_pos(kN);
  DevBuf<float> d_table(kN * kDim);
  d_x.Upload(h_x);
  d_pos.Upload(h_pos);
  if (kolibri_rope_table(d_pos.ptr, kN, kDim, kBase, d_table.ptr, nullptr) !=
              0 ||
      kolibri_rope_neox_qk(d_x.ptr, nullptr, d_table.ptr, kN, kHeads, 0, kDim,
                           nullptr) !=
          0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("RopeNeox", "kernel launch failed");
    return;
  }
  const auto got = d_x.Download();
  double max_err = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    max_err = std::max(max_err, static_cast<double>(std::fabs(got[i] - ref[i])));
  }
  if (max_err > 1e-5) {
    Fail("RopeNeox", "max_err > 1e-5");
    return;
  }
  std::printf("PASS RopeNeox (max_err=%.2e)\n", max_err);
}

void TestEmbedKQuants() {
  std::mt19937 rng(321);
  constexpr uint32_t kRows = 5, kDim = 512;

  for (int type : {KOLIBRI_TYPE_Q4_K, KOLIBRI_TYPE_Q6_K}) {
    const std::size_t blk_bytes = (type == KOLIBRI_TYPE_Q4_K) ? 144 : 210;
    const std::size_t row_bytes = (kDim / 256) * blk_bytes;
    std::vector<uint8_t> table(kRows * row_bytes);
    for (auto& b : table) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t sb = 0; sb < kDim / 256; ++sb) {
        uint8_t* blk = table.data() + r * row_bytes + sb * blk_bytes;
        uint16_t d = F32ToF16Bits(0.125f * (1 + (r + sb) % 4));
        if (type == KOLIBRI_TYPE_Q4_K) {
          std::memcpy(blk, &d, 2);
          uint16_t dmin = F32ToF16Bits(0.0625f);
          std::memcpy(blk + 2, &dmin, 2);
        } else {
          std::memcpy(blk + 208, &d, 2);
        }
      }
    }

    std::vector<int32_t> h_toks = {0, 1, 2, 3, 4};
    DevBuf<uint8_t> d_table(table.size());
    DevBuf<int32_t> d_toks(h_toks.size());
    DevBuf<float> d_emb(kRows * kDim);
    d_table.Upload(table);
    d_toks.Upload(h_toks);

    if (kolibri_embed(type, d_table.ptr, d_toks.ptr, kRows, kDim, d_emb.ptr,
                      nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail("EmbedKQuants", "embed launch failed");
      return;
    }
    const auto emb = d_emb.Download();

    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_x(kDim);
    for (auto& v : h_x) v = dist(rng);
    DevBuf<float> d_x(kDim), d_y(kRows);
    DevBuf<uint8_t> d_scratch(kolibri_gemv_scratch_bytes());
    d_x.Upload(h_x);
    if (kolibri_gemv(type, d_table.ptr, d_x.ptr, d_y.ptr, kRows, kDim, 1,
                     d_scratch.ptr, nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail("EmbedKQuants", "gemv cross-check failed");
      return;
    }
    const auto y = d_y.Download();

    double max_err = 0.0;
    double max_rel = 0.0;
    for (uint32_t r = 0; r < kRows; ++r) {
      double dot = 0.0;
      for (uint32_t i = 0; i < kDim; ++i) dot += emb[r * kDim + i] * h_x[i];
      double err = std::fabs(y[r] - dot);
      max_err = std::max(max_err, err);
      max_rel = std::max(max_rel, err / std::max(std::fabs(dot), 1.0));
    }
    if (max_rel > 1e-5) {
      std::fprintf(stderr, "FAIL [Embed type=%d]: max_err=%.4e max_rel=%.4e\n",
                   type, max_err, max_rel);
      ++g_failures;
      return;
    }
    std::printf("PASS Embed(type=%d) vs GEMV (max_err=%.2e, max_rel=%.2e)\n",
                type, max_err, max_rel);
  }
}

void TestSwaAttention() {
  std::mt19937 rng(555);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  constexpr uint32_t kWindow = 19;
  constexpr uint32_t kHead = 48, kKvHead = 4, kDim = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

  // Prefill chunk of 45 tokens starting at pos=10 with window=19 (> 2x window
  // wraps in a single chunk!): first seed pos 0..9 in ring, then run attention
  // across pos 10..54 reading <10 from ring and >=10 from k_cur/v_cur!
  constexpr uint32_t kSeed = 10, kChunk = 45;
  constexpr uint32_t kTotal = kSeed + kChunk;
  std::vector<float> all_k(kTotal * kKvHead * kDim);
  std::vector<float> all_v(kTotal * kKvHead * kDim);
  for (auto& v : all_k) v = dist(rng);
  for (auto& v : all_v) v = dist(rng);

  DevBuf<uint16_t> d_kc(kWindow * kKvHead * kDim),
      d_vc(kWindow * kKvHead * kDim);
  DevBuf<float> d_k_seed(kSeed * kKvHead * kDim),
      d_v_seed(kSeed * kKvHead * kDim);
  std::vector<float> h_k_seed(all_k.begin(), all_k.begin() + kSeed * kKvHead * kDim);
  std::vector<float> h_v_seed(all_v.begin(), all_v.begin() + kSeed * kKvHead * kDim);
  std::vector<int32_t> h_seed_pos(kSeed);
  std::iota(h_seed_pos.begin(), h_seed_pos.end(), 0);
  DevBuf<int32_t> d_seed_pos(kSeed);
  d_k_seed.Upload(h_k_seed);
  d_v_seed.Upload(h_v_seed);
  d_seed_pos.Upload(h_seed_pos);

  if (kolibri_kv_store_f16(d_k_seed.ptr, d_v_seed.ptr, d_kc.ptr, d_vc.ptr,
                           kWindow, d_seed_pos.ptr, kSeed, kKvHead, kDim, 0,
                           nullptr) != 0) {
    Fail("SwaAttention", "kv_store failed");
    return;
  }

  std::vector<float> h_k_cur(all_k.begin() + kSeed * kKvHead * kDim, all_k.end());
  std::vector<float> h_v_cur(all_v.begin() + kSeed * kKvHead * kDim, all_v.end());
  std::vector<int32_t> q_pos(kChunk);
  std::iota(q_pos.begin(), q_pos.end(), static_cast<int32_t>(kSeed));
  std::vector<float> h_q(kChunk * kHead * kDim);
  for (auto& v : h_q) v = dist(rng);
  DevBuf<float> d_q(h_q.size()), d_out(h_q.size()),
      d_k_cur(h_k_cur.size()), d_v_cur(h_v_cur.size());
  DevBuf<int32_t> d_qpos(kChunk);
  d_q.Upload(h_q);
  d_k_cur.Upload(h_k_cur);
  d_v_cur.Upload(h_v_cur);
  d_qpos.Upload(q_pos);

  if (kolibri_swa_attention(d_q.ptr, d_kc.ptr, d_vc.ptr, d_k_cur.ptr,
                            d_v_cur.ptr, kSeed, kWindow, d_qpos.ptr, scale,
                            d_out.ptr, kChunk, kHead, kKvHead, kDim, kWindow,
                            nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("SwaAttention", "swa kernel failed");
    return;
  }
  const auto got = d_out.Download();

  double max_err = 0.0;
  for (uint32_t t = 0; t < kChunk; ++t) {
    const uint32_t p = q_pos[t];
    const uint32_t k_start = (p + 1 > kWindow) ? (p + 1 - kWindow) : 0;
    for (uint32_t h = 0; h < kHead; ++h) {
      const uint32_t kvh = h / (kHead / kKvHead);
      std::vector<double> logits;
      double m = -1e30;
      for (uint32_t kp = k_start; kp <= p; ++kp) {
        double dot = 0.0;
        for (uint32_t d = 0; d < kDim; ++d) {
          float kv_f16 =
              F16BitsToF32(F32ToF16Bits(all_k[(kp * kKvHead + kvh) * kDim + d]));
          dot += h_q[(t * kHead + h) * kDim + d] * kv_f16;
        }
        dot *= scale;
        logits.push_back(dot);
        m = std::max(m, dot);
      }
      double denom = 0.0;
      for (double& lv : logits) {
        lv = std::exp(lv - m);
        denom += lv;
      }
      for (uint32_t d = 0; d < kDim; ++d) {
        double acc = 0.0;
        for (uint32_t idx = 0; idx < logits.size(); ++idx) {
          const uint32_t kp = k_start + idx;
          float vv_f16 =
              F16BitsToF32(F32ToF16Bits(all_v[(kp * kKvHead + kvh) * kDim + d]));
          acc += (logits[idx] / denom) * vv_f16;
        }
        max_err = std::max(
            max_err, std::fabs(got[(t * kHead + h) * kDim + d] - acc));
      }
    }
  }
  if (max_err > 1e-3) {
    Fail("SwaAttention", "max_err > 1e-3");
    return;
  }
  std::printf("PASS SwaAttention ring-wrap (max_err=%.2e)\n", max_err);
}

// The WMMA key scorer (prefill, 16 tokens per block) must give the scores and candidate
// keys of the per-token scorer, with and without a pool.
void TestScoreKeysWmma() {
  std::mt19937 rng(8080);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kHead = 48, kKvHead = 4, kDim = 128, kRoute = 12, kBlock = 16;
  constexpr uint32_t kTotal = 700, kN = 40, kSink = 4, kRecent = 16;
  constexpr uint32_t kBlocks = (kTotal + kBlock - 1) / kBlock;  // 44
  constexpr uint32_t kPoolBlocks = 8, kSlotStride = 64;
  const float scale = 1.0f / (static_cast<float>(kRoute) * std::sqrt(128.0f));

  std::vector<uint16_t> h_k(kTotal * kKvHead * kDim);
  for (auto& v : h_k) v = F32ToF16Bits(dist(rng));
  std::vector<float> h_q(kN * kHead * kDim);
  for (auto& v : h_q) v = 3.0f * dist(rng);
  std::vector<int32_t> h_pos(kN);
  for (uint32_t t = 0; t < kN; ++t) h_pos[t] = static_cast<int32_t>(kTotal - kN + t);
  std::vector<int32_t> h_pool(kN * kPoolBlocks, -1);
  for (uint32_t t = 0; t < kN; ++t) {
    std::vector<int32_t> blocks(kBlocks - 1);  // the last (partial) block never enters a pool
    std::iota(blocks.begin(), blocks.end(), 0);
    std::shuffle(blocks.begin(), blocks.end(), rng);
    const uint32_t used = (t % 7 == 3) ? kPoolBlocks - 2 : kPoolBlocks;  // some unused slots
    for (uint32_t s = 0; s < used; ++s) h_pool[t * kPoolBlocks + s] = blocks[s];
  }
  DevBuf<uint16_t> d_k(h_k.size());
  DevBuf<float> d_q(h_q.size());
  DevBuf<int32_t> d_pos(kN), d_pool(h_pool.size());
  DevBuf<uint16_t> d_slot(kN * kSlotStride);
  d_k.Upload(h_k);
  d_q.Upload(h_q);
  d_pos.Upload(h_pos);
  d_pool.Upload(h_pool);

  for (int use_pool = 0; use_pool <= 1; ++use_pool) {
    const uint32_t n_cand = use_pool ? kPoolBlocks * kBlock : kTotal;
    DevBuf<float> d_s_ref(kN * n_cand), d_s_new(kN * n_cand);
    DevBuf<int32_t> d_c_ref(kN * n_cand), d_c_new(kN * n_cand);
    if (kolibri_score_keys(d_q.ptr, kHead, d_k.ptr, use_pool ? d_pool.ptr : nullptr,
                           d_pos.ptr, d_s_ref.ptr, d_c_ref.ptr, kN, n_cand, kKvHead, kRoute,
                           kDim, kBlock, kSink, kRecent, use_pool, nullptr) != 0) {
      Fail("ScoreKeysWmma", "reference scorer failed");
      return;
    }
    if (use_pool && kolibri_slotmap_build(d_pool.ptr, d_slot.ptr, kN, kPoolBlocks,
                                          kSlotStride, nullptr) != 0) {
      Fail("ScoreKeysWmma", "slotmap build failed");
      return;
    }
    if (kolibri_score_keys_wmma(d_q.ptr, kHead, d_k.ptr, use_pool ? d_pool.ptr : nullptr,
                                use_pool ? d_slot.ptr : nullptr, d_pos.ptr, d_s_new.ptr,
                                d_c_new.ptr, kN, n_cand, kKvHead, kRoute, kDim, kBlock, kSink,
                                kRecent, use_pool, kBlocks, kSlotStride, nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail("ScoreKeysWmma", "wmma scorer failed");
      return;
    }
    const auto s_ref = d_s_ref.Download(), s_new = d_s_new.Download();
    const auto c_ref = d_c_ref.Download(), c_new = d_c_new.Download();
    double max_err = 0.0;
    for (size_t i = 0; i < s_ref.size(); ++i) {
      if (c_ref[i] != c_new[i]) {
        Fail("ScoreKeysWmma", "candidate key mismatch");
        return;
      }
      const bool ri = std::isinf(s_ref[i]), ni = std::isinf(s_new[i]);
      if (ri != ni) {
        Fail("ScoreKeysWmma", "-INF mask mismatch");
        return;
      }
      if (!ri) max_err = std::max(max_err, std::fabs(static_cast<double>(s_ref[i]) - s_new[i]));
    }
    if (max_err > 1e-3) {
      Fail("ScoreKeysWmma", "score mismatch");
      return;
    }
    std::printf("PASS ScoreKeysWmma %s (max_err=%.2e)\n", use_pool ? "pool" : "all keys", max_err);
  }
}

// F32 weights (the router) with 1..16 activation columns, against a double reference.
void TestGemvF32Columns() {
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kK = 2560;
  for (uint32_t m : {48u, 384u}) {
    std::vector<float> h_w(static_cast<size_t>(m) * kK);
    for (auto& v : h_w) v = dist(rng);
    DevBuf<float> d_w(h_w.size());
    d_w.Upload(h_w);
    for (uint32_t n : {1u, 3u, 4u, 5u, 8u, 9u, 16u}) {
      std::vector<float> h_x(static_cast<size_t>(n) * kK);
      for (auto& v : h_x) v = dist(rng);
      DevBuf<float> d_x(h_x.size()), d_y(static_cast<size_t>(n) * m);
      d_x.Upload(h_x);
      if (kolibri_gemv_float(KOLIBRI_TYPE_F32, d_w.ptr, d_x.ptr, d_y.ptr, m, kK, n, nullptr) != 0 ||
          hipDeviceSynchronize() != hipSuccess) {
        Fail("GemvF32Columns", "kernel failed");
        return;
      }
      const auto y = d_y.Download();
      double max_err = 0.0;
      for (uint32_t c = 0; c < n; ++c) {
        for (uint32_t r = 0; r < m; ++r) {
          double acc = 0.0;
          for (uint32_t i = 0; i < kK; ++i) acc += static_cast<double>(h_w[(size_t)r * kK + i]) * h_x[(size_t)c * kK + i];
          max_err = std::max(max_err, std::fabs(acc - y[(size_t)c * m + r]));
        }
      }
      if (max_err > 1e-3) {
        Fail("GemvF32Columns", "max_err > 1e-3");
        return;
      }
    }
  }
  std::printf("PASS GemvF32Columns (m=48/384, n=1..16)\n");
}

// Split-KV decode attention (n <= 16 tokens spread over up to 32 blocks per KV head) must agree
// with the single-block kernels: SWA ring, sparse (gathered keys with holes) and dense mode.
void TestDecodeSplitKv() {
  std::mt19937 rng(9191);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kHead = 48, kKvHead = 4, kDim = 128, kRing = 513, kKeys = 4096, kAttend = 2304;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
  const size_t part_floats = static_cast<size_t>(192) * 12 * 132;
  DevBuf<float> d_part(part_floats);

  std::vector<uint16_t> h_k(static_cast<size_t>(kKeys) * kKvHead * kDim), h_v(h_k.size());
  for (auto& v : h_k) v = F32ToF16Bits(dist(rng));
  for (auto& v : h_v) v = F32ToF16Bits(dist(rng));
  DevBuf<uint16_t> d_k(h_k.size()), d_v(h_v.size());
  d_k.Upload(h_k);
  d_v.Upload(h_v);

  for (uint32_t n : {1u, 5u, 16u}) {
    std::vector<float> h_q(static_cast<size_t>(n) * kHead * kDim);
    for (auto& v : h_q) v = dist(rng);
    std::vector<int32_t> h_pos(n);
    for (uint32_t t = 0; t < n; ++t) h_pos[t] = static_cast<int32_t>(1500 + t);
    DevBuf<float> d_q(h_q.size());
    DevBuf<int32_t> d_pos(n);
    d_q.Upload(h_q);
    d_pos.Upload(h_pos);

    auto compare = [&](const char* name, DevBuf<float>& a, DevBuf<float>& b) {
      const auto x = a.Download(), y = b.Download();
      double max_err = 0.0;
      for (size_t i = 0; i < x.size(); ++i) max_err = std::max(max_err, std::fabs(static_cast<double>(x[i]) - y[i]));
      if (max_err > 1e-5) {
        std::fprintf(stderr, "FAIL [DecodeSplitKv]: %s n=%u max_err=%.3e\n", name, n, max_err);
        ++g_failures;
        return false;
      }
      return true;
    };

    // SWA ring (ring = window = 513, all keys from the ring cache)
    DevBuf<float> o_ref(h_q.size()), o_split(h_q.size());
    if (kolibri_swa_attention(d_q.ptr, d_k.ptr, d_v.ptr, nullptr, nullptr, 1500, kRing, d_pos.ptr,
                              scale, o_ref.ptr, n, kHead, kKvHead, kDim, kRing, nullptr) != 0 ||
        kolibri_swa_attention2(d_q.ptr, d_k.ptr, d_v.ptr, nullptr, nullptr, 1500, kRing, d_pos.ptr,
                               scale, o_split.ptr, n, kHead, kKvHead, kDim, kRing, d_part.ptr,
                               nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail("DecodeSplitKv", "swa kernel failed");
      return;
    }
    if (!compare("swa", o_ref, o_split)) return;

    // sparse: random distinct key positions per token, some trailing holes (-1)
    std::vector<int32_t> h_att(static_cast<size_t>(n) * kAttend, -1);
    for (uint32_t t = 0; t < n; ++t) {
      std::vector<int32_t> keys(kKeys);
      std::iota(keys.begin(), keys.end(), 0);
      std::shuffle(keys.begin(), keys.end(), rng);
      const uint32_t used = kAttend - 37 * t;
      for (uint32_t j = 0; j < used; ++j) h_att[t * kAttend + j] = keys[j];
    }
    DevBuf<int32_t> d_att(h_att.size());
    d_att.Upload(h_att);
    DevBuf<float> s_ref(h_q.size()), s_split(h_q.size());
    if (kolibri_sparse_gqa_attention(d_q.ptr, d_k.ptr, d_v.ptr, d_att.ptr, kAttend, d_pos.ptr, scale,
                                     s_ref.ptr, n, kHead, kKvHead, kDim, 0, nullptr) != 0 ||
        kolibri_sparse_gqa_attention2(d_q.ptr, d_k.ptr, d_v.ptr, d_att.ptr, kAttend, d_pos.ptr, scale,
                                      s_split.ptr, n, kHead, kKvHead, kDim, 0, d_part.ptr,
                                      nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail("DecodeSplitKv", "sparse kernel failed");
      return;
    }
    if (!compare("sparse", s_ref, s_split)) return;

    // dense mode: keys 0..pos[t]
    DevBuf<float> d_ref(h_q.size()), d_split(h_q.size());
    if (kolibri_sparse_gqa_attention(d_q.ptr, d_k.ptr, d_v.ptr, nullptr, kAttend, d_pos.ptr, scale,
                                     d_ref.ptr, n, kHead, kKvHead, kDim, 1, nullptr) != 0 ||
        kolibri_sparse_gqa_attention2(d_q.ptr, d_k.ptr, d_v.ptr, nullptr, kAttend, d_pos.ptr, scale,
                                      d_split.ptr, n, kHead, kKvHead, kDim, 1, d_part.ptr,
                                      nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail("DecodeSplitKv", "dense kernel failed");
      return;
    }
    if (!compare("dense", d_ref, d_split)) return;
  }
  std::printf("PASS DecodeSplitKv (swa / sparse / dense, n = 1, 5, 16)\n");
}

// Prefill sparse / dense attention on WMMA (n > 16 tokens) against the scalar kernel run token by token.
void TestSparseWmma() {
  std::mt19937 rng(7373);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kHead = 48, kKvHead = 4, kDim = 128, kKeys = 3000, kAttend = 704, kN = 40;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
  std::vector<uint16_t> h_k(static_cast<size_t>(kKeys) * kKvHead * kDim), h_v(h_k.size());
  for (auto& v : h_k) v = F32ToF16Bits(dist(rng));
  for (auto& v : h_v) v = F32ToF16Bits(dist(rng));
  std::vector<float> h_q(static_cast<size_t>(kN) * kHead * kDim);
  for (auto& v : h_q) v = 2.0f * dist(rng);
  std::vector<int32_t> h_pos(kN);
  for (uint32_t i = 0; i < kN; ++i) h_pos[i] = static_cast<int32_t>(2000 + i);
  std::vector<int32_t> h_att(static_cast<size_t>(kN) * kAttend, -1);
  for (uint32_t i = 0; i < kN; ++i) {
    std::vector<int32_t> keys(kKeys);
    std::iota(keys.begin(), keys.end(), 0);
    std::shuffle(keys.begin(), keys.end(), rng);
    const uint32_t used = (i % 5 == 4) ? 37 : kAttend - 13 * (i % 4);  // incl. a short list and holes at the tail
    for (uint32_t j = 0; j < used; ++j) h_att[i * kAttend + j] = keys[j];
  }
  DevBuf<uint16_t> d_k(h_k.size()), d_v(h_v.size());
  DevBuf<float> d_q(h_q.size());
  DevBuf<int32_t> d_pos(kN), d_att(h_att.size());
  d_k.Upload(h_k); d_v.Upload(h_v); d_q.Upload(h_q); d_pos.Upload(h_pos); d_att.Upload(h_att);
  for (int dense = 0; dense <= 1; ++dense) {
    DevBuf<float> d_new(h_q.size()), d_ref(h_q.size());
    if (kolibri_sparse_gqa_attention(d_q.ptr, d_k.ptr, d_v.ptr, dense ? nullptr : d_att.ptr, kAttend,
                                     d_pos.ptr, scale, d_new.ptr, kN, kHead, kKvHead, kDim, dense,
                                     nullptr) != 0) {
      Fail("SparseWmma", "wmma kernel failed");
      return;
    }
    for (uint32_t i = 0; i < kN; ++i) {  // scalar reference, one token per call
      if (kolibri_sparse_gqa_attention(d_q.ptr + (size_t)i * kHead * kDim, d_k.ptr, d_v.ptr,
                                       dense ? nullptr : d_att.ptr + (size_t)i * kAttend, kAttend,
                                       d_pos.ptr + i, scale, d_ref.ptr + (size_t)i * kHead * kDim, 1,
                                       kHead, kKvHead, kDim, dense, nullptr) != 0) {
        Fail("SparseWmma", "reference kernel failed");
        return;
      }
    }
    if (hipDeviceSynchronize() != hipSuccess) {
      Fail("SparseWmma", "device error");
      return;
    }
    const auto a = d_new.Download(), b = d_ref.Download();
    double max_err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) max_err = std::max(max_err, std::fabs(static_cast<double>(a[i]) - b[i]));
    for (int rep = 0; rep < 8; ++rep) {  // the kernel must be reproducible bit for bit
      DevBuf<float> d_again(h_q.size());
      if (kolibri_sparse_gqa_attention(d_q.ptr, d_k.ptr, d_v.ptr, dense ? nullptr : d_att.ptr, kAttend,
                                       d_pos.ptr, scale, d_again.ptr, kN, kHead, kKvHead, kDim, dense,
                                       nullptr) != 0 || hipDeviceSynchronize() != hipSuccess ||
          d_again.Download() != a) {
        Fail("SparseWmma", "output differs between identical launches (not reproducible)");
        return;
      }
    }
    if (max_err > 2e-3) {
      std::fprintf(stderr, "FAIL [SparseWmma]: %s max_err=%.3e\n", dense ? "dense" : "sparse", max_err);
      ++g_failures;
      return;
    }
    std::printf("PASS SparseWmma %s (max_err=%.2e)\n", dense ? "dense" : "gathered keys", max_err);
  }
}

// The fused norm-add-norm kernel must be bit-identical to sum_slots_add + rms_norm_add + rms_norm.
void TestNormAddNorm() {
  std::mt19937 rng(6161);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  constexpr uint32_t kDim = 2560, kSlots = 6;
  const float eps = 1e-6f;
  std::vector<float> h_pw(kDim), h_nw(kDim);
  for (auto& v : h_pw) v = dist(rng);
  for (auto& v : h_nw) v = dist(rng);
  DevBuf<float> d_pw(kDim), d_nw(kDim);
  d_pw.Upload(h_pw);
  d_nw.Upload(h_nw);
  for (uint32_t rows : {1u, 5u, 16u}) {
    for (int with_slots = 0; with_slots <= 1; ++with_slots) {
      for (int with_next = 0; with_next <= 1; ++with_next) {
        std::vector<float> h_x(static_cast<size_t>(rows) * kDim), h_h(h_x.size()),
            h_s(static_cast<size_t>(rows) * kSlots * kDim);
        for (auto& v : h_x) v = dist(rng);
        for (auto& v : h_h) v = dist(rng);
        for (auto& v : h_s) v = dist(rng);
        DevBuf<float> x_ref(h_x.size()), x_new(h_x.size()), hid_ref(h_h.size()), hid_new(h_h.size()),
            slots(h_s.size()), n_ref(h_x.size()), n_new(h_x.size());
        x_ref.Upload(h_x); x_new.Upload(h_x); hid_ref.Upload(h_h); hid_new.Upload(h_h); slots.Upload(h_s);
        if (with_slots && kolibri_sum_slots_add(slots.ptr, x_ref.ptr, rows, kSlots, kDim, nullptr) != 0) {
          Fail("NormAddNorm", "sum_slots_add failed");
          return;
        }
        if (kolibri_rms_norm_add(x_ref.ptr, d_pw.ptr, hid_ref.ptr, hid_ref.ptr, rows, kDim, eps, nullptr) != 0 ||
            (with_next && kolibri_rms_norm(hid_ref.ptr, d_nw.ptr, n_ref.ptr, rows, kDim, kDim, eps, nullptr) != 0) ||
            kolibri_norm_add_norm(x_new.ptr, with_slots ? slots.ptr : nullptr, kSlots, d_pw.ptr, hid_new.ptr,
                                  with_next ? d_nw.ptr : nullptr, n_new.ptr, rows, kDim, eps, nullptr) != 0 ||
            hipDeviceSynchronize() != hipSuccess) {
          Fail("NormAddNorm", "kernel failed");
          return;
        }
        if (hid_ref.Download() != hid_new.Download() || (with_next && n_ref.Download() != n_new.Download())) {
          std::fprintf(stderr, "FAIL [NormAddNorm]: rows=%u slots=%d next=%d not bit-identical\n", rows, with_slots, with_next);
          ++g_failures;
          return;
        }
      }
    }
  }
  std::printf("PASS NormAddNorm (bit-identical to the unfused chain, rows 1/5/16)\n");
}

// Fused Q / K RMSNorm + NeoX rotation against rms_norm, rms_norm and rope_neox_qk one after the other
// (a few rows differ by one ulp of the norm scale, hence the tolerance).
void TestQkNormRope() {
  std::mt19937 rng(5151);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  constexpr uint32_t kQ = 48, kK = 4, kD = 128;
  const float eps = 1e-6f;
  std::vector<float> h_qw(kD), h_kw(kD);
  for (auto& v : h_qw) v = dist(rng);
  for (auto& v : h_kw) v = dist(rng);
  DevBuf<float> d_qw(kD), d_kw(kD);
  d_qw.Upload(h_qw); d_kw.Upload(h_kw);
  for (uint32_t n : {1u, 7u, 16u}) {
    std::vector<int32_t> h_pos(n);
    for (uint32_t t = 0; t < n; ++t) h_pos[t] = static_cast<int32_t>(4000 + t);
    DevBuf<int32_t> d_pos(n); d_pos.Upload(h_pos);
    DevBuf<float> d_table(static_cast<size_t>(n) * 64 * 2);
    if (kolibri_rope_table(d_pos.ptr, n, kD, 10000.0f, d_table.ptr, nullptr) != 0) { Fail("QkNormRope", "rope table failed"); return; }
    std::vector<float> h_q(static_cast<size_t>(n) * kQ * kD), h_k(static_cast<size_t>(n) * kK * kD);
    for (auto& v : h_q) v = dist(rng);
    for (auto& v : h_k) v = dist(rng);
    for (int rope = 0; rope <= 1; ++rope) {
      DevBuf<float> q_ref(h_q.size()), q_new(h_q.size()), k_ref(h_k.size()), k_new(h_k.size());
      q_ref.Upload(h_q); q_new.Upload(h_q); k_ref.Upload(h_k); k_new.Upload(h_k);
      if (kolibri_rms_norm(q_ref.ptr, d_qw.ptr, q_ref.ptr, n * kQ, kD, kD, eps, nullptr) != 0 ||
          kolibri_rms_norm(k_ref.ptr, d_kw.ptr, k_ref.ptr, n * kK, kD, kD, eps, nullptr) != 0 ||
          (rope && kolibri_rope_neox_qk(q_ref.ptr, k_ref.ptr, d_table.ptr, n, kQ, kK, kD, nullptr) != 0) ||
          kolibri_qk_norm_rope(q_new.ptr, k_new.ptr, d_qw.ptr, d_kw.ptr, rope ? d_table.ptr : nullptr, n, kQ, kK, kD, eps, nullptr) != 0 ||
          hipDeviceSynchronize() != hipSuccess) {
        Fail("QkNormRope", "kernel failed");
        return;
      }
      const auto qa = q_ref.Download(), qb = q_new.Download(), ka = k_ref.Download(), kb = k_new.Download();
      double err = 0.0;
      for (size_t i = 0; i < qa.size(); ++i) err = std::max(err, (double)std::fabs(qa[i] - qb[i]));
      for (size_t i = 0; i < ka.size(); ++i) err = std::max(err, (double)std::fabs(ka[i] - kb[i]));
      if (err > 5e-6) {
        std::fprintf(stderr, "FAIL [QkNormRope]: n=%u rope=%d max_err=%.3e\n", n, rope, err);
        ++g_failures;
        return;
      }
    }
  }
  std::printf("PASS QkNormRope (matches norm, norm, rope to 1 ulp-level; with and without rotation)\n");
}

// FP32 GEMM C[n][m] = A[n][k] * B[m][k]^T on shapes with and without full tiles / multiples of 4.
void TestSgemmNt() {
  std::mt19937 rng(2323);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  struct Shape { uint32_t n, m, k; };
  for (const Shape sh : {Shape{70, 100, 130}, Shape{33, 384, 2560}, Shape{130, 65, 17}, Shape{2048, 384, 2560}}) {
    std::vector<float> a(static_cast<size_t>(sh.n) * sh.k), b(static_cast<size_t>(sh.m) * sh.k);
    for (auto& v : a) v = dist(rng);
    for (auto& v : b) v = dist(rng);
    DevBuf<float> d_a(a.size()), d_b(b.size()), d_c(static_cast<size_t>(sh.n) * sh.m);
    d_a.Upload(a); d_b.Upload(b);
    if (kolibri_sgemm_nt(d_a.ptr, d_b.ptr, d_c.ptr, sh.n, sh.m, sh.k, nullptr) != 0 || hipDeviceSynchronize() != hipSuccess) {
      Fail("SgemmNt", "kernel failed");
      return;
    }
    const auto c = d_c.Download();
    double max_err = 0.0;
    for (uint32_t t = 0; t < sh.n; t += (sh.n > 200 ? 97 : 7)) {
      for (uint32_t r = 0; r < sh.m; r += 11) {
        double acc = 0.0;
        for (uint32_t i = 0; i < sh.k; ++i) acc += static_cast<double>(a[(size_t)t * sh.k + i]) * b[(size_t)r * sh.k + i];
        max_err = std::max(max_err, std::fabs(acc - c[(size_t)t * sh.m + r]));
      }
    }
    if (max_err > 1e-3) {
      std::fprintf(stderr, "FAIL [SgemmNt]: n=%u m=%u k=%u max_err=%.3e\n", sh.n, sh.m, sh.k, max_err);
      ++g_failures;
      return;
    }
  }
  std::printf("PASS SgemmNt (tile edges, k not a multiple of 4 / 16, 2048x384x2560)\n");
}

// Prefill variant: binary16 expert rows and the binary16 copy of the norm output, bit-identical to
// sum_slots_add_f16 + rms_norm_add + rms_norm + cast_f32_to_f16.
void TestNormAddNormH() {
  std::mt19937 rng(7171);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  constexpr uint32_t kDim = 2560, kSlots = 6;
  const float eps = 1e-6f;
  std::vector<float> h_pw(kDim), h_nw(kDim);
  for (auto& v : h_pw) v = dist(rng);
  for (auto& v : h_nw) v = dist(rng);
  DevBuf<float> d_pw(kDim), d_nw(kDim);
  d_pw.Upload(h_pw); d_nw.Upload(h_nw);
  for (uint32_t rows : {1u, 40u, 300u}) {
    for (int with_slots = 0; with_slots <= 1; ++with_slots) {
      std::vector<float> h_x(static_cast<size_t>(rows) * kDim), h_h(h_x.size());
      std::vector<uint16_t> h_s(static_cast<size_t>(rows) * kSlots * kDim);
      for (auto& v : h_x) v = dist(rng);
      for (auto& v : h_h) v = dist(rng);
      for (auto& v : h_s) v = F32ToF16Bits(dist(rng));
      DevBuf<float> x_ref(h_x.size()), x_new(h_x.size()), hid_ref(h_h.size()), hid_new(h_h.size()),
          n_ref(h_x.size()), n_new(h_x.size());
      DevBuf<uint16_t> slots(h_s.size()), nh_ref(h_x.size()), nh_new(h_x.size());
      x_ref.Upload(h_x); x_new.Upload(h_x); hid_ref.Upload(h_h); hid_new.Upload(h_h); slots.Upload(h_s);
      if ((with_slots && kolibri_sum_slots_add_f16(slots.ptr, x_ref.ptr, rows, kSlots, kDim, nullptr) != 0) ||
          kolibri_rms_norm_add(x_ref.ptr, d_pw.ptr, hid_ref.ptr, hid_ref.ptr, rows, kDim, eps, nullptr) != 0 ||
          kolibri_rms_norm(hid_ref.ptr, d_nw.ptr, n_ref.ptr, rows, kDim, kDim, eps, nullptr) != 0 ||
          kolibri_cast_f32_to_f16(n_ref.ptr, nh_ref.ptr, static_cast<uint64_t>(rows) * kDim, nullptr) != 0 ||
          kolibri_norm_add_norm_h(x_new.ptr, with_slots ? slots.ptr : nullptr, kSlots, d_pw.ptr, hid_new.ptr,
                                  d_nw.ptr, n_new.ptr, nh_new.ptr, rows, kDim, eps, nullptr) != 0 ||
          hipDeviceSynchronize() != hipSuccess) {
        Fail("NormAddNormH", "kernel failed");
        return;
      }
      if (hid_ref.Download() != hid_new.Download() || n_ref.Download() != n_new.Download() ||
          nh_ref.Download() != nh_new.Download()) {
        std::fprintf(stderr, "FAIL [NormAddNormH]: rows=%u slots=%d not bit-identical\n", rows, with_slots);
        ++g_failures;
        return;
      }
    }
  }
  std::printf("PASS NormAddNormH (bit-identical to the unfused prefill chain)\n");
}

// Binary16 output of the prefill attention kernels == float output followed by the cast.
void TestAttentionHalfOutput() {
  std::mt19937 rng(8181);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr uint32_t kHead = 48, kKvHead = 4, kDim = 128, kKeys = 2600, kAttend = 640, kN = 70, kRing = 513;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
  std::vector<uint16_t> h_k(static_cast<size_t>(kKeys) * kKvHead * kDim), h_v(h_k.size());
  for (auto& v : h_k) v = F32ToF16Bits(dist(rng));
  for (auto& v : h_v) v = F32ToF16Bits(dist(rng));
  std::vector<float> h_q(static_cast<size_t>(kN) * kHead * kDim), h_kc(static_cast<size_t>(kN) * kKvHead * kDim), h_vc(h_kc.size());
  for (auto& v : h_q) v = dist(rng);
  for (auto& v : h_kc) v = dist(rng);
  for (auto& v : h_vc) v = dist(rng);
  std::vector<int32_t> h_pos(kN), h_att(static_cast<size_t>(kN) * kAttend, -1);
  for (uint32_t i = 0; i < kN; ++i) h_pos[i] = static_cast<int32_t>(2000 + i);
  for (uint32_t i = 0; i < kN; ++i) {
    std::vector<int32_t> keys(kKeys); std::iota(keys.begin(), keys.end(), 0); std::shuffle(keys.begin(), keys.end(), rng);
    for (uint32_t j = 0; j < kAttend - 5 * (i % 3); ++j) h_att[i * kAttend + j] = keys[j];
  }
  DevBuf<uint16_t> d_k(h_k.size()), d_v(h_v.size());
  DevBuf<float> d_q(h_q.size()), d_kc(h_kc.size()), d_vc(h_vc.size());
  DevBuf<int32_t> d_pos(kN), d_att(h_att.size());
  d_k.Upload(h_k); d_v.Upload(h_v); d_q.Upload(h_q); d_kc.Upload(h_kc); d_vc.Upload(h_vc); d_pos.Upload(h_pos); d_att.Upload(h_att);
  const uint64_t count = static_cast<uint64_t>(kN) * kHead * kDim;
  DevBuf<float> o_f(count); DevBuf<uint16_t> o_cast(count), o_h(count);
  // SWA
  if (kolibri_swa_attention2(d_q.ptr, d_k.ptr, d_v.ptr, d_kc.ptr, d_vc.ptr, 2000, kRing, d_pos.ptr, scale, o_f.ptr, kN, kHead, kKvHead, kDim, kRing, nullptr, nullptr) != 0 ||
      kolibri_cast_f32_to_f16(o_f.ptr, o_cast.ptr, count, nullptr) != 0 ||
      kolibri_swa_attention_h(d_q.ptr, d_k.ptr, d_v.ptr, d_kc.ptr, d_vc.ptr, 2000, kRing, d_pos.ptr, scale, o_h.ptr, kN, kHead, kKvHead, kDim, kRing, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) { Fail("AttentionHalfOutput", "swa failed"); return; }
  if (o_cast.Download() != o_h.Download()) { Fail("AttentionHalfOutput", "swa output differs from float + cast"); return; }
  for (int dense = 0; dense <= 1; ++dense) {
    if (kolibri_sparse_gqa_attention(d_q.ptr, d_k.ptr, d_v.ptr, dense ? nullptr : d_att.ptr, kAttend, d_pos.ptr, scale, o_f.ptr, kN, kHead, kKvHead, kDim, dense, nullptr) != 0 ||
        kolibri_cast_f32_to_f16(o_f.ptr, o_cast.ptr, count, nullptr) != 0 ||
        kolibri_sparse_gqa_attention_h(d_q.ptr, d_k.ptr, d_v.ptr, dense ? nullptr : d_att.ptr, kAttend, d_pos.ptr, scale, o_h.ptr, kN, kHead, kKvHead, kDim, dense, nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) { Fail("AttentionHalfOutput", "sparse failed"); return; }
    if (o_cast.Download() != o_h.Download()) { Fail("AttentionHalfOutput", "sparse output differs from float + cast"); return; }
  }
  std::printf("PASS AttentionHalfOutput (swa, sparse, dense: bit-identical to float + cast)\n");
}

void TestTopkRadix() {
  constexpr uint32_t kRows = 3, kCount = 700, kK = 64;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(0.0f, 10.0f);

  std::vector<float> h_scores(kRows * kCount);
  std::vector<int32_t> h_map(kRows * kCount);
  for (uint32_t r = 0; r < kRows; ++r) {
    for (uint32_t i = 0; i < kCount; ++i) {
      h_map[r * kCount + i] = static_cast<int32_t>(1000 * r + i);
      h_scores[r * kCount + i] = dist(rng);
    }
  }
  for (uint32_t i = 0; i < 100; ++i) h_scores[i] = -INFINITY;
  for (uint32_t i = 200; i < 320; ++i) h_scores[i] = 100.0f;
  for (uint32_t i = 0; i < kCount; ++i) {
    h_scores[kCount + i] = (i % 41 == 0) ? (1.0f + i) : -INFINITY;
  }
  for (uint32_t i = 0; i < kCount; ++i) h_scores[2 * kCount + i] = -INFINITY;

  DevBuf<float> d_scores(h_scores.size());
  DevBuf<int32_t> d_map(h_map.size()), d_out(kRows * kK);
  d_scores.Upload(h_scores);
  d_map.Upload(h_map);

  if (kolibri_topk_radix(d_scores.ptr, d_map.ptr, d_out.ptr, kRows, kCount, kK,
                         0, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("TopkRadix", "kernel launch failed");
    return;
  }
  const auto got = d_out.Download();

  for (uint32_t j = 0; j < kK; ++j) {
    if (got[j] != static_cast<int32_t>(200 + j)) {
      Fail("TopkRadix", "row 0 tie-break mismatch");
      return;
    }
  }
  std::set<int32_t> exp1, got1;
  for (uint32_t i = 0; i < kCount; i += 41) exp1.insert(1000 + i);
  for (uint32_t j = 0; j < kK; ++j) {
    int32_t v = got[kK + j];
    if (j < exp1.size()) {
      got1.insert(v);
    } else if (v != -1) {
      Fail("TopkRadix", "row 1 trailing padding not -1");
      return;
    }
  }
  if (got1 != exp1) {
    Fail("TopkRadix", "row 1 finite set mismatch");
    return;
  }
  for (uint32_t j = 0; j < kK; ++j) {
    if (got[2 * kK + j] != -1) {
      Fail("TopkRadix", "row 2 all -INF not -1");
      return;
    }
  }
  std::printf("PASS TopkRadix (ties, partial finite, all -INF)\n");
}

void TestTwoLevelSparsePipeline() {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  constexpr uint32_t kTotalKv = 640, kBs = 16, kNBlk = kTotalKv / kBs;
  constexpr uint32_t kPoolBlocks = 8, kTopK = 32, kSink = 8, kRecent = 16;
  constexpr uint32_t kAttend = kTopK + kSink + kRecent;
  constexpr uint32_t kHead = 48, kKvHead = 4, kRoute = 12, kDim = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

  std::vector<float> h_k(kTotalKv * kKvHead * kDim);
  std::vector<float> h_v(kTotalKv * kKvHead * kDim);
  for (auto& v : h_k) v = dist(rng);
  for (auto& v : h_v) v = dist(rng);
  std::vector<int32_t> h_all_pos(kTotalKv);
  std::iota(h_all_pos.begin(), h_all_pos.end(), 0);

  DevBuf<float> d_k(h_k.size()), d_v(h_v.size());
  DevBuf<uint16_t> d_kc(h_k.size()), d_vc(h_v.size()), d_kblk(kNBlk * kDim);
  DevBuf<int32_t> d_all_pos(kTotalKv);
  d_k.Upload(h_k);
  d_v.Upload(h_v);
  d_all_pos.Upload(h_all_pos);

  constexpr uint32_t kQ = 2;
  std::vector<int32_t> q_pos = {12, 639};
  std::vector<float> h_q(kQ * kHead * kDim);
  for (auto& v : h_q) v = dist(rng);

  DevBuf<float> d_q(h_q.size()), d_bscores(kQ * kNBlk),
      d_kscores(kQ * kPoolBlocks * kBs), d_out(h_q.size());
  DevBuf<int32_t> d_qpos(kQ), d_pool(kQ * kPoolBlocks),
      d_cand(kQ * kPoolBlocks * kBs), d_attend(kQ * kAttend);
  d_q.Upload(h_q);
  d_qpos.Upload(q_pos);

  if (kolibri_kv_store_f16(d_k.ptr, d_v.ptr, d_kc.ptr, d_vc.ptr, kTotalKv,
                           d_all_pos.ptr, kTotalKv, kKvHead, kDim, 1,
                           nullptr) != 0 ||
      kolibri_update_block_keys(d_kc.ptr, d_kblk.ptr, 0, kTotalKv, kKvHead,
                                kDim, kBs, nullptr) != 0 ||
      kolibri_score_blocks(d_q.ptr, kHead, d_kblk.ptr, d_qpos.ptr,
                           d_bscores.ptr, kQ, kNBlk, kRoute, kDim, kBs,
                           nullptr) != 0 ||
      kolibri_topk_radix(d_bscores.ptr, nullptr, d_pool.ptr, kQ, kNBlk,
                         kPoolBlocks, 0, nullptr) != 0 ||
      kolibri_score_keys(d_q.ptr, kHead, d_kc.ptr, d_pool.ptr, d_qpos.ptr,
                         d_kscores.ptr, d_cand.ptr, kQ, kPoolBlocks * kBs,
                         kKvHead, kRoute, kDim, kBs, kSink, kRecent, 1,
                         nullptr) != 0 ||
      kolibri_topk_radix(d_kscores.ptr, d_cand.ptr, d_attend.ptr, kQ,
                         kPoolBlocks * kBs, kTopK, kAttend, nullptr) != 0 ||
      kolibri_append_always_keys(d_attend.ptr, d_qpos.ptr, kQ, kTopK, kSink,
                                 kRecent, nullptr) != 0 ||
      kolibri_sparse_gqa_attention(d_q.ptr, d_kc.ptr, d_vc.ptr, d_attend.ptr,
                                   kAttend, d_qpos.ptr, scale, d_out.ptr, kQ,
                                   kHead, kKvHead, kDim, 0, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("TwoLevelSparse", "pipeline launch failed");
    return;
  }

  const auto attend = d_attend.Download();
  const auto got = d_out.Download();
  const auto kc = d_kc.Download();
  const auto vc = d_vc.Download();

  // Token 0 (pos=12): exact {0..12}, zero duplicates
  std::vector<int32_t> valid0;
  for (uint32_t j = 0; j < kAttend; ++j) {
    if (attend[j] >= 0) valid0.push_back(attend[j]);
  }
  std::sort(valid0.begin(), valid0.end());
  if (valid0.size() != 13u) {
    Fail("TwoLevelSparse", "pos=12 attended count != 13");
    return;
  }
  for (int32_t i = 0; i < 13; ++i) {
    if (valid0[i] != i) {
      Fail("TwoLevelSparse", "pos=12 attended set != {0..12}");
      return;
    }
  }

  // Token 1 (pos=639): kAttend distinct keys including sinks & recent
  std::set<int32_t> uniq1;
  for (uint32_t j = 0; j < kAttend; ++j) {
    if (attend[kAttend + j] < 0) {
      Fail("TwoLevelSparse", "pos=639 missing attended key");
      return;
    }
    uniq1.insert(attend[kAttend + j]);
  }
  if (uniq1.size() != kAttend) {
    Fail("TwoLevelSparse", "pos=639 duplicate attended keys");
    return;
  }

  double max_err = 0.0;
  for (uint32_t t = 0; t < kQ; ++t) {
    for (uint32_t h = 0; h < kHead; ++h) {
      const uint32_t kvh = h / (kHead / kKvHead);
      std::vector<int32_t> keys;
      std::vector<double> logits;
      double m = -1e30;
      for (uint32_t j = 0; j < kAttend; ++j) {
        int32_t kp = attend[t * kAttend + j];
        if (kp < 0) continue;
        keys.push_back(kp);
        double dot = 0.0;
        for (uint32_t d = 0; d < kDim; ++d) {
          dot += h_q[(t * kHead + h) * kDim + d] *
                 F16BitsToF32(kc[(kp * kKvHead + kvh) * kDim + d]);
        }
        dot *= scale;
        logits.push_back(dot);
        m = std::max(m, dot);
      }
      double denom = 0.0;
      for (double& lv : logits) {
        lv = std::exp(lv - m);
        denom += lv;
      }
      for (uint32_t d = 0; d < kDim; ++d) {
        double acc = 0.0;
        for (std::size_t idx = 0; idx < keys.size(); ++idx) {
          acc += (logits[idx] / denom) *
                 F16BitsToF32(vc[(keys[idx] * kKvHead + kvh) * kDim + d]);
        }
        max_err = std::max(
            max_err, std::fabs(got[(t * kHead + h) * kDim + d] - acc));
      }
    }
  }
  if (max_err > 1e-3) {
    Fail("TwoLevelSparse", "sparse GQA max_err > 1e-3");
    return;
  }
  std::printf("PASS TwoLevelSparsePipeline (max_err=%.2e)\n", max_err);
}

void TestSwaRingTransfer() {
  // Exact Kolibri geometry: 40 SWA layers, 513-slot ring, 4*128=512 FP16/row,
  // verify batch of 8 wrapping across the 512 -> 0 boundary (pos_start = 510).
  constexpr uint32_t kLayers = 40;
  constexpr uint32_t kRing = 513;
  constexpr uint32_t kRowElems = 512;
  constexpr uint32_t kMaxSlots = 8;
  constexpr uint32_t kPosStart = 510;
  constexpr uint32_t kTotal = 8;
  constexpr uint32_t kKept = 3;  // keep t=0,1,2 (slots 510,511,512); reject t=3..7 (slots 0..4)

  const std::size_t ring_total =
      static_cast<std::size_t>(kLayers) * kRing * kRowElems;
  const std::size_t bak_total =
      static_cast<std::size_t>(kLayers) * kMaxSlots * kRowElems;

  std::vector<uint16_t> h_k(ring_total), h_v(ring_total);
  for (uint32_t s = 0; s < kLayers; ++s) {
    for (uint32_t r = 0; r < kRing; ++r) {
      const std::size_t base =
          (static_cast<std::size_t>(s) * kRing + r) * kRowElems;
      for (uint32_t e = 0; e < kRowElems; ++e) {
        h_k[base + e] = static_cast<uint16_t>((s * 997u + r * 31u + e) & 0xFFFFu);
        h_v[base + e] = static_cast<uint16_t>((s * 521u + r * 17u + e + 7u) & 0xFFFFu);
      }
    }
  }
  const std::vector<uint16_t> orig_k = h_k;
  const std::vector<uint16_t> orig_v = h_v;

  DevBuf<uint16_t> d_k(ring_total), d_v(ring_total);
  DevBuf<uint16_t> d_bak_k(bak_total), d_bak_v(bak_total);
  d_k.Upload(h_k);
  d_v.Upload(h_v);

  // 1. Backup slots t=1..7 across all 40 layers in one launch.
  if (kolibri_swa_ring_transfer(d_k.ptr, d_v.ptr, d_bak_k.ptr, d_bak_v.ptr,
                                kLayers, kRing, kRowElems, kMaxSlots,
                                kPosStart, /*t_begin=*/1, /*t_end=*/kTotal,
                                /*restore=*/0, nullptr) != 0) {
    Fail("SwaRingTransfer", "backup launch failed");
    return;
  }

  // 2. Simulate inline EvalChunk overwrite of slots (kPosStart + t) % kRing.
  std::vector<uint16_t> h_k_over = h_k;
  std::vector<uint16_t> h_v_over = h_v;
  for (uint32_t s = 0; s < kLayers; ++s) {
    for (uint32_t t = 0; t < kTotal; ++t) {
      const uint32_t slot = (kPosStart + t) % kRing;
      const std::size_t base =
          (static_cast<std::size_t>(s) * kRing + slot) * kRowElems;
      for (uint32_t e = 0; e < kRowElems; ++e) {
        h_k_over[base + e] = static_cast<uint16_t>(0xA000u ^ (s * 13u + t * 7u + e));
        h_v_over[base + e] = static_cast<uint16_t>(0xB000u ^ (s * 19u + t * 5u + e));
      }
    }
  }
  d_k.Upload(h_k_over);
  d_v.Upload(h_v_over);

  // 3. Restore rejected draft slots t=kKept..kTotal-1 (wraparound slots 0..4).
  if (kolibri_swa_ring_transfer(d_k.ptr, d_v.ptr, d_bak_k.ptr, d_bak_v.ptr,
                                kLayers, kRing, kRowElems, kMaxSlots,
                                kPosStart, /*t_begin=*/kKept, /*t_end=*/kTotal,
                                /*restore=*/1, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    Fail("SwaRingTransfer", "restore launch failed");
    return;
  }

  const auto got_k = d_k.Download();
  const auto got_v = d_v.Download();
  for (uint32_t s = 0; s < kLayers; ++s) {
    for (uint32_t r = 0; r < kRing; ++r) {
      const bool accepted = (r == 510u || r == 511u || r == 512u);
      const std::vector<uint16_t>& exp_k = accepted ? h_k_over : orig_k;
      const std::vector<uint16_t>& exp_v = accepted ? h_v_over : orig_v;
      const std::size_t base =
          (static_cast<std::size_t>(s) * kRing + r) * kRowElems;
      for (uint32_t e = 0; e < kRowElems; ++e) {
        if (got_k[base + e] != exp_k[base + e] ||
            got_v[base + e] != exp_v[base + e]) {
          std::fprintf(stderr,
                       "FAIL [SwaRingTransfer]: layer=%u slot=%u elem=%u\n",
                       s, r, e);
          ++g_failures;
          return;
        }
      }
    }
  }
  std::printf(
      "PASS SwaRingTransfer (40 layers x 513 ring wraparound rollback bit-exact)\n");
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::fprintf(stderr, "No HIP GPU available; skipping GPU kernel tests\n");
    return 77;
  }
  TestRoundNvfp4();
  TestRmsNormAdd();
  TestRouteSigmoid();
  TestRopeNeox();
  TestEmbedKQuants();
  TestSwaAttention();
  TestScoreKeysWmma();
  TestDecodeSplitKv();
  TestSparseWmma();
  TestNormAddNorm();
  TestNormAddNormH();
  TestAttentionHalfOutput();
  TestQkNormRope();
  TestSgemmNt();
  TestGemvF32Columns();
  TestTopkRadix();
  TestTwoLevelSparsePipeline();
  TestSwaRingTransfer();
  if (g_failures > 0) {
    std::fprintf(stderr, "%d test(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("ALL Kolibri 1.1 GPU kernel tests PASSED!\n");
  return 0;
}
