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
