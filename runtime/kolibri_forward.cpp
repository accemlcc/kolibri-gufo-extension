#include "runtime/kolibri_runtime.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <string>
#include <vector>

#include "kernels/rocm/kolibri_kernels.h"

namespace gufo::models::kolibri1 {
namespace {

constexpr std::uint32_t kDecodeMax = KOLIBRI_GEMV_MAX_TOKENS;  // 16
constexpr std::uint32_t kPrefillMax = Session::kPrefillMax;
constexpr std::uint32_t kSparseSubChunk = Session::kSparseSubChunk;

template <typename T>
bool AllocBuf(T** ptr, std::size_t count, std::vector<void*>* owned,
              std::uint64_t* tracked_bytes, std::string* error) {
  const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
  void* raw = nullptr;
  const hipError_t err = gufo::hip::AllocateDevice(&raw, bytes);
  if (err != hipSuccess) {
    if (error) {
      *error = std::string("kolibri1: AllocateDevice(") +
               std::to_string(bytes) + ") failed: " + hipGetErrorString(err);
    }
    return false;
  }
  owned->push_back(raw);
  *ptr = static_cast<T*>(raw);
  if (tracked_bytes) *tracked_bytes += bytes;
  return true;
}

bool CheckKernel(int rc, const char* op, std::string* error) {
  if (rc == 0) return true;
  if (error) *error = std::string("kolibri1: kernel failed: ") + op;
  return false;
}

bool IsFloatType(int type) noexcept {
  return type == KOLIBRI_TYPE_F32 || type == KOLIBRI_TYPE_F16 ||
         type == KOLIBRI_TYPE_BF16;
}

bool LaunchProj(const DeviceTensor& w, const float* x_f32,
                const std::uint16_t* x_h, float* y, std::uint32_t m,
                std::uint32_t k, std::uint32_t n, void* scratch,
                hipblasHandle_t blas, hipStream_t stream, const char* op,
                std::string* error) {
  if (n > kDecodeMax) {
    if (w.type == KOLIBRI_TYPE_F32) {
      // the router: plain FP32 tiled GEMM (about twice hipBLAS's speed at this shape)
      return CheckKernel(
          kolibri_sgemm_nt(x_f32, static_cast<const float*>(w.ptr), y, n, m, k,
                           stream),
          op, error);
    }
    if (!IsFloatType(w.type) && k % 256 == 0 && m % 16 == 0) {
      return CheckKernel(
          kolibri_f16_dense(w.type, w.ptr,
                            x_h ? static_cast<const void*>(x_h)
                                : static_cast<const void*>(x_f32),
                            y, m, n, k, 1, x_h ? KOLIBRI_F16_X_HALF : 0u,
                            stream),
          op, error);
    }
    for (std::uint32_t off = 0; off < n; off += kDecodeMax) {
      const std::uint32_t sn = std::min(kDecodeMax, n - off);
      if (!LaunchProj(w, x_f32 + static_cast<std::size_t>(off) * k, nullptr,
                      y + static_cast<std::size_t>(off) * m, m, k, sn, scratch,
                      blas, stream, op, error)) {
        return false;
      }
    }
    return true;
  }

  if (IsFloatType(w.type)) {
    return CheckKernel(
        kolibri_gemv_float(w.type, w.ptr, x_f32, y, m, k, n, stream), op,
        error);
  }
  return CheckKernel(
      kolibri_gemv(w.type, w.ptr, x_f32, y, m, k, n, scratch, stream), op,
      error);
}

bool LaunchProjPair(const DeviceTensor& w1, float* y1, std::uint32_t m1,
                    const DeviceTensor& w2, float* y2, std::uint32_t m2,
                    const float* x_f32, const std::uint16_t* x_h,
                    std::uint32_t k, std::uint32_t n, void* scratch,
                    hipblasHandle_t blas, hipStream_t stream, const char* op,
                    std::string* error) {
  if (w1.type == w2.type && !IsFloatType(w1.type) && k % 256 == 0) {
    if (n > kDecodeMax && m1 % 16 == 0 && m2 % 16 == 0) {
      return CheckKernel(
          kolibri_f16_dense_pair(w1.type, w1.ptr, y1, m1, w2.ptr, y2, m2,
                                 x_h ? static_cast<const void*>(x_h)
                                     : static_cast<const void*>(x_f32),
                                 n, k, x_h ? KOLIBRI_F16_X_HALF : 0u, stream),
          op, error);
    }
    if (n <= kDecodeMax) {
      return CheckKernel(
          kolibri_gemv_pair(w1.type, w1.ptr, y1, m1, w2.ptr, y2, m2, x_f32, k,
                            n, scratch, stream),
          op, error);
    }
  }
  return LaunchProj(w1, x_f32, x_h, y1, m1, k, n, scratch, blas, stream, op,
                    error) &&
         LaunchProj(w2, x_f32, x_h, y2, m2, k, n, scratch, blas, stream, op,
                    error);
}

}  // namespace

Session::~Session() {
  if (blas_ != nullptr) {
    (void)hipblasDestroy(static_cast<hipblasHandle_t>(blas_));
  }
  if (stream2_ != nullptr) {
    (void)hipStreamSynchronize(stream2_);
    (void)hipStreamDestroy(stream2_);
  }
  if (ev_fork_ != nullptr) (void)hipEventDestroy(ev_fork_);
  if (ev_join_ != nullptr) (void)hipEventDestroy(ev_join_);
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
  }
  for (void* p : owned_allocs_) {
    if (p != nullptr) (void)hipFree(p);
  }
}

std::unique_ptr<Session> Session::Create(const Model& model,
                                         std::uint32_t max_context,
                                         std::string* error) {
  const auto& cfg = model.config();
  if (max_context == 0 || max_context > cfg.context_length) {
    max_context = cfg.context_length;
  }

  std::unique_ptr<Session> s(new Session(model, max_context));
  const hipError_t serr =
      hipStreamCreateWithFlags(&s->stream_, hipStreamNonBlocking);
  if (serr != hipSuccess) {
    if (error) {
      *error = std::string("kolibri1: hipStreamCreateWithFlags failed: ") +
               hipGetErrorString(serr);
    }
    return nullptr;
  }
  hipblasHandle_t blas = nullptr;
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(blas, s->stream_) != HIPBLAS_STATUS_SUCCESS) {
    if (blas) (void)hipblasDestroy(blas);
    if (error) *error = "kolibri1: hipblasCreate failed";
    return nullptr;
  }
  s->blas_ = blas;

  const std::size_t kv_row_elems =
      static_cast<std::size_t>(cfg.n_head_kv) * cfg.head_dim;

  // 40 SWA ring caches (contiguous slab for single-launch verify backup/restore)
  s->swa_k_.resize(cfg.n_swa_layers, nullptr);
  s->swa_v_.resize(cfg.n_swa_layers, nullptr);
  const std::size_t swa_elems =
      static_cast<std::size_t>(cfg.n_swa) * kv_row_elems;
  const std::size_t swa_total_elems =
      static_cast<std::size_t>(cfg.n_swa_layers) * swa_elems;
  const std::size_t swa_backup_elems =
      static_cast<std::size_t>(cfg.n_swa_layers) * kVerifyMax * kv_row_elems;
  if (!AllocBuf(&s->swa_k_base_, swa_total_elems, &s->owned_allocs_,
                &s->state_bytes_, error) ||
      !AllocBuf(&s->swa_v_base_, swa_total_elems, &s->owned_allocs_,
                &s->state_bytes_, error) ||
      !AllocBuf(&s->swa_k_backup_, swa_backup_elems, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->swa_v_backup_, swa_backup_elems, &s->owned_allocs_,
                nullptr, error)) {
    return nullptr;
  }
  for (std::uint32_t i = 0; i < cfg.n_swa_layers; ++i) {
    s->swa_k_[i] = s->swa_k_base_ + static_cast<std::size_t>(i) * swa_elems;
    s->swa_v_[i] = s->swa_v_base_ + static_cast<std::size_t>(i) * swa_elems;
  }

  // 4 sparse KV caches + incremental block-mean key caches
  s->sparse_k_.resize(cfg.n_sparse_kv_sources, nullptr);
  s->sparse_v_.resize(cfg.n_sparse_kv_sources, nullptr);
  s->sparse_k_blk_.resize(cfg.n_sparse_kv_sources, nullptr);
  const std::size_t sparse_elems =
      static_cast<std::size_t>(max_context) * kv_row_elems;
  const std::size_t max_blks =
      std::max<std::size_t>(1, max_context / cfg.pool_block_size);
  for (std::uint32_t i = 0; i < cfg.n_sparse_kv_sources; ++i) {
    if (!AllocBuf(&s->sparse_k_[i], sparse_elems, &s->owned_allocs_,
                  &s->state_bytes_, error) ||
        !AllocBuf(&s->sparse_v_[i], sparse_elems, &s->owned_allocs_,
                  &s->state_bytes_, error) ||
        !AllocBuf(&s->sparse_k_blk_[i], max_blks * cfg.head_dim,
                  &s->owned_allocs_, &s->state_bytes_, error)) {
      return nullptr;
    }
  }

  // Reusable per-chunk scratch buffers
  const std::size_t q_dim = static_cast<std::size_t>(cfg.n_head) * cfg.head_dim;
  const std::size_t ffn_dim = std::max<std::size_t>(cfg.d_ff, cfg.d_ff_shexp);
  const std::size_t pool_size =
      static_cast<std::size_t>(cfg.pool_top_k_blocks) * cfg.pool_block_size;
  const std::size_t max_cand = std::max<std::size_t>(max_blks, pool_size);
  const std::size_t n_attend =
      static_cast<std::size_t>(cfg.indexer_top_k) + cfg.n_sink + cfg.n_recent;

  const std::size_t max_slots =
      static_cast<std::size_t>(kPrefillMax) * cfg.n_expert_used;
  const std::size_t max_tiles = max_slots / 16u + cfg.n_expert + 16u;
  const std::size_t dec_slots =
      static_cast<std::size_t>(kDecodeMax) * cfg.n_expert_used;
  bool any_split_exps = false;
  for (const auto& L : model.layers()) {
    if (!L.is_dense_ffn && L.ffn_gate_exps.type != L.ffn_up_exps.type) {
      any_split_exps = true;
    }
  }
  const std::size_t split_slots = any_split_exps ? max_slots : dec_slots;

  s->h_pos_.resize(kPrefillMax);
  std::uint8_t* gemv_raw = nullptr;

  if (!AllocBuf(&s->d_tokens_, kPrefillMax, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_pos_, kPrefillMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_rope_table_,
                static_cast<std::size_t>(kPrefillMax) * cfg.head_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_hidden_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_norm_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_norm_h_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_proj_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_q_, static_cast<std::size_t>(kPrefillMax) * q_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_k_, static_cast<std::size_t>(kPrefillMax) * kv_row_elems,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_v_, static_cast<std::size_t>(kPrefillMax) * kv_row_elems,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_attn_part_, static_cast<std::size_t>(192) * 12 * 132,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_attn_out_, static_cast<std::size_t>(kPrefillMax) * q_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_attn_out_h_,
                static_cast<std::size_t>(kPrefillMax) * q_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_pool_blocks_,
                static_cast<std::size_t>(kPrefillMax) * cfg.pool_top_k_blocks,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_slotmap_, static_cast<std::size_t>(kPrefillMax) * max_blks,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_scores_,
                static_cast<std::size_t>(kSparseSubChunk) * max_cand,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_cand_keys_,
                static_cast<std::size_t>(kSparseSubChunk) * max_cand,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_attend_keys_,
                static_cast<std::size_t>(kPrefillMax) * n_attend,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_ffn_gate_,
                static_cast<std::size_t>(kPrefillMax) * ffn_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_ffn_up_, static_cast<std::size_t>(kPrefillMax) * ffn_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_, static_cast<std::size_t>(kPrefillMax) * ffn_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_h_,
                static_cast<std::size_t>(kPrefillMax) * ffn_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_router_logits_,
                static_cast<std::size_t>(kPrefillMax) * cfg.n_expert,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_expert_ids_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_expert_w_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_rows_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_bounds_, cfg.n_expert + 1, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_routed_cursors_, cfg.n_expert, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_tiles_, max_tiles, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_exp_gate_, split_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_up_, split_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_, dec_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_h_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_out_, dec_slots * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_out_h_, max_slots * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_logits_,
                static_cast<std::size_t>(kVerifyMax) * cfg.n_vocab,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_argmax_, kVerifyMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&gemv_raw, kolibri_gemv_scratch_bytes(), &s->owned_allocs_,
                nullptr, error)) {
    return nullptr;
  }
  s->d_gemv_scratch_ = gemv_raw;
  {
    // second stream for independent decode kernels; own GEMV scratch (zeroed: it holds split counters)
    std::uint8_t* gemv_raw2 = nullptr;
    if (AllocBuf(&gemv_raw2, kolibri_gemv_scratch_bytes(), &s->owned_allocs_, nullptr, error) &&
        hipMemset(gemv_raw2, 0, kolibri_gemv_scratch_bytes()) == hipSuccess &&
        hipStreamCreateWithFlags(&s->stream2_, hipStreamNonBlocking) == hipSuccess &&
        hipEventCreateWithFlags(&s->ev_fork_, hipEventDisableTiming) == hipSuccess &&
        hipEventCreateWithFlags(&s->ev_join_, hipEventDisableTiming) == hipSuccess) {
      s->d_gemv_scratch2_ = gemv_raw2;
    } else {
      s->d_gemv_scratch2_ = nullptr;  // fall back to the single stream
      if (s->stream2_ != nullptr) { (void)hipStreamDestroy(s->stream2_); s->stream2_ = nullptr; }
      if (error) error->clear();
    }
  }
  s->last_logits_.resize(cfg.n_vocab, 0.0f);
  s->pass_logits_.resize(static_cast<std::size_t>(kVerifyMax) * cfg.n_vocab,
                         0.0f);

  if (!s->Reset(error)) return nullptr;
  return s;
}

bool Session::Reset(std::string* error) {
  position_ = 0;
  history_.clear();
  verify_tokens_.clear();
  verify_pos_start_ = 0;
  verify_backed_up_ = false;
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error) *error = "kolibri1: Reset stream sync failed";
    return false;
  }
  return true;
}

std::int32_t* Session::BeginRestore(std::uint32_t n) {
  position_ = n;
  history_.assign(n, 0);
  verify_tokens_.clear();
  verify_pos_start_ = 0;
  verify_backed_up_ = false;
  return history_.data();
}

bool Session::RebuildBlockKeys(std::string* error) {
  const auto& cfg = model_.config();
  if (cfg.indexer_top_k == 0 || position_ < cfg.pool_block_size) return true;
  for (std::uint32_t s = 0; s < cfg.n_sparse_kv_sources; ++s) {
    if (!CheckKernel(
            kolibri_update_block_keys(sparse_k_[s], sparse_k_blk_[s], 0,
                                      position_, cfg.n_head_kv, cfg.head_dim,
                                      cfg.pool_block_size, stream_),
            "rebuild_block_keys", error)) {
      return false;
    }
  }
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error) *error = "kolibri1: RebuildBlockKeys sync failed";
    return false;
  }
  return true;
}

bool Session::EvalChunk(std::span<const std::int32_t> tokens,
                        std::uint32_t pos_start, bool compute_last_logits,
                        std::vector<float>* logits_out, bool compute_all_logits,
                        std::string* error, Session* const* bsess) {
  const auto& cfg = model_.config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kPrefillMax) {
    if (error) *error = "kolibri1: invalid EvalChunk token count";
    return false;
  }
  if (pos_start + n > max_context_) {
    if (error) *error = "kolibri1: context length exceeded";
    return false;
  }

  for (std::uint32_t t = 0; t < n; ++t) {
    h_pos_[t] = bsess != nullptr ? static_cast<std::int32_t>(bsess[t]->position_)
                                 : static_cast<std::int32_t>(pos_start + t);
  }
  if (hipMemcpyAsync(d_tokens_, tokens.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      hipMemcpyAsync(d_pos_, h_pos_.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (error) *error = "kolibri1: H2D upload failed for tokens/pos";
    return false;
  }

  // One sin/cos table per chunk; every SWA layer reuses it (half-split NeoX).
  if (!CheckKernel(kolibri_rope_table(d_pos_, n, cfg.head_dim,
                                      cfg.rope_freq_base, d_rope_table_,
                                      stream_),
                   "rope_table", error)) {
    return false;
  }

  if (!CheckKernel(kolibri_embed(model_.tok_embd().type, model_.tok_embd().ptr,
                                 d_tokens_, n, cfg.d_model, d_hidden_, stream_),
                   "embed", error)) {
    return false;
  }

  auto blas = static_cast<hipblasHandle_t>(blas_);
  const bool batched = (n > kDecodeMax);
  const std::uint32_t q_dim = cfg.n_head * cfg.head_dim;
  const std::uint32_t kv_dim = cfg.n_head_kv * cfg.head_dim;
  const std::uint32_t n_route = cfg.n_head / cfg.n_head_kv;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  const std::uint32_t total_kv = pos_start + n;
  const std::uint32_t n_attend = cfg.indexer_top_k + cfg.n_sink + cfg.n_recent;
  const std::uint32_t pool_size = cfg.pool_top_k_blocks * cfg.pool_block_size;
  const bool dense_sparse_mode =
      (cfg.indexer_top_k == 0) || (total_kv <= n_attend);
  const bool use_pool = !dense_sparse_mode && (total_kv > pool_size);
  if (!dense_sparse_mode || (bsess != nullptr && cfg.indexer_top_k > 0)) {
    // Sink/recent keys depend only on positions, not on the layer: compute
    // them once for all rows; each sub-chunk's top-k fills the front.
    if (!CheckKernel(
            kolibri_append_always_keys(d_attend_keys_, d_pos_, n,
                                       cfg.indexer_top_k, cfg.n_sink,
                                       cfg.n_recent, stream_),
            "append_always_keys", error)) {
      return false;
    }
  }

  const auto& layers = model_.layers();
  bool norm_ready = false;  // d_norm_ already holds this layer's attn_norm (fused into the last layer's tail)
  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    const auto& L = layers[il];
    const bool have_norm = norm_ready;
    norm_ready = false;

    // 1. Pre-attention RMSNorm
    if (!have_norm && !CheckKernel(
            kolibri_rms_norm(d_hidden_,
                             static_cast<const float*>(L.attn_norm.ptr),
                             d_norm_, n, cfg.d_model, cfg.d_model,
                             cfg.rms_norm_eps, stream_),
            "attn_norm", error)) {
      return false;
    }
    const std::uint16_t* norm_h = nullptr;
    if (batched) {
      if (!have_norm &&  // the previous layer's fused tail already wrote the binary16 copy
          !CheckKernel(
              kolibri_cast_f32_to_f16(
                  d_norm_, d_norm_h_,
                  static_cast<std::uint64_t>(n) * cfg.d_model, stream_),
              "cast_attn_norm", error)) {
        return false;
      }
      norm_h = d_norm_h_;
    }

    // 2. Q / K / V projections + QK RMSNorm + NeoX RoPE (SWA layers only!)
    // Q / K RMSNorm and the SWA rotation run in one kernel (head_dim 128, K projection present)
    const bool fuse_qk = L.has_kv && cfg.head_dim == 128u;
    // decode / verify: the K / V projection does not depend on wq, so it runs on the second stream
    const bool par = !batched && stream2_ != nullptr && d_gemv_scratch2_ != nullptr;
    bool kv_async = false;
    // prefill: the WMMA attention kernels write binary16 straight into the input of wo (a last sub-chunk of
    // 1..16 tokens would use the scalar float kernel: then the old float output + cast is used)
    const bool attn_to_h = batched && (n % kSparseSubChunk == 0 || n % kSparseSubChunk > 16u);
    if (par && L.has_kv) {
      if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
          hipStreamWaitEvent(stream2_, ev_fork_, 0) != hipSuccess ||
          !LaunchProjPair(L.wk, d_k_, kv_dim, L.wv, d_v_, kv_dim, d_norm_, norm_h, cfg.d_model, n,
                          d_gemv_scratch2_, blas, stream2_, "wkv", error) ||
          hipEventRecord(ev_join_, stream2_) != hipSuccess) {
        if (error && error->empty()) *error = "kolibri1: second-stream K/V projection failed";
        return false;
      }
      kv_async = true;
    }
    if (!LaunchProj(L.wq, d_norm_, norm_h, d_q_, q_dim, cfg.d_model, n,
                    d_gemv_scratch_, blas, stream_, "wq", error) ||
        (!fuse_qk &&
         !CheckKernel(
             kolibri_rms_norm(d_q_, static_cast<const float*>(L.attn_q_norm.ptr),
                              d_q_, n * cfg.n_head, cfg.head_dim, cfg.head_dim,
                              cfg.rms_norm_eps, stream_),
             "q_norm", error))) {
      return false;
    }

    if (L.has_kv) {
      if (kv_async) {
        if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
          if (error) *error = "kolibri1: stream wait failed";
          return false;
        }
      } else if (!LaunchProjPair(L.wk, d_k_, kv_dim, L.wv, d_v_, kv_dim, d_norm_,
                          norm_h, cfg.d_model, n, d_gemv_scratch_, blas,
                          stream_, "wkv", error)) {
        return false;
      }
      if (fuse_qk) {
        if (!CheckKernel(
                kolibri_qk_norm_rope(
                    d_q_, d_k_, static_cast<const float*>(L.attn_q_norm.ptr),
                    static_cast<const float*>(L.attn_k_norm.ptr),
                    L.is_swa ? d_rope_table_ : nullptr, n, cfg.n_head,
                    cfg.n_head_kv, cfg.head_dim, cfg.rms_norm_eps, stream_),
                "qk_norm_rope", error)) {
          return false;
        }
      } else if (!CheckKernel(
                     kolibri_rms_norm(
                         d_k_, static_cast<const float*>(L.attn_k_norm.ptr),
                         d_k_, n * cfg.n_head_kv, cfg.head_dim, cfg.head_dim,
                         cfg.rms_norm_eps, stream_),
                     "k_norm", error)) {
        return false;
      }
    }

    if (bsess != nullptr) {
      // Decode batch: token i belongs to session bsess[i]; its attention runs alone (n = 1) on that session's
      // caches, in rows q/k/v/out/pool/attend row i of this arena.
      if (L.is_swa && !fuse_qk &&
          !CheckKernel(kolibri_rope_neox_qk(d_q_, d_k_, d_rope_table_, n, cfg.n_head, cfg.n_head_kv,
                                            cfg.head_dim, stream_),
                       "rope_qk", error)) {
        return false;
      }
      for (std::uint32_t i = 0; i < n; ++i) {
        Session& S = *bsess[i];
        const std::uint32_t pos_i = S.position_;
        const float* q_i = d_q_ + static_cast<std::size_t>(i) * q_dim;
        float* out_i = d_attn_out_ + static_cast<std::size_t>(i) * q_dim;
        const std::int32_t* pos_ptr = d_pos_ + i;
        if (L.is_swa) {
          if (!CheckKernel(
                  kolibri_swa_attention2(q_i, S.swa_k_[L.swa_slot], S.swa_v_[L.swa_slot],
                                         d_k_ + static_cast<std::size_t>(i) * kv_dim,
                                         d_v_ + static_cast<std::size_t>(i) * kv_dim, pos_i, cfg.n_swa,
                                         pos_ptr, attn_scale, out_i, 1, cfg.n_head, cfg.n_head_kv,
                                         cfg.head_dim, cfg.n_swa, d_attn_part_, stream_),
                  "swa_attention", error) ||
              !CheckKernel(
                  kolibri_kv_store_f16(d_k_ + static_cast<std::size_t>(i) * kv_dim,
                                       d_v_ + static_cast<std::size_t>(i) * kv_dim, S.swa_k_[L.swa_slot],
                                       S.swa_v_[L.swa_slot], cfg.n_swa, pos_ptr, 1, cfg.n_head_kv,
                                       cfg.head_dim, /*round_nvfp4=*/0, stream_),
                  "swa_kv_store", error)) {
            return false;
          }
          continue;
        }
        const std::uint32_t kv_slot = L.sparse_kv_slot;
        if (L.has_kv) {
          if (!CheckKernel(
                  kolibri_kv_store_f16(d_k_ + static_cast<std::size_t>(i) * kv_dim,
                                       d_v_ + static_cast<std::size_t>(i) * kv_dim, S.sparse_k_[kv_slot],
                                       S.sparse_v_[kv_slot], max_context_, pos_ptr, 1, cfg.n_head_kv,
                                       cfg.head_dim, cfg.indexer_top_k > 0 ? 1 : 0, stream_),
                  "sparse_kv_store", error)) {
            return false;
          }
          if (cfg.indexer_top_k > 0 &&
              !CheckKernel(
                  kolibri_update_block_keys(S.sparse_k_[kv_slot], S.sparse_k_blk_[kv_slot], pos_i, 1,
                                            cfg.n_head_kv, cfg.head_dim, cfg.pool_block_size, stream_),
                  "update_block_keys", error)) {
            return false;
          }
        }
        const std::uint32_t total_i = pos_i + 1;
        const bool dense_i = (cfg.indexer_top_k == 0) || (total_i <= n_attend);
        if (dense_i) {
          if (!CheckKernel(
                  kolibri_sparse_gqa_attention2(q_i, S.sparse_k_[kv_slot], S.sparse_v_[kv_slot], nullptr,
                                                n_attend, pos_ptr, attn_scale, out_i, 1, cfg.n_head,
                                                cfg.n_head_kv, cfg.head_dim, /*dense_mode=*/1,
                                                d_attn_part_, stream_),
                  "dense_gqa_attention", error)) {
            return false;
          }
          continue;
        }
        const bool pool_i = total_i > pool_size;
        const std::uint32_t n_blk_i = total_i / cfg.pool_block_size;
        const std::uint32_t n_cand_i = pool_i ? pool_size : total_i;
        std::int32_t* pool_row = d_pool_blocks_ + static_cast<std::size_t>(i) * cfg.pool_top_k_blocks;
        if (L.is_indexer && pool_i) {
          if (!CheckKernel(kolibri_score_blocks(q_i, cfg.n_head, S.sparse_k_blk_[kv_slot], pos_ptr,
                                                d_scores_, 1, n_blk_i, n_route, cfg.head_dim,
                                                cfg.pool_block_size, stream_),
                           "score_blocks", error) ||
              !CheckKernel(kolibri_topk_radix(d_scores_, nullptr, pool_row, 1, n_blk_i,
                                              cfg.pool_top_k_blocks, cfg.pool_top_k_blocks, stream_),
                           "topk_blocks", error)) {
            return false;
          }
        }
        std::int32_t* attend_row = d_attend_keys_ + static_cast<std::size_t>(i) * n_attend;
        if (!CheckKernel(kolibri_score_keys(q_i, cfg.n_head, S.sparse_k_[kv_slot],
                                            pool_i ? pool_row : nullptr, pos_ptr, d_scores_, d_cand_keys_,
                                            1, n_cand_i, cfg.n_head_kv, n_route, cfg.head_dim,
                                            cfg.pool_block_size, cfg.n_sink, cfg.n_recent,
                                            pool_i ? 1 : 0, stream_),
                         "score_keys", error) ||
            !CheckKernel(kolibri_topk_radix(d_scores_, d_cand_keys_, attend_row, 1, n_cand_i,
                                            cfg.indexer_top_k, n_attend, stream_),
                         "topk_keys", error) ||
            !CheckKernel(kolibri_sparse_gqa_attention2(q_i, S.sparse_k_[kv_slot], S.sparse_v_[kv_slot],
                                                       attend_row, n_attend, pos_ptr, attn_scale, out_i, 1,
                                                       cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                                       /*dense_mode=*/0, d_attn_part_, stream_),
                         "sparse_gqa_attention", error)) {
          return false;
        }
      }
    } else if (L.is_swa) {
      // SWA layers apply half-split NeoX RoPE to Q and K; sparse layers are NoPE.
      // Run SWA attention BEFORE updating the 513-slot ring cache (reading
      // kp >= pos_start directly from d_k_/d_v_ and kp < pos_start from the
      // unmodified ring cache), then store only the final min(n, n_swa) rows.
      const std::uint32_t tail_off = (n > cfg.n_swa) ? (n - cfg.n_swa) : 0u;
      const std::uint32_t tail_n = n - tail_off;
      if ((!fuse_qk &&
           !CheckKernel(kolibri_rope_neox_qk(d_q_, d_k_, d_rope_table_, n,
                                             cfg.n_head, cfg.n_head_kv,
                                             cfg.head_dim, stream_),
                        "rope_qk", error)) ||
          !CheckKernel(
              attn_to_h
                  ? kolibri_swa_attention_h(d_q_, swa_k_[L.swa_slot], swa_v_[L.swa_slot], d_k_, d_v_,
                                            pos_start, cfg.n_swa, d_pos_, attn_scale, d_attn_out_h_,
                                            n, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_swa,
                                            stream_)
                  : kolibri_swa_attention2(d_q_, swa_k_[L.swa_slot],
                                    swa_v_[L.swa_slot], d_k_, d_v_, pos_start,
                                    cfg.n_swa, d_pos_, attn_scale, d_attn_out_,
                                    n, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                    cfg.n_swa, d_attn_part_, stream_),
              "swa_attention", error)) {
        return false;
      }
      if (!CheckKernel(
              kolibri_kv_store_f16(
                  d_k_ + static_cast<std::size_t>(tail_off) * kv_dim,
                  d_v_ + static_cast<std::size_t>(tail_off) * kv_dim,
                  swa_k_[L.swa_slot], swa_v_[L.swa_slot], cfg.n_swa,
                  d_pos_ + tail_off, tail_n, cfg.n_head_kv, cfg.head_dim,
                  /*round_nvfp4=*/0, stream_),
              "swa_kv_store", error)) {
        return false;
      }
    } else {
      // Sparse (NoPE) layer
      const std::uint32_t kv_slot = L.sparse_kv_slot;
      if (L.has_kv) {
        if (!CheckKernel(
                kolibri_kv_store_f16(d_k_, d_v_, sparse_k_[kv_slot],
                                     sparse_v_[kv_slot], max_context_, d_pos_,
                                     n, cfg.n_head_kv, cfg.head_dim,
                                     /*round_nvfp4=*/cfg.indexer_top_k > 0 ? 1
                                                                           : 0,
                                     stream_),
                "sparse_kv_store", error)) {
          return false;
        }
        if (cfg.indexer_top_k > 0) {
          if (!CheckKernel(
                  kolibri_update_block_keys(
                      sparse_k_[kv_slot], sparse_k_blk_[kv_slot], pos_start, n,
                      cfg.n_head_kv, cfg.head_dim, cfg.pool_block_size,
                      stream_),
                  "update_block_keys", error)) {
            return false;
          }
        }
      }

      if (dense_sparse_mode) {
        if (!CheckKernel(
                attn_to_h
                    ? kolibri_sparse_gqa_attention_h(
                          d_q_, sparse_k_[kv_slot], sparse_v_[kv_slot], nullptr, n_attend, d_pos_,
                          attn_scale, d_attn_out_h_, n, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                          /*dense_mode=*/1, stream_)
                    : kolibri_sparse_gqa_attention2(
                    d_q_, sparse_k_[kv_slot], sparse_v_[kv_slot], nullptr, n_attend,
                    d_pos_, attn_scale, d_attn_out_, n, cfg.n_head,
                    cfg.n_head_kv, cfg.head_dim, /*dense_mode=*/1, d_attn_part_, stream_),
                "dense_gqa_attention", error)) {
          return false;
        }
      } else {
        const std::uint32_t n_blk = total_kv / cfg.pool_block_size;
        const std::uint32_t n_cand = use_pool ? pool_size : total_kv;
        const std::size_t max_blks_s =
            std::max<std::size_t>(1, max_context_ / cfg.pool_block_size);
        // prefill chunks: WMMA key scoring in tiles of 16 tokens (candidate layout unchanged)
        const bool wmma_score = n > 16u && cfg.pool_block_size == 16u && n_route <= 12u &&
                                (total_kv + 15u) / 16u <= 32768u && max_blks_s <= 65535u;
        for (std::uint32_t off = 0; off < n; off += kSparseSubChunk) {
          const std::uint32_t sn = std::min(kSparseSubChunk, n - off);
          const float* q_sub = d_q_ + static_cast<std::size_t>(off) * q_dim;
          float* out_sub = d_attn_out_ + static_cast<std::size_t>(off) * q_dim;
          const std::int32_t* pos_sub = d_pos_ + off;
          std::int32_t* pool_sub =
              d_pool_blocks_ +
              static_cast<std::size_t>(off) * cfg.pool_top_k_blocks;

          if (L.is_indexer && use_pool) {
            if (!CheckKernel(
                    kolibri_score_blocks(q_sub, cfg.n_head,
                                         sparse_k_blk_[kv_slot], pos_sub,
                                         d_scores_, sn, n_blk, n_route,
                                         cfg.head_dim, cfg.pool_block_size,
                                         stream_),
                    "score_blocks", error) ||
                !CheckKernel(
                    kolibri_topk_radix(d_scores_, nullptr, pool_sub, sn, n_blk,
                                       cfg.pool_top_k_blocks,
                                       cfg.pool_top_k_blocks, stream_),
                    "topk_blocks", error) ||
                (wmma_score &&
                 !CheckKernel(
                     kolibri_slotmap_build(
                         pool_sub,
                         d_slotmap_ + static_cast<std::size_t>(off) * max_blks_s, sn,
                         cfg.pool_top_k_blocks, static_cast<std::uint32_t>(max_blks_s),
                         stream_),
                     "slotmap", error))) {
              return false;
            }
          }
          if (!CheckKernel(
                  wmma_score
                      ? kolibri_score_keys_wmma(
                            q_sub, cfg.n_head, sparse_k_[kv_slot],
                            use_pool ? pool_sub : nullptr,
                            d_slotmap_ + static_cast<std::size_t>(off) * max_blks_s,
                            pos_sub, d_scores_, d_cand_keys_, sn, n_cand,
                            cfg.n_head_kv, n_route, cfg.head_dim,
                            cfg.pool_block_size, cfg.n_sink, cfg.n_recent,
                            use_pool ? 1 : 0, (total_kv + 15u) / 16u,
                            static_cast<std::uint32_t>(max_blks_s), stream_)
                      : kolibri_score_keys(q_sub, cfg.n_head, sparse_k_[kv_slot],
                                           use_pool ? pool_sub : nullptr, pos_sub,
                                           d_scores_, d_cand_keys_, sn, n_cand,
                                           cfg.n_head_kv, n_route, cfg.head_dim,
                                           cfg.pool_block_size, cfg.n_sink,
                                           cfg.n_recent, use_pool ? 1 : 0, stream_),
                  "score_keys", error) ||
              !CheckKernel(
                  kolibri_topk_radix(
                      d_scores_, d_cand_keys_,
                      d_attend_keys_ +
                          static_cast<std::size_t>(off) * n_attend,
                      sn, n_cand, cfg.indexer_top_k, n_attend, stream_),
                  "topk_keys", error) ||
              !CheckKernel(
                  attn_to_h
                      ? kolibri_sparse_gqa_attention_h(
                            q_sub, sparse_k_[kv_slot], sparse_v_[kv_slot],
                            d_attend_keys_ + static_cast<std::size_t>(off) * n_attend, n_attend,
                            pos_sub, attn_scale, d_attn_out_h_ + static_cast<std::size_t>(off) * q_dim,
                            sn, cfg.n_head, cfg.n_head_kv, cfg.head_dim, /*dense_mode=*/0, stream_)
                      : kolibri_sparse_gqa_attention2(
                      q_sub, sparse_k_[kv_slot], sparse_v_[kv_slot],
                      d_attend_keys_ +
                          static_cast<std::size_t>(off) * n_attend,
                      n_attend, pos_sub, attn_scale, out_sub,
                      sn, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                      /*dense_mode=*/0, d_attn_part_, stream_),
                  "sparse_gqa_attention", error)) {
            return false;
          }
        }
      }
    }


    // 3. Output projection Wo + fused post_attention_norm + residual add
    const std::uint16_t* attn_h = nullptr;
    if (batched) {
      if (!attn_to_h &&
          !CheckKernel(
              kolibri_cast_f32_to_f16(d_attn_out_, d_attn_out_h_,
                                      static_cast<std::uint64_t>(n) * q_dim,
                                      stream_),
              "cast_attn_out", error)) {
        return false;
      }
      attn_h = d_attn_out_h_;
    }
    if (!batched) {
      // decode / verify: wo, then post_attn_norm_add and the pre-FFN RMSNorm in one kernel
      if (!LaunchProj(L.wo, d_attn_out_, attn_h, d_proj_, cfg.d_model, q_dim, n,
                      d_gemv_scratch_, blas, stream_, "wo", error) ||
          !CheckKernel(
              kolibri_norm_add_norm(
                  d_proj_, nullptr, 0,
                  static_cast<const float*>(L.attn_post_norm.ptr), d_hidden_,
                  static_cast<const float*>(L.ffn_norm.ptr), d_norm_, n,
                  cfg.d_model, cfg.rms_norm_eps, stream_),
              "post_attn_ffn_norm", error)) {
        return false;
      }
    } else {
      // prefill: wo, then post_attn_norm_add, the pre-FFN RMSNorm and its binary16 copy in one kernel
      if (!LaunchProj(L.wo, d_attn_out_, attn_h, d_proj_, cfg.d_model, q_dim, n,
                      d_gemv_scratch_, blas, stream_, "wo", error) ||
          !CheckKernel(
              kolibri_norm_add_norm_h(
                  d_proj_, nullptr, 0,
                  static_cast<const float*>(L.attn_post_norm.ptr), d_hidden_,
                  static_cast<const float*>(L.ffn_norm.ptr), d_norm_, d_norm_h_, n,
                  cfg.d_model, cfg.rms_norm_eps, stream_),
              "post_attn_ffn_norm", error)) {
        return false;
      }
    }
    norm_h = batched ? d_norm_h_ : nullptr;

    // 5. Dense FFN (layers 0..leading_dense-1) or MoE + Shared Expert
    bool shexp_async = false;
    bool fuse_tail_h = false;
    bool fuse_tail = false;  // decode MoE: sum of the expert rows, post_ffw_norm_add and the next attn_norm in one kernel
    if (L.is_dense_ffn) {
      if (batched) {
        if (!LaunchProjPair(L.ffn_gate, d_ffn_gate_, cfg.d_ff, L.ffn_up,
                            d_ffn_up_, cfg.d_ff, d_norm_, norm_h, cfg.d_model,
                            n, d_gemv_scratch_, blas, stream_, "dense_gu",
                            error) ||
            !CheckKernel(
                kolibri_swiglu_f16(d_ffn_gate_, d_ffn_up_, nullptr,
                                   d_ffn_mid_h_, n, cfg.d_ff, stream_),
                "dense_swiglu_f16", error) ||
            !LaunchProj(L.ffn_down, nullptr, d_ffn_mid_h_, d_proj_, cfg.d_model,
                        cfg.d_ff, n, d_gemv_scratch_, blas, stream_,
                        "dense_down", error)) {
          return false;
        }
      } else {
        if (L.ffn_gate.type == L.ffn_up.type && !IsFloatType(L.ffn_gate.type)) {
          if (!CheckKernel(
                  kolibri_gemv_swiglu(L.ffn_gate.type, L.ffn_gate.ptr,
                                      L.ffn_up.ptr, d_norm_, d_ffn_mid_,
                                      cfg.d_ff, cfg.d_model, 0.0f, n,
                                      d_gemv_scratch_, stream_),
                  "dense_gemv_swiglu", error)) {
            return false;
          }
        } else {
          if (!LaunchProj(L.ffn_gate, d_norm_, nullptr, d_ffn_gate_, cfg.d_ff,
                          cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                          "dense_gate", error) ||
              !LaunchProj(L.ffn_up, d_norm_, nullptr, d_ffn_up_, cfg.d_ff,
                          cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                          "dense_up", error) ||
              !CheckKernel(kolibri_swiglu(d_ffn_gate_, d_ffn_up_, nullptr,
                                          d_ffn_mid_, n, cfg.d_ff, stream_),
                           "dense_swiglu", error)) {
            return false;
          }
        }
        if (!LaunchProj(L.ffn_down, d_ffn_mid_, nullptr, d_proj_, cfg.d_model,
                        cfg.d_ff, n, d_gemv_scratch_, blas, stream_,
                        "dense_down", error)) {
          return false;
        }
      }
    } else {
      // Router: selection = logits + exp_probs_b; weight = sigmoid(logits)
      // (decode / verify: the shared expert is independent of the router and the routed experts,
      // it runs on the second stream and is joined before the fused tail)
      if (par && hipEventRecord(ev_fork_, stream_) == hipSuccess &&
          hipStreamWaitEvent(stream2_, ev_fork_, 0) == hipSuccess) {
        shexp_async = true;
      }
      const std::uint32_t n_slots = n * cfg.n_expert_used;
      const std::uint32_t max_cols = std::min<std::uint32_t>(n, kDecodeMax);
      if (!LaunchProj(L.ffn_gate_inp, d_norm_, norm_h, d_router_logits_,
                      cfg.n_expert, cfg.d_model, n, d_gemv_scratch_, blas,
                      stream_, "router", error) ||
          !CheckKernel(
              kolibri_route_sigmoid(
                  d_router_logits_, static_cast<const float*>(L.exp_probs_b.ptr),
                  d_expert_ids_, d_expert_w_, n, cfg.n_expert,
                  cfg.n_expert_used, cfg.expert_weights_norm ? 1 : 0, stream_),
              "route_sigmoid", error)) {
        return false;
      }

      // Shared expert -> d_proj_
      if (batched) {
        if (!LaunchProjPair(L.ffn_gate_shexp, d_ffn_gate_, cfg.d_ff_shexp,
                            L.ffn_up_shexp, d_ffn_up_, cfg.d_ff_shexp, d_norm_,
                            norm_h, cfg.d_model, n, d_gemv_scratch_, blas,
                            stream_, "shexp_gu", error) ||
            !CheckKernel(
                kolibri_swiglu_f16(d_ffn_gate_, d_ffn_up_, nullptr,
                                   d_ffn_mid_h_, n, cfg.d_ff_shexp, stream_),
                "shexp_swiglu_f16", error) ||
            !LaunchProj(L.ffn_down_shexp, nullptr, d_ffn_mid_h_, d_proj_,
                        cfg.d_model, cfg.d_ff_shexp, n, d_gemv_scratch_, blas,
                        stream_, "shexp_down", error)) {
          return false;
        }
      } else {
        hipStream_t shstream = shexp_async ? stream2_ : stream_;
        void* shs = shexp_async ? d_gemv_scratch2_ : d_gemv_scratch_;
        if (L.ffn_gate_shexp.type == L.ffn_up_shexp.type &&
            !IsFloatType(L.ffn_gate_shexp.type)) {
          if (!CheckKernel(
                  kolibri_gemv_swiglu(L.ffn_gate_shexp.type,
                                      L.ffn_gate_shexp.ptr, L.ffn_up_shexp.ptr,
                                      d_norm_, d_ffn_mid_, cfg.d_ff_shexp,
                                      cfg.d_model, 0.0f, n, shs,
                                      shstream),
                  "shexp_gemv_swiglu", error)) {
            return false;
          }
        } else {
          if (!LaunchProj(L.ffn_gate_shexp, d_norm_, nullptr, d_ffn_gate_,
                          cfg.d_ff_shexp, cfg.d_model, n, shs, blas,
                          shstream, "shexp_gate", error) ||
              !LaunchProj(L.ffn_up_shexp, d_norm_, nullptr, d_ffn_up_,
                          cfg.d_ff_shexp, cfg.d_model, n, shs, blas,
                          shstream, "shexp_up", error) ||
              !CheckKernel(kolibri_swiglu(d_ffn_gate_, d_ffn_up_, nullptr,
                                          d_ffn_mid_, n, cfg.d_ff_shexp,
                                          shstream),
                           "shexp_swiglu", error)) {
            return false;
          }
        }
        if (!LaunchProj(L.ffn_down_shexp, d_ffn_mid_, nullptr, d_proj_,
                        cfg.d_model, cfg.d_ff_shexp, n, shs, blas,
                        shstream, "shexp_down", error)) {
          return false;
        }
        if (shexp_async && hipEventRecord(ev_join_, stream2_) != hipSuccess) {
          if (error) *error = "kolibri1: event record failed";
          return false;
        }
      }

      // Routed experts -> accumulate on top of d_proj_
      if (batched) {
        const std::uint32_t n_tiles = (n_slots / 128u) + cfg.n_expert;
        if (!CheckKernel(
                kolibri_f16_routed_plan_gpu(d_expert_ids_, n_slots,
                                            cfg.n_expert, d_routed_rows_,
                                            d_routed_bounds_, d_routed_tiles_,
                                            n_tiles, d_routed_cursors_,
                                            stream_),
                "routed_plan_gpu", error)) {
          return false;
        }
        if (L.ffn_gate_exps.type == L.ffn_up_exps.type) {
          if (!CheckKernel(
                  kolibri_f16_routed(L.ffn_gate_exps.type, L.ffn_gate_exps.ptr,
                                     L.ffn_up_exps.ptr, L.exp_gate_bytes,
                                     d_norm_h_, cfg.n_expert_used,
                                     d_routed_rows_, d_routed_bounds_,
                                     d_routed_tiles_, n_tiles, d_expert_w_,
                                     0.0f, d_exp_mid_h_, cfg.d_ff_exp,
                                     cfg.d_model, stream_),
                  "f16_routed_gu", error)) {
            return false;
          }
        } else {
          if (!CheckKernel(
                  kolibri_f16_routed(L.ffn_gate_exps.type, L.ffn_gate_exps.ptr,
                                     nullptr, L.exp_gate_bytes, d_norm_h_,
                                     cfg.n_expert_used, d_routed_rows_,
                                     d_routed_bounds_, d_routed_tiles_, n_tiles,
                                     nullptr, 0.0f, d_exp_gate_, cfg.d_ff_exp,
                                     cfg.d_model, stream_),
                  "f16_routed_gate", error) ||
              !CheckKernel(
                  kolibri_f16_routed(L.ffn_up_exps.type, L.ffn_up_exps.ptr,
                                     nullptr, L.exp_up_bytes, d_norm_h_,
                                     cfg.n_expert_used, d_routed_rows_,
                                     d_routed_bounds_, d_routed_tiles_, n_tiles,
                                     nullptr, 0.0f, d_exp_up_, cfg.d_ff_exp,
                                     cfg.d_model, stream_),
                  "f16_routed_up", error) ||
              !CheckKernel(
                  kolibri_swiglu_f16(d_exp_gate_, d_exp_up_, d_expert_w_,
                                     d_exp_mid_h_, n_slots, cfg.d_ff_exp,
                                     stream_),
                  "exps_swiglu_f16", error)) {
            return false;
          }
        }
        if (!CheckKernel(
                kolibri_f16_routed_f16(L.ffn_down_exps.type,
                                       L.ffn_down_exps.ptr, L.exp_down_bytes,
                                       d_exp_mid_h_, 1, d_routed_rows_,
                                       d_routed_bounds_, d_routed_tiles_,
                                       n_tiles, d_exp_out_h_, cfg.d_model,
                                       cfg.d_ff_exp, stream_),
                "f16_routed_down", error)) {
          return false;
        }
        if (il + 1 < cfg.n_layer) {
          fuse_tail_h = true;  // sum of the expert rows, post_ffw_norm_add, next attn_norm + its copy: one kernel
        } else if (!CheckKernel(kolibri_sum_slots_add_f16(d_exp_out_h_, d_proj_, n,
                                                          cfg.n_expert_used,
                                                          cfg.d_model, stream_),
                                "sum_slots_add_f16", error)) {
          return false;
        }
      } else {
        if (L.ffn_gate_exps.type == L.ffn_up_exps.type) {
          if (!CheckKernel(
                  kolibri_gemv_experts(L.ffn_gate_exps.type,
                                       L.ffn_gate_exps.ptr, L.ffn_up_exps.ptr,
                                       L.exp_gate_bytes, d_norm_,
                                       cfg.n_expert_used, d_expert_ids_,
                                       d_expert_w_, 0.0f, d_exp_mid_,
                                       cfg.d_ff_exp, cfg.d_model, n_slots,
                                       max_cols, stream_),
                  "exps_swiglu", error)) {
            return false;
          }
        } else {
          if (!CheckKernel(
                  kolibri_gemv_experts(L.ffn_gate_exps.type,
                                       L.ffn_gate_exps.ptr, nullptr,
                                       L.exp_gate_bytes, d_norm_,
                                       cfg.n_expert_used, d_expert_ids_,
                                       nullptr, 0.0f, d_exp_gate_, cfg.d_ff_exp,
                                       cfg.d_model, n_slots, max_cols, stream_),
                  "exps_gate", error) ||
              !CheckKernel(
                  kolibri_gemv_experts(L.ffn_up_exps.type, L.ffn_up_exps.ptr,
                                       nullptr, L.exp_up_bytes, d_norm_,
                                       cfg.n_expert_used, d_expert_ids_,
                                       nullptr, 0.0f, d_exp_up_, cfg.d_ff_exp,
                                       cfg.d_model, n_slots, max_cols, stream_),
                  "exps_up", error) ||
              !CheckKernel(kolibri_swiglu(d_exp_gate_, d_exp_up_, d_expert_w_,
                                          d_exp_mid_, n_slots, cfg.d_ff_exp,
                                          stream_),
                           "exps_swiglu_split", error)) {
            return false;
          }
        }
        if (!CheckKernel(
                kolibri_gemv_experts(L.ffn_down_exps.type, L.ffn_down_exps.ptr,
                                     nullptr, L.exp_down_bytes, d_exp_mid_, 1,
                                     d_expert_ids_, nullptr, 0.0f, d_exp_out_,
                                     cfg.d_model, cfg.d_ff_exp, n_slots,
                                     max_cols, stream_),
                "exps_down", error)) {
          return false;
        }
        fuse_tail = true;
      }
    }

    // 6. Fused post_ffw_norm + residual add
    if (fuse_tail) {
      if (shexp_async && hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
        if (error) *error = "kolibri1: stream wait failed";
        return false;
      }
      const bool has_next = il + 1 < cfg.n_layer;
      if (!CheckKernel(
              kolibri_norm_add_norm(
                  d_proj_, d_exp_out_, cfg.n_expert_used,
                  static_cast<const float*>(L.ffn_post_norm.ptr), d_hidden_,
                  has_next ? static_cast<const float*>(layers[il + 1].attn_norm.ptr)
                           : nullptr,
                  d_norm_, n, cfg.d_model, cfg.rms_norm_eps, stream_),
              "post_ffw_next_norm", error)) {
        return false;
      }
      norm_ready = has_next;
    } else if (fuse_tail_h) {
      if (!CheckKernel(
              kolibri_norm_add_norm_h(
                  d_proj_, d_exp_out_h_, cfg.n_expert_used,
                  static_cast<const float*>(L.ffn_post_norm.ptr), d_hidden_,
                  static_cast<const float*>(layers[il + 1].attn_norm.ptr), d_norm_,
                  d_norm_h_, n, cfg.d_model, cfg.rms_norm_eps, stream_),
              "post_ffw_next_norm", error)) {
        return false;
      }
      norm_ready = true;
    } else if (!CheckKernel(
            kolibri_rms_norm_add(
                d_proj_, static_cast<const float*>(L.ffn_post_norm.ptr),
                d_hidden_, d_hidden_, n, cfg.d_model, cfg.rms_norm_eps,
                stream_),
            "post_ffw_norm_add", error)) {
      return false;
    }
    // prefill chunk: let the host decode other sessions between layer groups
    if (batched && prefill_yield_groups_ > 1 && prefill_yield_ && il + 1 < cfg.n_layer) {
      const std::uint32_t per_group =
          (cfg.n_layer + static_cast<std::uint32_t>(prefill_yield_groups_) - 1u) /
          static_cast<std::uint32_t>(prefill_yield_groups_);
      if (per_group > 0 && (il + 1) % per_group == 0) prefill_yield_();
    }
  }

  // Final output_norm + LM head
  if (compute_all_logits) {
    if (n > kVerifyMax) {
      if (error) *error = "kolibri1: compute_all_logits exceeds kVerifyMax";
      return false;
    }
    if (!CheckKernel(
            kolibri_rms_norm(d_hidden_,
                             static_cast<const float*>(model_.output_norm().ptr),
                             d_norm_, n, cfg.d_model, cfg.d_model,
                             cfg.rms_norm_eps, stream_),
            "output_norm_all", error) ||
        !LaunchProj(model_.output(), d_norm_, nullptr, d_logits_, cfg.n_vocab,
                    cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                    "lm_head_all", error)) {
      return false;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(n) * cfg.n_vocab * sizeof(float);
    if (hipMemcpyAsync(pass_logits_.data(), d_logits_, bytes,
                       hipMemcpyDeviceToHost, stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess) {
      if (error) *error = "kolibri1: D2H copy of verify logits failed";
      return false;
    }
    return true;
  }

  if (compute_last_logits) {
    const float* last_h =
        d_hidden_ + static_cast<std::size_t>(n - 1) * cfg.d_model;
    if (!CheckKernel(
            kolibri_rms_norm(last_h,
                             static_cast<const float*>(model_.output_norm().ptr),
                             d_norm_, 1, cfg.d_model, cfg.d_model,
                             cfg.rms_norm_eps, stream_),
            "output_norm", error) ||
        !LaunchProj(model_.output(), d_norm_, nullptr, d_logits_, cfg.n_vocab,
                    cfg.d_model, 1, d_gemv_scratch_, blas, stream_, "lm_head",
                    error)) {
      return false;
    }
    std::vector<float>* dst = logits_out ? logits_out : &last_logits_;
    dst->resize(cfg.n_vocab);
    if (hipMemcpyAsync(dst->data(), d_logits_, cfg.n_vocab * sizeof(float),
                       hipMemcpyDeviceToHost, stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess) {
      if (error) *error = "kolibri1: D2H copy of logits failed";
      return false;
    }
    if (logits_out != nullptr && logits_out != &last_logits_) {
      last_logits_ = *logits_out;
    }
  }

  return true;
}

bool Session::Evaluate(std::span<const std::int32_t> tokens,
                       std::vector<float>* logits_out, std::string* error) {
  if (tokens.empty()) return true;
  if (position_ + tokens.size() > max_context_) {
    if (error) *error = "kolibri1: prompt exceeds max_context";
    return false;
  }
  if (write_hook_ != nullptr) {
    write_hook_(write_hook_data_, position_,
                position_ + static_cast<std::uint32_t>(tokens.size()));
  }

  std::size_t offset = 0;
  while (offset < tokens.size()) {
    const std::size_t chunk =
        std::min<std::size_t>(kPrefillMax, tokens.size() - offset);
    const bool is_last = (offset + chunk == tokens.size());
    if (!EvalChunk(tokens.subspan(offset, chunk), position_, is_last,
                   is_last ? logits_out : nullptr, /*compute_all_logits=*/false,
                   error)) {
      return false;
    }
    history_.insert(history_.end(), tokens.begin() + offset,
                    tokens.begin() + offset + chunk);
    position_ += static_cast<std::uint32_t>(chunk);
    offset += chunk;
  }
  return true;
}

bool Session::StepBatch(std::span<Session* const> sessions, std::span<const std::int32_t> tokens,
                        std::string* error) {
  const std::size_t n = sessions.size();
  if (n < 2 || n > kVerifyMax || tokens.size() != n) {
    if (error) *error = "kolibri1: StepBatch size out of range";
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (sessions[i] == nullptr || &sessions[i]->model_ != &sessions[0]->model_) {
      if (error) *error = "kolibri1: StepBatch sessions of different models";
      return false;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (sessions[j] == sessions[i]) {
        if (error) *error = "kolibri1: StepBatch session twice";
        return false;
      }
    }
    if (sessions[i]->position_ + 1 > sessions[i]->max_context_) {
      if (error) *error = "kolibri1: StepBatch context limit";
      return false;
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    Session& s = *sessions[i];
    if (s.write_hook_ != nullptr) s.write_hook_(s.write_hook_data_, s.position_, s.position_ + 1);
  }
  Session& arena = *sessions[0];
  if (!arena.EvalChunk(tokens, 0, /*compute_last_logits=*/false, nullptr, /*compute_all_logits=*/true, error,
                       sessions.data())) {
    return false;
  }
  const std::size_t vocab = arena.model_.config().n_vocab;
  for (std::size_t i = 0; i < n; ++i) {
    Session& s = *sessions[i];
    s.last_logits_.assign(arena.pass_logits_.begin() + static_cast<std::ptrdiff_t>(i * vocab),
                          arena.pass_logits_.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
    s.history_.push_back(tokens[i]);
    s.position_ += 1;
  }
  return true;
}

bool Session::Prompt(std::span<const std::int32_t> tokens, std::string* error) {
  return Evaluate(tokens, &last_logits_, error);
}

bool Session::Step(std::int32_t token, std::vector<float>* logits_out,
                   std::int32_t* argmax_out, std::string* error) {
  if (!Evaluate(std::span<const std::int32_t>(&token, 1),
                logits_out ? logits_out : &last_logits_, error)) {
    return false;
  }
  if (argmax_out != nullptr) {
    const auto& v = logits_out ? *logits_out : last_logits_;
    std::int32_t best = 0;
    float best_v = v.empty() ? 0.0f : v[0];
    for (std::size_t i = 1; i < v.size(); ++i) {
      if (v[i] > best_v) {
        best_v = v[i];
        best = static_cast<std::int32_t>(i);
      }
    }
    *argmax_out = best;
  }
  return true;
}

bool Session::Step(std::int32_t token, std::string* error) {
  return Step(token, &last_logits_, nullptr, error);
}

bool Session::VerifyTokens(std::span<const std::int32_t> tokens,
                           std::string* error) {
  const auto& cfg = model_.config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kVerifyMax) {
    if (error) *error = "kolibri1: VerifyTokens count out of range";
    return false;
  }
  if (position_ + n > max_context_) {
    if (error) *error = "kolibri1: context limit exceeded in VerifyTokens";
    return false;
  }
  if (write_hook_ != nullptr) {
    write_hook_(write_hook_data_, position_, position_ + n);
  }

  // Save the SWA ring rows that draft positions [position_+1 .. position_+n-1]
  // will overwrite whenever the ring wraps into live history (position_+n > n_swa),
  // using a single batched kernel across all 40 SWA layers.
  verify_pos_start_ = position_;
  verify_backed_up_ = false;
  if (n > 1 && position_ + n > cfg.n_swa) {
    const std::uint32_t row_elems = cfg.n_head_kv * cfg.head_dim;
    if (!CheckKernel(
            kolibri_swa_ring_transfer(swa_k_base_, swa_v_base_, swa_k_backup_,
                                      swa_v_backup_, cfg.n_swa_layers,
                                      cfg.n_swa, row_elems, kVerifyMax,
                                      position_, /*t_begin=*/1, /*t_end=*/n,
                                      /*restore=*/0, stream_),
            "swa_ring_backup", error)) {
      return false;
    }
    verify_backed_up_ = true;
  }

  verify_tokens_.assign(tokens.begin(), tokens.end());
  if (!EvalChunk(tokens, position_, /*compute_last_logits=*/false, nullptr,
                 /*compute_all_logits=*/true, error)) {
    verify_tokens_.clear();
    verify_backed_up_ = false;
    return false;
  }
  return true;
}

std::span<const float> Session::PassLogits(std::uint32_t index) const {
  const std::size_t nv = model_.config().n_vocab;
  return std::span<const float>(
      pass_logits_.data() + static_cast<std::size_t>(index) * nv, nv);
}

bool Session::Keep(std::uint32_t kept, std::string* error) {
  const auto& cfg = model_.config();
  const std::uint32_t total = static_cast<std::uint32_t>(verify_tokens_.size());
  if (kept == 0 || kept > total) {
    if (error) *error = "kolibri1: invalid Keep(kept) count";
    return false;
  }

  // Restore overwritten SWA ring slots for rejected draft positions [kept..total)
  // in a single batched launch on stream_ (ordered before the next step).
  if (verify_backed_up_ && kept < total) {
    const std::uint32_t row_elems = cfg.n_head_kv * cfg.head_dim;
    if (!CheckKernel(
            kolibri_swa_ring_transfer(swa_k_base_, swa_v_base_, swa_k_backup_,
                                      swa_v_backup_, cfg.n_swa_layers,
                                      cfg.n_swa, row_elems, kVerifyMax,
                                      verify_pos_start_, /*t_begin=*/kept,
                                      /*t_end=*/total, /*restore=*/1, stream_),
            "swa_ring_restore", error)) {
      return false;
    }
  }
  verify_backed_up_ = false;

  history_.insert(history_.end(), verify_tokens_.begin(),
                  verify_tokens_.begin() + kept);
  position_ += kept;

  const auto last = PassLogits(kept - 1);
  last_logits_.assign(last.begin(), last.end());
  verify_tokens_.clear();
  return true;
}

}  // namespace gufo::models::kolibri1
