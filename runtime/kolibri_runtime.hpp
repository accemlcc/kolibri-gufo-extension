#ifndef KOLIBRI1_RUNTIME_KOLIBRI_RUNTIME_HPP_
#define KOLIBRI1_RUNTIME_KOLIBRI_RUNTIME_HPP_

// Multi-shard GGUF HIP model loader and single-session autoregressive runtime
// for Aleph-Alpha Bienenelfe 1.1 / Kolibri 1.1 (kolibri1) on gfx1151.

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "runtime/tokenizer.hpp"

namespace gufo::models::kolibri1 {

struct Config {
  std::uint32_t n_layer = 50;
  std::uint32_t context_length = 262144;
  std::uint32_t d_model = 2560;
  std::uint32_t d_ff = 3584;  // leading dense layers
  std::uint32_t n_head = 48;
  std::uint32_t n_head_kv = 4;
  std::uint32_t head_dim = 128;
  std::uint32_t n_vocab = 128000;
  std::uint32_t leading_dense = 2;

  float rms_norm_eps = 1e-6f;
  float rope_freq_base = 10000.0f;
  std::uint32_t rope_dim = 128;

  // Sliding-window attention
  std::uint32_t n_swa = 513;

  // 2-level Lightning Indexer sparse attention (Kolibri 1.1; 0 for Kolibri 1.0)
  std::uint32_t indexer_top_k = 2048;
  std::uint32_t pool_block_size = 16;
  std::uint32_t pool_top_k_blocks = 1024;
  std::uint32_t n_sink = 8;
  std::uint32_t n_recent = 128;

  // MoE
  std::uint32_t n_expert = 384;
  std::uint32_t n_expert_used = 6;
  std::uint32_t d_ff_exp = 512;
  std::uint32_t d_ff_shexp = 512;
  bool expert_weights_norm = false;

  // Per-layer structure (length = n_layer)
  std::vector<bool> is_swa;
  std::vector<bool> is_indexer;
  std::vector<std::uint32_t> kv_source;  // source layer index (il if own KV)

  // Derived slot counts & mappings
  std::uint32_t n_swa_layers = 0;
  std::uint32_t n_sparse_layers = 0;
  std::uint32_t n_sparse_kv_sources = 0;
};

struct DeviceTensor {
  void* ptr = nullptr;
  int type = -1;
  std::size_t bytes = 0;
};

struct LayerWeights {
  bool is_swa = false;
  bool is_indexer = false;
  bool has_kv = false;
  bool is_dense_ffn = false;
  std::uint32_t swa_slot = 0;        // valid if is_swa
  std::uint32_t sparse_kv_slot = 0;  // valid if !is_swa (0..n_sparse_kv_sources-1)

  DeviceTensor attn_norm;
  DeviceTensor attn_post_norm;
  DeviceTensor wq;
  DeviceTensor wk;
  DeviceTensor wv;
  DeviceTensor wo;
  DeviceTensor attn_q_norm;
  DeviceTensor attn_k_norm;

  DeviceTensor ffn_norm;
  DeviceTensor ffn_post_norm;

  // Dense FFN (layers 0..leading_dense-1)
  DeviceTensor ffn_gate;
  DeviceTensor ffn_up;
  DeviceTensor ffn_down;

  // MoE FFN (layers leading_dense..n_layer-1)
  DeviceTensor ffn_gate_inp;
  DeviceTensor exp_probs_b;
  DeviceTensor ffn_gate_exps;
  DeviceTensor ffn_up_exps;
  DeviceTensor ffn_down_exps;
  std::uint64_t exp_gate_bytes = 0;
  std::uint64_t exp_up_bytes = 0;
  std::uint64_t exp_down_bytes = 0;
  DeviceTensor ffn_gate_shexp;
  DeviceTensor ffn_up_shexp;
  DeviceTensor ffn_down_shexp;
};

class Model {
 public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  static std::unique_ptr<Model> Load(const std::filesystem::path& gguf_path,
                                     std::string* error);

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] const Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::uint64_t weight_bytes() const noexcept {
    return weight_bytes_;
  }

  [[nodiscard]] const DeviceTensor& tok_embd() const noexcept {
    return tok_embd_;
  }
  [[nodiscard]] const DeviceTensor& output_norm() const noexcept {
    return output_norm_;
  }
  [[nodiscard]] const DeviceTensor& output() const noexcept { return output_; }
  [[nodiscard]] const std::vector<LayerWeights>& layers() const noexcept {
    return layers_;
  }

 private:
  Model() = default;

  Config config_;
  std::unique_ptr<Tokenizer> tokenizer_;
  DeviceTensor tok_embd_;
  DeviceTensor output_norm_;
  DeviceTensor output_;
  std::vector<LayerWeights> layers_;
  std::uint64_t weight_bytes_ = 0;
  std::vector<void*> owned_allocs_;
};

class Session {
 public:
  static constexpr std::uint32_t kPrefillMax = 2048;
  static constexpr std::uint32_t kSparseSubChunk = 256;
  static constexpr std::uint32_t kVerifyMax = 16;

  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  static std::unique_ptr<Session> Create(const Model& model,
                                         std::uint32_t max_context,
                                         std::string* error);

  bool Reset(std::string* error);

  /// Evaluate `tokens` sequentially starting at `position_`.
  /// If `logits_out` is non-null, writes the last token's `n_vocab` logits.
  bool Evaluate(std::span<const std::int32_t> tokens,
                std::vector<float>* logits_out, std::string* error);

  /// Evaluate `tokens`, storing the last token's logits in `LastLogits()`.
  bool Prompt(std::span<const std::int32_t> tokens, std::string* error);

  /// Single-token decode step returning greedy argmax token and optionally
  /// filling `logits_out`.
  bool Step(std::int32_t token, std::vector<float>* logits_out,
            std::int32_t* argmax_out, std::string* error);

  /// Single-token decode step updating `LastLogits()`.
  bool Step(std::int32_t token, std::string* error);

  /// One decode step of several different sessions at once: tokens[i] is fed to sessions[i] and every
  /// session's last_logits() holds the result. The weights are read once for the whole batch (2..kVerifyMax
  /// sessions, all of one model, no session twice). sessions[0]'s scratch buffers serve as the shared arena.
  static bool StepBatch(std::span<Session* const> sessions, std::span<const std::int32_t> tokens,
                        std::string* error);

  /// Multi-token verify pass (1..kVerifyMax tokens) for prompt-lookup
  /// speculation, saving overwritten SWA ring slots before running.
  bool VerifyTokens(std::span<const std::int32_t> tokens, std::string* error);

  /// Target logits after token `index` of the pending `VerifyTokens` pass.
  [[nodiscard]] std::span<const float> PassLogits(std::uint32_t index) const;

  /// Commit the first `kept` tokens (1..n) of the pending `VerifyTokens` pass,
  /// restoring overwritten SWA ring slots and block keys if `kept < n`.
  bool Keep(std::uint32_t kept, std::string* error);

  /// Hook invoked before overwriting append-row components `[first, end)`.
  using WriteHook = void (*)(void*, std::uint32_t first, std::uint32_t end);
  void SetWriteHook(WriteHook fn, void* data) noexcept {
    write_hook_ = fn;
    write_hook_data_ = data;
  }

  /// Prepare the session to receive a restored state of `n` tokens.
  std::int32_t* BeginRestore(std::uint32_t n);

  /// Rebuild sparse block-mean routing keys from restored sparse K caches.
  bool RebuildBlockKeys(std::string* error);

  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::uint64_t state_bytes() const noexcept {
    return state_bytes_;
  }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  /// For the next prefill chunks: call `yield` after about every n_layer / groups layers (groups <= 1 or an
  /// empty `yield` switches it off).
  void SetPrefillYield(std::size_t groups, std::function<void()> yield) {
    prefill_yield_groups_ = yield ? std::max<std::size_t>(groups, 1) : 1;
    prefill_yield_ = std::move(yield);
  }
  [[nodiscard]] const std::vector<std::int32_t>& History() const noexcept {
    return history_;
  }
  [[nodiscard]] std::vector<float>& LastLogits() noexcept {
    return last_logits_;
  }
  [[nodiscard]] const std::vector<float>& LastLogits() const noexcept {
    return last_logits_;
  }

  [[nodiscard]] void* SparseKRows(std::uint32_t slot) const {
    return sparse_k_.at(slot);
  }
  [[nodiscard]] void* SparseVRows(std::uint32_t slot) const {
    return sparse_v_.at(slot);
  }
  [[nodiscard]] void* SwaKBuffer(std::uint32_t swa_slot) const {
    return swa_k_.at(swa_slot);
  }
  [[nodiscard]] void* SwaVBuffer(std::uint32_t swa_slot) const {
    return swa_v_.at(swa_slot);
  }

 private:
  explicit Session(const Model& model, std::uint32_t max_context)
      : model_(model), max_context_(max_context) {}

  // bsess != nullptr: one token of each of `tokens.size()` different sessions (a decode batch); the shared
  // operations run once for all of them, the attention of token i uses bsess[i]'s own caches and position.
  bool EvalChunk(std::span<const std::int32_t> tokens, std::uint32_t pos_start,
                 bool compute_last_logits, std::vector<float>* logits_out,
                 bool compute_all_logits, std::string* error,
                 Session* const* bsess = nullptr);

  const Model& model_;
  std::uint32_t max_context_ = 0;
  std::uint32_t position_ = 0;
  std::uint64_t state_bytes_ = 0;
  hipStream_t stream_ = nullptr;
  // Host hook for prefill chunks: called between layer groups so that the host can run a decode round of
  // other sessions (the layers keep the arithmetic of an unsplit pass).
  std::function<void()> prefill_yield_;
  std::size_t prefill_yield_groups_ = 1;
  hipStream_t stream2_ = nullptr;       // decode: independent kernels (shared expert, K / V projection) overlap the main chain
  hipEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
  void* d_gemv_scratch2_ = nullptr;     // GEMV scratch of stream2_
  void* blas_ = nullptr;
  WriteHook write_hook_ = nullptr;
  void* write_hook_data_ = nullptr;
  std::vector<std::int32_t> history_;
  std::vector<float> last_logits_;

  // Pending verify pass state
  std::vector<std::int32_t> verify_tokens_;
  std::vector<float> pass_logits_;
  std::uint32_t verify_pos_start_ = 0;
  bool verify_backed_up_ = false;

  // Persistent session state on device:
  // 40 SWA ring caches stored contiguously: [n_swa_layers][n_swa][kv_row] FP16
  std::uint16_t* swa_k_base_ = nullptr;
  std::uint16_t* swa_v_base_ = nullptr;
  std::vector<std::uint16_t*> swa_k_;
  std::vector<std::uint16_t*> swa_v_;
  // SWA backup for verify rollback: [n_swa_layers][kVerifyMax][kv_row] FP16
  std::uint16_t* swa_k_backup_ = nullptr;
  std::uint16_t* swa_v_backup_ = nullptr;

  // 4 sparse KV sources: [max_context][n_head_kv][head_dim] FP16 each
  std::vector<std::uint16_t*> sparse_k_;
  std::vector<std::uint16_t*> sparse_v_;
  // 4 sparse block-mean key caches: [max_context / pool_block_size][head_dim]
  std::vector<std::uint16_t*> sparse_k_blk_;

  // Reusable per-chunk scratch (sized for kPrefillMax = 2048 tokens)
  std::vector<std::int32_t> h_pos_;
  std::int32_t* d_tokens_ = nullptr;
  std::int32_t* d_pos_ = nullptr;
  float* d_rope_table_ = nullptr;    // [kPrefillMax][head_dim] (sin,cos pairs)
  float* d_hidden_ = nullptr;        // [kPrefillMax][d_model]
  float* d_norm_ = nullptr;          // [kPrefillMax][d_model]
  std::uint16_t* d_norm_h_ = nullptr;// [kPrefillMax][d_model]
  float* d_proj_ = nullptr;          // [kPrefillMax][d_model]
  float* d_q_ = nullptr;             // [kPrefillMax][n_head * head_dim]
  float* d_k_ = nullptr;             // [kPrefillMax][n_head_kv * head_dim]
  float* d_v_ = nullptr;             // [kPrefillMax][n_head_kv * head_dim]
  float* d_attn_part_ = nullptr;     // split-KV decode scratch: 192*12*132 floats
  float* d_attn_out_ = nullptr;      // [kPrefillMax][n_head * head_dim]
  std::uint16_t* d_attn_out_h_ = nullptr;  // [kPrefillMax][n_head * head_dim]

  // Sparse routing scratch
  std::int32_t* d_pool_blocks_ = nullptr;  // [kPrefillMax][pool_top_k_blocks]
  std::uint16_t* d_slotmap_ = nullptr;     // [kPrefillMax][max_blks]: slot of a key block in the token's pool row
  float* d_scores_ = nullptr;        // [kSparseSubChunk][max_cand]
  std::int32_t* d_cand_keys_ = nullptr;    // [kSparseSubChunk][max_cand]
  std::int32_t* d_attend_keys_ = nullptr;  // [kPrefillMax][n_attend]

  // FFN & MoE scratch
  float* d_ffn_gate_ = nullptr;      // [kPrefillMax][max(d_ff, d_ff_shexp)]
  float* d_ffn_up_ = nullptr;        // [kPrefillMax][max(d_ff, d_ff_shexp)]
  float* d_ffn_mid_ = nullptr;       // [kPrefillMax][max(d_ff, d_ff_shexp)]
  std::uint16_t* d_ffn_mid_h_ = nullptr;
  float* d_router_logits_ = nullptr; // [kPrefillMax][n_expert]
  std::int32_t* d_expert_ids_ = nullptr;
  float* d_expert_w_ = nullptr;
  std::int32_t* d_routed_rows_ = nullptr;
  std::int32_t* d_routed_bounds_ = nullptr;
  std::int32_t* d_routed_cursors_ = nullptr;
  std::int32_t* d_routed_tiles_ = nullptr;
  float* d_exp_gate_ = nullptr;
  float* d_exp_up_ = nullptr;
  float* d_exp_mid_ = nullptr;
  std::uint16_t* d_exp_mid_h_ = nullptr;
  float* d_exp_out_ = nullptr;
  std::uint16_t* d_exp_out_h_ = nullptr;

  float* d_logits_ = nullptr;        // [kVerifyMax][n_vocab]
  std::int32_t* d_argmax_ = nullptr; // [kVerifyMax]
  void* d_gemv_scratch_ = nullptr;

  std::vector<void*> owned_allocs_;
};

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_RUNTIME_KOLIBRI_RUNTIME_HPP_
