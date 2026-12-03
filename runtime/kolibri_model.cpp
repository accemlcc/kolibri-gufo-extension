#include "runtime/kolibri_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "kernels/rocm/kolibri_kernels.h"

namespace gufo::models::kolibri1 {
namespace {

int ToKolibriType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kF32:
      return KOLIBRI_TYPE_F32;
    case core::GgmlType::kF16:
      return KOLIBRI_TYPE_F16;
    case core::GgmlType::kQ4_0:
      return KOLIBRI_TYPE_Q4_0;
    case core::GgmlType::kQ8_0:
      return KOLIBRI_TYPE_Q8_0;
    case core::GgmlType::kQ4_K:
      return KOLIBRI_TYPE_Q4_K;
    case core::GgmlType::kQ5_K:
      return KOLIBRI_TYPE_Q5_K;
    case core::GgmlType::kQ6_K:
      return KOLIBRI_TYPE_Q6_K;
    case core::GgmlType::kBF16:
      return KOLIBRI_TYPE_BF16;
    default:
      return -1;
  }
}

std::vector<std::uint64_t> ReadUintArray(const core::GgufReader& r,
                                         std::string_view key,
                                         std::size_t count,
                                         std::uint64_t fallback) {
  std::vector<std::uint64_t> out(count, fallback);
  const auto* mv = r.FindMetadata(key);
  if (mv == nullptr) return out;
  if (const auto* u64 = std::get_if<std::vector<std::uint64_t>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, u64->size()); ++i) {
      out[i] = (*u64)[i];
    }
  } else if (const auto* i64 =
                 std::get_if<std::vector<std::int64_t>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, i64->size()); ++i) {
      out[i] = static_cast<std::uint64_t>((*i64)[i]);
    }
  } else if (const auto* sv = std::get_if<std::uint64_t>(&mv->value)) {
    std::fill(out.begin(), out.end(), *sv);
  } else if (const auto* bv = std::get_if<bool>(&mv->value)) {
    std::fill(out.begin(), out.end(), *bv ? 1u : 0u);
  }
  return out;
}

std::vector<bool> ReadBoolArray(const core::GgufReader& r, std::string_view key,
                                std::size_t count, bool fallback) {
  const auto raw = ReadUintArray(r, key, count, fallback ? 1u : 0u);
  std::vector<bool> out(count, fallback);
  for (std::size_t i = 0; i < count; ++i) out[i] = (raw[i] != 0);
  return out;
}

bool ParseConfig(const core::GgufReader& r, Config* cfg, std::string* error) {
  if (r.GetMetadataString("general.architecture").value_or("") != "kolibri1") {
    if (error) *error = "kolibri1: GGUF architecture is not kolibri1";
    return false;
  }

  cfg->n_layer = r.GetMetadataUint32("kolibri1.block_count").value_or(0);
  if (cfg->n_layer == 0) {
    if (error) *error = "kolibri1: missing kolibri1.block_count";
    return false;
  }
  cfg->context_length =
      r.GetMetadataUint32("kolibri1.context_length").value_or(262144);
  cfg->d_model =
      r.GetMetadataUint32("kolibri1.embedding_length").value_or(2560);
  const auto ff_arr =
      ReadUintArray(r, "kolibri1.feed_forward_length", cfg->n_layer, 3584);
  cfg->d_ff = static_cast<std::uint32_t>(ff_arr[0]);
  cfg->n_head =
      r.GetMetadataUint32("kolibri1.attention.head_count").value_or(48);
  cfg->n_head_kv =
      r.GetMetadataUint32("kolibri1.attention.head_count_kv").value_or(4);
  cfg->head_dim =
      r.GetMetadataUint32("kolibri1.attention.key_length").value_or(128);
  const std::uint32_t v_dim =
      r.GetMetadataUint32("kolibri1.attention.value_length")
          .value_or(cfg->head_dim);
  cfg->n_vocab = r.GetMetadataUint32("kolibri1.vocab_size").value_or(0);
  if (cfg->n_vocab == 0) {
    const auto* emb = r.FindTensor("token_embd.weight");
    if (emb != nullptr && emb->dimensions.size() >= 2) {
      cfg->n_vocab = static_cast<std::uint32_t>(emb->dimensions[1]);
    }
  }
  cfg->leading_dense =
      r.GetMetadataUint32("kolibri1.leading_dense_block_count").value_or(2);
  cfg->rms_norm_eps =
      r.GetMetadataFloat32("kolibri1.attention.layer_norm_rms_epsilon")
          .value_or(1e-6f);
  cfg->rope_freq_base =
      r.GetMetadataFloat32("kolibri1.rope.freq_base").value_or(10000.0f);
  cfg->rope_dim =
      r.GetMetadataUint32("kolibri1.rope.dimension_count")
          .value_or(cfg->head_dim);
  cfg->n_swa =
      r.GetMetadataUint32("kolibri1.attention.sliding_window").value_or(513);

  cfg->n_expert = r.GetMetadataUint32("kolibri1.expert_count").value_or(384);
  cfg->n_expert_used =
      r.GetMetadataUint32("kolibri1.expert_used_count").value_or(6);
  const auto exp_ff =
      ReadUintArray(r, "kolibri1.expert_feed_forward_length", cfg->n_layer, 512);
  cfg->d_ff_exp = static_cast<std::uint32_t>(exp_ff[0]);
  cfg->d_ff_shexp =
      r.GetMetadataUint32("kolibri1.expert_shared_feed_forward_length")
          .value_or(cfg->d_ff_exp);
  cfg->expert_weights_norm =
      r.GetMetadataBool("kolibri1.expert_weights_norm").value_or(false);

  if (cfg->head_dim != 128 || v_dim != 128 || cfg->rope_dim != 128 ||
      cfg->n_head_kv == 0 || cfg->n_head / cfg->n_head_kv != 12 ||
      cfg->n_head % cfg->n_head_kv != 0 || cfg->n_swa == 0 ||
      cfg->d_model % 256 != 0) {
    if (error) {
      *error = "kolibri1: unsupported head/SWA/GQA dimensions";
    }
    return false;
  }

  cfg->is_swa = ReadBoolArray(r, "kolibri1.attention.sliding_window_pattern",
                              cfg->n_layer, false);

  cfg->indexer_top_k =
      r.GetMetadataUint32("kolibri1.attention.indexer.top_k").value_or(0);
  if (cfg->indexer_top_k > 0) {
    cfg->pool_block_size =
        r.GetMetadataUint32("kolibri1.attention.indexer.candidate_block_size")
            .value_or(16);
    cfg->pool_top_k_blocks =
        r.GetMetadataUint32("kolibri1.attention.indexer.candidate_top_k_blocks")
            .value_or(1024);
    cfg->is_indexer = ReadBoolArray(r, "kolibri1.attention.indexer.types",
                                    cfg->n_layer, false);
    const auto kv_src_raw =
        ReadUintArray(r, "kolibri1.attention.kv_source_map", cfg->n_layer, 0);
    cfg->kv_source.resize(cfg->n_layer);
    for (std::uint32_t il = 0; il < cfg->n_layer; ++il) {
      cfg->kv_source[il] = static_cast<std::uint32_t>(kv_src_raw[il]);
    }
    if (cfg->pool_block_size == 0 || cfg->pool_top_k_blocks == 0) {
      if (error) *error = "kolibri1: invalid sparse indexer block configuration";
      return false;
    }
  } else {
    cfg->is_indexer.assign(cfg->n_layer, false);
    cfg->kv_source.resize(cfg->n_layer);
    for (std::uint32_t il = 0; il < cfg->n_layer; ++il) cfg->kv_source[il] = il;
  }

  cfg->n_swa_layers = 0;
  cfg->n_sparse_layers = 0;
  cfg->n_sparse_kv_sources = 0;
  bool seen_indexer = false;
  for (std::uint32_t il = 0; il < cfg->n_layer; ++il) {
    const std::uint32_t src = cfg->kv_source[il];
    if (src > il || src >= cfg->n_layer) {
      if (error) *error = "kolibri1: invalid kv_source_map entry";
      return false;
    }
    if (cfg->is_swa[il]) {
      if (src != il || cfg->is_indexer[il]) {
        if (error) *error = "kolibri1: SWA layer cannot share KV or index";
        return false;
      }
      ++cfg->n_swa_layers;
    } else {
      if (cfg->indexer_top_k > 0 && !cfg->is_indexer[il] && !seen_indexer) {
        if (error) {
          *error = "kolibri1: reindexer layer precedes first indexer";
        }
        return false;
      }
      if (cfg->is_swa[src] || cfg->kv_source[src] != src) {
        if (error) *error = "kolibri1: sparse KV source must be an own-KV sparse layer";
        return false;
      }
      seen_indexer |= cfg->is_indexer[il];
      ++cfg->n_sparse_layers;
      if (src == il) ++cfg->n_sparse_kv_sources;
    }
  }
  return true;
}

struct PendingUpload {
  const core::GgufTensorInfo* info = nullptr;
  DeviceTensor* dst = nullptr;
};

bool QueueTensor(const core::GgufReader& r, const std::string& name,
                 bool required, std::vector<PendingUpload>* list,
                 DeviceTensor* dst, std::string* error) {
  const auto* t = r.FindTensor(name);
  if (t == nullptr) {
    if (!required) return true;
    if (error) *error = "kolibri1: missing required tensor " + name;
    return false;
  }
  const int ktype = ToKolibriType(t->type);
  if (ktype < 0) {
    if (error) {
      *error = "kolibri1: unsupported ggml type " +
               std::string(core::ToString(t->type)) + " for tensor " + name;
    }
    return false;
  }
  dst->type = ktype;
  dst->bytes = t->size_bytes;
  list->push_back(PendingUpload{t, dst});
  return true;
}

}  // namespace

Model::~Model() {
  for (void* p : owned_allocs_) {
    if (p != nullptr) (void)hipFree(p);
  }
}

std::unique_ptr<Model> Model::Load(const std::filesystem::path& gguf_path,
                                   std::string* error) {
  auto reader = core::GgufReader::OpenFile(gguf_path, error);
  if (reader == nullptr) return nullptr;

  std::unique_ptr<Model> model(new Model());
  if (!ParseConfig(*reader, &model->config_, error)) return nullptr;

  model->tokenizer_ = Tokenizer::Load(*reader, error);
  if (model->tokenizer_ == nullptr) return nullptr;

  const auto& cfg = model->config_;
  std::vector<PendingUpload> uploads;
  uploads.reserve(cfg.n_layer * 20 + 4);

  if (!QueueTensor(*reader, "token_embd.weight", true, &uploads,
                   &model->tok_embd_, error) ||
      !QueueTensor(*reader, "output_norm.weight", true, &uploads,
                   &model->output_norm_, error)) {
    return nullptr;
  }
  if (reader->HasTensor("output.weight")) {
    if (!QueueTensor(*reader, "output.weight", true, &uploads, &model->output_,
                     error)) {
      return nullptr;
    }
  } else {
    model->output_.type = model->tok_embd_.type;
    model->output_.bytes = model->tok_embd_.bytes;
  }

  model->layers_.resize(cfg.n_layer);
  std::uint32_t swa_slot = 0;
  std::uint32_t sparse_kv_slot = 0;
  std::unordered_map<std::uint32_t, std::uint32_t> layer_to_sparse_slot;

  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    auto& L = model->layers_[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    L.is_swa = cfg.is_swa[il];
    L.is_indexer = cfg.is_indexer[il];
    L.has_kv = (cfg.kv_source[il] == il);
    L.is_dense_ffn = (il < cfg.leading_dense);

    if (L.is_swa) {
      L.swa_slot = swa_slot++;
    } else {
      if (L.has_kv) {
        L.sparse_kv_slot = sparse_kv_slot++;
        layer_to_sparse_slot[il] = L.sparse_kv_slot;
      } else {
        L.sparse_kv_slot = layer_to_sparse_slot.at(cfg.kv_source[il]);
      }
    }

    if (!QueueTensor(*reader, p + "attn_norm.weight", true, &uploads,
                     &L.attn_norm, error) ||
        !QueueTensor(*reader, p + "post_attention_norm.weight", true, &uploads,
                     &L.attn_post_norm, error) ||
        !QueueTensor(*reader, p + "attn_q.weight", true, &uploads, &L.wq,
                     error) ||
        !QueueTensor(*reader, p + "attn_q_norm.weight", true, &uploads,
                     &L.attn_q_norm, error) ||
        !QueueTensor(*reader, p + "attn_output.weight", true, &uploads, &L.wo,
                     error)) {
      return nullptr;
    }
    if (L.has_kv) {
      if (!QueueTensor(*reader, p + "attn_k.weight", true, &uploads, &L.wk,
                       error) ||
          !QueueTensor(*reader, p + "attn_v.weight", true, &uploads, &L.wv,
                       error) ||
          !QueueTensor(*reader, p + "attn_k_norm.weight", true, &uploads,
                       &L.attn_k_norm, error)) {
        return nullptr;
      }
    }

    if (!QueueTensor(*reader, p + "ffn_norm.weight", true, &uploads,
                     &L.ffn_norm, error) ||
        !QueueTensor(*reader, p + "post_ffw_norm.weight", true, &uploads,
                     &L.ffn_post_norm, error)) {
      return nullptr;
    }
    if (L.is_dense_ffn) {
      if (!QueueTensor(*reader, p + "ffn_gate.weight", true, &uploads,
                       &L.ffn_gate, error) ||
          !QueueTensor(*reader, p + "ffn_up.weight", true, &uploads, &L.ffn_up,
                       error) ||
          !QueueTensor(*reader, p + "ffn_down.weight", true, &uploads,
                       &L.ffn_down, error)) {
        return nullptr;
      }
    } else {
      if (!QueueTensor(*reader, p + "ffn_gate_inp.weight", true, &uploads,
                       &L.ffn_gate_inp, error) ||
          !QueueTensor(*reader, p + "exp_probs_b.bias", true, &uploads,
                       &L.exp_probs_b, error) ||
          !QueueTensor(*reader, p + "ffn_gate_exps.weight", true, &uploads,
                       &L.ffn_gate_exps, error) ||
          !QueueTensor(*reader, p + "ffn_up_exps.weight", true, &uploads,
                       &L.ffn_up_exps, error) ||
          !QueueTensor(*reader, p + "ffn_down_exps.weight", true, &uploads,
                       &L.ffn_down_exps, error) ||
          !QueueTensor(*reader, p + "ffn_gate_shexp.weight", true, &uploads,
                       &L.ffn_gate_shexp, error) ||
          !QueueTensor(*reader, p + "ffn_up_shexp.weight", true, &uploads,
                       &L.ffn_up_shexp, error) ||
          !QueueTensor(*reader, p + "ffn_down_shexp.weight", true, &uploads,
                       &L.ffn_down_shexp, error)) {
        return nullptr;
      }
      L.exp_gate_bytes = L.ffn_gate_exps.bytes / cfg.n_expert;
      L.exp_up_bytes = L.ffn_up_exps.bytes / cfg.n_expert;
      L.exp_down_bytes = L.ffn_down_exps.bytes / cfg.n_expert;
    }
  }

  std::uint64_t total_bytes = 0;
  for (const auto& u : uploads) total_bytes += u.info->size_bytes;

  gufo::hip::WeightAllocator alloc(total_bytes);
  auto uploader =
      gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), error);
  if (uploader == nullptr) return nullptr;

  model->owned_allocs_.reserve(uploads.size());
  for (auto& u : uploads) {
    void* dev = nullptr;
    const hipError_t herr = alloc.Allocate(&dev, u.info->size_bytes);
    if (herr != hipSuccess) {
      if (error) {
        *error = std::string("kolibri1: GPU allocation failed for ") +
                 std::string(u.info->name) + ": " + hipGetErrorString(herr);
      }
      return nullptr;
    }
    model->owned_allocs_.push_back(dev);
    u.dst->ptr = dev;
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error)) {
      return nullptr;
    }
  }
  if (!uploader->Finish(error)) return nullptr;

  if (model->output_.ptr == nullptr) {
    model->output_.ptr = model->tok_embd_.ptr;
  }
  model->weight_bytes_ = total_bytes;
  return model;
}

}  // namespace gufo::models::kolibri1
