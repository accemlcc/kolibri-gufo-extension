/* HIP kernels for Aleph-Alpha Kolibri 1.1 / Bienenelfe 1.1 (kolibri1) on
 * gfx1151. All launches go to `stream` and return 0 on success. */
#pragma once

#include <hip/hip_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  KOLIBRI_TYPE_F32 = 0,
  KOLIBRI_TYPE_F16 = 1,
  KOLIBRI_TYPE_Q4_0 = 2,
  KOLIBRI_TYPE_Q8_0 = 8,
  KOLIBRI_TYPE_Q4_K = 12,
  KOLIBRI_TYPE_Q5_K = 13,
  KOLIBRI_TYPE_Q6_K = 14,
  KOLIBRI_TYPE_BF16 = 30,
};

#define KOLIBRI_GEMV_MAX_TOKENS 16
#define KOLIBRI_F16_X_HALF 1u
#define KOLIBRI_F16_OUT_HALF 2u

/* Multi-quant token embedding lookup: out[t, 0:dim] = row tokens[t] of table. */
int kolibri_embed(int type, const void* table, const int32_t* tokens,
                  uint32_t n, uint32_t dim, float* out, hipStream_t stream);

/* out[r] = x[r] / rms(x[r]) * weight (weight may be NULL). */
int kolibri_rms_norm(const float* x, const float* weight, float* out,
                     uint32_t rows, uint32_t dim, uint32_t stride, float eps,
                     hipStream_t stream);

/* Fused post-norm + residual add: out[r] = RMSNorm(x[r], weight, eps) + res[r]. */
int kolibri_rms_norm_add(const float* x, const float* weight, const float* res,
                         float* out, uint32_t rows, uint32_t dim, float eps,
                         hipStream_t stream);

/* hidden = RMSNorm(x + sum_j slots[row][j]) * post_w + hidden, then (next_w != NULL)
 * norm_out = RMSNorm(hidden) * next_w; bit-identical to sum_slots_add + rms_norm_add + rms_norm.
 * slots may be NULL (k_slots ignored); x is not written; dim <= 4096. */
int kolibri_norm_add_norm(const float* x, const float* slots, uint32_t k_slots,
                          const float* post_w, float* hidden, const float* next_w,
                          float* norm_out, uint32_t rows, uint32_t dim, float eps,
                          hipStream_t stream);
/* Prefill variant: the expert rows are binary16 (slots_h may be NULL), next_w / norm_out / norm_out_h are
 * required and norm_out_h receives the binary16 copy of norm_out; bit-identical to sum_slots_add_f16 +
 * rms_norm_add + rms_norm + cast_f32_to_f16. */
int kolibri_norm_add_norm_h(const float* x, const uint16_t* slots_h, uint32_t k_slots,
                            const float* post_w, float* hidden, const float* next_w,
                            float* norm_out, uint16_t* norm_out_h, uint32_t rows, uint32_t dim,
                            float eps, hipStream_t stream);

/* Row-wise argmax: out_ids[r] = argmax_{i < dim} logits[r, i]. */
int kolibri_argmax(const float* logits, uint32_t rows, uint32_t dim,
                   int32_t* out_ids, hipStream_t stream);

/* out = a + b (count floats); out may alias either. */
int kolibri_add(const float* a, const float* b, float* out, uint64_t count,
                hipStream_t stream);

/* dst[t] += sum_{s=0..k-1} y[t, s] over k slots of dim floats. */
int kolibri_sum_slots_add(const float* y, float* dst, uint32_t n, uint32_t k,
                          uint32_t dim, hipStream_t stream);
int kolibri_sum_slots_add_f16(const uint16_t* y_half, float* dst, uint32_t n,
                              uint32_t k, uint32_t dim, hipStream_t stream);

/* Standard SwiGLU: y = silu(gate) * up (* route_w[row] if non-NULL). */
int kolibri_swiglu(const float* gate, const float* up, const float* route_w,
                   float* y, uint32_t rows, uint32_t dim, hipStream_t stream);
int kolibri_swiglu_f16(const float* gate, const float* up, const float* route_w,
                       uint16_t* y_half, uint32_t rows, uint32_t dim,
                       hipStream_t stream);

/* Cast FP32 buffer to binary16 buffer (count elements). */
int kolibri_cast_f32_to_f16(const float* src, uint16_t* dst, uint64_t count,
                            hipStream_t stream);

/* Batched F32 GEMM C[n][m] = A[n][k] * B[m][k]^T for prefill (any n >= 1). */
int kolibri_sgemm_nt(const float* a, const float* b, float* c, uint32_t n,
                     uint32_t m, uint32_t k, hipStream_t stream);

/* F32/F16/BF16 dense matvec y[n][m] = x[n][k] W^T (row-major W[m][k]). */
int kolibri_gemv_float(int type, const void* w, const float* x, float* y,
                       uint32_t m, uint32_t k, uint32_t n, hipStream_t stream);

/* Batched FP16 WMMA projections (Q8_0, Q4_K, Q5_K, Q6_K, Q4_0; k%256==0, m%16==0). */
int kolibri_f16_dense(int type, const void* w, const void* x, void* out,
                      uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                      uint32_t io, hipStream_t stream);
int kolibri_f16_dense_add(int type, const void* w, const void* x,
                          const float* add, void* out, uint32_t m, uint32_t n,
                          uint32_t k, uint32_t io, hipStream_t stream);
int kolibri_f16_dense_pair(int type, const void* w1, void* out1, uint32_t m1,
                           const void* w2, void* out2, uint32_t m2,
                           const void* x, uint32_t n, uint32_t k, uint32_t io,
                           hipStream_t stream);
int kolibri_f16_routed(int type, const void* w, const void* w_up,
                       uint64_t expert_bytes, const void* x_half, uint32_t x_div,
                       const int32_t* rows, const int32_t* bounds,
                       const int32_t* tiles, uint32_t n_tiles,
                       const float* route_w, float limit, void* y, uint32_t m,
                       uint32_t k, hipStream_t stream);
int kolibri_f16_routed_f16(int type, const void* w, uint64_t expert_bytes,
                           const void* x_half, uint32_t x_div,
                           const int32_t* rows, const int32_t* bounds,
                           const int32_t* tiles, uint32_t n_tiles,
                           uint16_t* y_half, uint32_t m, uint32_t k,
                           hipStream_t stream);
uint32_t kolibri_f16_routed_plan(const int32_t* ids, uint32_t slots,
                                 uint32_t n_experts, int32_t* rows,
                                 int32_t* bounds, int32_t* tiles);
int kolibri_f16_routed_plan_gpu(const int32_t* ids, uint32_t slots,
                                uint32_t n_experts, int32_t* rows,
                                int32_t* bounds, int32_t* tiles,
                                uint32_t max_tiles, int32_t* cursors,
                                hipStream_t stream);

/* Decode GEMVs (1..16 tokens) for Q8_0, Q4_K, Q5_K, Q6_K, Q4_0 with k%256==0. */
uint64_t kolibri_gemv_scratch_bytes(void);
int kolibri_gemv(int type, const void* w, const float* x, float* y, uint32_t m,
                 uint32_t k, uint32_t n, void* scratch, hipStream_t stream);
int kolibri_gemv_add(int type, const void* w, const float* x, const float* add,
                     float* y, uint32_t m, uint32_t k, uint32_t n,
                     void* scratch, hipStream_t stream);
int kolibri_gemv_pair(int type, const void* w1, float* y1, uint32_t m1,
                      const void* w2, float* y2, uint32_t m2, const float* x,
                      uint32_t k, uint32_t n, void* scratch,
                      hipStream_t stream);
int kolibri_gemv_swiglu(int type, const void* gate, const void* up,
                        const float* x, float* y, uint32_t m, uint32_t k,
                        float limit, uint32_t n, void* scratch,
                        hipStream_t stream);
int kolibri_gemv_experts(int type, const void* w, const void* w_up,
                         uint64_t expert_bytes, const float* x,
                         uint32_t slots_per_x, const int32_t* ids,
                         const float* route_w, float limit, float* y,
                         uint32_t m, uint32_t k, uint32_t n_slots,
                         uint32_t max_cols, hipStream_t stream);

/* ----------------------------------------------------------- Kolibri Router */

/* Kolibri-1/1.1 sigmoid router:
 *   selection[e] = logits[e] + bias[e]
 *   pick top_k experts by selection[e]
 *   weight[k] = sigmoid(logits[ids[k]]) (unbiased logits; normalized if norm) */
int kolibri_route_sigmoid(const float* logits, const float* bias, int32_t* ids,
                          float* weights, uint32_t n, uint32_t n_experts,
                          uint32_t top_k, int norm, hipStream_t stream);

/* ------------------------------------------------------- RoPE & NVFP4 Cache */

/* Per-token sin/cos table for half-split NeoX RoPE:
 * table[(t * (head_dim/2) + i) * 2 + {0,1}] = sin/cos of
 * pos[t] * base^(-2i/head_dim), computed in FP64 and stored as FP32. */
int kolibri_rope_table(const int32_t* pos, uint32_t n, uint32_t head_dim,
                       float base, float* table, hipStream_t stream);

/* Applies a rope table (kolibri_rope_table) to Q [n][q_heads][head_dim] and
 * K [n][k_heads][head_dim] in place in a single launch. */
int kolibri_rope_neox_qk(float* q, float* k, const float* table, uint32_t n,
                         uint32_t q_heads, uint32_t k_heads,
                         uint32_t head_dim, hipStream_t stream);

/* RMSNorm of every Q / K head row (weights q_w / k_w), then, when `table` is not NULL, the
 * half-split NeoX rotation of the rope table; head_dim == 128. Bit-identical to kolibri_rms_norm on
 * q and k followed by kolibri_rope_neox_qk. k may be NULL when k_heads == 0. */
int kolibri_qk_norm_rope(float* q, float* k, const float* q_w, const float* k_w,
                         const float* table, uint32_t n, uint32_t q_heads, uint32_t k_heads,
                         uint32_t head_dim, float eps, hipStream_t stream);

/* Exact group-16 NVFP4 (E2M1 + E4M3 scale) rounding matching ggml_round_nvfp4. */
int kolibri_round_nvfp4(const float* src, float* dst, uint64_t count,
                        hipStream_t stream);

/* Store K, V [n][n_kv_head][head_dim] FP32 into binary16 cache
 * [ring][n_kv_head][head_dim] at slot pos[t] % ring. When round_nvfp4 != 0,
 * applies group-16 NVFP4 rounding before FP16 storage. */
int kolibri_kv_store_f16(const float* k, const float* v, uint16_t* k_cache,
                         uint16_t* v_cache, uint32_t ring, const int32_t* pos,
                         uint32_t n, uint32_t n_kv_head, uint32_t head_dim,
                         int round_nvfp4, hipStream_t stream);

/* Batched backup (restore=0) or restore (restore=1) of SWA ring cache rows
 * across all n_swa_layers in a single launch.
 * swa_k / swa_v have contiguous shape [n_swa_layers][ring][row_elems] (FP16).
 * backup_k / backup_v have shape [n_swa_layers][max_slots][row_elems] (FP16).
 * Copies t in [t_begin, t_end) between ring slot (pos_start + t) % ring and
 * backup slot t for both K and V. */
int kolibri_swa_ring_transfer(uint16_t* swa_k, uint16_t* swa_v,
                              uint16_t* backup_k, uint16_t* backup_v,
                              uint32_t n_swa_layers, uint32_t ring,
                              uint32_t row_elems, uint32_t max_slots,
                              uint32_t pos_start, uint32_t t_begin,
                              uint32_t t_end, int restore,
                              hipStream_t stream);

/* Compute mean(k_cache[b*bs .. b*bs+bs-1][kv_head=0]) rounded to NVFP4 ->
 * k_blk_cache[b][head_dim] FP16 for all complete blocks overlapping
 * [pos_start, pos_start + n). */
int kolibri_update_block_keys(const uint16_t* k_cache, uint16_t* k_blk_cache,
                              uint32_t pos_start, uint32_t n,
                              uint32_t n_kv_head, uint32_t head_dim,
                              uint32_t block_size, hipStream_t stream);

/* ------------------------------------------- Sliding-Window & Sparse GQA */

/* Causal sliding-window GQA over binary16 ring cache (head_dim=128,
 * n_head/n_kv_head=12): token t attends to [max(0, pos[t]-window+1) .. pos[t]].
 * When k_cur/v_cur are non-NULL, keys with kp >= pos_start are read from
 * k_cur/v_cur (FP32, staged as FP16) and keys with kp < pos_start are read
 * from the unmodified ring cache, allowing arbitrarily large prefill chunks
 * without ring-buffer overwrite corruption. */
/* Split-KV variant for decode (n <= 16): `part` is scratch of at least
 * 192*12*132 floats (nullptr = single block per KV head, as the plain call). */
/* Prefill (n > 16 tokens) with binary16 output [n][n_head * 128]: bit-identical to the float result
 * followed by kolibri_cast_f32_to_f16. */
int kolibri_swa_attention_h(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                            const float* k_cur, const float* v_cur, uint32_t pos_start,
                            uint32_t ring, const int32_t* pos, float scale, uint16_t* out_h,
                            uint32_t n, uint32_t n_head, uint32_t n_kv_head, uint32_t head_dim,
                            uint32_t window, hipStream_t stream);
int kolibri_sparse_gqa_attention_h(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   const int32_t* attend_keys, uint32_t n_attend, const int32_t* pos,
                                   float scale, uint16_t* out_h, uint32_t n, uint32_t n_head,
                                   uint32_t n_kv_head, uint32_t head_dim, int dense_mode,
                                   hipStream_t stream);
int kolibri_swa_attention2(const float* q, const uint16_t* k_cache,
                           const uint16_t* v_cache, const float* k_cur,
                           const float* v_cur, uint32_t pos_start,
                           uint32_t ring, const int32_t* pos, float scale,
                           float* out, uint32_t n, uint32_t n_head,
                           uint32_t n_kv_head, uint32_t head_dim,
                           uint32_t window, float* part, hipStream_t stream);
int kolibri_sparse_gqa_attention2(const float* q, const uint16_t* k_cache,
                                  const uint16_t* v_cache,
                                  const int32_t* attend_keys, uint32_t n_attend,
                                  const int32_t* pos, float scale, float* out,
                                  uint32_t n, uint32_t n_head,
                                  uint32_t n_kv_head, uint32_t head_dim,
                                  int dense_mode, float* part,
                                  hipStream_t stream);
int kolibri_swa_attention(const float* q, const uint16_t* k_cache,
                          const uint16_t* v_cache, const float* k_cur,
                          const float* v_cur, uint32_t pos_start, uint32_t ring,
                          const int32_t* pos, float scale, float* out,
                          uint32_t n, uint32_t n_head, uint32_t n_kv_head,
                          uint32_t head_dim, uint32_t window,
                          hipStream_t stream);


/* Coarse block scoring: scores[t][b] = mean_h ReLU(q[t][h] . k_blk[b]) /
 * sqrt(head_dim) for complete blocks with (b+1)*block_size - 1 <= pos[t],
 * else -INFINITY. q is the full [n][n_head][head_dim] projection; the first
 * n_route heads are used, NVFP4-rounded group-16 on LDS fill. */
int kolibri_score_blocks(const float* q, uint32_t n_head,
                         const uint16_t* k_blk_cache, const int32_t* pos,
                         float* scores, uint32_t n, uint32_t n_blk,
                         uint32_t n_route, uint32_t head_dim,
                         uint32_t block_size, hipStream_t stream);

/* Fine key scoring over either [0..n_cand) directly (use_pool=0) or blocks
 * pool_blocks[t][0..n_pool_blocks) (use_pool=1, n_cand=n_pool_blocks*bs).
 * Keys outside [n_sink, pos[t] - n_recent] get score -INFINITY.
 * Writes scores[t][c] and cand_keys[t][c]. q is the full
 * [n][n_head][head_dim] projection; the first n_route heads are used,
 * NVFP4-rounded group-16 on LDS fill. */
int kolibri_score_keys(const float* q, uint32_t n_head,
                       const uint16_t* k_cache, const int32_t* pool_blocks,
                       const int32_t* pos, float* scores, int32_t* cand_keys,
                       uint32_t n, uint32_t n_cand, uint32_t n_kv_head,
                       uint32_t n_route, uint32_t head_dim,
                       uint32_t block_size, uint32_t n_sink, uint32_t n_recent,
                       int use_pool, hipStream_t stream);

/* Prefill key scoring on WMMA tiles of 16 tokens (block_size == 16): same scores and
 * candidate layout as kolibri_score_keys. With a pool, slotmap[token * slot_stride + block]
 * must hold the slot of the block in the token's pool row (kolibri_slotmap_build), n_blk is
 * the number of key blocks (ceil(total keys / 16)). */
int kolibri_slotmap_build(const int32_t* pool_blocks, uint16_t* slotmap, uint32_t n,
                          uint32_t n_pool_blocks, uint32_t stride, hipStream_t stream);
int kolibri_score_keys_wmma(const float* q, uint32_t n_head, const uint16_t* k_cache,
                            const int32_t* pool_blocks, const uint16_t* slotmap,
                            const int32_t* pos, float* scores, int32_t* cand_keys,
                            uint32_t n, uint32_t n_cand, uint32_t n_kv_head,
                            uint32_t n_route, uint32_t head_dim, uint32_t block_size,
                            uint32_t n_sink, uint32_t n_recent, int use_pool,
                            uint32_t n_blk, uint32_t slot_stride, hipStream_t stream);

/* Exact deterministic GPU radix top-k over n rows of count floats.
 * Writes top k indices (0..count-1, or -1 if fewer than k finite scores) to
 * out_idx[t * out_stride + 0..k-1] (out_stride defaults to k if 0).
 * If map_keys != NULL, writes map_keys[t][idx] instead of idx. */
int kolibri_topk_radix(const float* scores, const int32_t* map_keys,
                       int32_t* out_idx, uint32_t n, uint32_t count,
                       uint32_t k, uint32_t out_stride, hipStream_t stream);

/* Append n_sink leading keys [0..min(n_sink-1,pos[t])] and n_recent trailing
 * keys [max(0,pos[t]-n_recent+1)..pos[t]] after the top_k selected keys in
 * attend_keys[n][top_k + n_sink + n_recent]. */
int kolibri_append_always_keys(int32_t* attend_keys, const int32_t* pos,
                               uint32_t n, uint32_t top_k, uint32_t n_sink,
                               uint32_t n_recent, hipStream_t stream);

/* Sparse (dense_mode=0, attending attend_keys[t][0..n_attend)) or dense causal
 * (dense_mode=1, attending 0..pos[t]) GQA over binary16 KV cache. */
int kolibri_sparse_gqa_attention(const float* q, const uint16_t* k_cache,
                                 const uint16_t* v_cache,
                                 const int32_t* attend_keys, uint32_t n_attend,
                                 const int32_t* pos, float scale, float* out,
                                 uint32_t n, uint32_t n_head,
                                 uint32_t n_kv_head, uint32_t head_dim,
                                 int dense_mode, hipStream_t stream);

#ifdef __cplusplus
}
#endif
