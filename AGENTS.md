# AGENTS.md — kolibri-gufo-extension

## Project Overview

External Gufo source extension (`kolibri1`) for Aleph Alpha Bienenelfe 1.1 / Kolibri 1.1 on AMD `gfx1151` (ROCm 10.x).

## Key Files

- `extension.json`, `extension.cmake`: Gufo extension manifest & CMake targets (`gufo_kolibri1`, `gufo_kolibri1_hip`, `gufo_kolibri1_text`, `kolibri1_eval_probe`, `kolibri1_tests`).
- `kernels/rocm/kolibri_kernels.{h,hip.cpp}`: Core HIP kernels (multi-quant embed, RMSNorm, fused post-norm+add, Kolibri sigmoid router, half-split NeoX RoPE, exact group-16 NVFP4 rounding, KV store, incremental block-mean keys, SWA GQA, 2-level Lightning Indexer block/key scorers, deterministic 4-pass 256-bin GPU radix top-k, sparse/dense GQA).
- `kernels/rocm/kolibri_gemv*.{hpp,hip.cpp}`, `kernels/rocm/kolibri_f16_mm.hip.cpp`: Decode GEMV & FP16 WMMA prefill kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`).
- `runtime/kolibri_{runtime.hpp,model.cpp,forward.cpp}`: GGUF loader, session state management, forward pass, and prompt-lookup verify/rollback.
- `continuation_adapter.{hpp,cpp}`, `runner.{hpp,cpp}`: Gufo `component-cache-v1` adapter and `HipTextModelRunner`.
- `chat_template.{hpp,cpp}`, `tool_calls.{hpp,cpp}`, `text_contract.{hpp,cpp}`: ChatML + `<think>` + JSON `<tool_call>` contract.

## Important Invariants

1. **RoPE**: Half-split NeoX RoPE is applied **only** to the 40 sliding-window layers (`is_swa == true`). The 10 sparse layers are strictly NoPE.
2. **Post-Norm**: Both attention and FFN apply `post_attention_norm` / `post_ffw_norm` **before** the residual add (`RMSNorm(out) + residual`).
3. **Router**: Bias (`exp_probs_b`) is added to raw router logits before top-6 selection; expert weights are `sigmoid(unbiased_logits)` (unnormalized when `expert_weights_norm == false`).
4. **Sparse Attention**: Exact NVFP4 rounding is applied to K/V on the 4 sparse KV source layers (`4, 19, 24, 29`) and to the 12 routing Q heads (`q_route`). `kolibri_append_always_keys` excludes `[0, n_sink)` from the recent range so short positions never duplicate sink keys.
5. **VGPR Spills**: Keep all HIP kernels at `0` VGPR spills on `gfx1151`.
