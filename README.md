# kolibri-gufo-extension

Native [Gufo](https://github.com/gufo-org/gufo) source extension for **Aleph Alpha Bienenelfe 1.1 / Kolibri 1.1** (`general.architecture = kolibri1`, 75B-A3.44B MoE, 256K context, Apache 2.0) on AMD Strix Halo (`gfx1151`, ROCm 10.x).

## Architecture Implemented

Matches Aleph Alpha's reference specification (`ggml-org/llama.cpp#32891`):

- **50-layer Hybrid Transformer** (`d_model = 2560`, `n_head = 48`, `n_head_kv = 4`, `head_dim = 128`, `n_vocab = 128000`, `context_length = 262144`):
  - **40 Sliding-Window Attention layers** (`n_swa = 513`, half-split NeoX RoPE `base = 10000.0`, FP16 ring KV cache, ~42 MiB total across all 40 layers).
  - **10 Sparse Global NoPE layers** (`4, 9, 14, 19, 24, 29, 34, 39, 44, 49`, no RoPE) sharing **4 NVFP4-rounded KV stores** (`4, 19, 24, 29`, ~2.0 GiB total at full 262K context).
  - **2-Level Lightning Indexer**:
    - Exact group-16 NVFP4 (`E2M1` + `E4M3` scale) rounding matching `ggml_round_nvfp4`.
    - Dense causal GQA fast path for `total_kv <= 2184`.
    - Incremental block-mean key cache (`block_size = 16`) for coarse top-`1024` block selection (`16384`-key candidate pool) on indexer layers (`4, 14, 19, 29`), reused by reindexer layers (`9, 24, 34, 39, 44, 49`).
    - Deterministic 4-pass 256-bin GPU radix top-`2048` selection + `8` sink keys + `128` recent keys (`<= 2184` attended keys total).
  - **Pre-norm + fused Post-norm + Residual** (`attn_norm` / `post_attention_norm`, `ffn_norm` / `post_ffw_norm`, per-head QK RMSNorm).
  - **2 leading dense SwiGLU layers** (`d_ff = 3584`) + **48 MoE layers** (`384` experts, top-`6` sigmoid router with pre-selection bias `exp_probs_b` and unbiased sigmoid weights + 1 shared expert, `d_ff_exp = d_ff_shexp = 512`).
- **Gufo Serving Integration**:
  - Multi-quant `token_embd` (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`, `BF16`, `F32`) + `gfx1151` decode GEMV & FP16 WMMA prefill kernels.
  - ChatML template (`<|im_start|>`, `<|im_end|>`, `<think>...</think>`, JSON `<tool_call>` / `<tool_response>`), prompt-lookup speculative decode, and `component-cache-v1` (zero-copy append-row sparse KV + 42 MiB SWA state, rebuilding block-mean keys on restore).

## Verified Performance (AMD Strix Halo `gfx1151`, `Kolibri-1.1-Q4_K_M.gguf`)

| Benchmark | Prompt Tokens | Prefill (PP) | Decode (TG) | Session State | Result |
|---|---:|---:|---:|---:|---|
| Short Chat (DE) | 57 | 315.2 tok/s | 57.8 tok/s | 104.6 MiB | Coherent German, clean EOS |
| Reasoning (`<think>`) | 71 | 468.7 tok/s | 53.2 tok/s | 104.6 MiB | Exact letter count |
| 32K Needle-in-a-Haystack | 31,429 | 667.3 tok/s | 37.4 tok/s | 299.1 MiB | Exact needle retrieval |
| 128K Needle-in-a-Haystack | 125,954 | 603.1 tok/s | 37.1 tok/s | 1,073.1 MiB | Exact needle retrieval (O(1) decode) |

## Build & Test

Configure inside Gufo's Nix package build shell:

```bash
nix develop /path/to/gufo#packages.x86_64-linux.default -c \
  cmake -S /path/to/gufo -B /path/to/gufo/build/kolibri -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DENGINE_ENABLE_HIP=ON \
    -DGUFO_EXTENSIONS=* -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
    -DGUFO_EXTENSION_DIRS=/path/to/kolibri-gufo-extension

nix develop /path/to/gufo#packages.x86_64-linux.default -c \
  cmake --build /path/to/gufo/build/kolibri --target kolibri1_tests kolibri1_probes gufo

ctest --test-dir /path/to/gufo/build/kolibri -R kolibri1 --output-on-failure
```

## License

MIT (see [LICENSE](LICENSE)). Third-party notices in [UPSTREAM.md](UPSTREAM.md) and [LICENSES/gufo.txt](LICENSES/gufo.txt).
