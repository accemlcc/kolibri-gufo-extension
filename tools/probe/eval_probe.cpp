// End-to-end AR evaluation & benchmark probe for Kolibri 1.1 / Bienenelfe 1.1.
// Usage:
//   kolibri1_eval_probe <model.gguf> [--prompt <text>] [--chat] [--no-think]
//                       [--max-tokens N] [--max-ctx N] [--bench-ctx N]

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "runtime/kolibri_runtime.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::int32_t Argmax(const std::vector<float>& logits) {
  std::int32_t best = 0;
  float best_v = logits.empty() ? 0.0f : logits[0];
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best = static_cast<std::int32_t>(i);
    }
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(
        stderr,
        "Usage: %s <model.gguf> [--prompt <text>] [--chat] [--no-think] "
        "[--max-tokens N] [--max-ctx N] [--bench-ctx N]\n",
        argv[0]);
    return 2;
  }

  const std::string model_path = argv[1];
  std::string prompt;
  bool use_chat = false;
  bool no_think = false;
  std::size_t max_tokens = 128;
  std::uint32_t max_ctx = 8192;
  std::uint32_t bench_ctx = 0;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--prompt" && i + 1 < argc) {
      prompt = argv[++i];
    } else if (arg == "--chat") {
      use_chat = true;
    } else if (arg == "--no-think") {
      no_think = true;
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      max_tokens =
          static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg == "--max-ctx" && i + 1 < argc) {
      max_ctx = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--bench-ctx" && i + 1 < argc) {
      bench_ctx =
          static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }
  }
  if (bench_ctx > 0 && max_ctx < bench_ctx + max_tokens + 64) {
    max_ctx = bench_ctx + static_cast<std::uint32_t>(max_tokens) + 64;
  }

  const auto t0 = Clock::now();
  std::string err;
  auto model = gufo::models::kolibri1::Model::Load(model_path, &err);
  if (!model) {
    std::fprintf(stderr, "Model::Load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s = SecondsSince(t0);
  const auto& cfg = model->config();
  std::printf(
      "Loaded Kolibri 1.1: %.2f GiB weights in %.2fs (layers=%u: %u SWA + %u "
      "sparse [%u KV sources], experts=%u top-%u, indexer_top_k=%u)\n",
      static_cast<double>(model->weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
      load_s, cfg.n_layer, cfg.n_swa_layers, cfg.n_sparse_layers,
      cfg.n_sparse_kv_sources, cfg.n_expert, cfg.n_expert_used,
      cfg.indexer_top_k);

  auto session =
      gufo::models::kolibri1::Session::Create(*model, max_ctx, &err);
  if (!session) {
    std::fprintf(stderr, "Session::Create failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("Session state allocated: %.1f MiB (max_ctx=%u)\n",
              static_cast<double>(session->state_bytes()) / (1024.0 * 1024.0),
              max_ctx);

  std::vector<std::int32_t> toks;
  if (bench_ctx > 0) {
    // Needle-in-a-haystack long-context benchmark!
    const std::string needle =
        "Geheime Projektnummer fuer Bienenelfe: KLB-7492-ALP. ";
    const std::string filler =
        "Dies ist ein allgemeiner Absatz ueber europaeische Forschung, "
        "Softwarearchitektur, offene Standards und effiziente Sprachmodelle "
        "auf moderner Hardware. ";
    const auto needle_toks = model->tokenizer().Encode(needle);
    const auto filler_toks = model->tokenizer().Encode(filler);

    gufo::ext::ChatRequest req;
    req.reasoning.enabled = false;
    std::string body;
    // Build approx bench_ctx tokens with needle placed in the middle
    const std::size_t target_fillers =
        bench_ctx > 200 ? (bench_ctx - 150) / std::max<std::size_t>(filler_toks.size(), 1) : 10;
    body.reserve(target_fillers * filler.size() + 512);
    for (std::size_t i = 0; i < target_fillers; ++i) {
      if (i == target_fillers / 2) body += needle;
      body += filler;
    }
    body += "\nFrage: Wie lautet die geheime Projektnummer fuer Bienenelfe? "
            "Antworte kurz mit der exakten Nummer.";
    req.messages.emplace_back(gufo::ext::ChatRole::kUser, body);
    std::vector<gufo::models::kolibri1::ContentSpan> spans;
    const std::string rendered = gufo::models::kolibri1::RenderChat(req, &spans);
    toks = model->tokenizer().EncodeWithSpecials(rendered, spans);
  } else {
    if (prompt.empty()) {
      prompt = "Die Hauptstadt von Deutschland ist";
    }
    if (use_chat) {
      gufo::ext::ChatRequest req;
      if (no_think) req.reasoning.enabled = false;
      req.messages.emplace_back(gufo::ext::ChatRole::kUser, prompt);
      std::vector<gufo::models::kolibri1::ContentSpan> spans;
      const std::string rendered =
          gufo::models::kolibri1::RenderChat(req, &spans);
      toks = model->tokenizer().EncodeWithSpecials(rendered, spans);
    } else {
      toks = model->tokenizer().EncodeWithSpecials(prompt);
    }
  }

  std::vector<float> logits;
  const auto t_pp0 = Clock::now();
  if (!session->Evaluate(toks, &logits, &err)) {
    std::fprintf(stderr, "Evaluate failed: %s\n", err.c_str());
    return 1;
  }
  const double pp_s = SecondsSince(t_pp0);
  std::int32_t next_tok = Argmax(logits);
  std::vector<std::int32_t> out = {next_tok};

  const std::int32_t eos = model->tokenizer().eos();
  const auto t_tg0 = Clock::now();
  for (std::size_t step = 1; step < max_tokens; ++step) {
    if (next_tok == eos) break;
    if (!session->Step(next_tok, &logits, &next_tok, &err)) {
      std::fprintf(stderr, "Step failed: %s\n", err.c_str());
      return 1;
    }
    out.push_back(next_tok);
  }
  const double tg_s = SecondsSince(t_tg0);
  const std::size_t decode_steps = out.size() > 1 ? out.size() - 1 : 0;
  std::printf("pp=%.1f tok/s (%zu tok in %.3fs) | tg=%.1f tok/s (%zu tok in "
              "%.3fs)\nOutput:\n%s\n",
              static_cast<double>(toks.size()) / std::max(pp_s, 1e-6),
              toks.size(), pp_s,
              decode_steps > 0
                  ? static_cast<double>(decode_steps) / std::max(tg_s, 1e-6)
                  : 0.0,
              decode_steps, tg_s, model->tokenizer().Decode(out).c_str());
  return 0;
}
