#ifndef KOLIBRI1_CHAT_TEMPLATE_HPP_
#define KOLIBRI1_CHAT_TEMPLATE_HPP_

// Aleph Alpha Kolibri 1.1 / Bienenelfe 1.1 ChatML template rendered in C++,
// matching the GGUF's `tokenizer.chat_template`.

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::kolibri1 {

struct KolibriTokens {
  static constexpr std::string_view kImStart = "<|im_start|>";
  static constexpr std::string_view kImEnd = "<|im_end|>";
  static constexpr std::string_view kEndOfText = "<|endoftext|>";
  static constexpr std::string_view kThinkOpen = "<think>";
  static constexpr std::string_view kThinkClose = "</think>";
  static constexpr std::string_view kCallOpen = "<tool_call>";
  static constexpr std::string_view kCallClose = "</tool_call>";
  static constexpr std::string_view kResponseOpen = "<tool_response>";
  static constexpr std::string_view kResponseClose = "</tool_response>";
};

/// A byte range of a rendered prompt holding request text. Control-token
/// spellings inside these spans stay plain text, never control tokens.
struct ContentSpan {
  std::size_t offset = 0;
  std::size_t size = 0;
};

[[nodiscard]] std::string RenderChat(
    const ext::ChatRequest& request,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::size_t* stable_prefix_bytes = nullptr);

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_CHAT_TEMPLATE_HPP_
