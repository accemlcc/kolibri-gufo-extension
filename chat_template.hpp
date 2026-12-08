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

/// The model writes the arguments of a tool call in a format that changes from call to call (one line, or indented over
/// several). The client gets them re-formatted, so the history of the next request can only render the call the way the
/// model wrote it if that text was kept: the scanner remembers the raw arguments of every complete call it reads, keyed by
/// name and the canonical JSON of the arguments, and the renderer looks them up. Bounded; a miss (after a restart) renders
/// the canonical form.
void RememberToolArguments(std::string_view name, std::string_view canonical_json,
                           std::string_view raw);
[[nodiscard]] bool RecallToolArguments(std::string_view name, std::string_view canonical_json,
                                       std::string* raw);

[[nodiscard]] std::string RenderChat(
    const ext::ChatRequest& request,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::size_t* stable_prefix_bytes = nullptr);

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_CHAT_TEMPLATE_HPP_
