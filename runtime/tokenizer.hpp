#ifndef KOLIBRI1_RUNTIME_TOKENIZER_HPP_
#define KOLIBRI1_RUNTIME_TOKENIZER_HPP_

// Byte-level GPT-2 BPE tokenizer for Kolibri 1.1 (`tokenizer.ggml.pre =
// qwen2`). Uses the Qwen2/Bailing single-digit Unicode pretokenizer
// (`'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}|...`) via ICU.

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "chat_template.hpp"

namespace gufo::models::kolibri1 {

class Tokenizer {
 public:
  [[nodiscard]] static std::unique_ptr<Tokenizer> Load(
      const core::GgufReader& reader, std::string* error);

  /// Plain text: special-token spellings are tokenized as ordinary text.
  [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text) const;

  /// Rendered chat: every control or user-defined token spelling becomes its
  /// id (longest match); text between is plain. Spellings overlapping any
  /// `literal` ContentSpan stay literal text.
  [[nodiscard]] std::vector<std::int32_t> EncodeWithSpecials(
      std::string_view text, std::span<const ContentSpan> literal = {},
      std::size_t base = 0) const;

  /// Counts how many of EncodeWithSpecials(text, literal, base)'s tokens encode
  /// text[0, cut) when `cut` falls on a special-token boundary outside
  /// `literal`. Encodes only the shorter half.
  [[nodiscard]] std::size_t TokensBefore(
      std::string_view text, std::size_t cut, std::size_t total,
      std::span<const ContentSpan> literal = {}, std::size_t base = 0) const;

  /// Bytes of one token; special tokens decode to their literal spelling.
  [[nodiscard]] std::string Decode(std::int32_t token) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;

  [[nodiscard]] std::int32_t Find(std::string_view spelling) const;
  [[nodiscard]] bool IsSpecial(std::int32_t token) const;
  [[nodiscard]] std::int32_t size() const {
    return static_cast<std::int32_t>(tokens_.size());
  }
  [[nodiscard]] std::int32_t bos() const { return bos_; }
  [[nodiscard]] std::int32_t eos() const { return eos_; }
  [[nodiscard]] std::int32_t pad() const { return pad_; }

 private:
  Tokenizer() = default;
  void EncodePlain(std::string_view text,
                   std::vector<std::int32_t>* out) const;
  void EmitPiece(std::string_view piece, std::vector<std::int32_t>* out) const;

  std::vector<std::string> tokens_;
  std::vector<bool> special_;
  std::unordered_map<std::string_view, std::int32_t> token_to_id_;
  std::unordered_map<std::string, std::int32_t> merge_rank_;
  // Special spellings indexed by first byte, longest first.
  std::vector<std::vector<std::int32_t>> specials_by_byte_;
  std::int32_t bos_ = -1;
  std::int32_t eos_ = -1;
  std::int32_t pad_ = -1;
};

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_RUNTIME_TOKENIZER_HPP_
