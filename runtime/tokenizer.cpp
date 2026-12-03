#include "runtime/tokenizer.hpp"

#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace gufo::models::kolibri1 {
namespace {

constexpr std::int64_t kTypeControl = 3;
constexpr std::int64_t kTypeUserDefined = 4;

bool GptPrintable(std::uint32_t b) noexcept {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
         (b >= 174 && b <= 255);
}

std::uint32_t ByteToCodepoint(std::uint8_t b) noexcept {
  static const auto kTable = [] {
    std::array<std::uint32_t, 256> t{};
    std::uint32_t n = 0;
    for (std::uint32_t x = 0; x < 256; ++x) {
      if (GptPrintable(x)) {
        t[x] = x;
      } else {
        t[x] = 256 + n++;
      }
    }
    return t;
  }();
  return kTable[b];
}

int CodepointToByte(std::uint32_t cp) noexcept {
  if (cp < 256 && GptPrintable(cp)) return static_cast<int>(cp);
  if (cp >= 256 && cp < 512) {
    static const auto kRev = [] {
      std::array<int, 256> r{};
      r.fill(-1);
      std::uint32_t n = 0;
      for (std::uint32_t b = 0; b < 256; ++b) {
        if (!GptPrintable(b)) r[n++] = static_cast<int>(b);
      }
      return r;
    }();
    return kRev[cp - 256];
  }
  return -1;
}

void Utf8Put(std::string* out, std::uint32_t cp) {
  if (cp <= 0x7f) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp <= 0xffff) {
    out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

struct Utf8Cp {
  UChar32 cp{0};
  std::size_t len{1};
};

Utf8Cp DecodeUtf8(std::string_view s, std::size_t pos) noexcept {
  const auto c0 = static_cast<std::uint8_t>(s[pos]);
  if (c0 < 0x80U) return {static_cast<UChar32>(c0), 1};
  std::size_t n = 1;
  UChar32 cp = c0;
  if ((c0 & 0xe0U) == 0xc0U) {
    n = 2;
    cp = static_cast<UChar32>(c0 & 0x1fU);
  } else if ((c0 & 0xf0U) == 0xe0U) {
    n = 3;
    cp = static_cast<UChar32>(c0 & 0x0fU);
  } else if ((c0 & 0xf8U) == 0xf0U) {
    n = 4;
    cp = static_cast<UChar32>(c0 & 0x07U);
  } else {
    return {static_cast<UChar32>(c0), 1};
  }
  if (pos + n > s.size()) return {static_cast<UChar32>(c0), 1};
  for (std::size_t i = 1; i < n; ++i) {
    const auto b = static_cast<std::uint8_t>(s[pos + i]);
    if ((b & 0xc0U) != 0x80U) return {static_cast<UChar32>(c0), 1};
    cp = static_cast<UChar32>((cp << 6U) | (b & 0x3fU));
  }
  return {cp, n};
}

bool IsLetter(UChar32 cp) noexcept {
  return (U_GET_GC_MASK(cp) & U_GC_L_MASK) != 0;
}

bool IsNumber(UChar32 cp) noexcept {
  const auto cat = static_cast<UCharCategory>(u_charType(cp));
  return cat == U_DECIMAL_DIGIT_NUMBER || cat == U_LETTER_NUMBER ||
         cat == U_OTHER_NUMBER;
}

bool IsWhitespace(UChar32 cp) noexcept { return u_isUWhiteSpace(cp) != 0; }

bool IsNewline(UChar32 cp) noexcept { return cp == '\r' || cp == '\n'; }

// Matches `'(?i:[sdmt]|ll|ve|re)`.
std::size_t ContractionEnd(std::string_view text, std::size_t pos) noexcept {
  if (text[pos] != '\'') return pos;
  constexpr std::array<std::string_view, 7> kSuffixes = {"s", "t", "re", "ve",
                                                         "m", "ll", "d"};
  for (const std::string_view suffix : kSuffixes) {
    std::size_t end = pos + 1;
    bool ok = true;
    for (const char ch : suffix) {
      if (end >= text.size()) {
        ok = false;
        break;
      }
      const Utf8Cp next = DecodeUtf8(text, end);
      if (u_foldCase(next.cp, U_FOLD_CASE_DEFAULT) != ch) {
        ok = false;
        break;
      }
      end += next.len;
    }
    if (ok) return end;
  }
  return pos;
}

// BailingMoE2 / Qwen2 single-digit pretokenizer regex:
//   '(?i:[sdmt]|ll|ve|re)
//   | [^\r\n\p{L}\p{N}]?+\p{L}+
//   | \p{N}
//   |  ?[^\s\p{L}\p{N}]++[\r\n]*
//   | \s*[\r\n]
//   | \s+(?!\S)
//   | \s+
std::size_t BailingPieceEnd(std::string_view text, std::size_t offset) noexcept {
  if (const std::size_t c = ContractionEnd(text, offset); c != offset) {
    return c;
  }

  const Utf8Cp first = DecodeUtf8(text, offset);
  if (IsLetter(first.cp)) {
    std::size_t end = offset + first.len;
    while (end < text.size()) {
      const Utf8Cp next = DecodeUtf8(text, end);
      if (!IsLetter(next.cp)) break;
      end += next.len;
    }
    return end;
  }

  if (!IsNewline(first.cp) && !IsLetter(first.cp) && !IsNumber(first.cp) &&
      offset + first.len < text.size()) {
    const Utf8Cp next = DecodeUtf8(text, offset + first.len);
    if (IsLetter(next.cp)) {
      std::size_t end = offset + first.len + next.len;
      while (end < text.size()) {
        const Utf8Cp ch = DecodeUtf8(text, end);
        if (!IsLetter(ch.cp)) break;
        end += ch.len;
      }
      return end;
    }
  }

  if (IsNumber(first.cp)) {
    return offset + first.len;
  }

  std::size_t punct_start = offset;
  if (first.cp == ' ' && offset + first.len < text.size()) {
    const Utf8Cp next = DecodeUtf8(text, offset + first.len);
    if (!IsWhitespace(next.cp) && !IsLetter(next.cp) && !IsNumber(next.cp)) {
      punct_start += first.len;
    }
  }
  const Utf8Cp punct = DecodeUtf8(text, punct_start);
  if (!IsWhitespace(punct.cp) && !IsLetter(punct.cp) && !IsNumber(punct.cp)) {
    std::size_t end = punct_start;
    while (end < text.size()) {
      const Utf8Cp next = DecodeUtf8(text, end);
      if (IsWhitespace(next.cp) || IsLetter(next.cp) || IsNumber(next.cp)) {
        break;
      }
      end += next.len;
    }
    while (end < text.size()) {
      const Utf8Cp next = DecodeUtf8(text, end);
      if (!IsNewline(next.cp)) break;
      end += next.len;
    }
    return end;
  }

  if (IsWhitespace(first.cp)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8Cp next = DecodeUtf8(text, end);
      if (!IsWhitespace(next.cp)) break;
      last_start = end;
      end += next.len;
      if (IsNewline(next.cp)) last_newline_end = end;
    }
    if (last_newline_end > offset) {
      return last_newline_end;
    }
    if (end < text.size() && last_start > offset) {
      return last_start;
    }
    return end;
  }

  return offset + first.len;
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::Load(const core::GgufReader& reader,
                                           std::string* error) {
  std::unique_ptr<Tokenizer> t(new Tokenizer());
  const auto model = reader.GetMetadataString("tokenizer.ggml.model");
  if (model.value_or("") != "gpt2") {
    if (error) *error = "kolibri1: expected a gpt2 (byte-level BPE) tokenizer";
    return nullptr;
  }
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  const auto merges = reader.GetMetadataStringArray("tokenizer.ggml.merges");
  if (tokens.empty() || merges.empty() || tokens.size() > INT32_MAX) {
    if (error) *error = "kolibri1: GGUF tokenizer tables are missing";
    return nullptr;
  }
  std::vector<std::int64_t> types;
  if (const auto* v = reader.FindMetadata("tokenizer.ggml.token_type")) {
    if (const auto* s = std::get_if<std::vector<std::int64_t>>(&v->value)) {
      types = *s;
    } else if (const auto* u =
                   std::get_if<std::vector<std::uint64_t>>(&v->value)) {
      types.reserve(u->size());
      for (const auto x : *u) types.push_back(static_cast<std::int64_t>(x));
    }
  }
  t->tokens_.assign(tokens.begin(), tokens.end());
  t->special_.assign(t->tokens_.size(), false);
  t->token_to_id_.reserve(t->tokens_.size());
  t->specials_by_byte_.resize(256);
  for (std::size_t i = 0; i < t->tokens_.size(); ++i) {
    const auto id = static_cast<std::int32_t>(i);
    t->token_to_id_.emplace(t->tokens_[i], id);
    const bool is_special =
        i < types.size() &&
        (types[i] == kTypeControl || types[i] == kTypeUserDefined);
    if (is_special && !t->tokens_[i].empty()) {
      t->special_[i] = true;
      t->specials_by_byte_[static_cast<std::uint8_t>(t->tokens_[i][0])]
          .push_back(id);
    }
  }
  for (auto& list : t->specials_by_byte_) {
    std::stable_sort(list.begin(), list.end(),
                     [&](std::int32_t a, std::int32_t b) {
                       return t->tokens_[a].size() > t->tokens_[b].size();
                     });
  }
  t->merge_rank_.reserve(merges.size());
  std::int32_t rank = 0;
  for (const auto m : merges) t->merge_rank_.emplace(std::string(m), rank++);
  t->bos_ = static_cast<std::int32_t>(
      reader.GetMetadataUint32("tokenizer.ggml.bos_token_id") ? static_cast<std::int32_t>(*reader.GetMetadataUint32("tokenizer.ggml.bos_token_id")) : -1);
  t->eos_ = static_cast<std::int32_t>(
      reader.GetMetadataUint32("tokenizer.ggml.eos_token_id").value_or(127906));
  t->pad_ = static_cast<std::int32_t>(
      reader.GetMetadataUint32("tokenizer.ggml.padding_token_id")
          .value_or(127901));
  return t;
}

std::int32_t Tokenizer::Find(std::string_view spelling) const {
  const auto it = token_to_id_.find(spelling);
  return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::IsSpecial(std::int32_t token) const {
  return token >= 0 && token < size() &&
         special_[static_cast<std::size_t>(token)];
}

std::string Tokenizer::Decode(std::int32_t token) const {
  if (token < 0 || token >= size()) return {};
  const std::string& s = tokens_[static_cast<std::size_t>(token)];
  if (special_[static_cast<std::size_t>(token)]) return s;
  std::string out;
  out.reserve(s.size());
  std::size_t pos = 0;
  while (pos < s.size()) {
    const Utf8Cp cp = DecodeUtf8(s, pos);
    pos += cp.len;
    const int b = CodepointToByte(static_cast<std::uint32_t>(cp.cp));
    if (b >= 0) out.push_back(static_cast<char>(b));
  }
  return out;
}

std::string Tokenizer::Decode(std::span<const std::int32_t> tokens) const {
  std::string out;
  for (const std::int32_t id : tokens) out += Decode(id);
  return out;
}

void Tokenizer::EmitPiece(std::string_view piece,
                          std::vector<std::int32_t>* out) const {
  std::string encoded;
  encoded.reserve(piece.size() * 2);
  for (const char c : piece) {
    Utf8Put(&encoded, ByteToCodepoint(static_cast<std::uint8_t>(c)));
  }
  std::vector<std::string> sym;
  sym.reserve(piece.size());
  for (std::size_t off = 0; off < encoded.size();) {
    const Utf8Cp cp = DecodeUtf8(encoded, off);
    sym.emplace_back(encoded.substr(off, cp.len));
    off += cp.len;
  }
  std::string key;
  while (sym.size() >= 2) {
    int best = -1;
    std::int32_t best_rank = INT32_MAX;
    for (std::size_t i = 0; i + 1 < sym.size(); ++i) {
      key.assign(sym[i]).append(" ").append(sym[i + 1]);
      const auto it = merge_rank_.find(key);
      if (it != merge_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best = static_cast<int>(i);
      }
    }
    if (best < 0) break;
    sym[static_cast<std::size_t>(best)] +=
        sym[static_cast<std::size_t>(best) + 1];
    sym.erase(sym.begin() + best + 1);
  }
  for (const auto& s : sym) {
    const auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) {
      out->push_back(it->second);
      continue;
    }
    for (std::size_t off = 0; off < s.size();) {
      const Utf8Cp cp = DecodeUtf8(s, off);
      const auto byte_it = token_to_id_.find(std::string_view(s).substr(off, cp.len));
      if (byte_it != token_to_id_.end()) out->push_back(byte_it->second);
      off += cp.len;
    }
  }
}

void Tokenizer::EncodePlain(std::string_view text,
                            std::vector<std::int32_t>* out) const {
  std::size_t pos = 0;
  std::unordered_map<std::string_view, std::vector<std::int32_t>> memo;
  while (pos < text.size()) {
    std::size_t end = BailingPieceEnd(text, pos);
    if (end <= pos) end = pos + DecodeUtf8(text, pos).len;
    const std::string_view piece = text.substr(pos, end - pos);
    pos = end;
    const bool memoize = piece.size() > 1 && piece.size() <= 64;
    if (memoize) {
      const auto found = memo.find(piece);
      if (found != memo.end()) {
        out->insert(out->end(), found->second.begin(), found->second.end());
        continue;
      }
    }
    const std::size_t first = out->size();
    EmitPiece(piece, out);
    if (memoize && memo.size() < 4096) {
      memo.emplace(
          piece, std::vector<std::int32_t>(out->begin() + first, out->end()));
    }
  }
}

std::vector<std::int32_t> Tokenizer::Encode(std::string_view text) const {
  std::vector<std::int32_t> out;
  EncodePlain(text, &out);
  return out;
}

std::vector<std::int32_t> Tokenizer::EncodeWithSpecials(
    std::string_view text, std::span<const ContentSpan> literal,
    std::size_t base) const {
  std::vector<std::int32_t> out;
  std::size_t span = 0;
  std::size_t p = 0;
  std::size_t next = 0;
  while (p < text.size()) {
    std::int32_t hit = -1;
    for (const std::int32_t id :
         specials_by_byte_[static_cast<std::uint8_t>(text[p])]) {
      const std::string& s = tokens_[static_cast<std::size_t>(id)];
      if (text.compare(p, s.size(), s) == 0) {
        hit = id;
        break;
      }
    }
    if (hit >= 0) {
      const std::size_t at = base + p;
      while (next < literal.size() &&
             literal[next].offset + literal[next].size <= at) {
        ++next;
      }
      if (next < literal.size() &&
          literal[next].offset <
              at + tokens_[static_cast<std::size_t>(hit)].size()) {
        hit = -1;
      }
    }
    if (hit < 0) {
      ++p;
      continue;
    }
    EncodePlain(text.substr(span, p - span), &out);
    out.push_back(hit);
    p += tokens_[static_cast<std::size_t>(hit)].size();
    span = p;
  }
  EncodePlain(text.substr(span), &out);
  return out;
}

std::size_t Tokenizer::TokensBefore(std::string_view text, std::size_t cut,
                                    std::size_t total,
                                    std::span<const ContentSpan> literal,
                                    std::size_t base) const {
  if (cut < text.size() - cut) {
    return EncodeWithSpecials(text.substr(0, cut), literal, base).size();
  }
  return total -
         std::min(total, EncodeWithSpecials(text.substr(cut), literal,
                                            base + cut)
                             .size());
}

}  // namespace gufo::models::kolibri1
