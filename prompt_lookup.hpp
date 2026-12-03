// Prompt lookup for Kolibri 1.1 speculative decoding: copies repeating spans
// from committed tokens with competing-candidate agreement gating.
// Adapted from hy4-gufo-extension / ling32-gufo-extension (UPSTREAM.md).
#ifndef KOLIBRI1_PROMPT_LOOKUP_HPP_
#define KOLIBRI1_PROMPT_LOOKUP_HPP_

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace gufo::models::kolibri1::lookup {

template <typename TokenId = std::int32_t>
class PromptLookup {
 public:
  static constexpr std::size_t kKeyTokens = 3;
  static constexpr std::size_t kMinMatch = 12;
  static constexpr std::size_t kSampledMinMatch = 24;
  static constexpr std::size_t kMaxMatch = 64;
  static constexpr std::size_t kMaxCandidates = 16;
  static constexpr std::size_t kResumeMinMatch = 5;
  static constexpr std::size_t kResumeWindow = 512;
  static constexpr std::size_t kResumeBack = 8;

  struct Match {
    std::size_t start{0};
    std::size_t length{0};
  };

  void Clear() {
    ClearIndex();
    request_start_ = kNoResume;
  }

  void BeginRequest() {
    resume_ = kNoResume;
    request_start_ = kNoResume;
  }

  [[nodiscard]] bool Step(std::size_t position) {
    if (request_start_ != kNoResume) return true;
    request_start_ = position;
    return false;
  }

  void Observe(std::size_t start, std::size_t proposed, std::size_t accepted) {
    resume_ = 2 * accepted < proposed ? kNoResume : start + accepted;
  }

  void Extend(std::span<const TokenId> committed, bool prompt_only = false) {
    if (prompt_only && request_start_ != kNoResume) {
      committed = committed.first(std::min(committed.size(), request_start_));
    }
    if (committed.size() < prev_.size() ||
        (!prev_.empty() && committed[prev_.size() - 1] != last_)) {
      ClearIndex();
    }
    for (std::size_t end = prev_.size(); end < committed.size(); ++end) {
      std::uint32_t previous = kNone;
      if (end >= kKeyTokens) {
        previous =
            head_.Exchange(Key(committed.subspan(end - kKeyTokens, kKeyTokens)),
                           static_cast<std::uint32_t>(end));
      }
      prev_.push_back(previous);
    }
    if (!prev_.empty()) last_ = committed[prev_.size() - 1];
  }

  [[nodiscard]] Match Find(std::span<const TokenId> committed,
                           std::span<const TokenId> tail,
                           std::size_t minimum = kMinMatch,
                           bool require_resume = false,
                           std::size_t* agreed = nullptr) const {
    const std::size_t context = committed.size() + tail.size();
    const std::size_t available =
        request_start_ == kNoResume
            ? context
            : context - std::min(context, request_start_);
    const std::size_t max_match = std::min(kMaxMatch, available);
    if (max_match < kKeyTokens ||
        (require_resume && (resume_ == kNoResume || max_match < minimum))) {
      return {};
    }
    const auto at = [&](std::size_t i) {
      return i < committed.size() ? committed[i] : tail[i - committed.size()];
    };
    TokenId key_tokens[kKeyTokens];
    for (std::size_t i = 0; i < kKeyTokens; ++i) {
      key_tokens[i] = at(context - kKeyTokens + i);
    }
    Match best{};
    Match candidates[kMaxCandidates];
    std::size_t candidate_count = 0;
    std::uint32_t end = head_.Find(Key(std::span<const TokenId>(key_tokens)));
    for (std::size_t n = 0; n < kMaxCandidates && end != kNone; ++n) {
      std::size_t length = kKeyTokens;
      while (length < max_match && end > length &&
             committed[end - length - 1] == at(context - length - 1)) {
        ++length;
      }
      const bool resumes = resume_ != kNoResume &&
                           end + kResumeBack >= resume_ &&
                           end <= resume_ + kResumeWindow;
      const bool allowed =
          require_resume
              ? resumes && length >= minimum
              : length >= minimum || (resumes && length >= kResumeMinMatch);
      if (end < prev_.size()) {
        candidates[candidate_count++] = {end, length};
        if (length > best.length && allowed) best = {end, length};
      }
      end = prev_[end];
    }
    if (agreed != nullptr && best.length != 0) {
      std::size_t same = prev_.size() - best.start;
      for (std::size_t i = 0; i < candidate_count; ++i) {
        const Match& other = candidates[i];
        if (other.start == best.start || 2 * other.length < best.length) {
          continue;
        }
        std::size_t k = 0;
        while (k < same && other.start + k < prev_.size() &&
               committed[other.start + k] == committed[best.start + k]) {
          ++k;
        }
        same = k;
      }
      *agreed = same;
    }
    return best;
  }

 private:
  void ClearIndex() {
    head_.Clear();
    prev_.clear();
    resume_ = kNoResume;
  }

  static constexpr std::uint32_t kNone =
      std::numeric_limits<std::uint32_t>::max();
  static constexpr std::size_t kNoResume =
      std::numeric_limits<std::size_t>::max();

  class Heads {
   public:
    std::uint32_t Exchange(std::uint64_t key, std::uint32_t value) {
      if (2 * (size_ + 1) > keys_.size()) Grow();
      std::size_t i = Slot(key);
      while (keys_[i] != kEmpty && keys_[i] != key) {
        i = (i + 1) & (keys_.size() - 1);
      }
      if (keys_[i] == kEmpty) {
        keys_[i] = key;
        ++size_;
        values_[i] = value;
        return kNone;
      }
      const std::uint32_t previous = values_[i];
      values_[i] = value;
      return previous;
    }

    [[nodiscard]] std::uint32_t Find(std::uint64_t key) const {
      if (size_ == 0) return kNone;
      for (std::size_t i = Slot(key);; i = (i + 1) & (keys_.size() - 1)) {
        if (keys_[i] == key) return values_[i];
        if (keys_[i] == kEmpty) return kNone;
      }
    }

    void Clear() {
      if (size_ != 0) {
        std::fill(keys_.begin(), keys_.end(), kEmpty);
        size_ = 0;
      }
    }

   private:
    static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};

    [[nodiscard]] std::size_t Slot(std::uint64_t key) const {
      return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
    }

    void Grow() {
      const std::size_t capacity = keys_.empty() ? 1024 : 2 * keys_.size();
      std::vector<std::uint64_t> keys(capacity, kEmpty);
      std::vector<std::uint32_t> values(capacity);
      keys.swap(keys_);
      values.swap(values_);
      shift_ = 64;
      for (std::size_t c = capacity; c > 1; c >>= 1) --shift_;
      size_ = 0;
      for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != kEmpty) {
          std::size_t j = Slot(keys[i]);
          while (keys_[j] != kEmpty) j = (j + 1) & (keys_.size() - 1);
          keys_[j] = keys[i];
          values_[j] = values[i];
          ++size_;
        }
      }
    }

    std::vector<std::uint64_t> keys_;
    std::vector<std::uint32_t> values_;
    std::size_t size_{0};
    unsigned shift_{64};
  };

  static std::uint64_t Key(std::span<const TokenId> tokens) {
    std::uint64_t key = 0;
    for (const auto t : tokens) {
      key = (key << 21) |
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t)) &
             0x1FFFFF);
    }
    return key;
  }

  Heads head_;
  std::vector<std::uint32_t> prev_;
  TokenId last_{0};
  std::size_t resume_{kNoResume};
  std::size_t request_start_{kNoResume};
};

}  // namespace gufo::models::kolibri1::lookup

#endif  // KOLIBRI1_PROMPT_LOOKUP_HPP_
