#ifndef KOLIBRI1_TOOL_CALLS_HPP_
#define KOLIBRI1_TOOL_CALLS_HPP_

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::kolibri1 {

/// Scans Kolibri 1.1 JSON tool calls:
///   <tool_call>
///   {"name": "...", "arguments": {...}}
///   </tool_call>
void ScanKolibriToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_TOOL_CALLS_HPP_
