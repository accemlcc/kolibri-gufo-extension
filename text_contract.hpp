#ifndef KOLIBRI1_TEXT_CONTRACT_HPP_
#define KOLIBRI1_TEXT_CONTRACT_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string_view>

namespace gufo::models::kolibri1 {

inline constexpr std::string_view kToolDialectId = "kolibri1";

[[nodiscard]] const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax();
[[nodiscard]] ext::ToolDialect ToolDialect();
[[nodiscard]] sampling::TextSamplingDefaults SamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
ProbeSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_TEXT_CONTRACT_HPP_
