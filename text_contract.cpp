#include "text_contract.hpp"

#include <string>

#include "chat_template.hpp"
#include "tool_calls.hpp"

namespace gufo::models::kolibri1 {

const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax() {
  using T = KolibriTokens;
  static const sampling::JsonConstraint::ToolSyntax syntax{
      .open = std::string(T::kCallOpen),
      .name_prefix = "\n{\"name\": \"",
      .name_suffix = "\", \"arguments\": ",
      .repeat_prefix = "",
      .repeat_suffix = "",
      .close = "}\n" + std::string(T::kCallClose),
      .call_separator = "\n",
      .block_close = "",
      .name_delimiters = "\"\\\r\n",
      .values = {},
      .tagged = std::nullopt,
      .reasoning_header = true,
  };
  return syntax;
}

ext::ToolDialect ToolDialect() {
  return {
      .markers = {KolibriTokens::kCallOpen},
      .reasoning_markers = {"<tool_call>\n{\"name\": \""},
      .closers = {KolibriTokens::kCallClose},
      .scan_tool_calls = &ScanKolibriToolCalls,
      .id = std::string(kToolDialectId),
      .syntax = ToolGrammarSyntax(),
  };
}

sampling::TextSamplingDefaults SamplingDefaults() {
  // Official Kolibri 1.1 generation_config.json / GGUF defaults.
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_p = 0.99F;
  values.top_k = 128;
  return {values, values, values};
}

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader&) {
  return SamplingDefaults();
}

}  // namespace gufo::models::kolibri1
