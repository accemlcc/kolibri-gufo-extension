#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "text_contract.hpp"
#include "tool_calls.hpp"

using namespace gufo;
using namespace gufo::models::kolibri1;

int main() {
  // 1. Default high reasoning + system + user.
  {
    ext::ChatRequest req;
    req.messages.emplace_back(ext::ChatRole::kSystem,
                              "Du bist ein hilfreicher Assistent.");
    req.messages.emplace_back(ext::ChatRole::kUser, "Was ist 2 + 2?");
    std::vector<ContentSpan> spans;
    std::size_t stable = 0;
    const std::string out = RenderChat(req, &spans, &stable);
    assert(out.find("<|im_start|>system\nDu bist ein hilfreicher Assistent.\n\n"
                    "# Reasoning effort\n\nReasoning effort is set to high.") ==
           0);
    assert(out.find("<|im_start|>user\nWas ist 2 + 2?<|im_end|>\n"
                    "<|im_start|>assistant\n") != std::string::npos);
    assert(out.ends_with("<|im_start|>assistant\n"));
    assert(stable ==
           out.size() - std::string("<|im_start|>assistant\n").size());
  }

  // 2. Reasoning disabled emits empty think block on generation prompt.
  {
    ext::ChatRequest req;
    req.reasoning.enabled = false;
    req.messages.emplace_back(ext::ChatRole::kUser, "Hi");
    const std::string out = RenderChat(req);
    assert(out.find("Reasoning is disabled.") != std::string::npos);
    assert(out.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
  }

  // 3. Tools + tool call + tool response round-trip.
  {
    ext::ChatRequest req;
    req.tools.push_back(
        {.name = "get_weather",
         .description = "Get weather",
         .parameters_json =
             R"({"type":"object","properties":{"city":{"type":"string"}}})",
         .definition_json = ""});
    req.messages.emplace_back(ext::ChatRole::kUser, "Wetter in Zuerich?");
    ext::ChatMessage asst;
    asst.role = ext::ChatRole::kAssistant;
    asst.thought = "Need weather tool.";
    ext::ChatMessage::ToolCall tc;
    tc.id = "call_1";
    tc.name = "get_weather";
    tc.arguments.push_back({"city", "Zuerich", true});
    asst.tool_calls.push_back(std::move(tc));
    req.messages.push_back(std::move(asst));
    ext::ChatMessage tool_msg(ext::ChatRole::kTool, R"({"temp":12})");
    tool_msg.tool_call_id = "call_1";
    req.messages.push_back(std::move(tool_msg));
    const std::string out = RenderChat(req);
    assert(out.find("<tools>\n") != std::string::npos);
    assert(out.find("<think>\nNeed weather tool.\n</think>\n\n<tool_call>\n"
                    "{\"name\": \"get_weather\", \"arguments\": "
                    "{\"city\": \"Zuerich\"}}\n"
                    "</tool_call><|im_end|>\n") != std::string::npos);
    assert(out.find("<|im_start|>user\n<tool_response>\n{\"temp\":12}\n"
                    "</tool_response><|im_end|>\n") != std::string::npos);
  }

  // 4. ScanKolibriToolCalls parser.
  {
    std::vector<ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    const std::string text =
        "Ich schaue nach.\n<tool_call>\n"
        "{\"name\": \"search\", \"arguments\": {\"q\": \"Kolibri 1.1\"}}\n"
        "</tool_call>";
    ScanKolibriToolCalls(text, {}, &calls, &spans, /*partial=*/false);
    assert(calls.size() == 1);
    assert(calls[0].name == "search");
    assert(calls[0].valid && calls[0].complete);
    assert(calls[0].arguments.size() == 1 &&
           calls[0].arguments[0].name == "q" &&
           calls[0].arguments[0].value == "Kolibri 1.1" &&
           calls[0].arguments[0].is_string);
    assert(spans.size() == 1 && spans[0].second == text.size());
  }

  // 5. Sampling defaults.
  {
    const auto d = SamplingDefaults();
    assert(d.thinking_enabled.temperature == 1.0F &&
           d.thinking_enabled.top_p == 0.99F &&
           d.thinking_enabled.top_k == 128);
  }

  std::printf("kolibri1_chat_template_test: all checks passed\n");
  return 0;
}
