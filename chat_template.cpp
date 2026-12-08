#include "chat_template.hpp"

#include <cstddef>
#include <list>
#include <mutex>
#include <unordered_map>
#include <gufo/ext/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::kolibri1 {
namespace {

using ext::ChatMessage;
using ext::ChatRole;
using T = KolibriTokens;

std::string_view StripNewlines(std::string_view v) {
  while (!v.empty() && v.front() == '\n') v.remove_prefix(1);
  while (!v.empty() && v.back() == '\n') v.remove_suffix(1);
  return v;
}

std::string_view LstripNewlines(std::string_view v) {
  while (!v.empty() && v.front() == '\n') v.remove_prefix(1);
  return v;
}

std::string_view RstripNewlines(std::string_view v) {
  while (!v.empty() && v.back() == '\n') v.remove_suffix(1);
  return v;
}

std::string_view TrimAscii(std::string_view v) {
  auto is_ws = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  };
  while (!v.empty() && is_ws(v.front())) v.remove_prefix(1);
  while (!v.empty() && is_ws(v.back())) v.remove_suffix(1);
  return v;
}

std::string ToolJson(const ext::ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    return json::parse(tool.definition_json)
        .tojson(json::Value::Numbers::kAsParsed);
  }
  json::Value fn = json::Value::object();
  fn["name"] = tool.name;
  if (!tool.description.empty()) fn["description"] = tool.description;
  fn["parameters"] =
      json::parse(tool.parameters_json.empty() ? "{}" : tool.parameters_json);
  json::Value wrapper = json::Value::object();
  wrapper["type"] = "function";
  wrapper["function"] = std::move(fn);
  return wrapper.tojson(json::Value::Numbers::kAsParsed);
}

std::mutex g_memo_mu;
std::unordered_map<std::string, std::list<std::pair<std::string, std::string>>::iterator> g_memo_index;
std::list<std::pair<std::string, std::string>> g_memo_lru;  // newest first: key, raw arguments
std::size_t g_memo_bytes = 0;
constexpr std::size_t kMemoMaxBytes = 64u << 20;
constexpr std::size_t kMemoMaxEntries = 8192;

std::string MemoKey(std::string_view name, std::string_view canonical_json) {
  std::string key(name);
  key += '\x1f';
  key += canonical_json;
  return key;
}

std::string Recalled(const std::string& name, const json::Value& obj) {
  std::string canonical = obj.tojson(json::Value::Numbers::kAsParsed);
  std::string raw;
  if (RecallToolArguments(name, canonical, &raw)) return raw;
  return canonical;
}

std::string ToolArgumentsJson(const ChatMessage::ToolCall& call) {
  if (call.partial_arguments.has_value() && !call.partial_arguments->empty()) {
    try {
      return Recalled(call.name, json::parse(*call.partial_arguments));
    } catch (...) {
      return *call.partial_arguments;
    }
  }
  json::Value obj = json::Value::object();
  for (const auto& arg : call.arguments) {
    if (arg.is_string) {
      obj[arg.name] = arg.value;
    } else {
      try {
        obj[arg.name] = json::parse(arg.value);
      } catch (...) {
        obj[arg.name] = arg.value;
      }
    }
  }
  return Recalled(call.name, obj);
}

class Writer {
 public:
  explicit Writer(std::vector<ContentSpan>* spans) : spans_(spans) {}

  void Markup(std::string_view text) { out_ += text; }

  void Text(std::string_view text) {
    if (text.empty()) return;
    if (spans_ != nullptr) {
      if (!spans_->empty() &&
          spans_->back().offset + spans_->back().size == out_.size()) {
        spans_->back().size += text.size();
      } else {
        spans_->push_back({out_.size(), text.size()});
      }
    }
    out_ += text;
  }

  std::string& str() { return out_; }

 private:
  std::string out_;
  std::vector<ContentSpan>* spans_;
};

bool IsToolResponseUserMessage(const ChatMessage& m) {
  const std::string full = m.content + m.framing_suffix;
  return full.starts_with(T::kResponseOpen) &&
         full.ends_with(T::kResponseClose);
}

std::string_view ReasoningSentence(const ReasoningOptions& r,
                                   bool* thinking_disabled) {
  constexpr std::string_view kNone =
      "Reasoning is disabled. Proceed straight to answering according to the "
      "user's instructions.";
  constexpr std::string_view kLow =
      "Reasoning effort is set to low. Think briefly through only the "
      "essential steps in the user's language, then proceed directly to the "
      "answer.";
  constexpr std::string_view kMedium =
      "Reasoning effort is set to medium. Think through the task methodically "
      "in the user's language, check key assumptions, and provide a "
      "well-supported answer.";
  constexpr std::string_view kHigh =
      "Reasoning effort is set to high. Think carefully through the task in "
      "the user's language, validate key assumptions, consider plausible "
      "alternatives, and prioritize correctness and clarity.";

  const bool disabled = r.enabled.has_value() && !*r.enabled;
  *thinking_disabled = disabled;
  if (disabled) return kNone;
  if (!r.effort.has_value()) return kHigh;
  switch (*r.effort) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return kLow;
    case ReasoningEffort::kMedium:
      return kMedium;
    case ReasoningEffort::kHigh:
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      return kHigh;
  }
  return kHigh;
}

}  // namespace

void RememberToolArguments(std::string_view name, std::string_view canonical_json,
                           std::string_view raw) {
  if (raw.empty() || raw.size() > (8u << 20)) return;
  const std::string key = MemoKey(name, canonical_json);
  std::lock_guard<std::mutex> lock(g_memo_mu);
  if (auto it = g_memo_index.find(key); it != g_memo_index.end()) {
    g_memo_bytes -= it->second->first.size() + it->second->second.size();
    g_memo_lru.erase(it->second);
    g_memo_index.erase(it);
  }
  g_memo_lru.emplace_front(key, std::string(raw));
  g_memo_index[key] = g_memo_lru.begin();
  g_memo_bytes += key.size() + raw.size();
  while (g_memo_lru.size() > kMemoMaxEntries || g_memo_bytes > kMemoMaxBytes) {
    auto& last = g_memo_lru.back();
    g_memo_bytes -= last.first.size() + last.second.size();
    g_memo_index.erase(last.first);
    g_memo_lru.pop_back();
  }
}

bool RecallToolArguments(std::string_view name, std::string_view canonical_json, std::string* raw) {
  const std::string key = MemoKey(name, canonical_json);
  std::lock_guard<std::mutex> lock(g_memo_mu);
  const auto it = g_memo_index.find(key);
  if (it == g_memo_index.end()) return false;
  *raw = it->second->second;
  return true;
}


std::string RenderChat(const ext::ChatRequest& request,
                       std::vector<ContentSpan>* content_spans,
                       std::size_t* stable_prefix_bytes) {
  const auto& messages = request.messages;
  if (messages.empty()) {
    throw std::invalid_argument("Kolibri 1.1 chat request has no messages");
  }
  for (const auto& m : messages) {
    if (!m.images.empty()) {
      throw std::invalid_argument(
          "Kolibri 1.1 is a text-only model and does not accept image inputs");
    }
  }
  if (content_spans) content_spans->clear();
  Writer w(content_spans);

  std::vector<ext::ChatTool> tools;
  if (request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
    tools = request.tools;
  }
  bool thinking_disabled = false;
  const std::string_view reasoning_sentence =
      ReasoningSentence(request.reasoning, &thinking_disabled);
  const bool preserve_thinking =
      request.reasoning.preserve_thinking.value_or(false);

  const bool has_system =
      messages[0].role == ChatRole::kSystem ||
      messages[0].role == ChatRole::kDeveloper;

  // System block (always emitted because reasoning_sentence is always set).
  w.Markup(T::kImStart);
  w.Markup("system\n");
  if (has_system) {
    w.Text(messages[0].content);
    w.Markup(messages[0].framing_suffix);
    w.Markup("\n\n");
  }
  w.Markup("# Reasoning effort\n\n");
  w.Markup(reasoning_sentence);
  if (!tools.empty()) {
    w.Markup(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the "
        "user query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>");
    for (const auto& tool : tools) {
      w.Markup("\n");
      w.Text(ToolJson(tool));
    }
    w.Markup(
        "\n</tools>\n\nFor each function call, return a json object with "
        "function name and arguments within <tool_call></tool_call> XML "
        "tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
        "<args-json-object>}\n</tool_call>");
  }
  w.Markup(T::kImEnd);
  w.Markup("\n");

  // Locate the last non-tool-response user message (matching the Jinja template).
  std::size_t last_query_index = messages.size() - 1;
  for (std::size_t idx = messages.size(); idx-- > 0;) {
    if (messages[idx].role == ChatRole::kUser &&
        !IsToolResponseUserMessage(messages[idx])) {
      last_query_index = idx;
      break;
    }
  }

  std::optional<std::size_t> stable;

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const ChatMessage& m = messages[i];
    if (m.role == ChatRole::kUser ||
        ((m.role == ChatRole::kSystem || m.role == ChatRole::kDeveloper) &&
         i > 0)) {
      const std::string_view role =
          (m.role == ChatRole::kUser) ? "user" : "system";
      w.Markup(T::kImStart);
      w.Markup(role);
      w.Markup("\n");
      w.Text(m.content);
      w.Markup(m.framing_suffix);
      w.Markup(T::kImEnd);
      w.Markup("\n");
    } else if (m.role == ChatRole::kAssistant) {
      std::string_view content = m.content;
      std::string_view reasoning = m.thought;
      if (reasoning.empty()) {
        const std::size_t close_pos = content.find(T::kThinkClose);
        if (close_pos != std::string_view::npos) {
          std::string_view head = RstripNewlines(content.substr(0, close_pos));
          const std::size_t open_pos = head.rfind(T::kThinkOpen);
          if (open_pos != std::string_view::npos) {
            head = head.substr(open_pos + T::kThinkOpen.size());
          }
          reasoning = LstripNewlines(head);
          content =
              LstripNewlines(content.substr(close_pos + T::kThinkClose.size()));
        }
      }

      const std::size_t msg_start = w.str().size();
      w.Markup(T::kImStart);
      w.Markup("assistant\n");

      const bool emit_think_block =
          (i > last_query_index) || preserve_thinking;
      if (emit_think_block) {
        if (!preserve_thinking && !stable) {
          // A subsequent user turn will drop this assistant's think block.
          stable = msg_start;
        }
        w.Markup(T::kThinkOpen);
        w.Markup("\n");
        if (!TrimAscii(reasoning).empty()) {
          w.Text(StripNewlines(reasoning));
        }
        w.Markup("\n");
        w.Markup(T::kThinkClose);
        w.Markup("\n\n");
      }

      const std::string_view body = LstripNewlines(content);
      w.Text(body);
      w.Markup(m.framing_suffix);

      if (!m.tool_calls.empty()) {
        for (std::size_t c = 0; c < m.tool_calls.size(); ++c) {
          if ((c == 0 && !body.empty()) || c > 0) {
            w.Markup("\n");
          }
          w.Markup(T::kCallOpen);
          w.Markup("\n{\"name\": \"");
          w.Text(m.tool_calls[c].name);
          w.Markup("\", \"arguments\": ");
          w.Text(ToolArgumentsJson(m.tool_calls[c]));
          w.Markup("}\n");
          w.Markup(T::kCallClose);
        }
      }
      w.Markup(T::kImEnd);
      w.Markup("\n");
    } else if (m.role == ChatRole::kTool) {
      if (i == 0 || messages[i - 1].role != ChatRole::kTool) {
        w.Markup(T::kImStart);
        w.Markup("user");
      }
      w.Markup("\n");
      w.Markup(T::kResponseOpen);
      w.Markup("\n");
      w.Text(m.content);
      w.Markup(m.framing_suffix);
      w.Markup("\n");
      w.Markup(T::kResponseClose);
      if (i + 1 == messages.size() || messages[i + 1].role != ChatRole::kTool) {
        w.Markup(T::kImEnd);
        w.Markup("\n");
      }
    }
  }

  // Generation prompt (add_generation_prompt=True).
  if (stable_prefix_bytes) {
    *stable_prefix_bytes = stable.value_or(w.str().size());
  }
  w.Markup(T::kImStart);
  w.Markup("assistant\n");
  if (thinking_disabled) {
    w.Markup(T::kThinkOpen);
    w.Markup("\n\n");
    w.Markup(T::kThinkClose);
    w.Markup("\n\n");
  }
  return std::move(w.str());
}

}  // namespace gufo::models::kolibri1
