#include "tool_calls.hpp"

#include <gufo/ext/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "chat_template.hpp"

namespace gufo::models::kolibri1 {
namespace {

std::string_view TrimWs(std::string_view v) {
  while (!v.empty() && (v.front() == ' ' || v.front() == '\t' ||
                        v.front() == '\n' || v.front() == '\r')) {
    v.remove_prefix(1);
  }
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t' ||
                        v.back() == '\n' || v.back() == '\r')) {
    v.remove_suffix(1);
  }
  return v;
}

bool ParseJsonToolCall(std::string_view body, bool complete,
                       ext::ScannedToolCall* out) {
  try {
    const auto obj = json::parse(body);
    if (!obj.is_object()) return false;
    const auto* name = obj.find("name");
    if (!name || !name->is_string() || name->str().empty()) return false;

    ext::ScannedToolCall call;
    call.name = name->str();
    call.complete = complete;
    call.valid = true;

    const auto* args = obj.find("arguments");
    if (args != nullptr) {
      json::Value args_obj;
      const json::Value* src = args;
      if (args->is_string()) {
        try {
          args_obj = json::parse(args->str());
          src = &args_obj;
        } catch (...) {
          call.valid = false;
        }
      }
      if (call.valid && src->is_object()) {
        for (const auto& [k, v] : src->members()) {
          if (v.is_string()) {
            call.arguments.push_back({k, v.str(), true});
          } else {
            call.arguments.push_back(
                {k, v.tojson(json::Value::Numbers::kAsParsed), false});
          }
        }
      } else if (call.valid && !src->is_null()) {
        call.valid = false;
      }
    }
    if (complete && call.valid && args != nullptr && args->is_object()) {
      // keep the arguments exactly as the model wrote them (see RememberToolArguments)
      const std::size_t key = body.find("\"arguments\"");
      const std::size_t colon = key == std::string_view::npos ? key : body.find(':', key);
      if (colon != std::string_view::npos) {
        std::string_view raw = TrimWs(body.substr(colon + 1));
        if (!raw.empty() && raw.back() == '}') {
          raw.remove_suffix(1);
          raw = TrimWs(raw);
          try {
            if (json::parse(raw).is_object()) {
              RememberToolArguments(call.name, args->tojson(json::Value::Numbers::kAsParsed), raw);
            }
          } catch (...) {
          }
        }
      }
    }
    *out = std::move(call);
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace

void ScanKolibriToolCalls(
    std::string_view text, std::span<const std::string_view>,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  constexpr std::string_view kOpen = KolibriTokens::kCallOpen;
  constexpr std::string_view kClose = KolibriTokens::kCallClose;

  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t open = text.find(kOpen, pos);
    if (open == std::string_view::npos) break;
    const std::size_t body_start = open + kOpen.size();
    const std::size_t close = text.find(kClose, body_start);
    if (close == std::string_view::npos) {
      if (!partial) break;
      const std::string_view body = TrimWs(text.substr(body_start));
      ext::ScannedToolCall call;
      if (!body.empty() && ParseJsonToolCall(body, /*complete=*/false, &call)) {
        if (calls) calls->push_back(std::move(call));
        if (spans) spans->emplace_back(open, text.size());
      }
      break;
    }

    const std::size_t end = close + kClose.size();
    const std::string_view body =
        TrimWs(text.substr(body_start, close - body_start));
    ext::ScannedToolCall call;
    if (ParseJsonToolCall(body, /*complete=*/true, &call)) {
      if (calls) calls->push_back(std::move(call));
      if (spans) spans->emplace_back(open, end);
    }
    pos = end;
  }
}

}  // namespace gufo::models::kolibri1
