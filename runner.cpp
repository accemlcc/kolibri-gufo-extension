#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "prompt_lookup.hpp"
#include "runtime/kolibri_runtime.hpp"
#include "runtime/tokenizer.hpp"
#include "text_contract.hpp"

namespace gufo::models::kolibri1 {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "kolibri1-gfx1151-state-v1";
constexpr std::uint32_t kDefaultContext = 65536;
constexpr std::size_t kBatchTransferStreams = 8;

std::size_t CacheCeilingBytes() {
  return std::max(HostSnapshotCeilingBytes(), HostSnapshotBudgetBytes());
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

std::vector<std::uint8_t> CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Kolibri 1.1 disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=kolibri1\n"
           << "artifact_id=" << ext::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=kolibri1-byte-bpe-v1\n"
           << "chat_template=kolibri1-chatml-v1\n"
           << "state_abi=" << kStateAbi << '\n'
           << "payload_layout=kolibri1-rocm-v1-f16-swa-sparse-nvfp4\n"
           << "numerics=kolibri1-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "prefill_policy=exact\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> ProcessIdentity(const void* model,
                                          std::uint32_t max_context) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n';
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

// Sessions decoded together in one pass (the shared operations take up to 16 columns, so 16 is the limit).
constexpr std::size_t kMaxBatchWidth = Session::kVerifyMax;

class Kolibri1TextRunnerState final : public TextRunnerState {
 public:
  Kolibri1TextRunnerState(Session& session, cache::Adapter& adapter,
                          cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    lookup_.Clear();
  }

  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] lookup::PromptLookup<std::int32_t>& lookup() { return lookup_; }

 private:
  lookup::PromptLookup<std::int32_t> lookup_;
  Session* session_{nullptr};
  cache::Adapter* adapter_{nullptr};
  cache::Slot* slot_{nullptr};
  std::size_t position_{0};
};

Kolibri1TextRunnerState& RequireState(TextRunnerState& state) {
  auto* s = dynamic_cast<Kolibri1TextRunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Kolibri 1.1");
  }
  return *s;
}

const Kolibri1TextRunnerState& RequireState(const TextRunnerState& state) {
  return RequireState(const_cast<TextRunnerState&>(state));
}

std::vector<TextRunnerToken> RunnerTokens(
    std::span<const std::int32_t> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const std::int32_t t : tokens) {
    if (t < 0) {
      throw std::invalid_argument("Kolibri 1.1 token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(t));
  }
  return converted;
}

std::vector<std::int32_t> EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken t : tokens) {
    if (t > static_cast<TextRunnerToken>(
                std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Kolibri 1.1 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(t));
  }
  return converted;
}

class Kolibri1TextRunner final : public HipTextModelRunner {
 public:
  Kolibri1TextRunner(std::shared_ptr<Model> model, std::string model_name,
                     std::uint32_t max_context,
                     std::string artifact_fingerprint, std::size_t sessions)
      : model_(std::move(model)),
        model_name_(std::move(model_name)),
        max_context_(max_context),
        sessions_(sessions),
        eos_id_(model_->tokenizer().eos()),
        eot_id_(model_->tokenizer().Find(KolibriTokens::kEndOfText)) {
    component_identity_ =
        artifact_fingerprint.empty()
            ? ProcessIdentity(model_.get(), max_context_)
            : CompatibilityIdentity(artifact_fingerprint, max_context_);
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {KolibriTokens::kThinkOpen,
            KolibriTokens::kThinkClose,
            {KolibriTokens::kThinkClose}};
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto adapter = std::make_unique<ContinuationAdapter>(
        model_, max_context_, component_identity_);
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return CacheCeilingBytes(); },
         [](std::string_view msg) { server::Logger::Warn("cache", msg); },
         [](std::string_view msg) { server::Logger::Info("cache", msg); },
         kBatchTransferStreams + sessions_});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& kolibri = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<Kolibri1TextRunnerState>(kolibri.GetSession(slot),
                                                     adapter, slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& kolibri = RequireState(state);
    if (kolibri.session().position() != position) {
      throw std::logic_error("Kolibri 1.1 component state position differs");
    }
    kolibri.set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_name_,
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = false,
                .incremental_prefill = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = true,
                .multi_token_decode = true,
                .batched_multi_token_decode = true,
                .batched_multi_token_decode_max_width = kMaxBatchWidth,
                .prefix_reuse = true,
                .in_pass_checkpoint = false,
                .max_in_pass_checkpoints = 0,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling = {.pass_tokens = Session::kPrefillMax,
                       .max_layer_groups = 8,
                       .max_yield_decode_width = kMaxBatchWidth},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes =
            static_cast<std::size_t>(model_->weight_bytes()),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = CacheCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes = std::nullopt,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= kMaxBatchWidth; ++width) {
      plans.push_back({.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  // One decode step of several sessions in one pass: the weights are read once for all of them (no
  // prompt-lookup drafting in a batch; a session that decodes alone still drafts).
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2) return TextModelRunner::DecodeBatch(decodes);
    const std::size_t count = decodes.size();
    std::vector<TextDecodeStep> steps(count);
    std::vector<sampling::SamplerState> work;
    work.reserve(count);
    std::vector<Session*> sessions;
    std::vector<std::int32_t> tokens;
    std::vector<std::size_t> index;
    for (std::size_t i = 0; i < count; ++i) {
      auto& kolibri = RequireState(decodes[i].state.get());
      work.emplace_back(decodes[i].sampler.get());
      if (decodes[i].max_tokens == 0) continue;
      if (kolibri.position() >= max_context_) {
        steps[i].stop = true;
        continue;
      }
      TextDecodeSelection anchor = Select(kolibri, work[i]);
      if (anchor.stop) {
        steps[i].stop = true;
        steps[i].terminal_logprobs = std::move(anchor.logprobs);
        decodes[i].sampler.get().CopyDrawStateFrom(work[i]);
        continue;
      }
      tokens.push_back(static_cast<std::int32_t>(anchor.token));
      sessions.push_back(&kolibri.session());
      index.push_back(i);
      steps[i].selections.push_back(std::move(anchor));
    }
    std::string error;
    if (sessions.size() >= 2) {
      if (!Session::StepBatch(sessions, tokens, &error)) {
        throw std::runtime_error("Kolibri 1.1 batched decode failed: " + error);
      }
    } else if (sessions.size() == 1) {
      if (!sessions[0]->Step(tokens[0], &error)) {
        throw std::runtime_error("Kolibri 1.1 decode failed: " + error);
      }
    }
    for (std::size_t k = 0; k < index.size(); ++k) {
      const std::size_t i = index[k];
      auto& kolibri = RequireState(decodes[i].state.get());
      kolibri.set_position(sessions[k]->position());
      decodes[i].sampler.get().CopyDrawStateFrom(work[i]);
      if (sessions.size() >= 2) {
        steps[i].execution_plan = TextExecutionPlan{.kind = TextExecutionPlanKind::kBatched,
                                                    .physical_width = sessions.size()};
      }
    }
    return steps;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(model_->config().n_vocab),
        [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              DecodeToken(static_cast<std::int32_t>(id)),
              IsStopToken(static_cast<std::int32_t>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->config().n_vocab;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return RunnerTokens(model_->tokenizer().EncodeWithSpecials(text));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<ContentSpan> spans;
    const std::string rendered = RenderChat(request, &spans);
    auto tokens =
        RunnerTokens(model_->tokenizer().EncodeWithSpecials(rendered, spans));
    if (tokens.empty()) return std::nullopt;
    return tokens;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderChat(request);
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    if (!request.messages.empty() &&
        request.messages.back().role == ext::ChatRole::kAssistant) {
      return ext::InitialOutputState::kAuto;
    }
    return request.reasoning.enabled.value_or(true)
               ? ext::InitialOutputState::kAuto
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    std::vector<ContentSpan> spans;
    std::size_t stable = 0;
    const std::string rendered = RenderChat(request, &spans, &stable);
    auto tokens =
        RunnerTokens(model_->tokenizer().EncodeWithSpecials(rendered, spans));
    if (tokens.empty()) return std::nullopt;
    TextPreparedPrompt prepared{std::move(tokens), nullptr};
    // The whole prompt counts as stable. The renderer's `stable` ends where the think block of the current turn's first
    // assistant message begins (a later user turn drops that block), and Gufo keeps a session's state only up to this
    // prefix. Kolibri cannot restore a state at such a boundary (no in-pass checkpoint), so every request of a tool loop
    // read the whole conversation again. With the whole prompt kept, the next request of the loop continues the live
    // state; a user turn that drops a think block reads the conversation again, as before.
    (void)stable;
    prepared.cache_prefix_tokens = prepared.tokens.size();
    return prepared;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const std::int32_t t : EngineTokens(tokens)) text += DecodeToken(t);
    return text;
  }

  void PreparePrefixReuse(TextRunnerState& state,
                          std::span<const TextRunnerToken> prefix)
      const override {
    if (RequireState(state).position() != prefix.size()) {
      throw std::logic_error(
          "Kolibri 1.1 reused prefix does not match checkpoint");
    }
    RequireState(state).lookup().BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& kolibri = RequireState(state);
    if (offset != kolibri.position() || offset != kolibri.session().position()) {
      throw std::logic_error(
          "Kolibri 1.1 prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Kolibri 1.1 prefill has no remaining input");
    }
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, Session::kPrefillMax});
    const auto tokens = EngineTokens(prompt.subspan(offset, consumed));
    kolibri.lookup().BeginRequest();
    std::string error;
    // beside decoding sessions the host splits the pass into layer groups and decodes between them
    struct YieldScope {
      Session& session;
      YieldScope(Session& s, const TextRunnerState& st) : session(s) {
        if (st.prefill_yield_groups() > 1)
          session.SetPrefillYield(st.prefill_yield_groups(), [&st] { st.YieldPrefill(); });
      }
      ~YieldScope() { session.SetPrefillYield(1, {}); }
    } yield_scope(kolibri.session(), state);
    if (!kolibri.session().Prompt(tokens, &error)) {
      throw std::runtime_error("Kolibri 1.1 prefill failed: " + error);
    }
    kolibri.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = (offset + consumed == prompt.size())};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& kolibri = RequireState(state);
    if (kolibri.position() >= max_context_) return Stop();
    return Select(kolibri, sampler);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& kolibri = RequireState(state);
    if (kolibri.position() >= max_context_) return Stop();
    return Select(kolibri, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& kolibri = RequireState(state);
    const std::int32_t tok = EngineTokens(std::span(&token, 1)).front();
    std::string error;
    if (!kolibri.session().Step(tok, &error)) {
      throw std::runtime_error("Kolibri 1.1 decode failed: " + error);
    }
    kolibri.set_position(kolibri.position() + 1);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& kolibri = RequireState(state);
    Session& session = kolibri.session();
    TextDecodeStep step;
    if (max_tokens == 0) return step;
    if (kolibri.position() >= max_context_) {
      step.stop = true;
      return step;
    }

    sampling::SamplerState work = sampler;
    TextDecodeSelection anchor = Select(kolibri, work);
    const std::size_t room = std::min<std::size_t>(
        {max_tokens - 1, max_context_ - kolibri.position() - 1,
         Session::kVerifyMax - 1});

    std::vector<std::int32_t> proposals;
    lookup::PromptLookup<std::int32_t>::Match copy{};
    if (!anchor.stop && room > 0) {
      copy = Copy(kolibri, static_cast<std::int32_t>(anchor.token), work, room,
                  &proposals);
    }

    if (anchor.stop || proposals.empty()) {
      step.stop = anchor.stop;
      if (anchor.stop) {
        step.terminal_logprobs = std::move(anchor.logprobs);
      } else {
        const auto tok = static_cast<std::int32_t>(anchor.token);
        step.selections.push_back(std::move(anchor));
        std::string error;
        if (!session.Step(tok, &error)) {
          throw std::runtime_error("Kolibri 1.1 decode failed: " + error);
        }
        kolibri.set_position(session.position());
      }
      sampler.CopyDrawStateFrom(work);
      return step;
    }

    const auto anchor_tok = static_cast<std::int32_t>(anchor.token);
    work.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));

    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(1 + proposals.size());
    verify_tokens.push_back(anchor_tok);
    verify_tokens.insert(verify_tokens.end(), proposals.begin(),
                         proposals.end());

    std::string error;
    if (!session.VerifyTokens(verify_tokens, &error)) {
      throw std::runtime_error("Kolibri 1.1 verify failed: " + error);
    }

    std::uint32_t kept = 1;
    for (std::uint32_t i = 0; i < proposals.size(); ++i) {
      const auto logits = session.PassLogits(i);
      const auto token = static_cast<std::int32_t>(work.Sample(logits));
      if (token != proposals[i]) {
        work.DeferSample(static_cast<sampling::TokenId>(token));
        break;
      }
      auto logprobs = sampling::CollectLogprobs(
          logits, static_cast<TextRunnerToken>(token),
          sampler.config().logprobs);
      if (kolibri.stop_at_eos() && IsStopToken(token)) {
        step.stop = true;
        step.terminal_logprobs = std::move(logprobs);
        break;
      }
      work.Accept(static_cast<sampling::TokenId>(token));
      ++kept;
      step.selections.push_back({.stop = false,
                                 .token = static_cast<TextRunnerToken>(token),
                                 .piece = DecodeToken(token),
                                 .logprobs = std::move(logprobs)});
    }

    if (!session.Keep(kept, &error)) {
      throw std::runtime_error("Kolibri 1.1 Keep failed: " + error);
    }
    kolibri.set_position(session.position());
    if (copy.length != 0) {
      kolibri.lookup().Observe(copy.start, proposals.size(), kept - 1);
    }
    sampler.CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = proposals.size();
    step.draft_accepted_tokens = kept - 1;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).position();
  }

 private:
  [[nodiscard]] std::string DecodeToken(std::int32_t token) const {
    return model_->tokenizer().Decode(token);
  }

  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept {
    return token == eos_id_ || (eot_id_ >= 0 && token == eot_id_);
  }

  static TextDecodeSelection Stop() {
    TextDecodeSelection selection;
    selection.stop = true;
    return selection;
  }

  lookup::PromptLookup<std::int32_t>::Match Copy(
      Kolibri1TextRunnerState& kolibri, std::int32_t anchor,
      const sampling::SamplerState& sampler, std::size_t cap,
      std::vector<std::int32_t>* copies) const {
    using Lookup = lookup::PromptLookup<std::int32_t>;
    Lookup& lk = kolibri.lookup();
    const std::vector<std::int32_t>& committed = kolibri.session().History();
    if (!lk.Step(committed.size())) return {};
    const bool sampled = !sampler.config().can_use_unmodified_argmax();
    cap = std::min<std::size_t>(cap, Session::kVerifyMax - 1);
    lk.Extend(committed, sampled);
    std::size_t agreed = 0;
    const auto match = lk.Find(
        committed, std::span<const std::int32_t>(&anchor, 1),
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch, false, &agreed);
    if (match.length == 0) return {};
    while (copies->size() < std::min(cap, agreed)) {
      const std::int32_t token = committed[match.start + copies->size()];
      copies->push_back(token);
      if (IsStopToken(token)) break;
    }
    return copies->empty() ? Lookup::Match{} : match;
  }

  TextDecodeSelection Select(Kolibri1TextRunnerState& kolibri,
                             sampling::SamplerState& sampler) const {
    const auto& logits = kolibri.session().LastLogits();
    if (logits.size() != model_->config().n_vocab) {
      throw std::runtime_error("Kolibri 1.1 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    const bool stop = kolibri.stop_at_eos() && IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(
                logits, static_cast<TextRunnerToken>(token),
                sampler.config().logprobs)};
  }

  std::shared_ptr<Model> model_;
  std::string model_name_;
  std::uint32_t max_context_;
  std::size_t sessions_;
  std::int32_t eos_id_;
  std::int32_t eot_id_;
  cache::Identity component_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateKolibri1TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto set_error = [&](std::string msg) {
    if (error != nullptr) *error = std::move(msg);
  };
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled) {
    set_error("Kolibri 1.1 does not have an MTP head; omit --speculative");
    return nullptr;
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }

  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto owner = core::GgufReader::OpenFile(options.model_path, &load_error);
    if (!owner) {
      set_error("Failed to open GGUF: " + load_error);
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(owner));
  }

  std::string load_error;
  std::unique_ptr<Model> loaded = Model::Load(options.model_path, &load_error);
  if (!loaded) {
    set_error("Failed to load Kolibri 1.1: " + load_error);
    return nullptr;
  }
  std::shared_ptr<Model> model(std::move(loaded));

  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    max_context = std::min<std::uint32_t>(model->config().context_length,
                                          kDefaultContext);
  }
  if (max_context < 2 || max_context > model->config().context_length) {
    set_error("Kolibri 1.1 context out of range");
    return nullptr;
  }

  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  try {
    if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
      model_fingerprint = core::GgufIdentityHex(*reader);
    }
    const std::string model_name(
        reader->GetMetadataString("general.name").value_or("Kolibri 1.1"));
    server::Logger::Info(
        "loader",
        "event=kolibri1_loaded resident_bytes=" +
            std::to_string(model->weight_bytes()) +
            " context=" + std::to_string(max_context));
    return std::make_shared<Kolibri1TextRunner>(
        std::move(model), model_name, max_context, std::move(model_fingerprint),
        options.session_count);
  } catch (const std::exception& e) {
    set_error(std::string("Kolibri 1.1 runner init failed: ") + e.what());
    return nullptr;
  }
}

}  // namespace gufo::models::kolibri1
