#include "continuation_adapter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace gufo::models::kolibri1 {
namespace {

using cache::Rows;
using cache::TransferResult;

void Check(hipError_t result) {
  if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

constexpr Rows kTokenChunkRows = 2048;
constexpr Rows kSparseChunkRows = 256;

struct Metadata {
  std::uint32_t version{1};
  std::uint32_t position{0};
};
static_assert(std::is_trivially_copyable_v<Metadata>);

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;

bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier) return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

}  // namespace

class ContinuationAdapter::State final : public cache::Slot {
 public:
  State(ContinuationAdapter& adapter, cache::MutationGuard& guard,
        std::unique_ptr<Session> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    this->session->SetWriteHook(&State::OnWrite, this);
  }

  ~State() override {
    for (const auto& job : jobs) (void)job->Wait();
    BeforeRelease();
    session->SetWriteHook(nullptr, nullptr);
  }

  [[nodiscard]] Rows Tokens() const { return session->position(); }
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }

  void RequireIdle() const {
    if (!IsValid() || pending) {
      throw std::logic_error("Kolibri 1.1 slot is not ready for execution");
    }
  }

  static void OnWrite(void* data, std::uint32_t first, std::uint32_t end) {
    static_cast<State*>(data)->BeforeWrite(first, end);
  }

  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending) {
      throw std::logic_error("Kolibri 1.1 slot is not ready for mutation");
    }
    if (first >= end) return;
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, first, end);
      }
    }
  }

  void GuardAll() {
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  void BeforeRelease() noexcept {
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeRelease(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  struct Job {
    State* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;

    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed) owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };

  class Signal final : public cache::CompletionSignal {
   public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

   private:
    std::shared_ptr<Job> job_;
  };

  ContinuationAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<Session> session;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;

  std::int32_t* restore_tokens{nullptr};
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
  Metadata metadata{};
};

ContinuationAdapter::ContinuationAdapter(std::shared_ptr<Model> model,
                                         std::uint32_t context,
                                         cache::Identity identity)
    : model_(std::move(model)),
      context_(context),
      identity_(std::move(identity)) {
  if (!model_ || identity_.empty() || context < 2) {
    throw std::invalid_argument("invalid Kolibri 1.1 adapter configuration");
  }

  const Config& cfg = model_->config();
  const auto add = [&](ContinuationPart part, std::uint32_t slot_idx,
                       cache::ComponentDescriptor d) {
    d.id = {static_cast<std::uint32_t>(components_.size() + 1)};
    d.layout_version = 1;
    components_.push_back({d, part, slot_idx});
  };

  add(ContinuationPart::kTokens, 0,
      {.id = {},
       .kind = cache::ComponentKind::kAppendRows,
       .row_bytes = sizeof(std::int32_t),
       .rows_per_chunk = kTokenChunkRows});

  const std::size_t kv_row_bytes =
      static_cast<std::size_t>(cfg.n_head_kv) * cfg.head_dim *
      sizeof(std::uint16_t);
  for (std::uint32_t s = 0; s < cfg.n_sparse_kv_sources; ++s) {
    add(ContinuationPart::kSparseKRows, s,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = kv_row_bytes,
         .rows_per_chunk = kSparseChunkRows});
    add(ContinuationPart::kSparseVRows, s,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = kv_row_bytes,
         .rows_per_chunk = kSparseChunkRows});
  }

  const std::size_t swa_buf_bytes =
      static_cast<std::size_t>(cfg.n_swa) * kv_row_bytes;
  const std::size_t total_swa_bytes =
      static_cast<std::size_t>(cfg.n_swa_layers) * 2 * swa_buf_bytes;

  add(ContinuationPart::kSwaState, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = total_swa_bytes});
  add(ContinuationPart::kLogits, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = static_cast<std::size_t>(cfg.n_vocab) * sizeof(float)});
  add(ContinuationPart::kMetadata, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = sizeof(Metadata)});

  for (const auto& c : components_) descriptors_.push_back(c.descriptor);

  const auto put = [&](std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
      identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
  };
  put(1);  // Component layout version 1
  put(context);
}

ContinuationAdapter::~ContinuationAdapter() = default;

ContinuationAdapter::State& ContinuationAdapter::As(cache::Slot& slot) const {
  auto& state = dynamic_cast<State&>(slot);
  if (&state.adapter != this) {
    throw std::invalid_argument("slot belongs to another Kolibri 1.1 adapter");
  }
  return state;
}

const ContinuationAdapter::State& ContinuationAdapter::As(
    const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}

const ContinuationComponent& ContinuationAdapter::Component(
    cache::ComponentId id) const {
  if (!id.value || id.value > components_.size()) {
    throw std::invalid_argument("invalid Kolibri 1.1 component ID");
  }
  return components_[id.value - 1];
}

Session& ContinuationAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  state.RequireIdle();
  return *state.session;
}

std::vector<cache::ComponentPosition> ContinuationAdapter::PositionsAt(
    Rows tokens) const {
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& c : components_) {
    positions.push_back({c.descriptor.id, tokens});
  }
  return positions;
}

std::vector<cache::BackingClass> ContinuationAdapter::BackingPlan(
    std::size_t ram) const {
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header) return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks) return {};
  return {{page, blocks, header + blocks * per_block}};
}

cache::Capabilities ContinuationAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}

std::span<const cache::ComponentDescriptor> ContinuationAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity ContinuationAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> ContinuationAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = Session::Create(*model_, context_, &error);
  if (!session) throw std::runtime_error(error);
  return std::make_unique<State>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> ContinuationAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("cannot query an invalid Kolibri 1.1 slot");
  }
  return PositionsAt(state.Tokens());
}

std::vector<Rows> ContinuationAdapter::PlanPrefill(const cache::Slot& slot,
                                                   Rows first, Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > context_) {
    throw std::invalid_argument("invalid Kolibri 1.1 prefill plan");
  }
  constexpr Rows kPass = Session::kPrefillMax;
  std::vector<Rows> result;
  while (first < end) {
    first += std::min<Rows>(end - first, kPass);
    result.push_back(first);
  }
  return result;
}

std::vector<ContinuationAdapter::Piece> ContinuationAdapter::PrivateRegion(
    State& state, const ContinuationComponent& c) const {
  const Config& cfg = model_->config();
  const auto total = c.descriptor.state_bytes;
  std::vector<Piece> pieces;
  std::size_t offset = 0;
  const auto add = [&](void* pointer, std::size_t bytes, bool host = false) {
    pieces.push_back({pointer, offset, bytes, host});
    offset += bytes;
  };

  switch (c.part) {
    case ContinuationPart::kSwaState: {
      const std::size_t buf_bytes =
          static_cast<std::size_t>(cfg.n_swa) * cfg.n_head_kv * cfg.head_dim *
          sizeof(std::uint16_t);
      for (std::uint32_t s = 0; s < cfg.n_swa_layers; ++s) {
        add(state.session->SwaKBuffer(s), buf_bytes, false);
        add(state.session->SwaVBuffer(s), buf_bytes, false);
      }
      break;
    }
    case ContinuationPart::kLogits: {
      auto& logits = state.session->LastLogits();
      if (logits.size() != cfg.n_vocab) logits.assign(cfg.n_vocab, 0.0f);
      add(logits.data(), total, true);
      break;
    }
    case ContinuationPart::kMetadata:
      add(&state.metadata, total, true);
      break;
    default:
      throw std::invalid_argument("component is not private state");
  }
  if (offset != total) {
    throw std::logic_error("Kolibri 1.1 private state differs from layout");
  }
  return pieces;
}

cache::Completion ContinuationAdapter::Transfer(
    State& state, bool load, cache::Stream& stream,
    const std::function<void(gufo::hip::TransferStream&)>& submit) {
  auto& hip_stream = dynamic_cast<gufo::hip::TransferStream&>(stream);
  if (!load) Check(hipStreamSynchronize(state.session->stream()));
  auto job = std::make_shared<State::Job>();
  job->owner = &state;
  job->load = load;
  auto signal = std::make_unique<State::Signal>(job);
  {
    const std::lock_guard lock(state.jobs_mutex);
    std::erase_if(state.jobs,
                  [](const auto& previous) { return previous->Settled(); });
    state.jobs.push_back(job);
  }
  ++state.pending;
  try {
    submit(hip_stream);
    job->completion.emplace(hip_stream.Complete());
  } catch (...) {
    (void)hip_stream.Synchronize();
    job->result = TransferResult::kFailed;
    --state.pending;
    if (load) state.failed = true;
    throw;
  }
  return cache::Completion(std::move(signal));
}

void ContinuationAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (state.restoring || state.failed || state.pending) {
    throw std::logic_error(
        "reset failed restores and settle transfers before BeginRestore");
  }
  if (positions.size() != descriptors_.size()) {
    throw std::invalid_argument("incomplete Kolibri 1.1 restore positions");
  }
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) !=
        1) {
      throw std::invalid_argument("missing or duplicate Kolibri 1.1 frontier");
    }
    ordered.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const auto n = ordered.front().valid_rows;
  if (!n || n >= context_ || ordered != PositionsAt(n)) {
    throw std::invalid_argument("inconsistent Kolibri 1.1 component frontiers");
  }
  Check(hipStreamSynchronize(state.session->stream()));
  state.GuardAll();
  state.restore_tokens =
      state.session->BeginRestore(static_cast<std::uint32_t>(n));
  state.expected = std::move(ordered);
  state.coverage.assign(descriptors_.size(), {});
  state.metadata = {};
  state.restoring = true;
}

cache::Completion ContinuationAdapter::CopyRowsOut(const cache::Slot& slot,
                                                   cache::ComponentId id,
                                                   Rows first, Rows end,
                                                   std::span<std::byte> bytes,
                                                   cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& c = Component(id);
  if (!state.IsValid()) {
    throw std::logic_error("cannot read an invalid Kolibri 1.1 slot");
  }
  const auto row = c.descriptor.row_bytes;
  if (!cache::HasRows(c.descriptor.kind) || first > end ||
      end > state.Tokens() || bytes.size() != (end - first) * row) {
    throw std::invalid_argument("invalid Kolibri 1.1 row capture");
  }
  const std::byte* source = nullptr;
  if (!bytes.empty()) {
    if (c.part == ContinuationPart::kTokens) {
      source =
          reinterpret_cast<const std::byte*>(state.session->History().data());
    } else if (c.part == ContinuationPart::kSparseKRows) {
      source = static_cast<const std::byte*>(
          state.session->SparseKRows(c.slot_index));
    } else {
      source = static_cast<const std::byte*>(
          state.session->SparseVRows(c.slot_index));
    }
    source += first * row;
  }
  return Transfer(state, false, stream,
                  [&](gufo::hip::TransferStream& transfer) {
                    if (bytes.empty()) return;
                    if (c.part == ContinuationPart::kTokens) {
                      std::memcpy(bytes.data(), source, bytes.size());
                    } else {
                      Check(hip::CopySnapshotToHost(
                          bytes.data(), source, bytes.size(),
                          transfer.Native()));
                    }
                  });
}

std::span<const std::byte> ContinuationAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, Rows first,
    Rows end) const {
  const auto& state = As(slot);
  const auto& c = Component(id);
  if (c.part != ContinuationPart::kSparseKRows &&
      c.part != ContinuationPart::kSparseVRows) {
    return {};
  }
  if (!state.IsValid() || first >= end || end > state.Tokens()) {
    throw std::invalid_argument("invalid Kolibri 1.1 borrowed range");
  }
  const auto row = c.descriptor.row_bytes;
  const void* base = c.part == ContinuationPart::kSparseKRows
                         ? state.session->SparseKRows(c.slot_index)
                         : state.session->SparseVRows(c.slot_index);
  return {static_cast<const std::byte*>(base) + first * row,
          (end - first) * row};
}

cache::Completion ContinuationAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Kolibri 1.1 load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto row = c.descriptor.row_bytes;
    if (!cache::HasRows(c.descriptor.kind) || first > end ||
        end > state.expected[id.value - 1].valid_rows ||
        bytes.size() != (end - first) * row) {
      throw std::invalid_argument("invalid Kolibri 1.1 row restore");
    }
    std::byte* destination = nullptr;
    if (!bytes.empty()) {
      if (c.part == ContinuationPart::kTokens) {
        destination = reinterpret_cast<std::byte*>(state.restore_tokens);
      } else if (c.part == ContinuationPart::kSparseKRows) {
        destination = static_cast<std::byte*>(
            state.session->SparseKRows(c.slot_index));
      } else {
        destination = static_cast<std::byte*>(
            state.session->SparseVRows(c.slot_index));
      }
      destination += first * row;
    }
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(first * row, end * row);
    }
    return Transfer(state, true, stream,
                    [&](gufo::hip::TransferStream& transfer) {
                      if (bytes.empty()) return;
                      if (c.part == ContinuationPart::kTokens) {
                        std::memcpy(destination, bytes.data(), bytes.size());
                      } else {
                        Check(hip::CopySnapshotToDevice(
                            destination, bytes.data(), bytes.size(),
                            transfer.Native()));
                      }
                    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion ContinuationAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    throw std::invalid_argument("incorrect Kolibri 1.1 private buffer size");
  }
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  if (!state.IsValid() || state.Tokens() == 0) {
    throw std::logic_error(
        "cannot capture an empty or invalid Kolibri 1.1 slot");
  }
  const auto& c = Component(id);
  const auto total = c.descriptor.state_bytes;
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
      offset > total || bytes.size() > total - offset) {
    throw std::invalid_argument("invalid Kolibri 1.1 private piece");
  }
  Metadata metadata{.position = static_cast<std::uint32_t>(state.Tokens())};
  auto pieces = PrivateRegion(state, c);
  if (c.part == ContinuationPart::kMetadata) {
    pieces = {{&metadata, 0, total, true}};
  }
  return Transfer(
      state, false, stream, [&](gufo::hip::TransferStream& transfer) {
        for (const auto& piece : pieces) {
          const auto first = std::max(offset, piece.offset);
          const auto end =
              std::min(offset + bytes.size(), piece.offset + piece.bytes);
          if (first >= end) continue;
          const auto* source = static_cast<const std::byte*>(piece.pointer) +
                               first - piece.offset;
          auto* destination = bytes.data() + first - offset;
          if (piece.host) {
            std::memcpy(destination, source, end - first);
          } else {
            Check(hip::CopySnapshotToHost(destination, source, end - first,
                                          transfer.Native()));
          }
        }
      });
}

cache::Completion ContinuationAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    As(slot).failed = true;
    throw std::invalid_argument("incorrect Kolibri 1.1 private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Kolibri 1.1 load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || bytes.size() > total - offset) {
      throw std::invalid_argument("invalid Kolibri 1.1 private piece");
    }
    const auto pieces = PrivateRegion(state, c);
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    return Transfer(
        state, true, stream, [&](gufo::hip::TransferStream& transfer) {
          for (const auto& piece : pieces) {
            const auto first = std::max(offset, piece.offset);
            const auto end =
                std::min(offset + bytes.size(), piece.offset + piece.bytes);
            if (first >= end) continue;
            auto* destination = static_cast<std::byte*>(piece.pointer) + first -
                                piece.offset;
            const auto* source = bytes.data() + first - offset;
            if (piece.host) {
              std::memcpy(destination, source, end - first);
            } else {
              Check(hip::CopySnapshotToDevice(destination, source, end - first,
                                              transfer.Native()));
            }
          }
        });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool ContinuationAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) {
    throw std::logic_error("Kolibri 1.1 validation requires an active restore");
  }
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || state.pending ||
      positions.size() != state.expected.size()) {
    return refuse();
  }
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& exp = state.expected[i];
    if (std::ranges::count(positions, exp) != 1) return refuse();
    const auto& d = descriptors_[i];
    const auto total =
        d.row_bytes ? exp.valid_rows * d.row_bytes : d.state_bytes;
    if (!Covered(state.coverage[i], total)) return refuse();
  }
  const auto n = state.expected.front().valid_rows;
  if (state.metadata.version != Metadata{}.version ||
      state.metadata.position != n) {
    return refuse();
  }
  std::string err;
  if (!state.session->RebuildBlockKeys(&err)) {
    return refuse();
  }
  state.restoring = false;
  state.coverage.clear();
  state.expected.clear();
  return true;
}

bool ContinuationAdapter::Invalidate(cache::Slot& slot) noexcept {
  State* resetting = nullptr;
  try {
    auto& state = As(slot);
    if (state.pending) return false;
    resetting = &state;
    state.BeforeRelease();
    std::string err;
    if (!state.session->Reset(&err)) {
      state.failed = true;
      return false;
    }
    state.failed = false;
    state.restoring = false;
    state.restore_tokens = nullptr;
    state.expected.clear();
    state.coverage.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    if (resetting) resetting->failed = true;
    return false;
  }
}

}  // namespace gufo::models::kolibri1
