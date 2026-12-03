#include <gufo/ext/generated/kolibri1_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

void kolibri1_provider_register(gufo::ext::Registry& registry) {
  namespace k1 = gufo::models::kolibri1;
  registry.AddProvider(
      gufo::ext::generated::extension_kolibri1::kProvider_kolibri1);
  registry.AddTextProvider({
      .id = "kolibri1",
      .probe = &k1::ProbeKolibri1,
      .probe_gguf = &k1::ProbeKolibri1Gguf,
      .create = &k1::CreateKolibri1TextRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &k1::ProbeSamplingDefaults,
      .accepts_unsized_tensors = false,
  });
}
