#include <gufo/ext/generated/kolibri1_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "text_contract.hpp"

void kolibri1_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(gufo::models::kolibri1::ToolDialect());
#if !defined(ENGINE_ENABLE_HIP)
  namespace k1 = gufo::models::kolibri1;
  registry.AddProvider(
      gufo::ext::generated::extension_kolibri1::kProvider_kolibri1);
  registry.AddTextProvider({
      .id = "kolibri1",
      .probe = &k1::ProbeKolibri1,
      .probe_gguf = &k1::ProbeKolibri1Gguf,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &k1::ProbeSamplingDefaults,
      .accepts_unsized_tensors = false,
  });
#else
  (void)registry;
#endif
}
