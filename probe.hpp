#ifndef KOLIBRI1_PROBE_HPP_
#define KOLIBRI1_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::kolibri1 {

[[nodiscard]] bool ProbeKolibri1Gguf(const core::GgufReader& reader);
[[nodiscard]] bool ProbeKolibri1(std::string_view model_root);

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_PROBE_HPP_
