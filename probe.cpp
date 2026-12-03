#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::kolibri1 {

bool ProbeKolibri1Gguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "kolibri1") {
    return false;
  }
  const auto type = reader.GetMetadataString("general.type").value_or("model");
  return type == "model";
}

bool ProbeKolibri1(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path.string(), &error);
    return reader != nullptr && ProbeKolibri1Gguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::kolibri1
