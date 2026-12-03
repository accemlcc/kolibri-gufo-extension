#ifndef KOLIBRI1_RUNNER_HPP_
#define KOLIBRI1_RUNNER_HPP_

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::kolibri1 {

/// `TextProvider::create` for `gufo serve`.
std::shared_ptr<ext::TextModelRunner> CreateKolibri1TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::kolibri1

#endif  // KOLIBRI1_RUNNER_HPP_
