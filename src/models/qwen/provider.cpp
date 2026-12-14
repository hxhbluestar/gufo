#include <gufo/ext/generated/qwen_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include <cstdint>
#include <cstdlib>

namespace {

// Local tuning knob: cap the DFlash2 draft width from the environment so one
// build can sweep verification row counts (rows = sessions * (1 + drafts)).
std::uint32_t DraftCapFromEnv() noexcept {
  const char* value = std::getenv("GUFO_DRAFT_CAP");
  if (value == nullptr || *value == '\0') {
    return 7;
  }
  const long parsed = std::strtol(value, nullptr, 10);
  if (parsed < 0) {
    return 0;
  }
  if (parsed > 7) {
    return 7;
  }
  return static_cast<std::uint32_t>(parsed);
}

}  // namespace

#include "src/models/qwen/probe.hpp"
#include "src/models/qwen/runner.hpp"

namespace gufo::models::qwen {

#if defined(ENGINE_ENABLE_HIP)
int RunQwenBenchmark(const ext::TextBenchOptions& opt,
                     const std::shared_ptr<const core::GgufReader>& reader,
                     std::chrono::steady_clock::time_point model_load_start);

int RunQwenPrompt(const ext::TextPromptOptions& opt,
                  const core::GgufReader& reader,
                  std::chrono::steady_clock::time_point model_load_start);

int RunQwenChat(const ext::TextPromptOptions& opt,
                const core::GgufReader& reader,
                std::chrono::steady_clock::time_point model_load_start);
#endif

}  // namespace gufo::models::qwen

void qwen_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen::kProvider_qwen27_q4);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "qwen27-q4",
      .probe = &gufo::models::qwen::ProbeQwen,
      .probe_gguf = &gufo::models::qwen::ProbeQwenGguf,
      .create = &gufo::models::qwen::CreateQwenTextRunner,
      .bench_driver = &gufo::models::qwen::RunQwenBenchmark,
      .prompt_driver = &gufo::models::qwen::RunQwenPrompt,
      .chat_driver = &gufo::models::qwen::RunQwenChat,
      .sampling_defaults = &gufo::models::qwen::QwenSamplingDefaults,
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens = DraftCapFromEnv(),
                                .min_draft_tokens = 1,
                                .draft_policy = "adaptive",
                                .draft_policies = {"fixed", "adaptive"}}},
  });
#endif
}
