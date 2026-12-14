#ifndef GUFO_SCHED_PROFILE_HPP_
#define GUFO_SCHED_PROFILE_HPP_

#include <cstddef>
#include <functional>

namespace gufo::sched {

/// Default prompt granularity. A prompt within it runs unsplit beside
/// decoders, a layered pass gets at most one group per unit of its tokens
/// (arXiv 2510.08055, section 4.4), and a long prompt alone stops after each
/// unit while a short peer or a capture waits. While a session is free, a
/// lone prompt keeps the profile's pass width, so an arrival waits at most
/// one such pass.
inline constexpr std::size_t kPrefillUnitTokens = 512;

/// How a text runner wants its prompts scheduled while other sessions
/// decode. Every text runner declares one; the host rejects a runner whose
/// fields are not all at least one.
struct TextSchedulingProfile {
  /// Prompt tokens one pass covers beside decoders: the model's efficient
  /// width, normally its full prefill pass.
  std::size_t pass_tokens{0};
  /// Layer groups one such pass may be split into, with a decode round for
  /// the other sessions between groups. One runs the pass unsplit.
  std::size_t max_layer_groups{1};
  /// Sessions one decode step between layer groups may batch. Each round
  /// steps every decoder once, in as many steps as this width needs.
  std::size_t max_yield_decode_width{1};

  /// Prompt unit for the scheduler. A model with a high fixed cost per
  /// pass can keep a larger prompt together while retaining its own finer
  /// checkpoint boundaries.
  std::size_t prefill_unit_tokens{kPrefillUnitTokens};

  bool operator==(const TextSchedulingProfile&) const = default;
};

/// Runs the host's decode round between two layer groups of a prefill pass.
/// It decodes only other sessions, never touches the prefilling state and
/// does not throw. The prefilling request's cancellation is reported through
/// the state's cancellation check, as for any pass.
using PrefillYield = std::function<void()>;

}  // namespace gufo::sched

#endif  // GUFO_SCHED_PROFILE_HPP_
