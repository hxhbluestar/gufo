#ifndef GUFO_FAMILIES_QWEN_KERNELS_VERIFY_PANEL_27B_HPP_
#define GUFO_FAMILIES_QWEN_KERNELS_VERIFY_PANEL_27B_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::hip {

inline constexpr std::size_t kMaxPanelRows = 96;

/// Optional, lossless transposition of a GGUF matrix into groups of 16
/// channels. Zero denotes an unhandled format, shape or size.
[[nodiscard]] std::size_t VerificationPanelBytes(core::GgmlType type,
                                                 std::size_t m,
                                                 std::size_t k) noexcept;

/// Only call for shapes accepted by VerificationPanelBytes. Source and
/// destination must be disjoint. Packing is an asynchronous model load step.
void PackVerificationPanel(core::GgmlType type, const void* weight,
                           void* destination, std::size_t m, std::size_t k,
                           hipStream_t stream);

/// Multiply preconverted FP16 rows by the panel. WMMA accumulates in FP32
/// in the same reduction order as LaunchBatchedQuantGEMMFp16.
void LaunchVerificationPanel(core::GgmlType type, const void* panel,
                             const void* activation, float* result,
                             std::size_t n, std::size_t m, std::size_t k,
                             hipStream_t stream);

/// Preserve the FP32 activation boundary before rounding to FP16.
void LaunchVerificationSwiGlu(const float* gate, const float* up, void* result,
                              std::size_t rows, std::size_t width,
                              hipStream_t stream);

}  // namespace gufo::hip

#endif  // GUFO_FAMILIES_QWEN_KERNELS_VERIFY_PANEL_27B_HPP_
