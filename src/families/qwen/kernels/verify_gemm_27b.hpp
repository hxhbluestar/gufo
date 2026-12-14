#ifndef GUFO_MODELS_QWEN_HIP_KERNELS_VERIFY_GEMM_27B_HPP_
#define GUFO_MODELS_QWEN_HIP_KERNELS_VERIFY_GEMM_27B_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::hip {

/// The explicit W8A8 mode applies only at or above its row threshold.
[[nodiscard]] bool VerifyWmma27Active(std::size_t rows) noexcept;

/// Exact 2..8-row tuning is always available. In opt-in W8A8 mode
/// the caller supplies QuantizedActivationBytes(batch,k) bytes belonging
/// to its stream. No allocation or cross-stream sharing during capture.
[[nodiscard]] bool TryLaunchVerifyGemm27(core::GgmlType type, const void* w,
                                         const float* x, float* y,
                                         std::size_t batch, std::size_t m,
                                         std::size_t k, hipStream_t stream,
                                         void* q8_scratch = nullptr);

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_KERNELS_VERIFY_GEMM_27B_HPP_
