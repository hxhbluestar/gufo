#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/kernels/verify_panel_27b.hpp"

namespace gufo::hip {
namespace {

using Quant = core::GgmlType;
using Codes = __attribute__((__vector_size__(16))) int;
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Accum8 = float __attribute__((ext_vector_type(8)));

union Fragment {
  Half16 values;
  uint4 halves[2];
  unsigned words[8];
};

// Each group covers 16 output channels and 256 consecutive elements of K.
// Pack low nibbles, high bits, bases and integer factors independently. The
// 16 consecutive channels of a wave now read each field in one coalesced run.
// The weights are never requantized.
struct NoHighBits {};
template<Quant Type>
struct alignas(16) Panel {
  Codes lo[8][16];
  using HighBits = std::conditional_t<
      Type == Quant::kQ5_K, unsigned[8][16],
      std::conditional_t<Type == Quant::kQ6_K, unsigned[16][16], NoHighBits>>;
  [[no_unique_address]] HighBits high;
  unsigned base[16];
  unsigned meta[Type == Quant::kIQ4_XS ? 2 : 4][16];
};

template<>
struct alignas(16) Panel<Quant::kIQ4_NL> {
  Codes q[8][16];
  float scale[8][16];
};
template<>
struct alignas(16) Panel<Quant::kQ8_0> {
  Codes q[8][2][16];
  float scale[8][16];
};

static_assert(sizeof(Panel<Quant::kQ4_K>) == 16 * 148);
static_assert(sizeof(Panel<Quant::kQ5_K>) == 16 * 180);
static_assert(sizeof(Panel<Quant::kQ6_K>) == 16 * 212);
static_assert(sizeof(Panel<Quant::kIQ4_XS>) == 16 * 140);
static_assert(sizeof(Panel<Quant::kIQ4_NL>) == 16 * 160);
static_assert(sizeof(Panel<Quant::kQ8_0>) == 16 * 288);

// Packing and projection agree on the same physical address. With the
// higher-bit K formats and IQ4_NL, adjacent waves stream adjacent output
// blocks at each K step. This keeps the bytes and K reduction order intact.
template<Quant Type>
__device__ __forceinline__ unsigned PanelOffset(unsigned channel,
                                                unsigned block,
                                                unsigned channels,
                                                unsigned blocks) {
  if constexpr (Type == Quant::kQ5_K || Type == Quant::kQ6_K ||
                Type == Quant::kIQ4_NL)
    return block * channels + channel;
  return channel * blocks + block;
}

template<Quant Type>
__global__ void ReorderPanels(const void* __restrict__ data,
                              Panel<Type>* __restrict__ panels, unsigned tiles,
                              unsigned k) {
  const unsigned i = threadIdx.x + blockDim.x * blockIdx.x;
  unsigned row = i / 8, kb = i % 8;
  if (row >= tiles * 16)
    return;
  const unsigned k8 = k / 256;
  unsigned col = row % 16;
  const unsigned group = row >> 4,
                 idx = (group / k8) * 16 * k8 + col * k8 + group % k8;
  auto& out = panels[PanelOffset<Type>(group / k8, group % k8, tiles / k8, k8)];
  if constexpr (Type == Quant::kQ8_0 || Type == Quant::kIQ4_NL) {
    const unsigned source = idx * 8 + kb;
    if constexpr (Type == Quant::kIQ4_NL) {
      const auto& b = static_cast<const IQ4NLBlock*>(data)[source];
      __builtin_memcpy(&out.q[kb][col], b.qs, 16);
      out.scale[kb][col] = __half2float(b.d);
    } else {
      const auto& b = static_cast<const Q8_0Block*>(data)[source];
      __builtin_memcpy(&out.q[kb][0][col], b.qs, 16);
      __builtin_memcpy(&out.q[kb][1][col], b.qs + 16, 16);
      out.scale[kb][col] = __half2float(b.d);
    }
  } else if constexpr (Type == Quant::kQ5_K || Type == Quant::kQ4_K) {
    using Block = std::conditional_t<Type == Quant::kQ5_K, Q5KBlock, Q4KBlock>;
    const Block& b = static_cast<const Block*>(data)[idx];
    uint32_t lo[4], hi[4], hi0[4], hi1[4];
    LoadQuantWords16(b.qs + (kb >> 1) * 32, lo);
    LoadQuantWords16(b.qs + (kb >> 1) * 32 + 16, hi);
    int s = (kb & 1) * 4;
    Codes q{};
    unsigned h = 0;
    if constexpr (Type == Quant::kQ5_K) {
      LoadQuantWords16(b.qh, hi0);
      LoadQuantWords16(b.qh + 16, hi1);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      q[j] = ((lo[j] >> s) & 0x0f0f0f0fU) | (((hi[j] >> s) & 0x0f0f0f0fU) << 4);
      if constexpr (Type == Quant::kQ5_K) {
        h |= ((hi0[j] >> kb) & 0x01010101U) << j;
        h |= ((hi1[j] >> kb) & 0x01010101U) << (j + 4);
      }
    }
    out.lo[kb][col] = q;
    if constexpr (Type == Quant::kQ5_K)
      out.high[kb][col] = h;
    if (kb == 0)
      __builtin_memcpy(&out.base[col], &b, 4);
    if ((kb & 1) == 0) {
      unsigned char s0, m0, s1, m1;
      GetQKScaleMin(kb, b.scales, s0, m0);
      GetQKScaleMin(kb + 1, b.scales, s1, m1);
      out.meta[kb / 2][col] = s0 | (m0 << 8) | (s1 << 16) | (m1 << 24);
    }
  } else if constexpr (Type == Quant::kQ6_K) {
    const auto& b = static_cast<const Q6KBlock*>(data)[idx];
    unsigned segment = kb % 4, half = kb / 4;
    unsigned ql_off = 64 * half + 32 * (segment & 1);
    unsigned qh_off = 32 * half;
    unsigned s = (segment >> 1) * 4;
    unsigned h = segment * 2;
    unsigned lo0[4], lo1[4], hi0[4], hi1[4];
    LoadQuantWords16(b.ql + ql_off, lo0);
    LoadQuantWords16(b.ql + ql_off + 16, lo1);
    LoadQuantWords16(b.qh + qh_off, hi0);
    LoadQuantWords16(b.qh + qh_off + 16, hi1);
    Codes q;
    unsigned a = 0, d = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      q[j] =
          ((lo0[j] >> s) & 0x0f0f0f0fU) | (((lo1[j] >> s) & 0x0f0f0f0fU) << 4);
      a |= ((hi0[j] >> h) & 0x03030303U) << (2 * j);
      d |= ((hi1[j] >> h) & 0x03030303U) << (2 * j);
    }
    out.lo[kb][col] = q;
    out.high[kb][col] = a;
    out.high[8 + kb][col] = d;
    if (kb == 0)
      out.base[col] = __float_as_uint(__half2float(b.d));
    if (kb % 2 == 0)
      __builtin_memcpy(&out.meta[kb / 2][col], b.scales + 2 * kb, 4);
  } else if constexpr (Type == Quant::kIQ4_XS) {
    const auto& b = static_cast<const IQ4XSBlock*>(data)[idx];
    Codes q;
    __builtin_memcpy(&q, b.qs + 16 * kb, 16);
    out.lo[kb][col] = q;
    if (kb == 0)
      out.base[col] = __float_as_uint(__half2float(b.d));
    if (kb % 4 == 0) {
      unsigned v = 0;
#pragma unroll
      for (unsigned j = 0; j < 4; j++)
        v |= unsigned(GetIQ4XSScale(kb + j, b) + 32) << (j * 8);
      out.meta[kb / 4][col] = v;
    }
  }
}

struct PackedBlock {
  Codes q;
  unsigned high;
  float scale;
  float offset;
};

template<Quant Type>
__device__ __forceinline__ PackedBlock Fetch(const Panel<Type>& p, unsigned kb,
                                             unsigned col, unsigned half) {
  PackedBlock result{};
  if constexpr (Type == Quant::kIQ4_NL || Type == Quant::kQ8_0) {
    result.scale = p.scale[kb][col];
    if constexpr (Type == Quant::kQ8_0)
      result.q = p.q[kb][half][col];
    else
      result.q = p.q[kb][col];
  } else {
    result.q = p.lo[kb][col];
    auto base = p.base[col];
    if constexpr (Type == Quant::kQ5_K || Type == Quant::kQ4_K) {
      if constexpr (Type == Quant::kQ5_K)
        result.high = p.high[kb][col];
      const unsigned pair = p.meta[kb / 2][col] >> ((kb & 1) * 16);
      __half2 factors;
      __builtin_memcpy(&factors, &base, 4);
      const auto f = __half22float2(factors);
      result.scale = f.x * float(pair & 255U);
      result.offset = f.y * float((pair >> 8) & 255U);
    } else if constexpr (Type == Quant::kIQ4_XS) {
      const unsigned scale = p.meta[kb / 4][col] >> ((kb & 3) * 8);
      result.scale = __uint_as_float(base) * float(int(scale & 255U) - 32);
    } else if constexpr (Type == Quant::kQ6_K) {
      const unsigned scale = p.meta[kb / 2][col] >> (((kb & 1) * 2 + half) * 8);
      result.scale =
          __uint_as_float(base) * float(static_cast<signed char>(scale));
      result.high = p.high[kb + 8 * half][col];
    }
  }
  return result;
}

// One half-wave decodes the first 16 values of each channel, the other the
// next 16. Each unsigned byte can go straight to a float conversion.
// For Q4_K and Q5_K the 11-bit half significand multiplied by the integer
// scale (at most 63) and code (at most 31) fits in FP32. Fusing the subtract
// therefore keeps the same rounding as the native FP16 decoder. Bias removal
// for symmetric formats is exact for the same reason.
template<Quant Type>
__device__ __forceinline__ Fragment Decode(const PackedBlock& block,
                                           unsigned half) {
  union {
    unsigned words[4];
    unsigned char bytes[16];
  } codes;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned w = static_cast<unsigned>(block.q[i]);
    if constexpr (Type != Quant::kQ8_0)
      w = (w >> (4 * half)) & 0x0f0f0f0fU;
    if constexpr (Type == Quant::kQ5_K)
      w |= ((block.high >> (i + 4 * half)) & 0x01010101U) << 4;
    if constexpr (Type == Quant::kQ6_K)
      w |= ((block.high >> (2 * i)) & 0x03030303U) << 4;
    if constexpr (Type == Quant::kIQ4_XS || Type == Quant::kIQ4_NL)
      w = Iq4NlLookup4(w);
    if constexpr (Type == Quant::kIQ4_XS || Type == Quant::kIQ4_NL ||
                  Type == Quant::kQ8_0)
      w ^= 0x80808080U;
    codes.words[i] = w;
  }
  float offset = block.offset;
  if constexpr (Type == Quant::kQ6_K)
    offset = 32.0F * block.scale;
  if constexpr (Type == Quant::kIQ4_XS || Type == Quant::kIQ4_NL ||
                Type == Quant::kQ8_0)
    offset = 128.0F * block.scale;
  Fragment result;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    result.values[i] = static_cast<_Float16>(
        __fmaf_rn(static_cast<float>(codes.bytes[i]), block.scale, -offset));
  return result;
}

__device__ __forceinline__ void BroadcastPair(const Fragment& local,
                                              unsigned lane, Fragment& low,
                                              Fragment& high) {
  // Exchange with lane XOR 16 so WMMA sees two complete copies of each
  // fragment without performing the scalar dequantization twice.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto bits = local.words[i];
    auto other = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210,
                                              0xfedcba98, false, false);
    low.words[i] = lane < 16 ? bits : other;
    high.words[i] = lane < 16 ? other : bits;
  }
}

// A wave owns 16 channels for all the tokens of this verification. The
// weight reduction stays in increasing K16 order. Waves share a swizzled
// activation tile. Depth counts 32-element panels, so K is divisible by
// every selected depth and a load never straddles a 256-weight group.
template<Quant Type, int Tiles, int Waves, int Depth, bool Early, bool Prefetch,
         bool DoubleBuffer>
__global__ __launch_bounds__(Waves * 32) void PanelGemm(
    const Panel<Type>* __restrict__ weights, const uint4* __restrict__ input,
    float* __restrict__ output, unsigned rows, unsigned m, unsigned k) {
  constexpr unsigned kThreads = 32 * Waves;
  constexpr unsigned kVectors = 16 * Tiles * Depth * 4;
  constexpr int kLoads = (kVectors + kThreads - 1) / kThreads;
  constexpr int kCopies = DoubleBuffer ? 2 : 1;
  static_assert(8 % Depth == 0);
  struct Tile {
    uint4 vectors[Depth][Tiles][16][4];
  };
  __shared__ Tile activations[kCopies];
  const unsigned lane = threadIdx.x % 32;
  const unsigned group = blockIdx.x * Waves + threadIdx.x / 32;
  const unsigned col = lane % 16;
  const unsigned blocks = k / 32;
  Accum8 acc[Tiles]{};
  uint4 loaded[kLoads];
  PackedBlock next[Depth];

  const auto fetch_input = [&](unsigned start) {
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      const unsigned row = i / (4 * Depth);
      const unsigned elem = i % (4 * Depth);
      if (i < kVectors) {
        loaded[j] =
            row < rows ? input[(row * blocks + start) * 4 + elem] : uint4{};
      }
    }
  };
  const auto store = [&](Tile& tile) {
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      const unsigned row = i / (4 * Depth);
      const unsigned elem = i % (4 * Depth);
      const unsigned part = (elem % 4) ^ ((row ^ (row / 4)) & 3);
      if (i < kVectors)
        tile.vectors[elem / 4][row / 16][row % 16][part] = loaded[j];
    }
  };
  const auto fetch_weights = [&](unsigned start) {
    const auto& panel =
        weights[PanelOffset<Type>(group, start / 8, m / 16, k / 256)];
#pragma unroll
    for (int u = 0; u < Depth; ++u)
      next[u] = Fetch(panel, start % 8 + u, col, lane / 16);
  };

  fetch_input(0);
  if constexpr (Prefetch)
    fetch_weights(0);
  for (unsigned start = 0; start < blocks; start += Depth) {
    if constexpr (!Prefetch)
      fetch_weights(start);
    Tile& tile = activations[(start / Depth) % kCopies];
    PackedBlock current[Depth];
#pragma unroll
    for (int u = 0; u < Depth; ++u)
      current[u] = next[u];
    store(tile);
    __syncthreads();
    if (start + Depth < blocks) {
      if constexpr (Prefetch)
        fetch_weights(start + Depth);
      fetch_input(start + Depth);
    }
    Fragment low[Depth], high[Depth];
    const auto convert = [&](int u) {
      BroadcastPair(Decode<Type>(current[u], lane / 16), lane, low[u], high[u]);
    };
    if constexpr (Early) {
#pragma unroll
      for (int u = 0; u < Depth; ++u)
        convert(u);
    }
#pragma unroll
    for (int u = 0; u < Depth; ++u) {
      if constexpr (!Early)
        convert(u);
#pragma unroll
      for (int r = 0; r < Tiles; ++r) {
        Fragment a, b;
        const unsigned shift = (col ^ (col / 4)) & 3;
        const auto& src = tile.vectors[u][r][col];
        a.halves[0] = src[shift];
        a.halves[1] = src[shift ^ 1];
        b.halves[0] = src[shift ^ 2];
        b.halves[1] = src[shift ^ 3];
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            a.values, low[u].values, acc[r]);
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            b.values, high[u].values, acc[r]);
      }
    }
    if constexpr (!DoubleBuffer)
      __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned row = t * 16 + 2 * i + lane / 16;
      if (row < rows)
        output[row * m + 16 * group + col] = acc[t][i];
    }
  }
}

template<Quant Type>
void Launch(const void* panel, const void* x, float* y, unsigned n, unsigned m,
            unsigned k, hipStream_t stream) {
  const auto run = [&]<int Tiles, int Waves, int Depth, bool Early = false,
                       bool Prefetch = false, bool DoubleBuffer = false>() {
    PanelGemm<Type, Tiles, Waves, Depth, Early, Prefetch, DoubleBuffer>
        <<<m / (16 * Waves), 32 * Waves, 0, stream>>>(
            static_cast<const Panel<Type>*>(panel),
            static_cast<const uint4*>(x), y, n, m, k);
  };
  // Cold-weight measurements group shapes by format, activation
  // tile count and whether enough output channels are available to fill
  // the machine with short K tiles.
  const bool wide = m >= 16384;
  constexpr bool bytes = Type == Quant::kQ8_0;
  constexpr bool six = Type == Quant::kQ6_K;
  constexpr bool nonlinear = Type == Quant::kIQ4_XS;
  constexpr bool deep =
      Type == Quant::kQ5_K || Type == Quant::kIQ4_NL || nonlinear;
  switch ((n + 15) / 16) {
    case 1:
      if constexpr (bytes)
        return run.template operator()<1, 4, 4, false, true>();
      if constexpr (six || Type == Quant::kIQ4_NL)
        return wide ? run.template operator()<1, 8, 2, false, false, true>()
                    : run.template operator()<1, 8, 4>();
      if constexpr (nonlinear)
        return wide ? run.template operator()<1, 4, 2, false, false, true>()
                    : run.template operator()<1, 4, 4, true>();
      return run.template operator()<1, 4, 4>();
    case 2:
      if constexpr (bytes)
        return run.template operator()<2, 4, 4, false, true>();
      if constexpr (nonlinear)
        return run.template operator()<2, 8, 4>();
      return wide ? run.template operator() < 2, 8, 2, false, false,
             six || Type == Quant::kQ5_K > ()
                  : run.template operator()<2, 4, 4>();
    case 3:
      if constexpr (bytes)
        return run.template operator()<3, 4, 4, false, true>();
      if (wide)
        return run.template operator()<3, 8, 2>();
      if constexpr (deep)
        return run.template operator()<3, 8, 4>();
      return run.template operator()<3, 4, 4, six>();
    case 4:
      if constexpr (bytes)
        return run.template operator()<4, 4, 4, false, true>();
      if constexpr (six)
        return run.template operator()<4, 4, 4>();
      if constexpr (nonlinear)
        return wide ? run.template operator()<4, 8, 2>()
                    : run.template operator()<4, 8, 4>();
      if constexpr (deep)
        return wide ? run.template operator()<4, 4, 4>()
                    : run.template operator()<4, 8, 4>();
      return wide ? run.template operator()<4, 4, 4>()
                  : run.template operator()<4, 8, 2, false, false, true>();
    case 5:
      if constexpr (bytes)
        return run.template operator()<5, 4, 2, false, true, true>();
      if constexpr (Type == Quant::kQ5_K)
        return run.template operator()<5, 8, 4>();
      if constexpr (nonlinear)
        return wide ? run.template operator()<5, 4, 4>()
                    : run.template operator()<5, 8, 2>();
      if constexpr (Type == Quant::kQ4_K)
        return wide ? run.template operator()<5, 4, 2, true, true>()
                    : run.template operator()<5, 8, 2>();
      return run.template operator()<5, 8, 2>();
    case 6:
      if constexpr (six)
        return run.template operator()<6, 8, 4>();
      if constexpr (nonlinear)
        return wide ? run.template operator()<6, 4, 2, true>()
                    : run.template operator()<6, 8, 2, true>();
      if constexpr (Type == Quant::kQ5_K)
        return wide ? run.template operator()<6, 4, 2, true, true>()
                    : run.template operator()<6, 8, 2, false, false, true>();
      return run.template operator()<6, 4, 2, true, true>();
    default:
      throw std::invalid_argument("invalid Qwen verification panel width");
  }
}

template<class Visitor>
std::size_t Visit(Quant type, Visitor visit) {
  switch (type) {
    case Quant::kQ4_K:
      return visit.template operator()<Quant::kQ4_K>();
    case Quant::kQ5_K:
      return visit.template operator()<Quant::kQ5_K>();
    case Quant::kQ6_K:
      return visit.template operator()<Quant::kQ6_K>();
    case Quant::kIQ4_XS:
      return visit.template operator()<Quant::kIQ4_XS>();
    case Quant::kIQ4_NL:
      return visit.template operator()<Quant::kIQ4_NL>();
    case Quant::kQ8_0:
      return visit.template operator()<Quant::kQ8_0>();
    default:
      return 0;
  }
}

__global__ void VerificationSwiGlu(const float* gate, const float* up,
                                   __half* output, unsigned elements) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    const float g = gate[i];
    float value = __fmul_rn(g * (1.0F / (1.0F + expf(-g))), up[i]);
    // Match the separate FP32 producer even at a halfway conversion.
    asm volatile("" : "+v"(value));
    output[i] = __float2half_rn(value);
  }
}

}  // namespace

std::size_t VerificationPanelBytes(Quant type, std::size_t m,
                                   std::size_t k) noexcept {
  constexpr auto limit = std::numeric_limits<unsigned>::max();
  if (m == 0 || k == 0 || m % 128 || k % 256 || m > limit / k ||
      m > limit / kMaxPanelRows || k > limit / kMaxPanelRows)
    return 0;
  return Visit(type, [&]<Quant Type>() {
    return (m / 16) * (k / 256) * sizeof(Panel<Type>);
  });
}

void PackVerificationPanel(Quant type, const void* weight, void* destination,
                           std::size_t m, std::size_t k, hipStream_t stream) {
  if (!VerificationPanelBytes(type, m, k) || !weight || !destination)
    throw std::invalid_argument("invalid Qwen verification weight panel");
  const unsigned groups = static_cast<unsigned>((m / 16) * (k / 256));
  Visit(type, [&]<Quant Type>() {
    ReorderPanels<Type><<<(groups + 1) / 2, 256, 0, stream>>>(
        weight, static_cast<Panel<Type>*>(destination), groups,
        static_cast<unsigned>(k));
    return std::size_t{1};
  });
}

void LaunchVerificationPanel(Quant type, const void* panel,
                             const void* activation, float* result,
                             std::size_t n, std::size_t m, std::size_t k,
                             hipStream_t stream) {
  if (n == 0 || n > kMaxPanelRows || !VerificationPanelBytes(type, m, k) ||
      !panel || !activation || !result)
    throw std::invalid_argument("invalid Qwen verification matrix");
  Visit(type, [&]<Quant Type>() {
    Launch<Type>(panel, activation, result, static_cast<unsigned>(n),
                 static_cast<unsigned>(m), static_cast<unsigned>(k), stream);
    return std::size_t{1};
  });
}

void LaunchVerificationSwiGlu(const float* gate, const float* up, void* result,
                              std::size_t rows, std::size_t width,
                              hipStream_t stream) {
  const auto size = static_cast<unsigned>(rows * width);
  VerificationSwiGlu<<<(size + 255) / 256, 256, 0, stream>>>(
      gate, up, static_cast<__half*>(result), size);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
