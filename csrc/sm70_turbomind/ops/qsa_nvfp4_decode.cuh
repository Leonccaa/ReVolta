// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qsa_nvfp4 {

__device__ __forceinline__ uint4 decode_e2m1x8_u4(unsigned packed,
                                                  half2 scale) {
  // The positive E2M1 values all have a zero low byte in FP16. A pair
  // of adjacent nibbles selects the two high bytes via PRMT.
  uint4 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned byte = (packed >> (8 * i)) & 0xffu;
    const unsigned hi = __byte_perm(0x3e3c3800u, 0x46444240u, byte & 0x77u);
    const unsigned pair = ((hi & 0xffu) << 8) | ((hi & 0xff00u) << 16) |
                          ((byte & 8u) << 12) | ((byte & 0x80u) << 24);
    const half2 values = __hmul2(*reinterpret_cast<const half2*>(&pair), scale);
    reinterpret_cast<unsigned*>(&r)[i] =
        *reinterpret_cast<const unsigned*>(&values);
  }
  return r;
}

__device__ __forceinline__ half nvfp4_kv_hmma_scale(uint8_t scale_code) {
  const unsigned code = scale_code;
  const unsigned mag = code & 0x7fU;
  if (mag == 0x7fU) return __ushort_as_half(0x0000U);
  const unsigned short bits =
      static_cast<unsigned short>(((code & 0x80U) << 8U) | (mag << 7U));
  return __float2half_rn(__half2float(__ushort_as_half(bits)) * 256.f);
}

}  // namespace qsa_nvfp4
