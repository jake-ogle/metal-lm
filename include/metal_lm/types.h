#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace metal_lm {

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
    U32 = 4,
    U8 = 5,
    F8_E4M3 = 6,
};

constexpr size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32:  return 4;
        case DType::F16:  return 2;
        case DType::BF16: return 2;
        case DType::I32:  return 4;
        case DType::U32:  return 4;
        case DType::U8:   return 1;
        case DType::F8_E4M3: return 1;
    }
    return 0;
}

constexpr std::string_view dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:  return "F32";
        case DType::F16:  return "F16";
        case DType::BF16: return "BF16";
        case DType::I32:  return "I32";
        case DType::U32:  return "U32";
        case DType::U8:   return "U8";
        case DType::F8_E4M3: return "F8_E4M3";
    }
    return "UNKNOWN";
}

// IEEE-754 bfloat16 <-> float32 conversion helpers (round-to-nearest-even).
inline uint16_t fp32_to_bf16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        // Preserve NaN as quiet NaN
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_fp32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return std::bit_cast<float>(bits);
}

// IEEE-754 float16 <-> float32 conversion helpers (round-to-nearest-even).
inline uint16_t fp32_to_fp16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (unbiased < -14) {
        // Subnormal fp16
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - unbiased);
        uint32_t half_bit = 1u << (shift + 12);
        uint32_t shifted = mant >> (shift + 13);
        uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
        if (rem > half_bit || (rem == half_bit && (shifted & 1u))) {
            shifted += 1u;
        }
        return static_cast<uint16_t>(sign | shifted);
    }

    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant += 1u;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp += 1u;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Normalize subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

} // namespace metal_lm
