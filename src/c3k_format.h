#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace cascade {

// Cascade-3 KING packed container format (.c3k, v1).
// Single-file binary layout:
//   [0 .. 63]                           : C3kHeader (64 bytes, little-endian)
//   [64 .. 64 + manifest_bytes - 1]     : UTF-8 JSON manifest (config + all 6,243 tensor offsets & SHA-256s)
//   [core_data_offset .. +core_bytes]   : 4096B-aligned section of all 355 non-expert core tensors (raw BF16/F32, 256B-aligned each)
//   [experts_data_offset .. +exp_bytes] : 4096B-aligned contiguous slab of all 23 * 128 routed experts in routing order:
//                                         for moe_slot in [0..22], expert_id in [0..127]:
//                                           up_proj  IQ4_NL_SOA32 (qs[1856, 84, 16B] | scales[1856, 84] fp16) = 2,806,272 B
//                                           down_proj IQ4_NL_SOA32 (qs[2688, 58, 16B] | scales[2688, 58] fp16) = 2,806,272 B
//                                         total per expert = 5,612,544 B (256B aligned per sub-array, 1024B per expert).

static constexpr char kC3kMagic[8] = {'C', '3', 'K', 'P', 'A', 'C', 'K', '\0'};
static constexpr uint32_t kC3kVersion = 1;
static constexpr uint64_t kC3kPageAlign = 4096;
static constexpr uint64_t kC3kTensorAlign = 256;
static constexpr uint64_t kC3kReservedManifestRegion = 4ULL * 1024ULL * 1024ULL; // 4 MiB reserved for header + JSON manifest

struct C3kHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t manifest_offset;
    uint64_t manifest_bytes;
    uint64_t core_data_offset;
    uint64_t core_data_bytes;
    uint64_t experts_data_offset;
    uint64_t experts_data_bytes;
};
static_assert(sizeof(C3kHeader) == 64, "C3kHeader must be exactly 64 bytes");

// Canonical 32-wide IQ4_NL non-linear codebook (identical to GGML kvalues_iq4nl).
static constexpr int kIq4NlBlockSize = 32;
static constexpr int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Canonical 32-wide Q8_0 symmetric block quantization (identical to GGML Q8_0, SoA layout).
static constexpr int kQ80BlockSize = 32;

inline constexpr size_t iq4_nl_qs_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K / kIq4NlBlockSize) * 16ULL;
}

inline constexpr size_t iq4_nl_scales_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K / kIq4NlBlockSize) * 2ULL;
}

inline constexpr size_t iq4_nl_matrix_bytes(int N, int K) {
    return iq4_nl_qs_bytes(N, K) + iq4_nl_scales_bytes(N, K);
}

inline constexpr size_t q8_0_qs_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K);
}

inline constexpr size_t q8_0_scales_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K / kQ80BlockSize) * 2ULL;
}

inline constexpr size_t q8_0_matrix_bytes(int N, int K) {
    return q8_0_qs_bytes(N, K) + q8_0_scales_bytes(N, K);
}

inline constexpr uint64_t align_up(uint64_t val, uint64_t align) {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

inline float bf16_to_f32_host(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// IEEE 754 round-to-nearest-even FP32 -> FP16
inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu);
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFF) {
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13) | 1u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    const int unbiased = exp - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased < -14) {
        if (unbiased < -25) {
            return sign;
        }
        const uint32_t m = mant | 0x800000u;
        const int shift = (-14 - unbiased) + 13; // 14..24
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = m & (round_bit - 1u);
        uint32_t res = m >> shift;
        if ((m & round_bit) && (sticky != 0u || (res & 1u))) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }

    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15) << 10;
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp += 0x0400u;
        }
    }
    return static_cast<uint16_t>(sign | h_exp | h_mant);
}

// IEEE 754 FP16 -> FP32
inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline int best_index_iq4nl(const float mid[15], float x) {
    int l = 15;
    for (int k = 0; k < 15; ++k) {
        l -= (x < mid[k]) ? 1 : 0;
    }
    return l;
}

// Quantizes one 32-element block using exact GGML IQ4_NL (ntry=7 squared-weight scale search).
// Packing order matches GGML half-split layout:
//   qs[j] & 0x0F -> element j       (j = 0..15)
//   qs[j] >> 4   -> element j + 16  (j = 0..15)
inline void quantize_block_iq4_nl(const float xb[32], uint8_t qs[16], uint16_t& d_f16) {
    static constexpr float kMid[15] = {
        -115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f, -4.5f,
        7.0f, 19.0f, 31.5f, 45.5f, 61.0f, 79.0f, 101.0f
    };
    static constexpr float kFval[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
        1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
    };
    static constexpr int kNtry = 7;
    static constexpr int kNt = 2 * kNtry + 2; // 16

    float amax = 0.0f;
    float max_v = 0.0f;
    float weight[32];
    for (int j = 0; j < 32; ++j) {
        const float v = xb[j];
        weight[j] = v * v;
        const float ax = std::fabs(v);
        if (ax > amax) {
            amax = ax;
            max_v = v;
        }
    }

    if (amax < 1e-15f) {
        d_f16 = 0;
        std::memset(qs, 0, 16);
        return;
    }

    float idt[kNt];
    float sqx[kNt];
    float sq2[kNt];
    const float d0 = -max_v / kFval[0];
    idt[0] = 1.0f / d0;
    for (int t = 1; t < kNt; ++t) {
        idt[t] = (static_cast<float>(t - 1 - kNtry) + kFval[0]) / max_v;
    }
    for (int t = 0; t < kNt; ++t) {
        sqx[t] = 0.0f;
        sq2[t] = 0.0f;
    }

    for (int j = 0; j < 32; ++j) {
        const float w = weight[j];
        const float v = xb[j];
        for (int t = 0; t < kNt; ++t) {
            const float q = kFval[best_index_iq4nl(kMid, idt[t] * v)];
            sqx[t] += w * q * v;
            sq2[t] += w * q * q;
        }
    }

    float d = (sq2[0] > 0.0f) ? (sqx[0] / sq2[0]) : 0.0f;
    float best = d * sqx[0];
    for (int t = 1; t < kNt; ++t) {
        if (sq2[t] > 0.0f && sqx[t] * sqx[t] > best * sq2[t]) {
            d = sqx[t] / sq2[t];
            best = d * sqx[t];
        }
    }

    d_f16 = f32_to_f16_bits(d);
    const float d_eff = f16_bits_to_f32(d_f16);
    if (d_eff == 0.0f) {
        std::memset(qs, 0, 16);
        return;
    }

    const float inv_d = 1.0f / d_eff;
    uint8_t L[32];
    for (int j = 0; j < 32; ++j) {
        L[j] = static_cast<uint8_t>(best_index_iq4nl(kMid, inv_d * xb[j]));
    }
    for (int j = 0; j < 16; ++j) {
        qs[j] = static_cast<uint8_t>(L[j] | (L[j + 16] << 4));
    }
}

// Quantizes BF16 row-major matrix [N, K] into IQ4_NL_SOA32 layout:
//   qs_dst     : [N, K/32, 16] uint8
//   scales_dst : [N, K/32] uint16 (IEEE FP16)
// Returns count of non-finite source elements encountered (must be 0).
inline size_t quantize_bf16_matrix_iq4_nl_soa32(const uint16_t* bf16_src, int N, int K,
                                                uint8_t* qs_dst, uint16_t* scales_dst) {
    if ((K % kIq4NlBlockSize) != 0) {
        throw std::runtime_error("quantize_bf16_matrix_iq4_nl_soa32: K must be divisible by 32");
    }
    const int nb = K / kIq4NlBlockSize;
    size_t non_finite = 0;
    float xb[32];
    for (int row = 0; row < N; ++row) {
        const uint16_t* src_row = bf16_src + static_cast<size_t>(row) * K;
        uint8_t* qs_row = qs_dst + static_cast<size_t>(row) * nb * 16ULL;
        uint16_t* sc_row = scales_dst + static_cast<size_t>(row) * nb;
        for (int b = 0; b < nb; ++b) {
            const uint16_t* sblk = src_row + static_cast<size_t>(b) * 32ULL;
            for (int j = 0; j < 32; ++j) {
                const float v = bf16_to_f32_host(sblk[j]);
                if (!std::isfinite(v)) ++non_finite;
                xb[j] = v;
            }
            quantize_block_iq4_nl(xb, qs_row + static_cast<size_t>(b) * 16ULL, sc_row[b]);
        }
    }
    return non_finite;
}

inline void dequantize_matrix_iq4_nl_soa32(const uint8_t* qs_src, const uint16_t* scales_src,
                                           int N, int K, float* f32_dst) {
    const int nb = K / kIq4NlBlockSize;
    for (int row = 0; row < N; ++row) {
        const uint8_t* qs_row = qs_src + static_cast<size_t>(row) * nb * 16ULL;
        const uint16_t* sc_row = scales_src + static_cast<size_t>(row) * nb;
        float* dst_row = f32_dst + static_cast<size_t>(row) * K;
        for (int b = 0; b < nb; ++b) {
            const float d = f16_bits_to_f32(sc_row[b]);
            const uint8_t* q = qs_row + static_cast<size_t>(b) * 16ULL;
            float* out = dst_row + static_cast<size_t>(b) * 32ULL;
            for (int j = 0; j < 16; ++j) {
                out[j] = d * static_cast<float>(kIq4NlValues[q[j] & 0x0Fu]);
                out[j + 16] = d * static_cast<float>(kIq4NlValues[q[j] >> 4]);
            }
        }
    }
}

// Quantizes one 32-element block using canonical symmetric Q8_0 (FP16 scale, int8 [-127..127]).
inline void quantize_block_q8_0(const float xb[32], int8_t qs[32], uint16_t& d_f16) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float ax = std::fabs(xb[j]);
        if (ax > amax) amax = ax;
    }
    const float d = amax / 127.0f;
    d_f16 = f32_to_f16_bits(d);
    const float d_eff = f16_bits_to_f32(d_f16);
    if (d_eff == 0.0f) {
        std::memset(qs, 0, 32);
        return;
    }
    const float inv_d = 1.0f / d_eff;
    for (int j = 0; j < 32; ++j) {
        const long v = std::lround(xb[j] * inv_d);
        const long clamped = (v < -127) ? -127 : ((v > 127) ? 127 : v);
        qs[j] = static_cast<int8_t>(clamped);
    }
}

// Quantizes BF16 row-major matrix [N, K] into Q8_0_SOA32 layout:
//   qs_dst     : [N, K/32, 32] int8
//   scales_dst : [N, K/32] uint16 (IEEE FP16)
// Returns count of non-finite source elements encountered (must be 0).
inline size_t quantize_bf16_matrix_q8_0_soa32(const uint16_t* bf16_src, int N, int K,
                                              int8_t* qs_dst, uint16_t* scales_dst) {
    if ((K % kQ80BlockSize) != 0) {
        throw std::runtime_error("quantize_bf16_matrix_q8_0_soa32: K must be divisible by 32");
    }
    const int nb = K / kQ80BlockSize;
    size_t non_finite = 0;
    float xb[32];
    for (int row = 0; row < N; ++row) {
        const uint16_t* src_row = bf16_src + static_cast<size_t>(row) * K;
        int8_t* qs_row = qs_dst + static_cast<size_t>(row) * K;
        uint16_t* sc_row = scales_dst + static_cast<size_t>(row) * nb;
        for (int b = 0; b < nb; ++b) {
            const uint16_t* sblk = src_row + static_cast<size_t>(b) * 32ULL;
            for (int j = 0; j < 32; ++j) {
                const float v = bf16_to_f32_host(sblk[j]);
                if (!std::isfinite(v)) ++non_finite;
                xb[j] = v;
            }
            quantize_block_q8_0(xb, qs_row + static_cast<size_t>(b) * 32ULL, sc_row[b]);
        }
    }
    return non_finite;
}

inline void dequantize_matrix_q8_0_soa32(const int8_t* qs_src, const uint16_t* scales_src,
                                         int N, int K, float* f32_dst) {
    const int nb = K / kQ80BlockSize;
    for (int row = 0; row < N; ++row) {
        const int8_t* qs_row = qs_src + static_cast<size_t>(row) * K;
        const uint16_t* sc_row = scales_src + static_cast<size_t>(row) * nb;
        float* dst_row = f32_dst + static_cast<size_t>(row) * K;
        for (int b = 0; b < nb; ++b) {
            const float d = f16_bits_to_f32(sc_row[b]);
            const int8_t* q = qs_row + static_cast<size_t>(b) * 32ULL;
            float* out = dst_row + static_cast<size_t>(b) * 32ULL;
            for (int j = 0; j < 32; ++j) {
                out[j] = d * static_cast<float>(q[j]);
            }
        }
    }
}

} // namespace cascade
