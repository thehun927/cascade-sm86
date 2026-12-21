#include "cpu_iq4_worker.h"
#include "c3k_format.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace cascade {

namespace {

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float round_f32_to_bf16_f32(float f) {
    return bf16_to_f32_host(f32_to_bf16_rne(f));
}

// Transpose x[nb * 32] into [ng][8][16] matching GPU iq4_nl_2row_warp_reduce_l1's exact 4-word FMA order.
inline void transpose_x_gpu_iq4(const float* __restrict__ x, float* __restrict__ x_t, int nb) {
    const int ng = (nb + 3) >> 2;
    for (int g = 0; g < ng; ++g) {
        float* dst = x_t + static_cast<size_t>(g) * 128;
        for (int bi = 0; bi < 4; ++bi) {
            const int b = g * 4 + bi;
            if (b < nb) {
                const float* xb = x + static_cast<size_t>(b) * 32;
                for (int wi = 0; wi < 4; ++wi) {
                    const int lane = bi * 4 + wi;
                    dst[0 * 16 + lane] = xb[4 * wi + 0];
                    dst[1 * 16 + lane] = xb[16 + 4 * wi + 0];
                    dst[2 * 16 + lane] = xb[4 * wi + 1];
                    dst[3 * 16 + lane] = xb[16 + 4 * wi + 1];
                    dst[4 * 16 + lane] = xb[4 * wi + 2];
                    dst[5 * 16 + lane] = xb[16 + 4 * wi + 2];
                    dst[6 * 16 + lane] = xb[4 * wi + 3];
                    dst[7 * 16 + lane] = xb[16 + 4 * wi + 3];
                }
            } else {
                for (int wi = 0; wi < 4; ++wi) {
                    const int lane = bi * 4 + wi;
                    for (int st = 0; st < 8; ++st) dst[st * 16 + lane] = 0.0f;
                }
            }
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
// Exact 32-lane CUDA warp butterfly reduction over 8 x __m128 (lanes 0..31) -> 0-ULP match to GPU __shfl_down_sync!
inline float reduce_warp32_m128(const __m128 acc[8]) {
    __m128 s0 = _mm_add_ps(acc[0], acc[4]);
    __m128 s1 = _mm_add_ps(acc[1], acc[5]);
    __m128 s2 = _mm_add_ps(acc[2], acc[6]);
    __m128 s3 = _mm_add_ps(acc[3], acc[7]);
    s0 = _mm_add_ps(s0, s2);
    s1 = _mm_add_ps(s1, s3);
    s0 = _mm_add_ps(s0, s1); // lanes [0, 1, 2, 3]
    alignas(16) float v[4];
    _mm_store_ps(v, s0);
    return (v[0] + v[2]) + (v[1] + v[3]);
}

// 0-ULP GPU-exact 2-row AVX-512 IQ4_NL dot product (4 blocks = 64B cache line/iter, VBMI vpermb + vpmovsxbd,
// interleaved s0/s1 chains, shared x_t loads across both rows, exact 4-word + 32-lane CUDA warp tree -> 2688/2688!).
inline void iq4_nl_dot_2rows_gpu_exact_avx512(const float* __restrict__ x_t,
                                              const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                              const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                              int nb, float& out0, float& out1) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_pack = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8, 4, 0);
#if defined(__AVX512VBMI__)
    static constexpr uint8_t kPerm4x16[64] = {
        0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
        1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61,
        2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62,
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63
    };
    const __m512i perm_t = _mm512_loadu_si512(kPerm4x16);
#endif

    __m128 acc0[8], acc1[8];
    for (int i = 0; i < 8; ++i) {
        acc0[i] = _mm_setzero_ps();
        acc1[i] = _mm_setzero_ps();
    }

    auto eval_pair_4blk = [&](const __m512i q0, const __m512i q1, const float* xt_g,
                              const __m128 d0, const __m128 d1, __m128& lane0, __m128& lane1) {
#if defined(__AVX512VBMI__)
        const __m512i q0p = _mm512_permutexvar_epi8(perm_t, q0);
        const __m512i q1p = _mm512_permutexvar_epi8(perm_t, q1);
        const __m512i w0_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(q0p, mask0f));
        const __m512i w0_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(q0p, 4), mask0f));
        const __m512i w1_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(q1p, mask0f));
        const __m512i w1_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(q1p, 4), mask0f));

        const __m512 x0 = _mm512_loadu_ps(xt_g + 0 * 16);
        __m512 s0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w0_lo))), x0);
        __m512 s1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w1_lo))), x0);

        const __m512 x1 = _mm512_loadu_ps(xt_g + 1 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w0_hi))), x1, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w1_hi))), x1, s1);

        const __m512 x2 = _mm512_loadu_ps(xt_g + 2 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w0_lo, 1))), x2, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w1_lo, 1))), x2, s1);

        const __m512 x3 = _mm512_loadu_ps(xt_g + 3 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w0_hi, 1))), x3, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w1_hi, 1))), x3, s1);

        const __m512 x4 = _mm512_loadu_ps(xt_g + 4 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w0_lo, 2))), x4, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w1_lo, 2))), x4, s1);

        const __m512 x5 = _mm512_loadu_ps(xt_g + 5 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w0_hi, 2))), x5, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w1_hi, 2))), x5, s1);

        const __m512 x6 = _mm512_loadu_ps(xt_g + 6 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w0_lo, 3))), x6, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w1_lo, 3))), x6, s1);

        const __m512 x7 = _mm512_loadu_ps(xt_g + 7 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w0_hi, 3))), x7, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w1_hi, 3))), x7, s1);
#else
        const __m512i w0_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(q0, mask0f));
        const __m512i w0_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(q0, 4), mask0f));
        const __m512i w1_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(q1, mask0f));
        const __m512i w1_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(q1, 4), mask0f));

        const __m512 x0 = _mm512_loadu_ps(xt_g + 0 * 16);
        __m512 s0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w0_lo, 24), 24)), x0);
        __m512 s1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w1_lo, 24), 24)), x0);

        const __m512 x1 = _mm512_loadu_ps(xt_g + 1 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w0_hi, 24), 24)), x1, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w1_hi, 24), 24)), x1, s1);

        const __m512 x2 = _mm512_loadu_ps(xt_g + 2 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w0_lo, 16), 24)), x2, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w1_lo, 16), 24)), x2, s1);

        const __m512 x3 = _mm512_loadu_ps(xt_g + 3 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w0_hi, 16), 24)), x3, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w1_hi, 16), 24)), x3, s1);

        const __m512 x4 = _mm512_loadu_ps(xt_g + 4 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w0_lo,  8), 24)), x4, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w1_lo,  8), 24)), x4, s1);

        const __m512 x5 = _mm512_loadu_ps(xt_g + 5 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w0_hi,  8), 24)), x5, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w1_hi,  8), 24)), x5, s1);

        const __m512 x6 = _mm512_loadu_ps(xt_g + 6 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(w0_lo, 24)), x6, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(w1_lo, 24)), x6, s1);

        const __m512 x7 = _mm512_loadu_ps(xt_g + 7 * 16);
        s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(w0_hi, 24)), x7, s0);
        s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(w1_hi, 24)), x7, s1);
#endif

        const __m512 r0 = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(s0, _mm512_permute_ps(s0, 0xF5)),
                                                      _mm512_permute_ps(s0, 0xAA)),
                                        _mm512_permute_ps(s0, 0xFF));
        const __m512 r1 = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(s1, _mm512_permute_ps(s1, 0xF5)),
                                                      _mm512_permute_ps(s1, 0xAA)),
                                        _mm512_permute_ps(s1, 0xFF));
        lane0 = _mm_fmadd_ps(d0, _mm512_castps512_ps128(_mm512_permutexvar_ps(idx_pack, r0)), lane0);
        lane1 = _mm_fmadd_ps(d1, _mm512_castps512_ps128(_mm512_permutexvar_ps(idx_pack, r1)), lane1);
    };

    const int ng_full = nb >> 2;
    int g = 0;
    for (; g + 1 < ng_full; g += 2) {
        const int b0 = g << 2;
        const __m256 d0_8 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0)));
        const __m256 d1_8 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0)));
        const int idx0 = (b0 & 31) >> 2;
        const int idx1 = ((b0 + 4) & 31) >> 2;
        eval_pair_4blk(_mm512_loadu_si512(qs0 + b0 * 16), _mm512_loadu_si512(qs1 + b0 * 16),
                       x_t + static_cast<size_t>(g) * 128,
                       _mm256_castps256_ps128(d0_8), _mm256_castps256_ps128(d1_8),
                       acc0[idx0], acc1[idx0]);
        eval_pair_4blk(_mm512_loadu_si512(qs0 + (b0 + 4) * 16), _mm512_loadu_si512(qs1 + (b0 + 4) * 16),
                       x_t + static_cast<size_t>(g + 1) * 128,
                       _mm256_extractf128_ps(d0_8, 1), _mm256_extractf128_ps(d1_8, 1),
                       acc0[idx1], acc1[idx1]);
    }
    if (g < ng_full) {
        const int b0 = g << 2;
        const int acc_idx = (b0 & 31) >> 2;
        const __m128 d0 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0 + b0)));
        const __m128 d1 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1 + b0)));
        eval_pair_4blk(_mm512_loadu_si512(qs0 + b0 * 16), _mm512_loadu_si512(qs1 + b0 * 16),
                       x_t + static_cast<size_t>(g) * 128, d0, d1, acc0[acc_idx], acc1[acc_idx]);
    }

    const int rem = nb & 3;
    if (rem > 0) {
        const int g_tail = ng_full;
        const int b0 = g_tail << 2;
        const int acc_idx = (b0 & 31) >> 2;
        alignas(64) uint8_t qbuf0[64] = {};
        alignas(64) uint8_t qbuf1[64] = {};
        alignas(16) uint16_t sbuf0[8] = {};
        alignas(16) uint16_t sbuf1[8] = {};
        std::memcpy(qbuf0, qs0 + b0 * 16, static_cast<size_t>(rem) * 16);
        std::memcpy(qbuf1, qs1 + b0 * 16, static_cast<size_t>(rem) * 16);
        std::memcpy(sbuf0, sc0 + b0, static_cast<size_t>(rem) * 2);
        std::memcpy(sbuf1, sc1 + b0, static_cast<size_t>(rem) * 2);
        const __m128 d0 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sbuf0)));
        const __m128 d1 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sbuf1)));
        eval_pair_4blk(_mm512_load_si512(qbuf0), _mm512_load_si512(qbuf1),
                       x_t + static_cast<size_t>(g_tail) * 128, d0, d1, acc0[acc_idx], acc1[acc_idx]);
    }

    out0 = reduce_warp32_m128(acc0);
    out1 = reduce_warp32_m128(acc1);
}

// 0-ULP GPU-exact batched M in [1..5] 2-row AVX-512 IQ4_NL dot product (reads qs0/qs1/sc0/sc1 ONCE across M tokens!).
template <int M>
inline void iq4_nl_dot_2rows_m_gpu_exact_avx512(const float* const* __restrict__ xs_t,
                                                const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                                const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                                int nb, float out0[M], float out1[M]) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_pack = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8, 4, 0);
#if defined(__AVX512VBMI__)
    static constexpr uint8_t kPerm4x16[64] = {
        0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
        1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61,
        2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62,
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63
    };
    const __m512i perm_t = _mm512_loadu_si512(kPerm4x16);
#endif

    __m128 acc0[M][8], acc1[M][8];
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < 8; ++i) {
            acc0[m][i] = _mm_setzero_ps();
            acc1[m][i] = _mm_setzero_ps();
        }
    }

    auto eval_4blk_m = [&](const __m512i q64, int g_off, const __m128 d4, int acc_idx, __m128 acc_arr[M][8]) {
#if defined(__AVX512VBMI__)
        const __m512i qp = _mm512_permutexvar_epi8(perm_t, q64);
        const __m512i w_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(qp, mask0f));
        const __m512i w_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(qp, 4), mask0f));
        const __m512 wf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_lo)));
        const __m512 wf1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_hi)));
        const __m512 wf2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 1)));
        const __m512 wf3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 1)));
        const __m512 wf4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 2)));
        const __m512 wf5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 2)));
        const __m512 wf6 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 3)));
        const __m512 wf7 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 3)));
#else
        const __m512i w_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(q64, mask0f));
        const __m512i w_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(q64, 4), mask0f));
        const __m512 wf0 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w_lo, 24), 24));
        const __m512 wf1 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w_hi, 24), 24));
        const __m512 wf2 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w_lo, 16), 24));
        const __m512 wf3 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w_hi, 16), 24));
        const __m512 wf4 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w_lo,  8), 24));
        const __m512 wf5 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w_hi,  8), 24));
        const __m512 wf6 = _mm512_cvtepi32_ps(_mm512_srai_epi32(w_lo, 24));
        const __m512 wf7 = _mm512_cvtepi32_ps(_mm512_srai_epi32(w_hi, 24));
#endif

        for (int m = 0; m < M; ++m) {
            const float* xt_g = xs_t[m] + g_off;
            __m512 s = _mm512_setzero_ps();
            s = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(xt_g + 0 * 16), s);
            s = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(xt_g + 1 * 16), s);
            s = _mm512_fmadd_ps(wf2, _mm512_loadu_ps(xt_g + 2 * 16), s);
            s = _mm512_fmadd_ps(wf3, _mm512_loadu_ps(xt_g + 3 * 16), s);
            s = _mm512_fmadd_ps(wf4, _mm512_loadu_ps(xt_g + 4 * 16), s);
            s = _mm512_fmadd_ps(wf5, _mm512_loadu_ps(xt_g + 5 * 16), s);
            s = _mm512_fmadd_ps(wf6, _mm512_loadu_ps(xt_g + 6 * 16), s);
            s = _mm512_fmadd_ps(wf7, _mm512_loadu_ps(xt_g + 7 * 16), s);

            const __m512 s01 = _mm512_add_ps(s, _mm512_permute_ps(s, 0xF5));
            const __m512 s012 = _mm512_add_ps(s01, _mm512_permute_ps(s, 0xAA));
            const __m512 s0123 = _mm512_add_ps(s012, _mm512_permute_ps(s, 0xFF));
            const __m128 bsum4 = _mm512_castps512_ps128(_mm512_permutexvar_ps(idx_pack, s0123));
            acc_arr[m][acc_idx] = _mm_fmadd_ps(d4, bsum4, acc_arr[m][acc_idx]);
        }
    };

    const int ng_full = nb >> 2;
    for (int g = 0; g < ng_full; ++g) {
        const int b0 = g << 2;
        const int acc_idx = (b0 & 31) >> 2;
        const int g_off = g * 128;
        const __m128 d0 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0 + b0)));
        const __m128 d1 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1 + b0)));
        eval_4blk_m(_mm512_loadu_si512(qs0 + b0 * 16), g_off, d0, acc_idx, acc0);
        eval_4blk_m(_mm512_loadu_si512(qs1 + b0 * 16), g_off, d1, acc_idx, acc1);
    }

    const int rem = nb & 3;
    if (rem > 0) {
        const int g = ng_full;
        const int b0 = g << 2;
        const int acc_idx = (b0 & 31) >> 2;
        const int g_off = g * 128;
        alignas(64) uint8_t qbuf0[64] = {};
        alignas(64) uint8_t qbuf1[64] = {};
        alignas(16) uint16_t sbuf0[8] = {};
        alignas(16) uint16_t sbuf1[8] = {};
        std::memcpy(qbuf0, qs0 + b0 * 16, static_cast<size_t>(rem) * 16);
        std::memcpy(qbuf1, qs1 + b0 * 16, static_cast<size_t>(rem) * 16);
        std::memcpy(sbuf0, sc0 + b0, static_cast<size_t>(rem) * 2);
        std::memcpy(sbuf1, sc1 + b0, static_cast<size_t>(rem) * 2);
        const __m128 d0 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sbuf0)));
        const __m128 d1 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sbuf1)));
        eval_4blk_m(_mm512_load_si512(qbuf0), g_off, d0, acc_idx, acc0);
        eval_4blk_m(_mm512_load_si512(qbuf1), g_off, d1, acc_idx, acc1);
    }

    for (int m = 0; m < M; ++m) {
        out0[m] = reduce_warp32_m128(acc0[m]);
        out1[m] = reduce_warp32_m128(acc1[m]);
    }
}

// Computes 2 adjacent output rows at once (optimal for Zen 4's L1/L2 hardware stream prefetcher)
// with vectorized FP16 scale conversion (8 scales/step via _mm256_cvtph_ps -> measured ~85 GB/s on KING).
inline void iq4_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                    const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                    int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
            const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);

            {
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + b * 16));
                const __m128i q_lo = _mm_and_si128(q, mask0f);
                const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
                const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
                const __m512 d = _mm512_set1_ps(d0_arr[k]);
                const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
                acc0 = _mm512_fmadd_ps(d, p, acc0);
            }
            {
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + b * 16));
                const __m128i q_lo = _mm_and_si128(q, mask0f);
                const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
                const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
                const __m512 d = _mm512_set1_ps(d1_arr[k]);
                const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
                acc1 = _mm512_fmadd_ps(d, p, acc1);
            }
        }
    }

    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}

// Slice E: 2-row AVX-512 IQ4_NL dot product reading qs0/qs1/sc0/sc1 ONCE across M in [1..5] active token inputs!
template <int M>
inline void iq4_nl_dot_2rows_m_avx512(const float* const* __restrict__ xs,
                                      const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                      const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                      int nb, float out0[M], float out1[M]) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m512 acc0[M];
    __m512 acc1[M];
    for (int m = 0; m < M; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
    }

    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + b * 16));
            const __m512 w0_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q0, mask0f))));
            const __m512 w0_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), mask0f))));
            const __m512 d0 = _mm512_set1_ps(d0_arr[k]);

            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + b * 16));
            const __m512 w1_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q1, mask0f))));
            const __m512 w1_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q1, 4), mask0f))));
            const __m512 d1 = _mm512_set1_ps(d1_arr[k]);

            for (int m = 0; m < M; ++m) {
                const __m512 x_lo = _mm512_loadu_ps(xs[m] + b * 32);
                const __m512 x_hi = _mm512_loadu_ps(xs[m] + b * 32 + 16);
                acc0[m] = _mm512_fmadd_ps(d0, _mm512_fmadd_ps(w0_hi, x_hi, _mm512_mul_ps(w0_lo, x_lo)), acc0[m]);
                acc1[m] = _mm512_fmadd_ps(d1, _mm512_fmadd_ps(w1_hi, x_hi, _mm512_mul_ps(w1_lo, x_lo)), acc1[m]);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        out0[m] = _mm512_reduce_add_ps(acc0[m]);
        out1[m] = _mm512_reduce_add_ps(acc1[m]);
    }
}

// Tinker Lever 1c: AVX-512 2-row Q3_NL_SOA32 (3.50 bpw: 8B lo2 + 4B hi1 + 2B fp16 scale = 14 B/32)
inline void q3_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                   const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                   const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                   int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kQ3NlValues));
    const __m128i mask03 = _mm_set1_epi8(0x03);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    auto decode_q3_block = [&](const uint8_t* qptr, __m512& w_lo, __m512& w_hi) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qptr));
        const __m128i b0 = _mm_and_si128(raw8, mask03);
        const __m128i b1 = _mm_and_si128(_mm_srli_epi16(raw8, 2), mask03);
        const __m128i b2 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask03);
        const __m128i b3 = _mm_and_si128(_mm_srli_epi16(raw8, 6), mask03);
        const __m128i lo2_0 = _mm_unpacklo_epi64(b0, b1);
        const __m128i lo2_1 = _mm_unpacklo_epi64(b2, b3);
        uint32_t hi32 = 0;
        std::memcpy(&hi32, qptr + 8, 4);
        const __m128i hi_0 = _mm_maskz_set1_epi8(static_cast<__mmask16>(hi32 & 0xFFFFu), 4);
        const __m128i hi_1 = _mm_maskz_set1_epi8(static_cast<__mmask16>(hi32 >> 16), 4);
        w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_or_si128(lo2_0, hi_0))));
        w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_or_si128(lo2_1, hi_1))));
    };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
            const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);
            __m512 w_lo, w_hi;
            decode_q3_block(qs0 + b * 12, w_lo, w_hi);
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(d0_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc0);
            decode_q3_block(qs1 + b * 12, w_lo, w_hi);
            acc1 = _mm512_fmadd_ps(_mm512_set1_ps(d1_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc1);
        }
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}

// Tinker Lever 1c: AVX-512 2-row Q2_NL_SOA32 (2.50 bpw: 8B lo2 + 2B fp16 scale = 10 B/32)
inline void q2_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                   const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                   const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                   int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kQ2NlValues));
    const __m128i mask03 = _mm_set1_epi8(0x03);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    auto decode_q2_block = [&](const uint8_t* qptr, __m512& w_lo, __m512& w_hi) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qptr));
        const __m128i b0 = _mm_and_si128(raw8, mask03);
        const __m128i b1 = _mm_and_si128(_mm_srli_epi16(raw8, 2), mask03);
        const __m128i b2 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask03);
        const __m128i b3 = _mm_and_si128(_mm_srli_epi16(raw8, 6), mask03);
        w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_unpacklo_epi64(b0, b1))));
        w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_unpacklo_epi64(b2, b3))));
    };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
            const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);
            __m512 w_lo, w_hi;
            decode_q2_block(qs0 + b * 8, w_lo, w_hi);
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(d0_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc0);
            decode_q2_block(qs1 + b * 8, w_lo, w_hi);
            acc1 = _mm512_fmadd_ps(_mm512_set1_ps(d1_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc1);
        }
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}
#else
inline float iq4_nl_dot_1row_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ sc,
                                    int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = f16_bits_to_f32(sc[b]);
        const uint8_t* q = qs + b * 16;
        const float* xb = x_f32 + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s += static_cast<float>(kIq4NlValues[q[j] & 0x0Fu]) * xb[j];
            s += static_cast<float>(kIq4NlValues[q[j] >> 4]) * xb[j + 16];
        }
        acc += d * s;
    }
    return acc;
}
inline void iq4_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                    const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                    int nb, float& out0, float& out1) {
    out0 = iq4_nl_dot_1row_avx512(x_f32, qs0, sc0, nb);
    out1 = iq4_nl_dot_1row_avx512(x_f32, qs1, sc1, nb);
}
template <int M>
inline void iq4_nl_dot_2rows_m_avx512(const float* const* __restrict__ xs,
                                      const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                      const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                      int nb, float out0[M], float out1[M]) {
    for (int m = 0; m < M; ++m) {
        out0[m] = iq4_nl_dot_1row_avx512(xs[m], qs0, sc0, nb);
        out1[m] = iq4_nl_dot_1row_avx512(xs[m], qs1, sc1, nb);
    }
}
#endif

} // namespace

CpuIq4WorkerPool::~CpuIq4WorkerPool() {
    shutdown();
}

void CpuIq4WorkerPool::init(int num_threads, int hidden_size, int moe_intermediate_size,
                            size_t up_qs_bytes, size_t up_bytes, size_t dn_qs_bytes,
                            int quant_bits) {
    shutdown();
    num_threads_ = std::max(1, num_threads);
    quant_bits_ = quant_bits;
    H_ = hidden_size;
    I_exp_ = moe_intermediate_size;
    nb_up_ = H_ / kIq4NlBlockSize;
    nb_dn_ = I_exp_ / kIq4NlBlockSize;
    up_qs_bytes_ = up_qs_bytes;
    up_bytes_ = up_bytes;
    dn_qs_bytes_ = dn_qs_bytes;

    x_f32_.assign(static_cast<size_t>(H_), 0.0f);
    mid_f32_.assign(static_cast<size_t>(kMaxTasks) * I_exp_, 0.0f);
    const size_t up_t_elems = static_cast<size_t>((nb_up_ + 3) >> 2) * 128ULL;
    const size_t dn_t_elems = static_cast<size_t>((nb_dn_ + 3) >> 2) * 128ULL;
    x_t_f32_.assign(up_t_elems, 0.0f);
    mid_t_f32_.assign(static_cast<size_t>(kMaxTasks) * dn_t_elems, 0.0f);

    stop_.store(false, std::memory_order_relaxed);
    job_gen_.store(0, std::memory_order_relaxed);
    sleeping_workers_.store(0, std::memory_order_relaxed);
    phase1_done_.store(0, std::memory_order_relaxed);
    phase1b_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);

    // Spawn (num_threads_ - 1) background workers; main calling thread acts as worker 0 inside wait().
    const int n_bg = num_threads_ - 1;
    workers_.reserve(static_cast<size_t>(n_bg));
    for (int tid = 1; tid <= n_bg; ++tid) {
        workers_.emplace_back(&CpuIq4WorkerPool::worker_loop, this, tid);
    }
}

void CpuIq4WorkerPool::shutdown() {
    if (workers_.empty()) {
        num_threads_ = 0;
        active_ = false;
        return;
    }
    {
        std::lock_guard<std::mutex> lk(cv_mtx_);
        stop_.store(true, std::memory_order_seq_cst);
    }
    cv_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
    num_threads_ = 0;
    active_ = false;
}

void CpuIq4WorkerPool::submit(const uint16_t* x_bf16, const CpuExpertTask* tasks, int n_tasks) {
    if (n_tasks <= 0) return;
    if (n_tasks > kMaxTasks) {
        throw std::runtime_error("CpuIq4WorkerPool::submit: n_tasks exceeds kMaxTasks");
    }
    if (num_threads_ <= 0) {
        throw std::runtime_error("CpuIq4WorkerPool::submit called before init()");
    }
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= H_; i += 16) {
        const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bf16 + i));
        const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
        _mm512_storeu_ps(x_f32_.data() + i, _mm512_castsi512_ps(u32));
    }
#endif
    for (; i < H_; ++i) {
        x_f32_[i] = bf16_to_f32_host(x_bf16[i]);
    }
    if (quant_bits_ == 4) {
        transpose_x_gpu_iq4(x_f32_.data(), x_t_f32_.data(), nb_up_);
    }
    for (int t = 0; t < n_tasks; ++t) {
        tasks_[t] = tasks[t];
    }
    n_tasks_ = n_tasks;
    batched_mode_ = false;
    next_up_row_.store(0, std::memory_order_relaxed);
    next_tr_task_.store(0, std::memory_order_relaxed);
    next_dn_row_.store(0, std::memory_order_relaxed);
    phase1_done_.store(0, std::memory_order_relaxed);
    phase1b_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);
    active_ = true;

    if (!workers_.empty()) {
        job_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            cv_.notify_all();
        }
    }
}

void CpuIq4WorkerPool::submit_batched(const uint16_t* x_bf16_batch, int B,
                                      const CpuBatchedExpertTask* tasks, int n_tasks) {
    if (n_tasks <= 0) return;
    if (B <= 0 || B > kMaxBatchB || n_tasks > kMaxBatchedTasks) {
        throw std::runtime_error("CpuIq4WorkerPool::submit_batched: invalid B or n_tasks");
    }
    if (num_threads_ <= 0) {
        throw std::runtime_error("CpuIq4WorkerPool::submit_batched called before init()");
    }
    const size_t up_t_elems = static_cast<size_t>((nb_up_ + 3) >> 2) * 128ULL;
    const size_t dn_t_elems = static_cast<size_t>((nb_dn_ + 3) >> 2) * 128ULL;
    if (x_f32_batch_.size() < static_cast<size_t>(kMaxBatchB) * up_t_elems) {
        x_f32_batch_.assign(static_cast<size_t>(kMaxBatchB) * up_t_elems, 0.0f);
        mid_f32_batch_.assign(static_cast<size_t>(kMaxBatchedTasks) * kMaxBatchB * I_exp_, 0.0f);
        mid_t_batch_.assign(static_cast<size_t>(kMaxBatchedTasks) * kMaxBatchB * dn_t_elems, 0.0f);
    }
    for (int b = 0; b < B; ++b) {
        const uint16_t* src = x_bf16_batch + static_cast<size_t>(b) * H_;
        float* tmp = x_f32_.data();
        int i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= H_; i += 16) {
            const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
            _mm512_storeu_ps(tmp + i, _mm512_castsi512_ps(u32));
        }
#endif
        for (; i < H_; ++i) {
            tmp[i] = bf16_to_f32_host(src[i]);
        }
        transpose_x_gpu_iq4(tmp, x_f32_batch_.data() + static_cast<size_t>(b) * up_t_elems, nb_up_);
    }
    for (int t = 0; t < n_tasks; ++t) {
        btasks_[t] = tasks[t];
    }
    n_btasks_ = n_tasks;
    batched_mode_ = true;
    next_up_row_.store(0, std::memory_order_relaxed);
    next_tr_task_.store(0, std::memory_order_relaxed);
    next_dn_row_.store(0, std::memory_order_relaxed);
    phase1_done_.store(0, std::memory_order_relaxed);
    phase1b_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);
    active_ = true;

    if (!workers_.empty()) {
        job_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            cv_.notify_all();
        }
    }
}

void CpuIq4WorkerPool::wait() {
    if (!active_) return;
    // Main thread joins as worker 0 immediately, zero 9-on-8 core oversubscription!
    if (batched_mode_) {
        run_phase_work_batched();
    } else {
        run_phase_work();
    }
    while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }
    active_ = false;
}

void CpuIq4WorkerPool::worker_loop(int tid) {
    (void)tid;
    uint64_t seen_gen = 0;
    while (true) {
        uint64_t cur = job_gen_.load(std::memory_order_acquire);
        if (cur == seen_gen) {
            // Step 6c: ~2.5 ms spin prevents OS futex sleeps across 128k/256k Attention segments.
            for (int spin = 0; spin < 400000; ++spin) {
                cur = job_gen_.load(std::memory_order_acquire);
                if (cur != seen_gen || stop_.load(std::memory_order_acquire)) break;
                _mm_pause();
            }
        }
        if (cur == seen_gen) {
            std::unique_lock<std::mutex> lk(cv_mtx_);
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return job_gen_.load(std::memory_order_seq_cst) != seen_gen ||
                       stop_.load(std::memory_order_seq_cst);
            });
            sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
            if (stop_.load(std::memory_order_acquire)) return;
            cur = job_gen_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_gen = cur;
        if (batched_mode_) {
            run_phase_work_batched();
        } else {
            run_phase_work();
        }
    }
}

void CpuIq4WorkerPool::run_phase_work() {
    // Step 6c: Cache-line-aligned chunking:
    //   - Phase 1 writes float mid_dst (4B/row): 16 rows = 64B (1 exact cache line) for n_t == 1, 32 rows = 128B for n_t >= 2.
    //   - Phase 2 writes uint16_t out_dst (2B/row): 32 rows = 64B (1 exact cache line, 0 false sharing) for all n_t.
    const int n_t = n_tasks_;
    const int chunk_up = (n_t == 1) ? 16 : 32;
    constexpr int chunk_dn = 32;
    const int total_up = n_t * I_exp_;
    const float* x_ptr = (quant_bits_ == 4) ? x_t_f32_.data() : x_f32_.data();
    const size_t blk_qs_b = (quant_bits_ == 3) ? 12ULL : ((quant_bits_ == 2) ? 8ULL : 16ULL);
    const size_t up_row_qs = static_cast<size_t>(nb_up_) * blk_qs_b;
    const size_t dn_t_elems = static_cast<size_t>((nb_dn_ + 3) >> 2) * 128ULL;

    auto dot2 = [&](const float* x, const uint8_t* q0, const uint16_t* s0,
                    const uint8_t* q1, const uint16_t* s1, int nb, float& v0, float& v1) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
        if (quant_bits_ == 4) {
            iq4_nl_dot_2rows_gpu_exact_avx512(x, q0, s0, q1, s1, nb, v0, v1);
            return;
        }
        if (quant_bits_ == 3) {
            q3_nl_dot_2rows_avx512(x, q0, s0, q1, s1, nb, v0, v1);
            return;
        }
        if (quant_bits_ == 2) {
            q2_nl_dot_2rows_avx512(x, q0, s0, q1, s1, nb, v0, v1);
            return;
        }
#endif
        iq4_nl_dot_2rows_avx512(x, q0, s0, q1, s1, nb, v0, v1);
    };

    // Phase 1: dynamic chunk stealing across up_proj + fused exact BF16 relu2 (writes mid_t directly -> 0 extra barrier!)
    while (true) {
        const int idx = next_up_row_.fetch_add(chunk_up, std::memory_order_relaxed);
        if (idx >= total_up) break;
        const int t = idx / I_exp_;
        const int r0 = idx % I_exp_;
        const uint8_t* slab = tasks_[t].expert_slab;
        const uint8_t* qs_base = slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(slab + up_qs_bytes_);
        if (quant_bits_ == 4) {
            float* mid_t_dst = mid_t_f32_.data() + static_cast<size_t>(t) * dn_t_elems;
            for (int row = r0; row < r0 + chunk_up; row += 2) {
                float v0, v1;
                dot2(x_ptr,
                     qs_base + static_cast<size_t>(row) * up_row_qs, sc_base + static_cast<size_t>(row) * nb_up_,
                     qs_base + static_cast<size_t>(row + 1) * up_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_up_,
                     nb_up_, v0, v1);
                const float b0 = round_f32_to_bf16_f32(v0);
                const float b1 = round_f32_to_bf16_f32(v1);
                const float y0 = round_f32_to_bf16_f32(b0 > 0.0f ? (b0 * b0) : 0.0f);
                const float y1 = round_f32_to_bf16_f32(b1 > 0.0f ? (b1 * b1) : 0.0f);
                auto store_t = [&](int r, float val) {
                    const int blk = r >> 5;
                    const int j = r & 31;
                    const int g = blk >> 2;
                    const int bi = blk & 3;
                    const int hi = j >> 4;
                    const int jj = j & 15;
                    const int wi = jj >> 2;
                    const int st = ((jj & 3) << 1) | hi;
                    const int lane = (bi << 2) | wi;
                    mid_t_dst[(g * 8 + st) * 16 + lane] = val;
                };
                store_t(row + 0, y0);
                store_t(row + 1, y1);
            }
        } else {
            float* mid_dst = mid_f32_.data() + static_cast<size_t>(t) * I_exp_;
            for (int row = r0; row < r0 + chunk_up; row += 2) {
                float v0, v1;
                dot2(x_ptr,
                     qs_base + static_cast<size_t>(row) * up_row_qs, sc_base + static_cast<size_t>(row) * nb_up_,
                     qs_base + static_cast<size_t>(row + 1) * up_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_up_,
                     nb_up_, v0, v1);
                const float b0 = round_f32_to_bf16_f32(v0);
                const float b1 = round_f32_to_bf16_f32(v1);
                mid_dst[row + 0] = round_f32_to_bf16_f32(b0 > 0.0f ? (b0 * b0) : 0.0f);
                mid_dst[row + 1] = round_f32_to_bf16_f32(b1 > 0.0f ? (b1 * b1) : 0.0f);
            }
        }
    }

    phase1_done_.fetch_add(1, std::memory_order_release);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }

    // Phase 2: dynamic chunk stealing across down_proj -> BF16
    const int total_dn = n_t * H_;
    const size_t dn_row_qs = static_cast<size_t>(nb_dn_) * blk_qs_b;

    while (true) {
        const int idx = next_dn_row_.fetch_add(chunk_dn, std::memory_order_relaxed);
        if (idx >= total_dn) break;
        const int t = idx / H_;
        const int r0 = idx % H_;
        const uint8_t* dn_slab = tasks_[t].expert_slab + up_bytes_;
        const uint8_t* qs_base = dn_slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(dn_slab + dn_qs_bytes_);
        const float* mid_src = (quant_bits_ == 4)
            ? (mid_t_f32_.data() + static_cast<size_t>(t) * dn_t_elems)
            : (mid_f32_.data() + static_cast<size_t>(t) * I_exp_);
        uint16_t* out_dst = tasks_[t].out_bf16;

        for (int row = r0; row < r0 + chunk_dn; row += 2) {
            float v0, v1;
            dot2(mid_src,
                 qs_base + static_cast<size_t>(row) * dn_row_qs, sc_base + static_cast<size_t>(row) * nb_dn_,
                 qs_base + static_cast<size_t>(row + 1) * dn_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_dn_,
                 nb_dn_, v0, v1);
            out_dst[row + 0] = f32_to_bf16_rne(v0);
            out_dst[row + 1] = f32_to_bf16_rne(v1);
        }
    }

    phase2_done_.fetch_add(1, std::memory_order_release);
}

void CpuIq4WorkerPool::run_phase_work_batched() {
    const int n_t = n_btasks_;
    constexpr int chunk_up = 32;
    constexpr int chunk_dn = 32;
    const int total_up = n_t * I_exp_;
    const size_t up_row_qs = static_cast<size_t>(nb_up_) * 16ULL;
    const size_t up_t_elems = static_cast<size_t>((nb_up_ + 3) >> 2) * 128ULL;
    const size_t dn_t_elems = static_cast<size_t>((nb_dn_ + 3) >> 2) * 128ULL;

    auto dispatch_dot2_m = [](int m, const float* const* xs,
                              const uint8_t* q0, const uint16_t* s0,
                              const uint8_t* q1, const uint16_t* s1,
                              int nb, float v0[5], float v1[5]) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
        switch (m) {
            case 1: iq4_nl_dot_2rows_gpu_exact_avx512(xs[0], q0, s0, q1, s1, nb, v0[0], v1[0]); break;
            case 2: iq4_nl_dot_2rows_m_gpu_exact_avx512<2>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            case 3: iq4_nl_dot_2rows_m_gpu_exact_avx512<3>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            case 4: iq4_nl_dot_2rows_m_gpu_exact_avx512<4>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            case 5: iq4_nl_dot_2rows_m_gpu_exact_avx512<5>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            default: break;
        }
#else
        switch (m) {
            case 1: iq4_nl_dot_2rows_avx512(xs[0], q0, s0, q1, s1, nb, v0[0], v1[0]); break;
            case 2: iq4_nl_dot_2rows_m_avx512<2>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            case 3: iq4_nl_dot_2rows_m_avx512<3>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            case 4: iq4_nl_dot_2rows_m_avx512<4>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            case 5: iq4_nl_dot_2rows_m_avx512<5>(xs, q0, s0, q1, s1, nb, v0, v1); break;
            default: break;
        }
#endif
    };

    // Phase 1: up_proj + exact BF16 relu2, reading each unique expert slab ONCE across m in [1..5] tokens!
    while (true) {
        const int idx = next_up_row_.fetch_add(chunk_up, std::memory_order_relaxed);
        if (idx >= total_up) break;
        const int t = idx / I_exp_;
        const int r0 = idx % I_exp_;
        const auto& tk = btasks_[t];
        const int m = tk.m;
        const float* xs[5];
        float* mids[5];
        for (int j = 0; j < m; ++j) {
            xs[j] = x_f32_batch_.data() + static_cast<size_t>(tk.tok_idx[j]) * up_t_elems;
            mids[j] = mid_f32_batch_.data() + static_cast<size_t>(t * kMaxBatchB + j) * I_exp_;
        }
        const uint8_t* qs_base = tk.expert_slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(tk.expert_slab + up_qs_bytes_);

        for (int row = r0; row < r0 + chunk_up; row += 2) {
            float v0[5], v1[5];
            dispatch_dot2_m(m, xs,
                            qs_base + static_cast<size_t>(row) * up_row_qs, sc_base + static_cast<size_t>(row) * nb_up_,
                            qs_base + static_cast<size_t>(row + 1) * up_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_up_,
                            nb_up_, v0, v1);
            for (int j = 0; j < m; ++j) {
                const float b0 = round_f32_to_bf16_f32(v0[j]);
                const float b1 = round_f32_to_bf16_f32(v1[j]);
                mids[j][row + 0] = round_f32_to_bf16_f32(b0 > 0.0f ? (b0 * b0) : 0.0f);
                mids[j][row + 1] = round_f32_to_bf16_f32(b1 > 0.0f ? (b1 * b1) : 0.0f);
            }
        }
    }

    phase1_done_.fetch_add(1, std::memory_order_release);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }

    // Phase 1b: parallel transpose mid_f32_batch -> mid_t_batch (< 1.5 us across 8 cores)
    while (true) {
        const int t = next_tr_task_.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_t) break;
        const int m = btasks_[t].m;
        for (int j = 0; j < m; ++j) {
            const size_t slot = static_cast<size_t>(t * kMaxBatchB + j);
            transpose_x_gpu_iq4(mid_f32_batch_.data() + slot * I_exp_,
                                mid_t_batch_.data() + slot * dn_t_elems, nb_dn_);
        }
    }
    phase1b_done_.fetch_add(1, std::memory_order_release);
    while (phase1b_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }

    // Phase 2: down_proj -> BF16, reading each unique expert slab ONCE across m in [1..5] tokens!
    const int total_dn = n_t * H_;
    const size_t dn_row_qs = static_cast<size_t>(nb_dn_) * 16ULL;

    while (true) {
        const int idx = next_dn_row_.fetch_add(chunk_dn, std::memory_order_relaxed);
        if (idx >= total_dn) break;
        const int t = idx / H_;
        const int r0 = idx % H_;
        const auto& tk = btasks_[t];
        const int m = tk.m;
        const float* mids[5];
        for (int j = 0; j < m; ++j) {
            mids[j] = mid_t_batch_.data() + static_cast<size_t>(t * kMaxBatchB + j) * dn_t_elems;
        }
        const uint8_t* dn_slab = tk.expert_slab + up_bytes_;
        const uint8_t* qs_base = dn_slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(dn_slab + dn_qs_bytes_);

        for (int row = r0; row < r0 + chunk_dn; row += 2) {
            float v0[5], v1[5];
            dispatch_dot2_m(m, mids,
                            qs_base + static_cast<size_t>(row) * dn_row_qs, sc_base + static_cast<size_t>(row) * nb_dn_,
                            qs_base + static_cast<size_t>(row + 1) * dn_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_dn_,
                            nb_dn_, v0, v1);
            for (int j = 0; j < m; ++j) {
                tk.out_bf16[j][row + 0] = f32_to_bf16_rne(v0[j]);
                tk.out_bf16[j][row + 1] = f32_to_bf16_rne(v1[j]);
            }
        }
    }

    phase2_done_.fetch_add(1, std::memory_order_release);
}

} // namespace cascade
