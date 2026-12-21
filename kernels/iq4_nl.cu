#include "kernels.h"

#include <cuda_fp16.h>
#include <stdexcept>

namespace cascade {
namespace kernels {

namespace {

__device__ __constant__ float kIq4NlLutF32[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

// Step 6b (Lever 2): Pure in-register 4-nibble PRMT codebook lookup + IEEE-754 0x4B000000u bit-exact
// int->float conversion (0 SMEM, 0 LDS.32, 0 slow MIO/XU I2F instructions, 0 SHF sign-extends, 0 ULP diff).
// Stored biased by +128 as unsigned bytes u in [1..241]; (0x4B000000u | u) - 8388736.0f == float(u - 128) exactly!
static constexpr uint32_t kIq4LutU0 = 0x3F2D1801u; // {-127,-104, -83, -65} + 128 = {  1,  24,  45,  63}
static constexpr uint32_t kIq4LutU1 = 0x766A5D4Fu; // { -49, -35, -22, -10} + 128 = { 79,  93, 106, 118}
static constexpr uint32_t kIq4LutU2 = 0xA6998D81u; // {  +1, +13, +25, +38} + 128 = {129, 141, 153, 166}
static constexpr uint32_t kIq4LutU3 = 0xF1D9C5B5u; // { +53, +69, +89,+113} + 128 = {181, 197, 217, 241}

__device__ __forceinline__ uint32_t decode_iq4nl_4nib_u8(uint32_t sel) {
    const uint32_t idx7 = sel & 0x7777u;
    const uint32_t neg  = __byte_perm(kIq4LutU0, kIq4LutU1, idx7);
    const uint32_t pos  = __byte_perm(kIq4LutU2, kIq4LutU3, idx7);
    const uint32_t mux  = 0x3210u | ((sel & 0x8888u) >> 1);
    return __byte_perm(neg, pos, mux);
}

__device__ __forceinline__ float u8_byte_to_iq4_f32(uint32_t packed, uint32_t byte_sel) {
    // 1 PRMT + 1 FP32 FADD -> exact IEEE-754 float(u - 128) with ZERO I2F/SHF instructions!
    const uint32_t bits = __byte_perm(packed, 0x4B000000u, byte_sel);
    return __uint_as_float(bits) - 8388736.0f;
}

__device__ __forceinline__ float dot_word_iq4_nl_prmt(uint32_t w, const float4& xlo, const float4& xhi) {
    const uint32_t p0 = decode_iq4nl_4nib_u8(w & 0xFFFFu);
    const uint32_t p1 = decode_iq4nl_4nib_u8(w >> 16);
    float s = 0.0f;
    s = fmaf(u8_byte_to_iq4_f32(p0, 0x7650u), xlo.x, s);
    s = fmaf(u8_byte_to_iq4_f32(p0, 0x7651u), xhi.x, s);
    s = fmaf(u8_byte_to_iq4_f32(p0, 0x7652u), xlo.y, s);
    s = fmaf(u8_byte_to_iq4_f32(p0, 0x7653u), xhi.y, s);
    s = fmaf(u8_byte_to_iq4_f32(p1, 0x7650u), xlo.z, s);
    s = fmaf(u8_byte_to_iq4_f32(p1, 0x7651u), xhi.z, s);
    s = fmaf(u8_byte_to_iq4_f32(p1, 0x7652u), xlo.w, s);
    s = fmaf(u8_byte_to_iq4_f32(p1, 0x7653u), xhi.w, s);
    return s;
}

__device__ __forceinline__ void unpack_u4_bf16_to_2f4(uint4 v, float4& a, float4& b) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// Helper computing 2 rows per warp reading x directly through L1 cache (__ldg on uint4; x is only 3.6-8.0 KiB,
// 100% L1-resident with 0 SMEM, 0 __syncthreads(), 0 spills, and exact Step-5 4-word reduction order!).
__device__ __forceinline__ void iq4_nl_2row_warp_reduce_l1(
    const uint4* __restrict__ x_u4,
    const uint8_t* __restrict__ qs,
    const uint16_t* __restrict__ scales_u16,
    int row0, int N, int nb, int lane,
    float& acc0, float& acc1) {
    const bool h1 = (row0 + 1 < N);

    const uint4* qs_r0 = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row0) * nb;
    const uint4* qs_r1 = h1 ? (qs_r0 + nb) : qs_r0;
    const __half* sc_r0 = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row0) * nb;
    const __half* sc_r1 = h1 ? (sc_r0 + nb) : sc_r0;

    acc0 = 0.0f;
    acc1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 qv0 = __ldg(qs_r0 + b);
            const uint4 qv1 = __ldg(qs_r1 + b);
            const float d0 = __half2float(__ldg(sc_r0 + b));
            const float d1 = __half2float(__ldg(sc_r1 + b));

            const uint4* xb = x_u4 + (b << 2);
            float4 xlo0, xlo1, xhi0, xhi1;
            unpack_u4_bf16_to_2f4(__ldg(xb + 0), xlo0, xlo1);
            unpack_u4_bf16_to_2f4(__ldg(xb + 2), xhi0, xhi1);

            float b0s = dot_word_iq4_nl_prmt(qv0.x, xlo0, xhi0) + dot_word_iq4_nl_prmt(qv0.y, xlo1, xhi1);
            float b1s = dot_word_iq4_nl_prmt(qv1.x, xlo0, xhi0) + dot_word_iq4_nl_prmt(qv1.y, xlo1, xhi1);

            unpack_u4_bf16_to_2f4(__ldg(xb + 1), xlo0, xlo1);
            unpack_u4_bf16_to_2f4(__ldg(xb + 3), xhi0, xhi1);

            b0s = (b0s + dot_word_iq4_nl_prmt(qv0.z, xlo0, xhi0)) + dot_word_iq4_nl_prmt(qv0.w, xlo1, xhi1);
            b1s = (b1s + dot_word_iq4_nl_prmt(qv1.z, xlo0, xhi0)) + dot_word_iq4_nl_prmt(qv1.w, xlo1, xhi1);

            acc0 = fmaf(d0, b0s, acc0);
            acc1 = fmaf(d1, b1s, acc1);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }
}

// Slice E: Bit-exact (0-ULP vs T=1) decode + dot helpers for B<=5 batched IQ4_NL verify.
__device__ __forceinline__ void decode_word_iq4_nl_f32(uint32_t w, float out[8]) {
    const uint32_t p0 = decode_iq4nl_4nib_u8(w & 0xFFFFu);
    const uint32_t p1 = decode_iq4nl_4nib_u8(w >> 16);
    out[0] = u8_byte_to_iq4_f32(p0, 0x7650u);
    out[1] = u8_byte_to_iq4_f32(p0, 0x7651u);
    out[2] = u8_byte_to_iq4_f32(p0, 0x7652u);
    out[3] = u8_byte_to_iq4_f32(p0, 0x7653u);
    out[4] = u8_byte_to_iq4_f32(p1, 0x7650u);
    out[5] = u8_byte_to_iq4_f32(p1, 0x7651u);
    out[6] = u8_byte_to_iq4_f32(p1, 0x7652u);
    out[7] = u8_byte_to_iq4_f32(p1, 0x7653u);
}

__device__ __forceinline__ float dot_decoded_iq4_f32(const float w[8], const float4& xlo, const float4& xhi) {
    float s = 0.0f;
    s = fmaf(w[0], xlo.x, s);
    s = fmaf(w[1], xhi.x, s);
    s = fmaf(w[2], xlo.y, s);
    s = fmaf(w[3], xhi.y, s);
    s = fmaf(w[4], xlo.z, s);
    s = fmaf(w[5], xhi.z, s);
    s = fmaf(w[6], xlo.w, s);
    s = fmaf(w[7], xhi.w, s);
    return s;
}

template <int B>
__device__ __forceinline__ void iq4_nl_1row_batched_warp_reduce_l1(
    const uint4* __restrict__ x_u4,
    int K_u4,
    const uint8_t* __restrict__ qs,
    const uint16_t* __restrict__ scales_u16,
    int row, int nb, int lane,
    float acc[B]) {
    const uint4* qs_r = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row) * nb;
    const __half* sc_r = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row) * nb;

    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 qv = __ldg(qs_r + b);
            const float d = __half2float(__ldg(sc_r + b));

            float w0[8], w1[8];
            decode_word_iq4_nl_f32(qv.x, w0);
            decode_word_iq4_nl_f32(qv.y, w1);

            float bsum[B];
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                const uint4* xb = x_u4 + static_cast<int64_t>(m) * K_u4 + (b << 2);
                float4 xlo0, xlo1, xhi0, xhi1;
                unpack_u4_bf16_to_2f4(__ldg(xb + 0), xlo0, xlo1);
                unpack_u4_bf16_to_2f4(__ldg(xb + 2), xhi0, xhi1);
                bsum[m] = dot_decoded_iq4_f32(w0, xlo0, xhi0) + dot_decoded_iq4_f32(w1, xlo1, xhi1);
            }

            decode_word_iq4_nl_f32(qv.z, w0);
            decode_word_iq4_nl_f32(qv.w, w1);

            #pragma unroll
            for (int m = 0; m < B; ++m) {
                const uint4* xb = x_u4 + static_cast<int64_t>(m) * K_u4 + (b << 2);
                float4 xlo0, xlo1, xhi0, xhi1;
                unpack_u4_bf16_to_2f4(__ldg(xb + 1), xlo0, xlo1);
                unpack_u4_bf16_to_2f4(__ldg(xb + 3), xhi0, xhi1);
                bsum[m] = (bsum[m] + dot_decoded_iq4_f32(w0, xlo0, xhi0)) + dot_decoded_iq4_f32(w1, xlo1, xhi1);
                acc[m] = fmaf(d, bsum[m], acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }
}

template <int WARPS_PER_BLOCK, int B, bool FUSE_RELU2, bool FUSE_RESIDUAL>
__global__ void gemv_iq4_nl_batched_bf16_kernel(const bf16_t* __restrict__ x,
                                                const uint8_t* __restrict__ qs,
                                                const uint16_t* __restrict__ scales_u16,
                                                const bf16_t* __restrict__ residual,
                                                bf16_t* __restrict__ y,
                                                int N, int K, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int K_u4 = K >> 3;
    float acc[B];
    iq4_nl_1row_batched_warp_reduce_l1<B>(x_u4, K_u4, qs, scales_u16, row, nb, lane, acc);

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < B; ++m) {
            const int64_t idx = static_cast<int64_t>(m) * N + row;
            if constexpr (FUSE_RELU2) {
                const float bf_mid = __bfloat162float(__float2bfloat16(acc[m]));
                const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
                y[idx] = __float2bfloat16(r2);
            } else if constexpr (FUSE_RESIDUAL) {
                const float bf_mid = __bfloat162float(__float2bfloat16(acc[m]));
                const float res = __bfloat162float(residual[idx]);
                y[idx] = __float2bfloat16(res + bf_mid);
            } else {
                y[idx] = __float2bfloat16(acc[m]);
            }
        }
    }
}

template <int WARPS_PER_BLOCK, int B>
__global__ void gemv_iq4_nl_qkv_batched_bf16_kernel(const bf16_t* __restrict__ x,
                                                    const uint8_t* __restrict__ q_qs, const uint16_t* __restrict__ q_sc, bf16_t* __restrict__ q_y, int N_q,
                                                    const uint8_t* __restrict__ k_qs, const uint16_t* __restrict__ k_sc, bf16_t* __restrict__ k_y, int N_k,
                                                    const uint8_t* __restrict__ v_qs, const uint16_t* __restrict__ v_sc, bf16_t* __restrict__ v_y, int N_v,
                                                    int K, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vrow = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    const uint8_t* qs = nullptr;
    const uint16_t* sc = nullptr;
    bf16_t* y = nullptr;
    int row = 0;
    int N = 0;
    if (vrow < N_q) {
        qs = q_qs; sc = q_sc; y = q_y; row = vrow; N = N_q;
    } else if (vrow < N_q + N_k) {
        qs = k_qs; sc = k_sc; y = k_y; row = vrow - N_q; N = N_k;
    } else if (vrow < N_q + N_k + N_v) {
        qs = v_qs; sc = v_sc; y = v_y; row = vrow - N_q - N_k; N = N_v;
    } else {
        return;
    }

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int K_u4 = K >> 3;
    float acc[B];
    iq4_nl_1row_batched_warp_reduce_l1<B>(x_u4, K_u4, qs, sc, row, nb, lane, acc);

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < B; ++m) {
            y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(acc[m]);
        }
    }
}

template <int WARPS_PER_BLOCK, bool FUSE_RELU2>
__global__ void gemv_iq4_nl_multi_batched_bf16_kernel(MultiIq4BatchedGroup group, int N, int K, int nb) {
    const int u = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int m_cnt = static_cast<int>(group.m_count[u]);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(group.x_base);
    const int K_u4 = K >> 3;

    const uint4* qs_r = reinterpret_cast<const uint4*>(group.qs[u]) + static_cast<int64_t>(row) * nb;
    const __half* sc_r = reinterpret_cast<const __half*>(group.scales[u]) + static_cast<int64_t>(row) * nb;

    float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t in_s[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) in_s[j] = group.in_slot[u][j];

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 qv = __ldg(qs_r + b);
            const float d = __half2float(__ldg(sc_r + b));

            float w0[8], w1[8];
            decode_word_iq4_nl_f32(qv.x, w0);
            decode_word_iq4_nl_f32(qv.y, w1);

            float bsum[5];
            for (int j = 0; j < m_cnt; ++j) {
                const uint4* xb = x_base_u4 + static_cast<int64_t>(in_s[j]) * K_u4 + (b << 2);
                float4 xlo0, xlo1, xhi0, xhi1;
                unpack_u4_bf16_to_2f4(__ldg(xb + 0), xlo0, xlo1);
                unpack_u4_bf16_to_2f4(__ldg(xb + 2), xhi0, xhi1);
                bsum[j] = dot_decoded_iq4_f32(w0, xlo0, xhi0) + dot_decoded_iq4_f32(w1, xlo1, xhi1);
            }

            decode_word_iq4_nl_f32(qv.z, w0);
            decode_word_iq4_nl_f32(qv.w, w1);

            for (int j = 0; j < m_cnt; ++j) {
                const uint4* xb = x_base_u4 + static_cast<int64_t>(in_s[j]) * K_u4 + (b << 2);
                float4 xlo0, xlo1, xhi0, xhi1;
                unpack_u4_bf16_to_2f4(__ldg(xb + 1), xlo0, xlo1);
                unpack_u4_bf16_to_2f4(__ldg(xb + 3), xhi0, xhi1);
                bsum[j] = (bsum[j] + dot_decoded_iq4_f32(w0, xlo0, xhi0)) + dot_decoded_iq4_f32(w1, xlo1, xhi1);
                acc[j] = fmaf(d, bsum[j], acc[j]);
            }
        }
    }

    for (int j = 0; j < m_cnt; ++j) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[j] += __shfl_down_sync(0xFFFFFFFFu, acc[j], offset);
        }
    }

    if (lane == 0) {
        for (int j = 0; j < m_cnt; ++j) {
            const int64_t dst = static_cast<int64_t>(group.out_slot[u][j]) * N + row;
            if constexpr (FUSE_RELU2) {
                const float bf_mid = __bfloat162float(__float2bfloat16(acc[j]));
                const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
                group.y_base[dst] = __float2bfloat16(r2);
            } else {
                group.y_base[dst] = __float2bfloat16(acc[j]);
            }
        }
    }
}

template <int WARPS_PER_BLOCK, bool FUSE_RELU2, bool FUSE_RESIDUAL>
__global__ void gemv_iq4_nl_2row_bf16_kernel(const bf16_t* __restrict__ x,
                                             const uint8_t* __restrict__ qs,
                                             const uint16_t* __restrict__ scales_u16,
                                             const bf16_t* __restrict__ residual,
                                             bf16_t* __restrict__ y,
                                             int N, int K, int nb) {
    const int m = blockIdx.y;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    if (row0 >= N) return;

    float acc0, acc1;
    iq4_nl_2row_warp_reduce_l1(x_u4, qs, scales_u16, row0, N, nb, lane, acc0, acc1);

    if (lane == 0) {
        const int64_t y_base = static_cast<int64_t>(m) * N;
        auto write_one = [&](int row, float val) {
            if constexpr (FUSE_RELU2) {
                const float bf_mid = __bfloat162float(__float2bfloat16(val));
                const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
                y[y_base + row] = __float2bfloat16(r2);
            } else if constexpr (FUSE_RESIDUAL) {
                const float bf_mid = __bfloat162float(__float2bfloat16(val));
                const float res = __bfloat162float(residual[y_base + row]);
                y[y_base + row] = __float2bfloat16(res + bf_mid);
            } else {
                y[y_base + row] = __float2bfloat16(val);
            }
        };
        write_one(row0, acc0);
        if (row0 + 1 < N) write_one(row0 + 1, acc1);
    }
}

// Fused Attention Q + K + V IQ4_NL GEMV sharing L1-cached d_norm_buf_.
template <int WARPS_PER_BLOCK>
__global__ void gemv_iq4_nl_qkv_2row_bf16_kernel(const bf16_t* __restrict__ x,
                                                 const uint8_t* __restrict__ q_qs, const uint16_t* __restrict__ q_sc, bf16_t* __restrict__ q_y, int N_q,
                                                 const uint8_t* __restrict__ k_qs, const uint16_t* __restrict__ k_sc, bf16_t* __restrict__ k_y, int N_k,
                                                 const uint8_t* __restrict__ v_qs, const uint16_t* __restrict__ v_sc, bf16_t* __restrict__ v_y, int N_v,
                                                 int nb) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vrow0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;

    const uint8_t* qs = nullptr;
    const uint16_t* sc = nullptr;
    bf16_t* y = nullptr;
    int row0 = 0;
    int N = 0;
    if (vrow0 < N_q) {
        qs = q_qs; sc = q_sc; y = q_y; row0 = vrow0; N = N_q;
    } else if (vrow0 < N_q + N_k) {
        qs = k_qs; sc = k_sc; y = k_y; row0 = vrow0 - N_q; N = N_k;
    } else if (vrow0 < N_q + N_k + N_v) {
        qs = v_qs; sc = v_sc; y = v_y; row0 = vrow0 - N_q - N_k; N = N_v;
    } else {
        return;
    }

    float acc0, acc1;
    iq4_nl_2row_warp_reduce_l1(x_u4, qs, sc, row0, N, nb, lane, acc0, acc1);

    if (lane == 0) {
        y[row0] = __float2bfloat16(acc0);
        if (row0 + 1 < N) y[row0 + 1] = __float2bfloat16(acc1);
    }
}

template <int WARPS_PER_BLOCK, bool FUSE_RELU2>
__global__ void gemv_iq4_nl_multi_2row_bf16_kernel(MultiIq4ExpertBatch batch, int N, int nb) {
    const int e_idx = blockIdx.y;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(batch.x[e_idx]);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    if (row0 >= N) return;

    float acc0, acc1;
    iq4_nl_2row_warp_reduce_l1(x_u4, batch.qs[e_idx], batch.scales[e_idx], row0, N, nb, lane, acc0, acc1);

    if (lane == 0) {
        bf16_t* y = batch.y[e_idx];
        auto write_one = [&](int row, float val) {
            if constexpr (FUSE_RELU2) {
                const float bf_mid = __bfloat162float(__float2bfloat16(val));
                const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
                y[row] = __float2bfloat16(r2);
            } else {
                y[row] = __float2bfloat16(val);
            }
        };
        write_one(row0, acc0);
        if (row0 + 1 < N) write_one(row0 + 1, acc1);
    }
}

// Coalesced dequantizer IQ4_NL_SOA32 -> FP32 [N, K] for legacy/unit-test compatibility
__global__ void dequant_iq4_nl_to_f32_kernel(const uint8_t* __restrict__ qs,
                                             const uint16_t* __restrict__ scales_u16,
                                             float* __restrict__ out,
                                             int64_t total_blocks) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = kIq4NlLutF32[threadIdx.x];
    }
    __syncthreads();

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 4;
    if (blk >= total_blocks) return;

    const int j = static_cast<int>(tid & 15);
    const uint8_t q = __ldg(qs + blk * 16 + j);
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(scales_u16) + blk));
    float* dst = out + blk * 32;
    dst[j] = d * s_lut[q & 0x0Fu];
    dst[j + 16] = d * s_lut[q >> 4];
}

// Coalesced vectorized dequantizer IQ4_NL_SOA32 -> BF16 [N, K] for Tensor-Core prefill GEMM (M > 1).
// 4 threads per 32-element block (each thread decodes 4 bytes = 8 nibbles -> 2 x uint2 coalesced BF16 stores).
// When STREAMING_LDCS=true, uses __ldcs (evict-first) on cold expert weights to avoid polluting L2 cache.
template <bool STREAMING_LDCS>
__global__ void dequant_iq4_nl_to_bf16_kernel(const uint8_t* __restrict__ qs,
                                              const uint16_t* __restrict__ scales_u16,
                                              bf16_t* __restrict__ out,
                                              int64_t total_blocks) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 2;
    if (blk >= total_blocks) return;
    const int lane4 = static_cast<int>(tid & 3); // 0..3 -> bytes 4*lane4 .. 4*lane4+3

    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(qs);
    uint32_t w;
    uint16_t sc_bits;
    if constexpr (STREAMING_LDCS) {
        w = __ldcs(qs_u32 + blk * 4 + lane4);
        sc_bits = __ldcs(scales_u16 + blk);
    } else {
        w = __ldg(qs_u32 + blk * 4 + lane4);
        sc_bits = __ldg(scales_u16 + blk);
    }
    const float d = __half2float(__ushort_as_half(sc_bits));

    const uint32_t p0 = decode_iq4nl_4nib_u8(w & 0xFFFFu);
    const uint32_t p1 = decode_iq4nl_4nib_u8(w >> 16);

    const float lo0 = d * u8_byte_to_iq4_f32(p0, 0x7650u);
    const float hi0 = d * u8_byte_to_iq4_f32(p0, 0x7651u);
    const float lo1 = d * u8_byte_to_iq4_f32(p0, 0x7652u);
    const float hi1 = d * u8_byte_to_iq4_f32(p0, 0x7653u);
    const float lo2 = d * u8_byte_to_iq4_f32(p1, 0x7650u);
    const float hi2 = d * u8_byte_to_iq4_f32(p1, 0x7651u);
    const float lo3 = d * u8_byte_to_iq4_f32(p1, 0x7652u);
    const float hi3 = d * u8_byte_to_iq4_f32(p1, 0x7653u);

    const __nv_bfloat162 b_lo01 = __floats2bfloat162_rn(lo0, lo1);
    const __nv_bfloat162 b_lo23 = __floats2bfloat162_rn(lo2, lo3);
    const __nv_bfloat162 b_hi01 = __floats2bfloat162_rn(hi0, hi1);
    const __nv_bfloat162 b_hi23 = __floats2bfloat162_rn(hi2, hi3);

    uint2 v_lo, v_hi;
    v_lo.x = *reinterpret_cast<const uint32_t*>(&b_lo01);
    v_lo.y = *reinterpret_cast<const uint32_t*>(&b_lo23);
    v_hi.x = *reinterpret_cast<const uint32_t*>(&b_hi01);
    v_hi.y = *reinterpret_cast<const uint32_t*>(&b_hi23);

    uint2* out_u2 = reinterpret_cast<uint2*>(out + blk * 32);
    out_u2[lane4] = v_lo;
    out_u2[4 + lane4] = v_hi;
}

// Bit-exact int8x4 -> fp32 dot product (exact arithmetic shift -> BFE.S32 + I2F on parallel XU/MIO pipe).
__device__ __forceinline__ float dot_i8x4_f4_fast(uint32_t w, const float4& xv) {
    const int32_t i0 = static_cast<int32_t>(w << 24) >> 24;
    const int32_t i1 = static_cast<int32_t>(w << 16) >> 24;
    const int32_t i2 = static_cast<int32_t>(w <<  8) >> 24;
    const int32_t i3 = static_cast<int32_t>(w) >> 24;
    float s = static_cast<float>(i0) * xv.x;
    s = fmaf(static_cast<float>(i1), xv.y, s);
    s = fmaf(static_cast<float>(i2), xv.z, s);
    s = fmaf(static_cast<float>(i3), xv.w, s);
    return s;
}

__device__ __forceinline__ float dot_u4_bf16_q8tail(uint4 x4, uint4 w4) {
    float s = 0.0f;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(xb[i]);
        const float2 wf = __bfloat1622float2(wb[i]);
        s = fmaf(xf.x, wf.x, s);
        s = fmaf(xf.y, wf.y, s);
    }
    return s;
}

// Coalesced sm_86 Q8_0_SOA32 GEMV (T == 1, strict FP32 accumulation, stride-36 FP32 SMEM s_x with
// 0 bank conflicts on LDS.128, zero-I2F bit-exact PRMT int8->fp32, and optional fused BF16 tail
// rows e.g. Mamba-2 dt[64] in ONE kernel launch -> 0 separate dt launches!).
//   qs: [N_q8, nb, 32] int8 (2 x uint4 per 32-element block), scales: [N_q8, nb] FP16.
//   tail_bf16 (optional): [N_tail, K] BF16 for rows [N_q8 .. N_q8 + N_tail - 1] (N_q8 must be even).
template <int WARPS_PER_BLOCK, bool OUT_BF16, bool FUSE_RESIDUAL, bool HAS_BF16_TAIL>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32, 5)
gemv_q8_0_2row_smem_kernel(const bf16_t* __restrict__ x,
                           const int8_t* __restrict__ qs,
                           const uint16_t* __restrict__ scales_u16,
                           const bf16_t* __restrict__ tail_bf16,
                           const bf16_t* __restrict__ residual,
                           void* __restrict__ y_out,
                           int N_q8, int N_total, int K, int nb) {
    extern __shared__ float s_x[]; // [nb * 36]
    for (int idx = threadIdx.x; idx < K; idx += blockDim.x) {
        const int blk = idx >> 5;
        const int off = idx & 31;
        s_x[blk * 36 + off] = __bfloat162float(x[idx]);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    if (row0 >= N_total) return;
    const int row1 = row0 + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool has_r1 = (row1 < N_total);

    if constexpr (HAS_BF16_TAIL) {
        if (row0 >= N_q8) {
            const int dt_r0 = row0 - N_q8;
            const int K_vec8 = K >> 3;
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
            const uint4* w_r0 = reinterpret_cast<const uint4*>(tail_bf16) + static_cast<int64_t>(dt_r0) * K_vec8;
            const uint4* w_r1 = has_r1 ? (w_r0 + K_vec8) : w_r0;
            for (int k = lane; k < K_vec8; k += 32) {
                const uint4 xv = __ldg(x_u4 + k);
                const uint4 w0 = __ldg(w_r0 + k);
                const uint4 w1 = __ldg(w_r1 + k);
                acc0 += dot_u4_bf16_q8tail(xv, w0);
                acc1 += dot_u4_bf16_q8tail(xv, w1);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
                acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
            }
            if (lane == 0) {
                bf16_t* yb = static_cast<bf16_t*>(y_out);
                yb[row0] = __float2bfloat16(acc0);
                if (has_r1) yb[row1] = __float2bfloat16(acc1);
            }
            return;
        }
        has_r1 = (row1 < N_q8);
    }

    const uint4* qs_r0 = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row0) * (nb * 2);
    const __half* sc_r0 = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row0) * nb;
    const uint4* qs_r1 = has_r1 ? (qs_r0 + (nb * 2)) : qs_r0;
    const __half* sc_r1 = has_r1 ? (sc_r0 + nb) : sc_r0;

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 q0_lo = __ldg(qs_r0 + 2 * b);
            const uint4 q0_hi = __ldg(qs_r0 + 2 * b + 1);
            const uint4 q1_lo = __ldg(qs_r1 + 2 * b);
            const uint4 q1_hi = __ldg(qs_r1 + 2 * b + 1);
            const float d0 = __half2float(__ldg(sc_r0 + b));
            const float d1 = __half2float(__ldg(sc_r1 + b));
            const float* xb = s_x + b * 36;

            const float4 x0 = *reinterpret_cast<const float4*>(xb +  0);
            const float4 x1 = *reinterpret_cast<const float4*>(xb +  4);
            const float4 x2 = *reinterpret_cast<const float4*>(xb +  8);
            const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
            float bsum0 = dot_i8x4_f4_fast(q0_lo.x, x0) + dot_i8x4_f4_fast(q0_lo.y, x1) +
                          dot_i8x4_f4_fast(q0_lo.z, x2) + dot_i8x4_f4_fast(q0_lo.w, x3);
            float bsum1 = dot_i8x4_f4_fast(q1_lo.x, x0) + dot_i8x4_f4_fast(q1_lo.y, x1) +
                          dot_i8x4_f4_fast(q1_lo.z, x2) + dot_i8x4_f4_fast(q1_lo.w, x3);

            const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
            const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
            const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
            const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);
            bsum0 += dot_i8x4_f4_fast(q0_hi.x, x4) + dot_i8x4_f4_fast(q0_hi.y, x5) +
                     dot_i8x4_f4_fast(q0_hi.z, x6) + dot_i8x4_f4_fast(q0_hi.w, x7);
            bsum1 += dot_i8x4_f4_fast(q1_hi.x, x4) + dot_i8x4_f4_fast(q1_hi.y, x5) +
                     dot_i8x4_f4_fast(q1_hi.z, x6) + dot_i8x4_f4_fast(q1_hi.w, x7);

            acc0 = fmaf(d0, bsum0, acc0);
            acc1 = fmaf(d1, bsum1, acc1);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }

    if (lane == 0) {
        auto write_row = [&](int r, float val) {
            if constexpr (!OUT_BF16) {
                static_cast<float*>(y_out)[r] = val;
            } else {
                bf16_t* yb = static_cast<bf16_t*>(y_out);
                if constexpr (FUSE_RESIDUAL) {
                    const float bf = __bfloat162float(__float2bfloat16(val));
                    const float res = __bfloat162float(residual[r]);
                    yb[r] = __float2bfloat16(res + bf);
                } else {
                    yb[r] = __float2bfloat16(val);
                }
            }
        };
        write_row(row0, acc0);
        if (has_r1) write_row(row1, acc1);
    }
}

// Slice E: Batched B<=5 Q8_0_SOA32 GEMV reading weights ONCE across B tokens with 0-ULP T=1 reduction order.
// Direct L1 __ldg on x[0..B-1] (0 SMEM, high occupancy) + optional fused BF16 dt[64] tail.
template <int WARPS_PER_BLOCK, int B, bool OUT_BF16, bool FUSE_RESIDUAL, bool HAS_BF16_TAIL>
__global__ void gemv_q8_0_batched_kernel(const bf16_t* __restrict__ x,
                                         const int8_t* __restrict__ qs,
                                         const uint16_t* __restrict__ scales_u16,
                                         const bf16_t* __restrict__ tail_bf16,
                                         const bf16_t* __restrict__ residual,
                                         void* __restrict__ y_out,
                                         int N_q8, int N_total, int K, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N_total) return;

    const int K_vec8 = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    if constexpr (HAS_BF16_TAIL) {
        if (row >= N_q8) {
            const int dt_r = row - N_q8;
            const uint4* w_r = reinterpret_cast<const uint4*>(tail_bf16) + static_cast<int64_t>(dt_r) * K_vec8;
            for (int k = lane; k < K_vec8; k += 32) {
                const uint4 wv = __ldg(w_r + k);
                #pragma unroll
                for (int m = 0; m < B; ++m) {
                    const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * K_vec8 + k);
                    acc[m] += dot_u4_bf16_q8tail(xv, wv);
                }
            }
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
                }
            }
            if (lane == 0) {
                bf16_t* yb = static_cast<bf16_t*>(y_out);
                #pragma unroll
                for (int m = 0; m < B; ++m) {
                    yb[static_cast<int64_t>(m) * N_total + row] = __float2bfloat16(acc[m]);
                }
            }
            return;
        }
    }

    const uint4* qs_r = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row) * (nb * 2);
    const __half* sc_r = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row) * nb;

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 q_lo = __ldg(qs_r + 2 * b);
            const uint4 q_hi = __ldg(qs_r + 2 * b + 1);
            const float d = __half2float(__ldg(sc_r + b));

            #pragma unroll
            for (int m = 0; m < B; ++m) {
                const uint4* xb = x_u4 + static_cast<int64_t>(m) * K_vec8 + (b << 2);
                float4 x0, x1, x2, x3;
                unpack_u4_bf16_to_2f4(__ldg(xb + 0), x0, x1);
                unpack_u4_bf16_to_2f4(__ldg(xb + 1), x2, x3);
                float bsum = dot_i8x4_f4_fast(q_lo.x, x0) + dot_i8x4_f4_fast(q_lo.y, x1) +
                             dot_i8x4_f4_fast(q_lo.z, x2) + dot_i8x4_f4_fast(q_lo.w, x3);
                float4 x4, x5, x6, x7;
                unpack_u4_bf16_to_2f4(__ldg(xb + 2), x4, x5);
                unpack_u4_bf16_to_2f4(__ldg(xb + 3), x6, x7);
                bsum += dot_i8x4_f4_fast(q_hi.x, x4) + dot_i8x4_f4_fast(q_hi.y, x5) +
                        dot_i8x4_f4_fast(q_hi.z, x6) + dot_i8x4_f4_fast(q_hi.w, x7);
                acc[m] = fmaf(d, bsum, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < B; ++m) {
            const int64_t idx = static_cast<int64_t>(m) * N_total + row;
            if constexpr (!OUT_BF16) {
                static_cast<float*>(y_out)[idx] = acc[m];
            } else {
                bf16_t* yb = static_cast<bf16_t*>(y_out);
                if constexpr (FUSE_RESIDUAL) {
                    const float bf = __bfloat162float(__float2bfloat16(acc[m]));
                    const float res = __bfloat162float(residual[idx]);
                    yb[idx] = __float2bfloat16(res + bf);
                } else {
                    yb[idx] = __float2bfloat16(acc[m]);
                }
            }
        }
    }
}

// Coalesced dequantizer Q8_0_SOA32 -> FP32 [N, K] for tiled prefill/PPL GEMM (M > 1)
__global__ void dequant_q8_0_to_f32_kernel(const int8_t* __restrict__ qs,
                                           const uint16_t* __restrict__ scales_u16,
                                           float* __restrict__ out,
                                           int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int64_t blk = idx >> 5;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(scales_u16) + blk));
    out[idx] = d * static_cast<float>(__ldg(qs + idx));
}

__global__ void dequant_q8_0_to_bf16_kernel(const int8_t* __restrict__ qs,
                                            const uint16_t* __restrict__ scales_u16,
                                            bf16_t* __restrict__ out,
                                            int64_t total_quads) {
    const int64_t qidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (qidx >= total_quads) return;
    const int64_t blk = qidx >> 3;
    const uint32_t w = __ldcs(reinterpret_cast<const uint32_t*>(qs) + qidx);
    const float d = __half2float(__ushort_as_half(__ldcs(scales_u16 + blk)));
    const int32_t i0 = static_cast<int32_t>(w << 24) >> 24;
    const int32_t i1 = static_cast<int32_t>(w << 16) >> 24;
    const int32_t i2 = static_cast<int32_t>(w <<  8) >> 24;
    const int32_t i3 = static_cast<int32_t>(w) >> 24;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(d * static_cast<float>(i0), d * static_cast<float>(i1));
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(d * static_cast<float>(i2), d * static_cast<float>(i3));
    uint2 v;
    v.x = *reinterpret_cast<const uint32_t*>(&b01);
    v.y = *reinterpret_cast<const uint32_t*>(&b23);
    reinterpret_cast<uint2*>(out)[qidx] = v;
}

} // namespace

void gemv_iq4_nl_bf16(const bf16_t* x, const uint8_t* qs, const uint16_t* scales_u16,
                      bf16_t* y, int M, int N, int K,
                      bool fuse_relu2, cudaStream_t stream, const bf16_t* residual) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_bf16: invalid dimensions");
    }
    constexpr int kWarpsPerBlock = 2;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);
    if (fuse_relu2) {
        gemv_iq4_nl_2row_bf16_kernel<kWarpsPerBlock, true, false><<<grid, block, 0, stream>>>(
            x, qs, scales_u16, nullptr, y, N, K, nb);
    } else if (residual != nullptr) {
        gemv_iq4_nl_2row_bf16_kernel<kWarpsPerBlock, false, true><<<grid, block, 0, stream>>>(
            x, qs, scales_u16, residual, y, N, K, nb);
    } else {
        gemv_iq4_nl_2row_bf16_kernel<kWarpsPerBlock, false, false><<<grid, block, 0, stream>>>(
            x, qs, scales_u16, nullptr, y, N, K, nb);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_iq4_nl_qkv_bf16(const bf16_t* x,
                          const uint8_t* q_qs, const uint16_t* q_sc, bf16_t* q_y, int N_q,
                          const uint8_t* k_qs, const uint16_t* k_sc, bf16_t* k_y, int N_k,
                          const uint8_t* v_qs, const uint16_t* v_sc, bf16_t* v_y, int N_v,
                          int K, cudaStream_t stream) {
    if (N_q <= 0 || N_k <= 0 || N_v <= 0 || K <= 0 || (K % 32) != 0 ||
        (N_q % 4) != 0 || (N_k % 4) != 0 || (N_v % 4) != 0) {
        throw std::runtime_error("gemv_iq4_nl_qkv_bf16: invalid dimensions (N_q/k/v must be multiples of 4)");
    }
    constexpr int kWarpsPerBlock = 2;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    const int total_rows = N_q + N_k + N_v;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid(total_rows / kRowsPerBlock);
    gemv_iq4_nl_qkv_2row_bf16_kernel<kWarpsPerBlock><<<grid, block, 0, stream>>>(
        x, q_qs, q_sc, q_y, N_q, k_qs, k_sc, k_y, N_k, v_qs, v_sc, v_y, N_v, nb);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_iq4_nl_multi_bf16(const MultiIq4ExpertBatch& batch, int N, int K,
                            bool fuse_relu2, cudaStream_t stream) {
    if (batch.count <= 0) return;
    if (batch.count > 6 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_multi_bf16: invalid batch or dimensions");
    }
    constexpr int kWarpsPerBlock = 2;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, batch.count);
    if (fuse_relu2) {
        gemv_iq4_nl_multi_2row_bf16_kernel<kWarpsPerBlock, true><<<grid, block, 0, stream>>>(batch, N, nb);
    } else {
        gemv_iq4_nl_multi_2row_bf16_kernel<kWarpsPerBlock, false><<<grid, block, 0, stream>>>(batch, N, nb);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_iq4_nl_batched_bf16(const bf16_t* x, const uint8_t* qs, const uint16_t* scales_u16,
                              bf16_t* y, int B, int N, int K,
                              bool fuse_relu2, cudaStream_t stream, const bf16_t* residual) {
    if (B <= 0 || B > 5 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_batched_bf16: invalid dimensions");
    }
    if (B == 1) {
        gemv_iq4_nl_bf16(x, qs, scales_u16, y, 1, N, K, fuse_relu2, stream, residual);
        return;
    }
    constexpr int kWarps = 4;
    const int nb = K / 32;
    dim3 block(kWarps * 32);
    dim3 grid((N + kWarps - 1) / kWarps);
    auto dispatch = [&](auto tag) {
        constexpr int kB = decltype(tag)::value;
        if (fuse_relu2) {
            gemv_iq4_nl_batched_bf16_kernel<kWarps, kB, true, false><<<grid, block, 0, stream>>>(
                x, qs, scales_u16, nullptr, y, N, K, nb);
        } else if (residual != nullptr) {
            gemv_iq4_nl_batched_bf16_kernel<kWarps, kB, false, true><<<grid, block, 0, stream>>>(
                x, qs, scales_u16, residual, y, N, K, nb);
        } else {
            gemv_iq4_nl_batched_bf16_kernel<kWarps, kB, false, false><<<grid, block, 0, stream>>>(
                x, qs, scales_u16, nullptr, y, N, K, nb);
        }
    };
    switch (B) {
        case 2: dispatch(std::integral_constant<int, 2>{}); break;
        case 3: dispatch(std::integral_constant<int, 3>{}); break;
        case 4: dispatch(std::integral_constant<int, 4>{}); break;
        case 5: dispatch(std::integral_constant<int, 5>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_iq4_nl_qkv_batched_bf16(const bf16_t* x,
                                  const uint8_t* q_qs, const uint16_t* q_sc, bf16_t* q_y, int N_q,
                                  const uint8_t* k_qs, const uint16_t* k_sc, bf16_t* k_y, int N_k,
                                  const uint8_t* v_qs, const uint16_t* v_sc, bf16_t* v_y, int N_v,
                                  int B, int K, cudaStream_t stream) {
    if (B <= 0 || B > 5 || N_q <= 0 || N_k <= 0 || N_v <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_qkv_batched_bf16: invalid dimensions");
    }
    if (B == 1) {
        gemv_iq4_nl_qkv_bf16(x, q_qs, q_sc, q_y, N_q, k_qs, k_sc, k_y, N_k, v_qs, v_sc, v_y, N_v, K, stream);
        return;
    }
    constexpr int kWarps = 4;
    const int nb = K / 32;
    const int total_rows = N_q + N_k + N_v;
    dim3 block(kWarps * 32);
    dim3 grid((total_rows + kWarps - 1) / kWarps);
    switch (B) {
        case 2: gemv_iq4_nl_qkv_batched_bf16_kernel<kWarps, 2><<<grid, block, 0, stream>>>(
                    x, q_qs, q_sc, q_y, N_q, k_qs, k_sc, k_y, N_k, v_qs, v_sc, v_y, N_v, K, nb); break;
        case 3: gemv_iq4_nl_qkv_batched_bf16_kernel<kWarps, 3><<<grid, block, 0, stream>>>(
                    x, q_qs, q_sc, q_y, N_q, k_qs, k_sc, k_y, N_k, v_qs, v_sc, v_y, N_v, K, nb); break;
        case 4: gemv_iq4_nl_qkv_batched_bf16_kernel<kWarps, 4><<<grid, block, 0, stream>>>(
                    x, q_qs, q_sc, q_y, N_q, k_qs, k_sc, k_y, N_k, v_qs, v_sc, v_y, N_v, K, nb); break;
        case 5: gemv_iq4_nl_qkv_batched_bf16_kernel<kWarps, 5><<<grid, block, 0, stream>>>(
                    x, q_qs, q_sc, q_y, N_q, k_qs, k_sc, k_y, N_k, v_qs, v_sc, v_y, N_v, K, nb); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_iq4_nl_multi_batched_bf16(const MultiIq4BatchedGroup& group, int N, int K,
                                    bool fuse_relu2, cudaStream_t stream) {
    if (group.count <= 0) return;
    if (group.count > 30 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_multi_batched_bf16: invalid group or dimensions");
    }
    constexpr int kWarps = 4;
    const int nb = K / 32;
    dim3 block(kWarps * 32);
    dim3 grid((N + kWarps - 1) / kWarps, group.count);
    if (fuse_relu2) {
        gemv_iq4_nl_multi_batched_bf16_kernel<kWarps, true><<<grid, block, 0, stream>>>(group, N, K, nb);
    } else {
        gemv_iq4_nl_multi_batched_bf16_kernel<kWarps, false><<<grid, block, 0, stream>>>(group, N, K, nb);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_iq4_nl_to_f32(const uint8_t* qs, const uint16_t* scales_u16,
                           float* out, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("dequant_iq4_nl_to_f32: invalid dimensions");
    }
    const int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    const int64_t total_threads = total_blocks * 16;
    const int threads = 256;
    const int blocks = static_cast<int>((total_threads + threads - 1) / threads);
    dequant_iq4_nl_to_f32_kernel<<<blocks, threads, 0, stream>>>(qs, scales_u16, out, total_blocks);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_iq4_nl_to_bf16(const uint8_t* qs, const uint16_t* scales_u16,
                            bf16_t* out, int N, int K, cudaStream_t stream, bool streaming_ldcs) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("dequant_iq4_nl_to_bf16: invalid dimensions");
    }
    const int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    const int64_t total_threads = total_blocks * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((total_threads + threads - 1) / threads);
    if (streaming_ldcs) {
        dequant_iq4_nl_to_bf16_kernel<true><<<blocks, threads, 0, stream>>>(qs, scales_u16, out, total_blocks);
    } else {
        dequant_iq4_nl_to_bf16_kernel<false><<<blocks, threads, 0, stream>>>(qs, scales_u16, out, total_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
}

void init_iq4_q8_kernels() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute(gemv_q8_0_2row_smem_kernel<8, false, false, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_q8_0_2row_smem_kernel<8, true, true, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_q8_0_2row_smem_kernel<8, true, false, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_q8_0_2row_smem_kernel<8, true, false, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
}

void gemv_q8_0_to_f32_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                           float* y, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_q8_0_to_f32_sm86: invalid dimensions");
    }
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    const size_t smem_bytes = static_cast<size_t>(nb) * 36ULL * sizeof(float);
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock);
    gemv_q8_0_2row_smem_kernel<kWarpsPerBlock, false, false, false><<<grid, block, smem_bytes, stream>>>(
        x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_q8_0_to_bf16_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                            bf16_t* y, int N, int K, const bf16_t* residual, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_q8_0_to_bf16_sm86: invalid dimensions");
    }
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    const size_t smem_bytes = static_cast<size_t>(nb) * 36ULL * sizeof(float);
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock);
    if (residual != nullptr) {
        gemv_q8_0_2row_smem_kernel<kWarpsPerBlock, true, true, false><<<grid, block, smem_bytes, stream>>>(
            x, qs, scales_u16, nullptr, residual, y, N, N, K, nb);
    } else {
        gemv_q8_0_2row_smem_kernel<kWarpsPerBlock, true, false, false><<<grid, block, smem_bytes, stream>>>(
            x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_q8_0_with_bf16_tail_to_bf16_sm86(const bf16_t* x,
                                           const int8_t* qs, const uint16_t* scales_u16, int N_q8,
                                           const bf16_t* tail_bf16, int N_tail,
                                           bf16_t* y, int K, cudaStream_t stream) {
    if (N_q8 <= 0 || N_tail < 0 || K <= 0 || (K % 32) != 0 || (N_q8 % 2) != 0) {
        throw std::runtime_error("gemv_q8_0_with_bf16_tail_to_bf16_sm86: invalid dimensions");
    }
    if (N_tail == 0 || tail_bf16 == nullptr) {
        gemv_q8_0_to_bf16_sm86(x, qs, scales_u16, y, N_q8, K, nullptr, stream);
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    const size_t smem_bytes = static_cast<size_t>(nb) * 36ULL * sizeof(float);
    const int N_total = N_q8 + N_tail;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N_total + kRowsPerBlock - 1) / kRowsPerBlock);
    gemv_q8_0_2row_smem_kernel<kWarpsPerBlock, true, false, true><<<grid, block, smem_bytes, stream>>>(
        x, qs, scales_u16, tail_bf16, nullptr, y, N_q8, N_total, K, nb);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_q8_0_to_f32_batched_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                                   float* y, int B, int N, int K, cudaStream_t stream) {
    if (B <= 0 || B > 5 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_q8_0_to_f32_batched_sm86: invalid dimensions");
    }
    if (B == 1) {
        gemv_q8_0_to_f32_sm86(x, qs, scales_u16, y, N, K, stream);
        return;
    }
    constexpr int kWarps = 4;
    const int nb = K / 32;
    dim3 block(kWarps * 32);
    dim3 grid((N + kWarps - 1) / kWarps);
    switch (B) {
        case 2: gemv_q8_0_batched_kernel<kWarps, 2, false, false, false><<<grid, block, 0, stream>>>(x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb); break;
        case 3: gemv_q8_0_batched_kernel<kWarps, 3, false, false, false><<<grid, block, 0, stream>>>(x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb); break;
        case 4: gemv_q8_0_batched_kernel<kWarps, 4, false, false, false><<<grid, block, 0, stream>>>(x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb); break;
        case 5: gemv_q8_0_batched_kernel<kWarps, 5, false, false, false><<<grid, block, 0, stream>>>(x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_q8_0_to_bf16_batched_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                                    bf16_t* y, int B, int N, int K, const bf16_t* residual, cudaStream_t stream) {
    if (B <= 0 || B > 5 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_q8_0_to_bf16_batched_sm86: invalid dimensions");
    }
    if (B == 1) {
        gemv_q8_0_to_bf16_sm86(x, qs, scales_u16, y, N, K, residual, stream);
        return;
    }
    constexpr int kWarps = 4;
    const int nb = K / 32;
    dim3 block(kWarps * 32);
    dim3 grid((N + kWarps - 1) / kWarps);
    auto dispatch = [&](auto tag) {
        constexpr int kB = decltype(tag)::value;
        if (residual != nullptr) {
            gemv_q8_0_batched_kernel<kWarps, kB, true, true, false><<<grid, block, 0, stream>>>(x, qs, scales_u16, nullptr, residual, y, N, N, K, nb);
        } else {
            gemv_q8_0_batched_kernel<kWarps, kB, true, false, false><<<grid, block, 0, stream>>>(x, qs, scales_u16, nullptr, nullptr, y, N, N, K, nb);
        }
    };
    switch (B) {
        case 2: dispatch(std::integral_constant<int, 2>{}); break;
        case 3: dispatch(std::integral_constant<int, 3>{}); break;
        case 4: dispatch(std::integral_constant<int, 4>{}); break;
        case 5: dispatch(std::integral_constant<int, 5>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_q8_0_with_bf16_tail_to_bf16_batched_sm86(const bf16_t* x,
                                                   const int8_t* qs, const uint16_t* scales_u16, int N_q8,
                                                   const bf16_t* tail_bf16, int N_tail,
                                                   bf16_t* y, int B, int K, cudaStream_t stream) {
    if (B <= 0 || B > 5 || N_q8 <= 0 || N_tail < 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_q8_0_with_bf16_tail_to_bf16_batched_sm86: invalid dimensions");
    }
    if (B == 1) {
        gemv_q8_0_with_bf16_tail_to_bf16_sm86(x, qs, scales_u16, N_q8, tail_bf16, N_tail, y, K, stream);
        return;
    }
    if (N_tail == 0 || tail_bf16 == nullptr) {
        gemv_q8_0_to_bf16_batched_sm86(x, qs, scales_u16, y, B, N_q8, K, nullptr, stream);
        return;
    }
    constexpr int kWarps = 4;
    const int nb = K / 32;
    const int N_total = N_q8 + N_tail;
    dim3 block(kWarps * 32);
    dim3 grid((N_total + kWarps - 1) / kWarps);
    switch (B) {
        case 2: gemv_q8_0_batched_kernel<kWarps, 2, true, false, true><<<grid, block, 0, stream>>>(x, qs, scales_u16, tail_bf16, nullptr, y, N_q8, N_total, K, nb); break;
        case 3: gemv_q8_0_batched_kernel<kWarps, 3, true, false, true><<<grid, block, 0, stream>>>(x, qs, scales_u16, tail_bf16, nullptr, y, N_q8, N_total, K, nb); break;
        case 4: gemv_q8_0_batched_kernel<kWarps, 4, true, false, true><<<grid, block, 0, stream>>>(x, qs, scales_u16, tail_bf16, nullptr, y, N_q8, N_total, K, nb); break;
        case 5: gemv_q8_0_batched_kernel<kWarps, 5, true, false, true><<<grid, block, 0, stream>>>(x, qs, scales_u16, tail_bf16, nullptr, y, N_q8, N_total, K, nb); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_q8_0_to_f32(const int8_t* qs, const uint16_t* scales_u16,
                         float* out, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("dequant_q8_0_to_f32: invalid dimensions");
    }
    const int64_t total_elems = static_cast<int64_t>(N) * K;
    const int threads = 256;
    const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
    dequant_q8_0_to_f32_kernel<<<blocks, threads, 0, stream>>>(qs, scales_u16, out, total_elems);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_q8_0_to_bf16(const int8_t* qs, const uint16_t* scales_u16,
                          bf16_t* out, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("dequant_q8_0_to_bf16: invalid dimensions");
    }
    const int64_t total_quads = (static_cast<int64_t>(N) * K) >> 2;
    const int threads = 256;
    const int blocks = static_cast<int>((total_quads + threads - 1) / threads);
    dequant_q8_0_to_bf16_kernel<<<blocks, threads, 0, stream>>>(qs, scales_u16, out, total_quads);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
