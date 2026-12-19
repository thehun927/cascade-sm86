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

// Bank-conflict-free IQ4_NL LUT lookup via replicated shared table s_lut[16][32]:
// bank(&(s_lut[nib][lane])) == (nib * 32 + lane) % 32 == lane -> 32 distinct banks for all 32 lanes!
// Eliminates MIO-bound SHFL.IDX instructions on sm_86.
__device__ __forceinline__ float dot_word_iq4_nl_smem(uint32_t w, const float4& xlo, const float4& xhi,
                                                      const float (&s_lut)[16][32], int lane) {
    float s = 0.0f;
    s = fmaf(s_lut[(w >>  0) & 0xFu][lane], xlo.x, s);
    s = fmaf(s_lut[(w >>  4) & 0xFu][lane], xhi.x, s);
    s = fmaf(s_lut[(w >>  8) & 0xFu][lane], xlo.y, s);
    s = fmaf(s_lut[(w >> 12) & 0xFu][lane], xhi.y, s);
    s = fmaf(s_lut[(w >> 16) & 0xFu][lane], xlo.z, s);
    s = fmaf(s_lut[(w >> 20) & 0xFu][lane], xhi.z, s);
    s = fmaf(s_lut[(w >> 24) & 0xFu][lane], xlo.w, s);
    s = fmaf(s_lut[(w >> 28) & 0xFu][lane], xhi.w, s);
    return s;
}

template <int WARPS_PER_BLOCK, bool FUSE_RELU2, bool FUSE_RESIDUAL>
__global__ void gemv_iq4_nl_2row_bf16_kernel(const bf16_t* __restrict__ x,
                                             const uint8_t* __restrict__ qs,
                                             const uint16_t* __restrict__ scales_u16,
                                             const bf16_t* __restrict__ residual,
                                             bf16_t* __restrict__ y,
                                             int N, int K, int nb) {
    __shared__ float s_lut[16][32];
    extern __shared__ float s_x[]; // [nb * 36]

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_lut[i >> 5][i & 31] = kIq4NlLutF32[i >> 5];
    }

    const int m = blockIdx.y;
    const bf16_t* x_row = x + static_cast<int64_t>(m) * K;
    for (int idx = threadIdx.x; idx < K; idx += blockDim.x) {
        const int blk = idx >> 5;
        const int off = idx & 31;
        s_x[blk * 36 + off] = __bfloat162float(x_row[idx]);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has_r1 = (row1 < N);

    const uint4* qs_r0 = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row0) * nb;
    const __half* sc_r0 = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row0) * nb;
    const uint4* qs_r1 = has_r1 ? (qs_r0 + nb) : qs_r0;
    const __half* sc_r1 = has_r1 ? (sc_r0 + nb) : sc_r0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 qv0 = __ldg(qs_r0 + b);
            const uint4 qv1 = __ldg(qs_r1 + b);
            const float d0 = __half2float(__ldg(sc_r0 + b));
            const float d1 = __half2float(__ldg(sc_r1 + b));
            const float* xb = s_x + b * 36;

            const float4 xlo0 = *reinterpret_cast<const float4*>(xb + 0);
            const float4 xhi0 = *reinterpret_cast<const float4*>(xb + 16);
            float bsum0 = dot_word_iq4_nl_smem(qv0.x, xlo0, xhi0, s_lut, lane);
            float bsum1 = dot_word_iq4_nl_smem(qv1.x, xlo0, xhi0, s_lut, lane);

            const float4 xlo1 = *reinterpret_cast<const float4*>(xb + 4);
            const float4 xhi1 = *reinterpret_cast<const float4*>(xb + 20);
            bsum0 += dot_word_iq4_nl_smem(qv0.y, xlo1, xhi1, s_lut, lane);
            bsum1 += dot_word_iq4_nl_smem(qv1.y, xlo1, xhi1, s_lut, lane);

            const float4 xlo2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 xhi2 = *reinterpret_cast<const float4*>(xb + 24);
            bsum0 += dot_word_iq4_nl_smem(qv0.z, xlo2, xhi2, s_lut, lane);
            bsum1 += dot_word_iq4_nl_smem(qv1.z, xlo2, xhi2, s_lut, lane);

            const float4 xlo3 = *reinterpret_cast<const float4*>(xb + 12);
            const float4 xhi3 = *reinterpret_cast<const float4*>(xb + 28);
            bsum0 += dot_word_iq4_nl_smem(qv0.w, xlo3, xhi3, s_lut, lane);
            bsum1 += dot_word_iq4_nl_smem(qv1.w, xlo3, xhi3, s_lut, lane);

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
        auto write_out = [&](int r, float val) {
            if constexpr (FUSE_RELU2) {
                const float bf_mid = __bfloat162float(__float2bfloat16(val));
                const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
                y[static_cast<int64_t>(m) * N + r] = __float2bfloat16(r2);
            } else if constexpr (FUSE_RESIDUAL) {
                const float bf_mid = __bfloat162float(__float2bfloat16(val));
                const float res = __bfloat162float(residual[static_cast<int64_t>(m) * N + r]);
                y[static_cast<int64_t>(m) * N + r] = __float2bfloat16(res + bf_mid);
            } else {
                y[static_cast<int64_t>(m) * N + r] = __float2bfloat16(val);
            }
        };
        write_out(row0, acc0);
        if (has_r1) write_out(row1, acc1);
    }
}

template <int WARPS_PER_BLOCK, bool FUSE_RELU2>
__global__ void gemv_iq4_nl_multi_2row_bf16_kernel(MultiIq4ExpertBatch batch, int N, int K, int nb) {
    __shared__ float s_lut[16][32];
    extern __shared__ float s_x[]; // [nb * 36]

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_lut[i >> 5][i & 31] = kIq4NlLutF32[i >> 5];
    }

    const int e_idx = blockIdx.y;
    const bf16_t* x_row = batch.x[e_idx];
    for (int idx = threadIdx.x; idx < K; idx += blockDim.x) {
        const int blk = idx >> 5;
        const int off = idx & 31;
        s_x[blk * 36 + off] = __bfloat162float(x_row[idx]);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has_r1 = (row1 < N);

    const uint4* qs_r0 = reinterpret_cast<const uint4*>(batch.qs[e_idx]) + static_cast<int64_t>(row0) * nb;
    const __half* sc_r0 = reinterpret_cast<const __half*>(batch.scales[e_idx]) + static_cast<int64_t>(row0) * nb;
    const uint4* qs_r1 = has_r1 ? (qs_r0 + nb) : qs_r0;
    const __half* sc_r1 = has_r1 ? (sc_r0 + nb) : sc_r0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const uint4 qv0 = __ldg(qs_r0 + b);
            const uint4 qv1 = __ldg(qs_r1 + b);
            const float d0 = __half2float(__ldg(sc_r0 + b));
            const float d1 = __half2float(__ldg(sc_r1 + b));
            const float* xb = s_x + b * 36;

            const float4 xlo0 = *reinterpret_cast<const float4*>(xb + 0);
            const float4 xhi0 = *reinterpret_cast<const float4*>(xb + 16);
            float bsum0 = dot_word_iq4_nl_smem(qv0.x, xlo0, xhi0, s_lut, lane);
            float bsum1 = dot_word_iq4_nl_smem(qv1.x, xlo0, xhi0, s_lut, lane);

            const float4 xlo1 = *reinterpret_cast<const float4*>(xb + 4);
            const float4 xhi1 = *reinterpret_cast<const float4*>(xb + 20);
            bsum0 += dot_word_iq4_nl_smem(qv0.y, xlo1, xhi1, s_lut, lane);
            bsum1 += dot_word_iq4_nl_smem(qv1.y, xlo1, xhi1, s_lut, lane);

            const float4 xlo2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 xhi2 = *reinterpret_cast<const float4*>(xb + 24);
            bsum0 += dot_word_iq4_nl_smem(qv0.z, xlo2, xhi2, s_lut, lane);
            bsum1 += dot_word_iq4_nl_smem(qv1.z, xlo2, xhi2, s_lut, lane);

            const float4 xlo3 = *reinterpret_cast<const float4*>(xb + 12);
            const float4 xhi3 = *reinterpret_cast<const float4*>(xb + 28);
            bsum0 += dot_word_iq4_nl_smem(qv0.w, xlo3, xhi3, s_lut, lane);
            bsum1 += dot_word_iq4_nl_smem(qv1.w, xlo3, xhi3, s_lut, lane);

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
        bf16_t* y = batch.y[e_idx];
        auto write_out = [&](int r, float val) {
            if constexpr (FUSE_RELU2) {
                const float bf_mid = __bfloat162float(__float2bfloat16(val));
                const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
                y[r] = __float2bfloat16(r2);
            } else {
                y[r] = __float2bfloat16(val);
            }
        };
        write_out(row0, acc0);
        if (has_r1) write_out(row1, acc1);
    }
}

// Coalesced dequantizer IQ4_NL_SOA32 -> FP32 [N, K] for prefill GEMM (M > 1)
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

__device__ __forceinline__ float dot_i8x4_f4(uint32_t w, const float4& xv) {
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

// Coalesced sm_86 Q8_0_SOA32 GEMV (T == 1, strict FP32 accumulation -> FP32 logits for lm_head):
//   qs: [N, nb, 32] int8 (2 x uint4 per 32-element block), scales: [N, nb] FP16.
//   8 warps/block x 2 rows/warp = 16 rows/block; stride-36 s_x gives 0 bank conflicts on LDS.128!
template <int WARPS_PER_BLOCK>
__global__ void gemv_q8_0_2row_to_f32_kernel(const bf16_t* __restrict__ x,
                                             const int8_t* __restrict__ qs,
                                             const uint16_t* __restrict__ scales_u16,
                                             float* __restrict__ y,
                                             int N, int K, int nb) {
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
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has_r1 = (row1 < N);

    const uint4* qs_r0 = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row0) * (nb * 2);
    const __half* sc_r0 = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row0) * nb;
    const uint4* qs_r1 = has_r1 ? (qs_r0 + (nb * 2)) : qs_r0;
    const __half* sc_r1 = has_r1 ? (sc_r0 + nb) : sc_r0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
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
            float bsum0 = dot_i8x4_f4(q0_lo.x, x0) + dot_i8x4_f4(q0_lo.y, x1) +
                          dot_i8x4_f4(q0_lo.z, x2) + dot_i8x4_f4(q0_lo.w, x3);
            float bsum1 = dot_i8x4_f4(q1_lo.x, x0) + dot_i8x4_f4(q1_lo.y, x1) +
                          dot_i8x4_f4(q1_lo.z, x2) + dot_i8x4_f4(q1_lo.w, x3);

            const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
            const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
            const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
            const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);
            bsum0 += dot_i8x4_f4(q0_hi.x, x4) + dot_i8x4_f4(q0_hi.y, x5) +
                     dot_i8x4_f4(q0_hi.z, x6) + dot_i8x4_f4(q0_hi.w, x7);
            bsum1 += dot_i8x4_f4(q1_hi.x, x4) + dot_i8x4_f4(q1_hi.y, x5) +
                     dot_i8x4_f4(q1_hi.z, x6) + dot_i8x4_f4(q1_hi.w, x7);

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
        y[row0] = acc0;
        if (has_r1) y[row1] = acc1;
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

} // namespace

void gemv_iq4_nl_bf16(const bf16_t* x, const uint8_t* qs, const uint16_t* scales_u16,
                      bf16_t* y, int M, int N, int K,
                      bool fuse_relu2, cudaStream_t stream, const bf16_t* residual) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_bf16: invalid dimensions");
    }
    constexpr int kWarpsPerBlock = 4;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    const size_t smem_bytes = static_cast<size_t>(nb) * 36ULL * sizeof(float);
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);
    if (fuse_relu2) {
        gemv_iq4_nl_2row_bf16_kernel<kWarpsPerBlock, true, false><<<grid, block, smem_bytes, stream>>>(
            x, qs, scales_u16, nullptr, y, N, K, nb);
    } else if (residual != nullptr) {
        gemv_iq4_nl_2row_bf16_kernel<kWarpsPerBlock, false, true><<<grid, block, smem_bytes, stream>>>(
            x, qs, scales_u16, residual, y, N, K, nb);
    } else {
        gemv_iq4_nl_2row_bf16_kernel<kWarpsPerBlock, false, false><<<grid, block, smem_bytes, stream>>>(
            x, qs, scales_u16, nullptr, y, N, K, nb);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_iq4_nl_multi_bf16(const MultiIq4ExpertBatch& batch, int N, int K,
                            bool fuse_relu2, cudaStream_t stream) {
    if (batch.count <= 0) return;
    if (batch.count > 6 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_multi_bf16: invalid batch or dimensions");
    }
    constexpr int kWarpsPerBlock = 4;
    constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
    const int nb = K / 32;
    const size_t smem_bytes = static_cast<size_t>(nb) * 36ULL * sizeof(float);
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, batch.count);
    if (fuse_relu2) {
        gemv_iq4_nl_multi_2row_bf16_kernel<kWarpsPerBlock, true><<<grid, block, smem_bytes, stream>>>(batch, N, K, nb);
    } else {
        gemv_iq4_nl_multi_2row_bf16_kernel<kWarpsPerBlock, false><<<grid, block, smem_bytes, stream>>>(batch, N, K, nb);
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
    gemv_q8_0_2row_to_f32_kernel<kWarpsPerBlock><<<grid, block, smem_bytes, stream>>>(
        x, qs, scales_u16, y, N, K, nb);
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

} // namespace kernels
} // namespace cascade
