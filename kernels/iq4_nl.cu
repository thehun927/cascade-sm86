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

__device__ __forceinline__ float dot_word_iq4_nl(uint32_t w, const float4& xlo, const float4& xhi, float my_lut) {
    float s = 0.0f;
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >>  0) & 0xFu)), xlo.x, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >>  4) & 0xFu)), xhi.x, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >>  8) & 0xFu)), xlo.y, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >> 12) & 0xFu)), xhi.y, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >> 16) & 0xFu)), xlo.z, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >> 20) & 0xFu)), xhi.z, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >> 24) & 0xFu)), xlo.w, s);
    s = fmaf(__shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((w >> 28) & 0xFu)), xhi.w, s);
    return s;
}

// Custom sm_86 IQ4_NL_SOA32 dequantizing GEMV:
//   Y_bf16[M, N] = X_bf16[M, K] @ dequant(W_iq4_nl[N, K])^T
// Design invariants:
//   - 4 warps/block (128 threads), 1 warp per output row -> 100% coalesced LDG.E.128 on qs[N, K/32, 16B]
//   - Stride-36 float shared-memory layout for X[m, :] -> 0 bank conflicts on LDS.128 (float4)
//   - Warp-register __shfl_sync LUT lookup -> 0 bank conflicts on IQ4_NL codebook
//   - Strict FP32 inner-block and cross-block accumulation -> single BF16 write per output element
template <int WARPS_PER_BLOCK, bool FUSE_RELU2>
__global__ void gemv_iq4_nl_bf16_kernel(const bf16_t* __restrict__ x,
                                        const uint8_t* __restrict__ qs,
                                        const uint16_t* __restrict__ scales_u16,
                                        bf16_t* __restrict__ y,
                                        int N, int K, int nb) {
    extern __shared__ float s_x[]; // [nb * 36]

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
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const float my_lut = kIq4NlLutF32[lane & 15];
    const uint4* qs_row = reinterpret_cast<const uint4*>(qs) + static_cast<int64_t>(row) * nb;
    const __half* sc_row = reinterpret_cast<const __half*>(scales_u16) + static_cast<int64_t>(row) * nb;

    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        const bool valid = (b < nb);
        const uint4 qv = valid ? __ldg(qs_row + b) : make_uint4(0u, 0u, 0u, 0u);
        const float d = valid ? __half2float(__ldg(sc_row + b)) : 0.0f;
        const float* xb = s_x + (valid ? (b * 36) : 0);

        const float4 xlo0 = *reinterpret_cast<const float4*>(xb + 0);
        const float4 xhi0 = *reinterpret_cast<const float4*>(xb + 16);
        float bsum = dot_word_iq4_nl(qv.x, xlo0, xhi0, my_lut);

        const float4 xlo1 = *reinterpret_cast<const float4*>(xb + 4);
        const float4 xhi1 = *reinterpret_cast<const float4*>(xb + 20);
        bsum += dot_word_iq4_nl(qv.y, xlo1, xhi1, my_lut);

        const float4 xlo2 = *reinterpret_cast<const float4*>(xb + 8);
        const float4 xhi2 = *reinterpret_cast<const float4*>(xb + 24);
        bsum += dot_word_iq4_nl(qv.z, xlo2, xhi2, my_lut);

        const float4 xlo3 = *reinterpret_cast<const float4*>(xb + 12);
        const float4 xhi3 = *reinterpret_cast<const float4*>(xb + 28);
        bsum += dot_word_iq4_nl(qv.w, xlo3, xhi3, my_lut);

        if (valid) {
            acc = fmaf(d, bsum, acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }

    if (lane == 0) {
        if constexpr (FUSE_RELU2) {
            const float bf_mid = __bfloat162float(__float2bfloat16(acc));
            const float r2 = (bf_mid > 0.0f) ? (bf_mid * bf_mid) : 0.0f;
            y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(r2);
        } else {
            y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(acc);
        }
    }
}

// Coalesced dequantizer IQ4_NL_SOA32 -> FP32 [N, K] for prefill GEMM (M > 1)
// Exact same FP32 weight reconstruction as gemv_iq4_nl_bf16_kernel (zero BF16 weight rounding gap).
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

} // namespace

void gemv_iq4_nl_bf16(const bf16_t* x, const uint8_t* qs, const uint16_t* scales_u16,
                      bf16_t* y, int M, int N, int K,
                      bool fuse_relu2, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::runtime_error("gemv_iq4_nl_bf16: invalid dimensions");
    }
    constexpr int kWarpsPerBlock = 4;
    const int nb = K / 32;
    const size_t smem_bytes = static_cast<size_t>(nb) * 36ULL * sizeof(float);
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
    if (fuse_relu2) {
        gemv_iq4_nl_bf16_kernel<kWarpsPerBlock, true><<<grid, block, smem_bytes, stream>>>(x, qs, scales_u16, y, N, K, nb);
    } else {
        gemv_iq4_nl_bf16_kernel<kWarpsPerBlock, false><<<grid, block, smem_bytes, stream>>>(x, qs, scales_u16, y, N, K, nb);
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

} // namespace kernels
} // namespace cascade
