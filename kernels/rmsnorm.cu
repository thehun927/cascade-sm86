#include "kernels.h"

namespace cascade {
namespace kernels {

namespace {

__global__ void embedding_lookup_kernel(const bf16_t* __restrict__ table,
                                        const int32_t* __restrict__ token_ids,
                                        bf16_t* __restrict__ out,
                                        int T, int hidden_size) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && d < hidden_size) {
        const int32_t tok = token_ids[t];
        out[static_cast<int64_t>(t) * hidden_size + d] =
            table[static_cast<int64_t>(tok) * hidden_size + d];
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Matches NemotronHRMSNorm: variance & weight multiply in FP32, cast to BF16 at the end.
__global__ void rms_norm_bf16_kernel(const bf16_t* __restrict__ x,
                                     const float* __restrict__ w,
                                     bf16_t* __restrict__ out,
                                     int hidden_size, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bf16_t* x_row = x + static_cast<int64_t>(t) * hidden_size;
    bf16_t* out_row = out + static_cast<int64_t>(t) * hidden_size;

    float sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);

    __shared__ float warp_sums[8];
    if (lane == 0) {
        warp_sums[warp] = sq;
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            s_inv_rms = rsqrtf(total / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        out_row[i] = __float2bfloat16(w[i] * (v * inv_rms));
    }
}

__global__ void add_residual_bf16_kernel(const bf16_t* __restrict__ a,
                                         const bf16_t* __restrict__ b,
                                         bf16_t* __restrict__ out,
                                         int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

__global__ void cast_bf16_to_f32_kernel(const bf16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __bfloat162float(in[idx]);
    }
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ in, bf16_t* __restrict__ out, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(in[idx]);
    }
}

} // namespace

void embedding_lookup_bf16(const bf16_t* table, const int32_t* token_ids, bf16_t* out, int T, int hidden_size) {
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, T);
    embedding_lookup_kernel<<<grid, block>>>(table, token_ids, out, T, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void rms_norm_bf16(const bf16_t* x, const float* w, bf16_t* out, int T, int hidden_size, float eps) {
    rms_norm_bf16_kernel<<<T, 256>>>(x, w, out, hidden_size, eps);
    CUDA_CHECK(cudaGetLastError());
}

void add_residual_bf16(const bf16_t* a, const bf16_t* b, bf16_t* out, int64_t n) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    add_residual_bf16_kernel<<<blocks, threads>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void cast_bf16_to_f32(const bf16_t* in, float* out, int64_t n) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    cast_bf16_to_f32_kernel<<<blocks, threads>>>(in, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void cast_f32_to_bf16(const float* in, bf16_t* out, int64_t n) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    cast_f32_to_bf16_kernel<<<blocks, threads>>>(in, out, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace cascade
} // namespace kernels
