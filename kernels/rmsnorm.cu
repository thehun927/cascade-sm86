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

__global__ void argmax_f32_stage1_kernel(const float* __restrict__ logits, int n,
                                         float* __restrict__ block_vals, int32_t* __restrict__ block_idx,
                                         unsigned long long* __restrict__ nonfinite_count) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    int nf = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) ++nf;
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    if (nonfinite_count != nullptr && __any_sync(0xffffffffu, nf > 0)) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            nf += __shfl_down_sync(0xffffffffu, nf, offset);
        }
        if ((tid & 31) == 0 && nf > 0) {
            atomicAdd(nonfinite_count, static_cast<unsigned long long>(nf));
        }
    }
    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < (blockDim.x >> 5)) ? s_i[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = v;
            block_idx[blockIdx.x] = idx;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(const float* __restrict__ block_vals,
                                         const int32_t* __restrict__ block_idx,
                                         int n_blocks, int32_t* __restrict__ out_idx) {
    const int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        const float v = block_vals[i];
        const int32_t idx = block_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < (blockDim.x >> 5)) ? s_i[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            *out_idx = idx;
        }
    }
}

__global__ void argmax_f32_batched_stage1_kernel(const float* __restrict__ logits, int n,
                                                 float* __restrict__ block_vals, int32_t* __restrict__ block_idx,
                                                 unsigned long long* __restrict__ nonfinite_count) {
    const int b = blockIdx.y;
    const float* logits_b = logits + static_cast<int64_t>(b) * n;
    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    int nf = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = logits_b[i];
        if (!isfinite(v)) ++nf;
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    if (nonfinite_count != nullptr && __any_sync(0xffffffffu, nf > 0)) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            nf += __shfl_down_sync(0xffffffffu, nf, offset);
        }
        if ((tid & 31) == 0 && nf > 0) {
            atomicAdd(nonfinite_count, static_cast<unsigned long long>(nf));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < (blockDim.x >> 5)) ? s_i[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_vals[static_cast<int64_t>(b) * gridDim.x + blockIdx.x] = v;
            block_idx[static_cast<int64_t>(b) * gridDim.x + blockIdx.x] = idx;
        }
    }
}

__global__ void argmax_f32_batched_stage2_kernel(const float* __restrict__ block_vals,
                                                 const int32_t* __restrict__ block_idx,
                                                 int n_blocks, int32_t* __restrict__ out_idx) {
    const int b = blockIdx.y;
    const float* bv_b = block_vals + static_cast<int64_t>(b) * n_blocks;
    const int32_t* bi_b = block_idx + static_cast<int64_t>(b) * n_blocks;
    const int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        const float v = bv_b[i];
        const int32_t idx = bi_b[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < (blockDim.x >> 5)) ? s_i[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_idx[b] = idx;
        }
    }
}

} // namespace

void embedding_lookup_bf16(const bf16_t* table, const int32_t* token_ids, bf16_t* out,
                           int T, int hidden_size, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, T);
    embedding_lookup_kernel<<<grid, block, 0, stream>>>(table, token_ids, out, T, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void rms_norm_bf16(const bf16_t* x, const float* w, bf16_t* out,
                   int T, int hidden_size, float eps, cudaStream_t stream) {
    rms_norm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, out, hidden_size, eps);
    CUDA_CHECK(cudaGetLastError());
}

void add_residual_bf16(const bf16_t* a, const bf16_t* b, bf16_t* out,
                       int64_t n, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    add_residual_bf16_kernel<<<blocks, threads, 0, stream>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void cast_bf16_to_f32(const bf16_t* in, float* out, int64_t n, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    cast_bf16_to_f32_kernel<<<blocks, threads, 0, stream>>>(in, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void cast_f32_to_bf16(const float* in, bf16_t* out, int64_t n, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    cast_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(in, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void argmax_f32(const float* logits, int n, float* d_block_vals, int32_t* d_block_idx,
                int32_t* d_out_idx, cudaStream_t stream,
                unsigned long long* d_nonfinite_count) {
    constexpr int kBlocks = 128;
    argmax_f32_stage1_kernel<<<kBlocks, 256, 0, stream>>>(logits, n, d_block_vals, d_block_idx, d_nonfinite_count);
    CUDA_CHECK(cudaGetLastError());
    argmax_f32_stage2_kernel<<<1, 256, 0, stream>>>(d_block_vals, d_block_idx, kBlocks, d_out_idx);
    CUDA_CHECK(cudaGetLastError());
}

void argmax_f32_batched(const float* logits, int B, int n, float* d_block_vals, int32_t* d_block_idx,
                        int32_t* d_out_idx, cudaStream_t stream,
                        unsigned long long* d_nonfinite_count) {
    if (B <= 0) return;
    if (B == 1) {
        argmax_f32(logits, n, d_block_vals, d_block_idx, d_out_idx, stream, d_nonfinite_count);
        return;
    }
    constexpr int kBlocks = 128;
    argmax_f32_batched_stage1_kernel<<<dim3(kBlocks, B), 256, 0, stream>>>(
        logits, n, d_block_vals, d_block_idx, d_nonfinite_count);
    CUDA_CHECK(cudaGetLastError());
    argmax_f32_batched_stage2_kernel<<<dim3(1, B), 256, 0, stream>>>(
        d_block_vals, d_block_idx, kBlocks, d_out_idx);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace cascade
} // namespace kernels
