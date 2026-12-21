#include "kernels.h"

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace cascade {
namespace kernels {

namespace {

// Warp-parallel top-6 reduction (4 warps = 128 threads, exact tie-breaking favoring lower expert ID).
__global__ void moe_router_topk_f32_kernel(const float* __restrict__ router_logits,
                                           const float* __restrict__ corr_bias,
                                           int32_t* __restrict__ topk_indices,
                                           float* __restrict__ topk_weights,
                                           int n_experts, int top_k, float scale) {
    const int t = blockIdx.x;
    const int e = threadIdx.x; // 0..127 (n_experts == 128)
    const int warp = e >> 5;
    const int lane = e & 31;

    __shared__ float s_scores[128];
    __shared__ float s_wval[4];
    __shared__ int32_t s_widx[4];
    __shared__ int32_t s_chosen[16];
    __shared__ float s_chosen_w[16];

    float my_choice = -FLT_MAX;
    if (e < n_experts) {
        const float logit = router_logits[static_cast<int64_t>(t) * n_experts + e];
        const float sig = 1.0f / (1.0f + expf(-logit));
        s_scores[e] = sig;
        my_choice = sig + corr_bias[e];
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float v = my_choice;
        int32_t idx = e;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp] = v;
            s_widx[warp] = idx;
        }
        __syncthreads();

        if (e == 0) {
            float bv = s_wval[0];
            int32_t bi = s_widx[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wval[w] > bv || (s_wval[w] == bv && s_widx[w] < bi)) {
                    bv = s_wval[w];
                    bi = s_widx[w];
                }
            }
            s_chosen[k] = bi;
            s_chosen_w[k] = s_scores[bi];
        }
        __syncthreads();

        if (e == s_chosen[k]) {
            my_choice = -FLT_MAX;
        }
    }

    if (e == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) w_sum += s_chosen_w[k];
        const float inv_denom = scale / (w_sum + 1e-20f);
        int32_t* out_idx = topk_indices + static_cast<int64_t>(t) * top_k;
        float* out_w = topk_weights + static_cast<int64_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = s_chosen[k];
            out_w[k] = s_chosen_w[k] * inv_denom;
        }
    }
}

__global__ void relu2_bf16_inplace_kernel(bf16_t* __restrict__ x, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = __bfloat162float(x[idx]);
        const float r = (v > 0.0f) ? (v * v) : 0.0f;
        x[idx] = __float2bfloat16(r);
    }
}

__global__ void moe_gather_tokens_bf16_kernel(const bf16_t* __restrict__ src,
                                              const int32_t* __restrict__ tok_indices,
                                              bf16_t* __restrict__ dst,
                                              int M, int hidden_size) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && d < hidden_size) {
        const int tok = tok_indices[m];
        dst[static_cast<int64_t>(m) * hidden_size + d] = src[static_cast<int64_t>(tok) * hidden_size + d];
    }
}

// Matches HF MmapNemotronHExperts.forward (modeling_nemotron_h.py:809-810):
//   weighted = bf16(float(src) * w)
//   dst_bf16[tok] = bf16(float(dst_bf16[tok]) + float(weighted))
// Called in ascending expert-ID order (0..127), identical in prefill and decode.
// Each tok_indices[m] within a single expert bucket is unique -> race-free.
__global__ void moe_scatter_weighted_add_bf16_kernel(const bf16_t* __restrict__ src,
                                                     const int32_t* __restrict__ tok_indices,
                                                     const float* __restrict__ tok_weights,
                                                     bf16_t* __restrict__ dst_bf16,
                                                     int M, int hidden_size) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && d < hidden_size) {
        const int tok = tok_indices[m];
        const float w = tok_weights[m];
        const float val = __bfloat162float(src[static_cast<int64_t>(m) * hidden_size + d]);
        const float term_bf16 = __bfloat162float(__float2bfloat16(w * val));
        const int64_t dst_idx = static_cast<int64_t>(tok) * hidden_size + d;
        const float cur = __bfloat162float(dst_bf16[dst_idx]);
        dst_bf16[dst_idx] = __float2bfloat16(cur + term_bf16);
    }
}

// Fused T=1 MoE combine in strict ascending expert-ID order (0..5) + shared + residual.
// Bit-exact match to sequential moe_scatter_weighted_add_bf16(0..5) + add_residual(shared) + add_residual(x_in).
__global__ void moe_combine_6_bf16_kernel(const bf16_t* __restrict__ slot_outs,
                                          const float* __restrict__ sorted_weights,
                                          const bf16_t* __restrict__ shared_out,
                                          const bf16_t* __restrict__ x_in,
                                          bf16_t* __restrict__ x_out,
                                          int hidden_size) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size) return;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float w = sorted_weights[k];
        const float val = __bfloat162float(slot_outs[static_cast<int64_t>(k) * hidden_size + d]);
        const float term = __bfloat162float(__float2bfloat16(w * val));
        acc = __bfloat162float(__float2bfloat16(acc + term));
    }
    const float sh = __bfloat162float(shared_out[d]);
    const float mix = __bfloat162float(__float2bfloat16(acc + sh));
    const float xin = __bfloat162float(x_in[d]);
    x_out[d] = __float2bfloat16(xin + mix);
}

// Slice E: Batched B<=5 MoE combine (0-ULP identical to B calls of moe_combine_6_bf16).
__global__ void moe_combine_6_batched_bf16_kernel(const bf16_t* __restrict__ slot_outs,
                                                  const float* __restrict__ sorted_weights,
                                                  const bf16_t* __restrict__ shared_out,
                                                  const bf16_t* __restrict__ x_in,
                                                  bf16_t* __restrict__ x_out,
                                                  int hidden_size) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size) return;

    const bf16_t* slots_b = slot_outs + static_cast<int64_t>(b) * 6 * hidden_size;
    const float* w_b = sorted_weights + static_cast<int64_t>(b) * 6;
    const int64_t row_off = static_cast<int64_t>(b) * hidden_size + d;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float w = w_b[k];
        const float val = __bfloat162float(slots_b[static_cast<int64_t>(k) * hidden_size + d]);
        const float term = __bfloat162float(__float2bfloat16(w * val));
        acc = __bfloat162float(__float2bfloat16(acc + term));
    }
    const float sh = __bfloat162float(shared_out[row_off]);
    const float mix = __bfloat162float(__float2bfloat16(acc + sh));
    const float xin = __bfloat162float(x_in[row_off]);
    x_out[row_off] = __float2bfloat16(xin + mix);
}

} // namespace

void moe_router_topk_f32(const float* router_logits, const float* corr_bias,
                         int32_t* topk_indices, float* topk_weights,
                         int T, int n_experts, int top_k, float scale,
                         cudaStream_t stream) {
    if (n_experts != 128 || top_k > 16) {
        throw std::runtime_error("moe_router_topk_f32: unsupported n_experts or top_k");
    }
    moe_router_topk_f32_kernel<<<T, 128, 0, stream>>>(router_logits, corr_bias, topk_indices, topk_weights, n_experts, top_k, scale);
    CUDA_CHECK(cudaGetLastError());
}

void relu2_bf16_inplace(bf16_t* x, int64_t n, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    relu2_bf16_inplace_kernel<<<blocks, threads, 0, stream>>>(x, n);
    CUDA_CHECK(cudaGetLastError());
}

void moe_gather_tokens_bf16(const bf16_t* src, const int32_t* tok_indices, bf16_t* dst,
                            int M, int hidden_size, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, M);
    moe_gather_tokens_bf16_kernel<<<grid, block, 0, stream>>>(src, tok_indices, dst, M, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_scatter_weighted_add_bf16(const bf16_t* src, const int32_t* tok_indices, const float* tok_weights,
                                   bf16_t* dst_bf16, int M, int hidden_size,
                                   cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, M);
    moe_scatter_weighted_add_bf16_kernel<<<grid, block, 0, stream>>>(src, tok_indices, tok_weights, dst_bf16, M, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_combine_6_bf16(const bf16_t* slot_outs, const float* sorted_weights,
                        const bf16_t* shared_out, const bf16_t* x_in,
                        bf16_t* x_out, int hidden_size, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (hidden_size + threads - 1) / threads;
    moe_combine_6_bf16_kernel<<<blocks, threads, 0, stream>>>(slot_outs, sorted_weights, shared_out, x_in, x_out, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_combine_6_batched_bf16(const bf16_t* slot_outs, const float* sorted_weights,
                                const bf16_t* shared_out, const bf16_t* x_in,
                                bf16_t* x_out, int B, int hidden_size, cudaStream_t stream) {
    if (B <= 0) return;
    if (B == 1) {
        moe_combine_6_bf16(slot_outs, sorted_weights, shared_out, x_in, x_out, hidden_size, stream);
        return;
    }
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, B);
    moe_combine_6_batched_bf16_kernel<<<grid, block, 0, stream>>>(
        slot_outs, sorted_weights, shared_out, x_in, x_out, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
