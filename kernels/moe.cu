#include "kernels.h"

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace cascade {
namespace kernels {

namespace {

// Exact NemotronHTopkRouter (n_group=1, topk_group=1, norm_topk_prob=true, scale=2.5):
//   scores = sigmoid(router_logits)
//   scores_for_choice = scores + e_score_correction_bias
//   topk_idx = topk(scores_for_choice, k=6)
//   topk_w = scale * scores[topk_idx] / (sum(scores[topk_idx]) + 1e-20)
__global__ void moe_router_topk_f32_kernel(const float* __restrict__ router_logits,
                                           const float* __restrict__ corr_bias,
                                           int32_t* __restrict__ topk_indices,
                                           float* __restrict__ topk_weights,
                                           int n_experts, int top_k, float scale) {
    const int t = blockIdx.x;
    const int e = threadIdx.x; // 0..127 (n_experts == 128)

    __shared__ float s_scores[128];
    __shared__ float s_choice[128];

    if (e < n_experts) {
        const float logit = router_logits[static_cast<int64_t>(t) * n_experts + e];
        const float sig = 1.0f / (1.0f + expf(-logit));
        s_scores[e] = sig;
        s_choice[e] = sig + corr_bias[e];
    }
    __syncthreads();

    if (e == 0) {
        int32_t chosen[16];
        float weights[16];
        float w_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            int best_idx = -1;
            float best_val = -FLT_MAX;
            for (int i = 0; i < n_experts; ++i) {
                const float v = s_choice[i];
                if (v > best_val) {
                    best_val = v;
                    best_idx = i;
                }
            }
            chosen[k] = best_idx;
            s_choice[best_idx] = -FLT_MAX;
            const float w = s_scores[best_idx];
            weights[k] = w;
            w_sum += w;
        }

        const float inv_denom = scale / (w_sum + 1e-20f);
        int32_t* out_idx = topk_indices + static_cast<int64_t>(t) * top_k;
        float* out_w = topk_weights + static_cast<int64_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = chosen[k];
            out_w[k] = weights[k] * inv_denom;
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

} // namespace

void moe_router_topk_f32(const float* router_logits, const float* corr_bias,
                         int32_t* topk_indices, float* topk_weights,
                         int T, int n_experts, int top_k, float scale) {
    if (n_experts != 128 || top_k > 16) {
        throw std::runtime_error("moe_router_topk_f32: unsupported n_experts or top_k");
    }
    moe_router_topk_f32_kernel<<<T, 128>>>(router_logits, corr_bias, topk_indices, topk_weights, n_experts, top_k, scale);
    CUDA_CHECK(cudaGetLastError());
}

void relu2_bf16_inplace(bf16_t* x, int64_t n) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    relu2_bf16_inplace_kernel<<<blocks, threads>>>(x, n);
    CUDA_CHECK(cudaGetLastError());
}

void moe_gather_tokens_bf16(const bf16_t* src, const int32_t* tok_indices, bf16_t* dst, int M, int hidden_size) {
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, M);
    moe_gather_tokens_bf16_kernel<<<grid, block>>>(src, tok_indices, dst, M, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void moe_scatter_weighted_add_bf16(const bf16_t* src, const int32_t* tok_indices, const float* tok_weights,
                                   bf16_t* dst_bf16, int M, int hidden_size) {
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, M);
    moe_scatter_weighted_add_bf16_kernel<<<grid, block>>>(src, tok_indices, tok_weights, dst_bf16, M, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
