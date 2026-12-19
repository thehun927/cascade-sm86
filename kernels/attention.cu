#include "kernels.h"

#include <cmath>

namespace cascade {
namespace kernels {

namespace {

__global__ void kv_cache_append_bf16_kernel(const bf16_t* __restrict__ k_in,
                                            const bf16_t* __restrict__ v_in,
                                            bf16_t* __restrict__ k_cache,
                                            bf16_t* __restrict__ v_cache,
                                            int T, int past_len, int max_seq_len,
                                            int n_kv_heads, int head_dim) {
    const int d = threadIdx.x;
    const int kv_h = blockIdx.x;
    const int t = blockIdx.y;
    if (t < T && kv_h < n_kv_heads && d < head_dim) {
        const int64_t src_idx = (static_cast<int64_t>(t) * n_kv_heads + kv_h) * head_dim + d;
        const int64_t dst_idx = (static_cast<int64_t>(kv_h) * max_seq_len + (past_len + t)) * head_dim + d;
        k_cache[dst_idx] = k_in[src_idx];
        v_cache[dst_idx] = v_in[src_idx];
    }
}

__device__ __forceinline__ float warp_reduce_sum_attn(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Exact FP32 online-softmax causal NoPE GQA attention (1 block = 128 threads = 1 head_dim vector).
__global__ void gqa_causal_attention_bf16_kernel(const bf16_t* __restrict__ q,
                                                 const bf16_t* __restrict__ k_cache,
                                                 const bf16_t* __restrict__ v_cache,
                                                 bf16_t* __restrict__ out,
                                                 int past_len, int max_seq_len,
                                                 int n_q_heads, int n_kv_heads,
                                                 int head_dim, float scale) {
    const int q_h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..127 (head_dim == 128)
    const int warp = d >> 5;
    const int lane = d & 31;

    const int kv_group = n_q_heads / n_kv_heads;
    const int kv_h = q_h / kv_group;

    const bf16_t* q_vec = q + (static_cast<int64_t>(t) * n_q_heads + q_h) * head_dim;
    const bf16_t* k_head = k_cache + static_cast<int64_t>(kv_h) * max_seq_len * head_dim;
    const bf16_t* v_head = v_cache + static_cast<int64_t>(kv_h) * max_seq_len * head_dim;

    const float q_val = __bfloat162float(q_vec[d]);
    const int valid_len = past_len + t + 1;

    __shared__ float warp_sums[4];
    __shared__ float s_score;

    float m = 0.0f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int j = 0; j < valid_len; ++j) {
        const float k_val = __bfloat162float(k_head[static_cast<int64_t>(j) * head_dim + d]);
        float partial = warp_reduce_sum_attn(q_val * k_val);
        if (lane == 0) {
            warp_sums[warp] = partial;
        }
        __syncthreads();

        if (warp == 0) {
            float total = (lane < 4) ? warp_sums[lane] : 0.0f;
            total = warp_reduce_sum_attn(total);
            if (lane == 0) {
                s_score = total * scale;
            }
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (j == 0) ? score : fmaxf(m, score);
        const float alpha = (j == 0) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        const float v_val = __bfloat162float(v_head[static_cast<int64_t>(j) * head_dim + d]);
        acc = acc * alpha + p * v_val;
        m = m_new;
    }

    bf16_t* out_vec = out + (static_cast<int64_t>(t) * n_q_heads + q_h) * head_dim;
    out_vec[d] = __float2bfloat16(acc / l);
}

__global__ void kv_cache_append_decode_bf16_kernel(const bf16_t* __restrict__ k_in,
                                                   const bf16_t* __restrict__ v_in,
                                                   bf16_t* __restrict__ k_cache,
                                                   bf16_t* __restrict__ v_cache,
                                                   const int32_t* __restrict__ d_past_len,
                                                   int max_seq_len, int n_kv_heads, int head_dim) {
    const int d = threadIdx.x;
    const int kv_h = blockIdx.x;
    const int past_len = *d_past_len;
    if (kv_h < n_kv_heads && d < head_dim) {
        const int64_t src_idx = static_cast<int64_t>(kv_h) * head_dim + d;
        const int64_t dst_idx = (static_cast<int64_t>(kv_h) * max_seq_len + past_len) * head_dim + d;
        k_cache[dst_idx] = k_in[src_idx];
        v_cache[dst_idx] = v_in[src_idx];
    }
}

__global__ void gqa_decode_attention_bf16_kernel(const bf16_t* __restrict__ q,
                                                 const bf16_t* __restrict__ k_cache,
                                                 const bf16_t* __restrict__ v_cache,
                                                 bf16_t* __restrict__ out,
                                                 const int32_t* __restrict__ d_past_len,
                                                 int max_seq_len, int n_q_heads, int n_kv_heads,
                                                 int head_dim, float scale) {
    const int q_h = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    const int kv_group = n_q_heads / n_kv_heads;
    const int kv_h = q_h / kv_group;

    const bf16_t* q_vec = q + static_cast<int64_t>(q_h) * head_dim;
    const bf16_t* k_head = k_cache + static_cast<int64_t>(kv_h) * max_seq_len * head_dim;
    const bf16_t* v_head = v_cache + static_cast<int64_t>(kv_h) * max_seq_len * head_dim;

    const float q_val = __bfloat162float(q_vec[d]);
    const int valid_len = *d_past_len + 1;

    __shared__ float warp_sums[4];
    __shared__ float s_score;

    float m = 0.0f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int j = 0; j < valid_len; ++j) {
        const float k_val = __bfloat162float(k_head[static_cast<int64_t>(j) * head_dim + d]);
        float partial = warp_reduce_sum_attn(q_val * k_val);
        if (lane == 0) {
            warp_sums[warp] = partial;
        }
        __syncthreads();

        if (warp == 0) {
            float total = (lane < 4) ? warp_sums[lane] : 0.0f;
            total = warp_reduce_sum_attn(total);
            if (lane == 0) {
                s_score = total * scale;
            }
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (j == 0) ? score : fmaxf(m, score);
        const float alpha = (j == 0) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        const float v_val = __bfloat162float(v_head[static_cast<int64_t>(j) * head_dim + d]);
        acc = acc * alpha + p * v_val;
        m = m_new;
    }

    bf16_t* out_vec = out + static_cast<int64_t>(q_h) * head_dim;
    out_vec[d] = __float2bfloat16(acc / l);
}

} // namespace

void kv_cache_append_bf16(const bf16_t* k_in, const bf16_t* v_in,
                          bf16_t* k_cache, bf16_t* v_cache,
                          int T, int past_len, int max_seq_len, int n_kv_heads, int head_dim,
                          cudaStream_t stream) {
    dim3 block(head_dim);
    dim3 grid(n_kv_heads, T);
    kv_cache_append_bf16_kernel<<<grid, block, 0, stream>>>(k_in, v_in, k_cache, v_cache, T, past_len, max_seq_len, n_kv_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_causal_attention_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                               bf16_t* out, int T, int past_len, int max_seq_len,
                               int n_q_heads, int n_kv_heads, int head_dim, float scale,
                               cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::runtime_error("gqa_causal_attention_bf16 requires head_dim == 128");
    }
    dim3 block(128);
    dim3 grid(n_q_heads, T);
    gqa_causal_attention_bf16_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, out, past_len, max_seq_len, n_q_heads, n_kv_heads, head_dim, scale);
    CUDA_CHECK(cudaGetLastError());
}

void kv_cache_append_decode_bf16(const bf16_t* k_in, const bf16_t* v_in,
                                 bf16_t* k_cache, bf16_t* v_cache,
                                 const int32_t* d_past_len, int max_seq_len,
                                 int n_kv_heads, int head_dim, cudaStream_t stream) {
    kv_cache_append_decode_bf16_kernel<<<n_kv_heads, head_dim, 0, stream>>>(
        k_in, v_in, k_cache, v_cache, d_past_len, max_seq_len, n_kv_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_decode_attention_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                               bf16_t* out, const int32_t* d_past_len, int max_seq_len,
                               int n_q_heads, int n_kv_heads, int head_dim, float scale,
                               cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::runtime_error("gqa_decode_attention_bf16 requires head_dim == 128");
    }
    gqa_decode_attention_bf16_kernel<<<n_q_heads, 128, 0, stream>>>(
        q, k_cache, v_cache, out, d_past_len, max_seq_len, n_q_heads, n_kv_heads, head_dim, scale);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
