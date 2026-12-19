#include "kernels.h"

#include <cfloat>
#include <cmath>
#include <stdexcept>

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

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void unpack_u2_bf16(uint2 v, float& f0, float& f1, float& f2, float& f3) {
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const float2 p01 = __bfloat1622float2(b01);
    const float2 p23 = __bfloat1622float2(b23);
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
}

// Tiled Grouped-GQA causal attention for prefill (T >= 1, head_dim == 128, kv_group == 16).
// 1 block = 16 warps (512 threads) = ALL 16 Q heads sharing 1 KV head -> reads KV cache 1x instead of 16x!
// Cooperative 16-token KV tiles in shared memory (8 KiB) -> 32x fewer __syncthreads() than per-token sync.
__global__ void gqa_causal_prefill_grouped_bf16_kernel(const bf16_t* __restrict__ q,
                                                       const bf16_t* __restrict__ k_cache,
                                                       const bf16_t* __restrict__ v_cache,
                                                       bf16_t* __restrict__ out,
                                                       int past_len, int max_seq_len,
                                                       int n_q_heads, int n_kv_heads, float scale) {
    const int kv_h = blockIdx.x;
    const int t_q = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..15 (one Q head per warp)
    const int lane = threadIdx.x & 31; // 0..31 (4 head_dim elems per lane -> 128 total)
    const int q_h = kv_h * 16 + warp;

    const int valid_len = past_len + t_q + 1;

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q + (static_cast<int64_t>(t_q) * n_q_heads + q_h) * 128);
    float q0, q1, q2, q3;
    unpack_u2_bf16(__ldg(q_u2 + lane), q0, q1, q2, q3);
    q0 *= scale;
    q1 *= scale;
    q2 *= scale;
    q3 *= scale;

    const uint2* k_head = reinterpret_cast<const uint2*>(k_cache + static_cast<int64_t>(kv_h) * max_seq_len * 128);
    const uint2* v_head = reinterpret_cast<const uint2*>(v_cache + static_cast<int64_t>(kv_h) * max_seq_len * 128);

    __shared__ uint2 s_k[16][32];
    __shared__ uint2 s_v[16][32];

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int j0 = 0; j0 < valid_len; j0 += 16) {
        const int j_pos = j0 + warp;
        if (j_pos < valid_len) {
            s_k[warp][lane] = __ldg(k_head + static_cast<int64_t>(j_pos) * 32 + lane);
            s_v[warp][lane] = __ldg(v_head + static_cast<int64_t>(j_pos) * 32 + lane);
        }
        __syncthreads();

        const int tile_len = (valid_len - j0 < 16) ? (valid_len - j0) : 16;
        for (int s = 0; s < tile_len; ++s) {
            float k0, k1, k2, k3;
            unpack_u2_bf16(s_k[s][lane], k0, k1, k2, k3);
            const float partial = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
            const float score = warp_allreduce_sum(partial);

            float v0, v1, v2, v3;
            unpack_u2_bf16(s_v[s][lane], v0, v1, v2, v3);

            if (score > m) {
                const float alpha = (l > 0.0f) ? __expf(m - score) : 0.0f;
                l = l * alpha + 1.0f;
                acc0 = fmaf(acc0, alpha, v0);
                acc1 = fmaf(acc1, alpha, v1);
                acc2 = fmaf(acc2, alpha, v2);
                acc3 = fmaf(acc3, alpha, v3);
                m = score;
            } else {
                const float p = __expf(score - m);
                l += p;
                acc0 = fmaf(p, v0, acc0);
                acc1 = fmaf(p, v1, acc1);
                acc2 = fmaf(p, v2, acc2);
                acc3 = fmaf(p, v3, acc3);
            }
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l;
    bf16_t* out_vec = out + (static_cast<int64_t>(t_q) * n_q_heads + q_h) * 128 + lane * 4;
    out_vec[0] = __float2bfloat16(acc0 * inv_l);
    out_vec[1] = __float2bfloat16(acc1 * inv_l);
    out_vec[2] = __float2bfloat16(acc2 * inv_l);
    out_vec[3] = __float2bfloat16(acc3 * inv_l);
}

// FlashDecoding Split-K Grouped-GQA Stage 1 (T == 1 decode, CUDA-graphable via *d_past_len).
// Grid: (n_kv_heads=2, num_splits=64) = 128 blocks saturating all 46 sm_86 SMs at long context.
// Block: 512 threads = 16 warps (all 16 Q heads sharing kv_h -> 1x KV read instead of 16x!).
__global__ void gqa_flash_decode_splitk_kernel(const bf16_t* __restrict__ q,
                                               const bf16_t* __restrict__ k_cache,
                                               const bf16_t* __restrict__ v_cache,
                                               const int32_t* __restrict__ d_past_len,
                                               int max_seq_len, int num_splits, float scale,
                                               float* __restrict__ split_m,
                                               float* __restrict__ split_l,
                                               float* __restrict__ split_acc) {
    const int kv_h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..15
    const int lane = threadIdx.x & 31; // 0..31
    const int q_h = kv_h * 16 + warp;

    const int64_t valid_len = static_cast<int64_t>(*d_past_len) + 1;
    const int j_start = static_cast<int>((valid_len * split_id) / num_splits);
    const int j_end = static_cast<int>((valid_len * (split_id + 1)) / num_splits);

    const int sl_idx = q_h * num_splits + split_id;
    if (j_start >= j_end) {
        if (lane == 0) {
            split_m[sl_idx] = -FLT_MAX;
            split_l[sl_idx] = 0.0f;
        }
        return;
    }

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q + static_cast<int64_t>(q_h) * 128);
    float q0, q1, q2, q3;
    unpack_u2_bf16(__ldg(q_u2 + lane), q0, q1, q2, q3);
    q0 *= scale;
    q1 *= scale;
    q2 *= scale;
    q3 *= scale;

    const uint2* k_head = reinterpret_cast<const uint2*>(k_cache + static_cast<int64_t>(kv_h) * max_seq_len * 128);
    const uint2* v_head = reinterpret_cast<const uint2*>(v_cache + static_cast<int64_t>(kv_h) * max_seq_len * 128);

    __shared__ uint2 s_k[16][32];
    __shared__ uint2 s_v[16][32];

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int j0 = j_start; j0 < j_end; j0 += 16) {
        const int j_pos = j0 + warp;
        if (j_pos < j_end) {
            s_k[warp][lane] = __ldg(k_head + static_cast<int64_t>(j_pos) * 32 + lane);
            s_v[warp][lane] = __ldg(v_head + static_cast<int64_t>(j_pos) * 32 + lane);
        }
        __syncthreads();

        const int tile_len = (j_end - j0 < 16) ? (j_end - j0) : 16;
        for (int s = 0; s < tile_len; ++s) {
            float k0, k1, k2, k3;
            unpack_u2_bf16(s_k[s][lane], k0, k1, k2, k3);
            const float partial = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
            const float score = warp_allreduce_sum(partial);

            float v0, v1, v2, v3;
            unpack_u2_bf16(s_v[s][lane], v0, v1, v2, v3);

            if (score > m) {
                const float alpha = (l > 0.0f) ? __expf(m - score) : 0.0f;
                l = l * alpha + 1.0f;
                acc0 = fmaf(acc0, alpha, v0);
                acc1 = fmaf(acc1, alpha, v1);
                acc2 = fmaf(acc2, alpha, v2);
                acc3 = fmaf(acc3, alpha, v3);
                m = score;
            } else {
                const float p = __expf(score - m);
                l += p;
                acc0 = fmaf(p, v0, acc0);
                acc1 = fmaf(p, v1, acc1);
                acc2 = fmaf(p, v2, acc2);
                acc3 = fmaf(p, v3, acc3);
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        split_m[sl_idx] = m;
        split_l[sl_idx] = l;
    }
    float4* dst = reinterpret_cast<float4*>(split_acc + static_cast<int64_t>(sl_idx) * 128) + lane;
    *dst = make_float4(acc0, acc1, acc2, acc3);
}

// FlashDecoding Stage 2: exact FP32 log-sum-exp combine across num_splits (<= 64) per Q head.
__global__ void gqa_flash_decode_combine_kernel(const float* __restrict__ split_m,
                                                const float* __restrict__ split_l,
                                                const float* __restrict__ split_acc,
                                                bf16_t* __restrict__ out,
                                                int num_splits) {
    const int q_h = blockIdx.x;
    const int d = threadIdx.x; // 0..127

    __shared__ float sm[64];
    __shared__ float sl[64];
    if (d < num_splits) {
        sm[d] = split_m[q_h * num_splits + d];
        sl[d] = split_l[q_h * num_splits + d];
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        if (sl[s] > 0.0f) {
            m_max = fmaxf(m_max, sm[s]);
        }
    }

    float sum_l = 0.0f;
    float sum_acc = 0.0f;
    const int64_t base = static_cast<int64_t>(q_h) * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        if (sl[s] > 0.0f) {
            const float w = expf(sm[s] - m_max);
            sum_l += sl[s] * w;
            sum_acc = fmaf(split_acc[(base + s) * 128 + d], w, sum_acc);
        }
    }

    out[static_cast<int64_t>(q_h) * 128 + d] = __float2bfloat16(sum_acc / sum_l);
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
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16) {
        throw std::runtime_error("gqa_causal_attention_bf16 requires head_dim == 128 and n_q_heads == 16 * n_kv_heads");
    }
    dim3 block(512);
    dim3 grid(n_kv_heads, T);
    gqa_causal_prefill_grouped_bf16_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, out, past_len, max_seq_len, n_q_heads, n_kv_heads, scale);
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

void gqa_flash_decode_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                           bf16_t* out, const int32_t* d_past_len, int max_seq_len,
                           int n_q_heads, int n_kv_heads, int head_dim, float scale,
                           float* d_split_m, float* d_split_l, float* d_split_acc, int num_splits,
                           cudaStream_t stream) {
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16 || num_splits <= 0 || num_splits > 64) {
        throw std::runtime_error("gqa_flash_decode_bf16: invalid geometry or num_splits");
    }
    dim3 grid1(n_kv_heads, num_splits);
    gqa_flash_decode_splitk_kernel<<<grid1, 512, 0, stream>>>(
        q, k_cache, v_cache, d_past_len, max_seq_len, num_splits, scale, d_split_m, d_split_l, d_split_acc);
    CUDA_CHECK(cudaGetLastError());
    gqa_flash_decode_combine_kernel<<<n_q_heads, 128, 0, stream>>>(
        d_split_m, d_split_l, d_split_acc, out, num_splits);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
