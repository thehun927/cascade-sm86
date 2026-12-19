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

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// FlashDecoding Split-K Grouped-GQA Stage 1 (T == 1 decode, CUDA-graphable via *d_past_len).
// Step 6a (Lever 1 + Contingency 1B):
//   - 3-stage cp.async.cg software pipeline (24.75 KiB K/V ring, bank-conflict-free stride-17 uint4)
//   - Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for Q[16,128] @ K[16,128]^T -> FP32 S[16,16]
//     (0 SHFL, 0 PRMT on Q/K; 4 warps = 2 N-halves x 2 K-halves, Q resident in registers)
//   - Parallel lane softmax (1 MUFU.EX2 per Q head per 16-token tile; 1 acc rescale per 16 tokens)
//   - Strict FP32 P @ V with 4 Q heads per warp (4x less V LDS & BF16->FP32 unpack; zero BF16 quant of P)
// Grid: (n_kv_heads=2, num_splits=69) = 138 blocks = exact 3 blocks/SM on RTX 3070 (46 SMs).
__global__ void __launch_bounds__(128, 3)
gqa_flash_decode_splitk_kernel(const bf16_t* __restrict__ q,
                               const bf16_t* __restrict__ k_cache,
                               const bf16_t* __restrict__ v_cache,
                               const int32_t* __restrict__ d_past_len,
                               int max_seq_len, int num_splits, float scale,
                               float* __restrict__ split_m,
                               float* __restrict__ split_l,
                               float* __restrict__ split_acc) {
    static constexpr int kStages = 3;
    static constexpr int kTileTok = 16;
    static constexpr int kRowStrideU4 = 17; // 16 x uint4 (256B) + 1 x uint4 pad = 272B (68 u32s)
    static constexpr int kRowStrideU2 = kRowStrideU4 * 2;  // 34 uint2 per token row

    const int kv_h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31

    const int64_t valid_len = static_cast<int64_t>(*d_past_len) + 1;
    const int j_start = static_cast<int>((valid_len * split_id) / num_splits);
    const int j_end = static_cast<int>((valid_len * (split_id + 1)) / num_splits);

    if (j_start >= j_end) {
        if (tid < 16) {
            const int sl_idx = (kv_h * 16 + tid) * num_splits + split_id;
            split_m[sl_idx] = -FLT_MAX;
            split_l[sl_idx] = 0.0f;
        }
        return;
    }

    // Load Q[16, 128] BF16 fragments for this warp's K-half (k_half=0 -> cols 0..63, k_half=1 -> cols 64..127)
    // directly into registers (16 uint32_t regs/thread; 0 spills, stays in registers across entire KV loop).
    const int n_half = warp & 1; // 0 -> tokens 0..7, 1 -> tokens 8..15
    const int k_half = warp >> 1; // 0 -> k=0..63, 1 -> k=64..127
    const int grp = lane >> 2;   // 0..7 (Q head row0=grp, row1=grp+8; K tok=n_half*8+grp)
    const int tig = lane & 3;    // 0..3 (k pairs: 2*tig, 2*tig+8; output token pair: 2*tig, 2*tig+1)

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(kv_h * 16) * 128);
    uint32_t qa[4][4]; // [k_step 0..3][frag 0..3]
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k_u32_base = k_half * 32 + ks * 8;
        const int row0 = grp;
        const int row1 = grp + 8;
        qa[ks][0] = __ldg(q_u32 + row0 * 64 + k_u32_base + tig);
        qa[ks][1] = __ldg(q_u32 + row1 * 64 + k_u32_base + tig);
        qa[ks][2] = __ldg(q_u32 + row0 * 64 + k_u32_base + tig + 4);
        qa[ks][3] = __ldg(q_u32 + row1 * 64 + k_u32_base + tig + 4);
    }

    __shared__ alignas(16) uint4 s_k[kStages][kTileTok][kRowStrideU4];
    __shared__ alignas(16) uint4 s_v[kStages][kTileTok][kRowStrideU4];
    __shared__ float s_s[2][16][17]; // K-half partial FP32 scores [k_half][q_head 0..15][tok 0..15]
    __shared__ float s_p[16][17];    // FP32 softmax weights [q_head 0..15][tok 0..15]

    // Cooperative cp.async.cg fetch: 128 threads x 4 x 16B = 8,192 B/tile (2 K rows + 2 V rows per thread group)
    // tid = (sub_row 0..7) * 16 + (col 0..15): loads tok = sub_row and tok = sub_row + 8 for BOTH K and V!
    const int load_tok0 = tid >> 4; // 0..7
    const int load_col = tid & 15;  // 0..15
    const uint4* k_base = reinterpret_cast<const uint4*>(
        k_cache + (static_cast<int64_t>(kv_h) * max_seq_len + j_start) * 128) + load_col;
    const uint4* v_base = reinterpret_cast<const uint4*>(
        v_cache + (static_cast<int64_t>(kv_h) * max_seq_len + j_start) * 128) + load_col;
    const uint32_t sk_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][load_tok0][load_col]));
    const uint32_t sk_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][load_tok0 + 8][load_col]));
    const uint32_t sv_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][load_tok0][load_col]));
    const uint32_t sv_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][load_tok0 + 8][load_col]));
    static constexpr uint32_t kStageBytes = static_cast<uint32_t>(kTileTok * kRowStrideU4 * sizeof(uint4));
    const int split_len = j_end - j_start;

    auto issue_tile = [&](int tile_idx, int stage) {
        const uint32_t stg_off = static_cast<uint32_t>(stage) * kStageBytes;
        const int rel0 = tile_idx * kTileTok + load_tok0;
        const bool in0 = (rel0 < split_len);
        const int64_t off0 = static_cast<int64_t>(in0 ? rel0 : (split_len - 1)) * 16;
        const int sz0 = in0 ? 16 : 0;

        const int rel1 = rel0 + 8;
        const bool in1 = (rel1 < split_len);
        const int64_t off1 = static_cast<int64_t>(in1 ? rel1 : (split_len - 1)) * 16;
        const int sz1 = in1 ? 16 : 0;

        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sk_addr0 + stg_off), "l"(k_base + off0), "r"(sz0) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sk_addr1 + stg_off), "l"(k_base + off1), "r"(sz1) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sv_addr0 + stg_off), "l"(v_base + off0), "r"(sz0) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sv_addr1 + stg_off), "l"(v_base + off1), "r"(sz1) : "memory");
    };

    const int n_tiles = (split_len + kTileTok - 1) >> 4;

    // Prologue: prime stages 0 and 1 (always 2 committed groups in flight)
    issue_tile(0, 0);
    cp_async_commit_group();
    if (n_tiles > 1) {
        issue_tile(1, 1);
    }
    cp_async_commit_group();

    // Per-warp FP32 state for its 4 assigned Q heads (q_base = warp * 4 .. +3)
    // Each lane owns 4 head_dim coordinates (lane*4 .. lane*4+3)
    float m_q[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {};

    int stage = 0;
    for (int t = 0; t < n_tiles; ++t) {
        cp_async_wait_group<1>();
        __syncthreads();

        // Issue tile t+2 into stage (t+2)%3 (safe: last consumed in iteration t-1, before __syncthreads())
        const int next_stage = (stage == 0) ? 2 : (stage - 1);
        if (t + 2 < n_tiles) {
            issue_tile(t + 2, next_stage);
        }
        cp_async_commit_group();

        // 1. Tensor Core Q[16, 128] @ K[16, 128]^T -> partial FP32 S[2][16][16] (0 SHFL, 0 PRMT!)
        const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(&s_k[stage][n_half * 8 + grp][0]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_u32_base = k_half * 32 + ks * 8;
            const uint32_t b0 = sk_u32[k_u32_base + tig];
            const uint32_t b1 = sk_u32[k_u32_base + tig + 4];
            mma_m16n8k16_f32_bf16(d0, d1, d2, d3,
                                  qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                  b0, b1, d0, d1, d2, d3);
        }
        const int tok_pair = n_half * 8 + tig * 2;
        s_s[k_half][grp][tok_pair]         = d0;
        s_s[k_half][grp][tok_pair + 1]     = d1;
        s_s[k_half][grp + 8][tok_pair]     = d2;
        s_s[k_half][grp + 8][tok_pair + 1] = d3;

        __syncthreads();

        // 2. Parallel online softmax over tile_len (<= 16) tokens for this warp's 4 Q heads (1 EX2/head!)
        const int rem = split_len - (t << 4);
        const int tile_len = (rem < kTileTok) ? rem : kTileTok;
        const int q_base = warp * 4;
        const int tok_lane = lane & 15;
        const bool tok_valid = (tok_lane < tile_len);

        float alpha_q[4];
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const int qh = q_base + qi;
            const float sc = tok_valid ? ((s_s[0][qh][tok_lane] + s_s[1][qh][tok_lane]) * scale) : -FLT_MAX;
            float m_tile = sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
            }
            const float m_new = fmaxf(m_q[qi], m_tile);
            const float alpha = (l_q[qi] > 0.0f) ? __expf(m_q[qi] - m_new) : 0.0f;
            const float p = tok_valid ? __expf(sc - m_new) : 0.0f;
            float l_tile = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
            }
            l_q[qi] = l_q[qi] * alpha + l_tile;
            m_q[qi] = m_new;
            alpha_q[qi] = alpha;
            if (lane < 16) {
                s_p[qh][lane] = p;
            }
        }
        __syncwarp();

        // Rescale FP32 accumulators ONCE per 16-token tile!
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const float a = alpha_q[qi];
            acc[qi][0] *= a;
            acc[qi][1] *= a;
            acc[qi][2] *= a;
            acc[qi][3] *= a;
        }

        // 3. Strict FP32 P @ V: read & unpack V ONCE per token, reuse across 4 Q heads (4x less V LDS/PRMT!)
        const uint2* sv_u2 = reinterpret_cast<const uint2*>(&s_v[stage][0][0]);
        if (tile_len == kTileTok) {
            #pragma unroll
            for (int s = 0; s < kTileTok; ++s) {
                float v0, v1, v2, v3;
                unpack_u2_bf16(sv_u2[s * kRowStrideU2 + lane], v0, v1, v2, v3);
                #pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const float p = s_p[q_base + qi][s];
                    acc[qi][0] = fmaf(p, v0, acc[qi][0]);
                    acc[qi][1] = fmaf(p, v1, acc[qi][1]);
                    acc[qi][2] = fmaf(p, v2, acc[qi][2]);
                    acc[qi][3] = fmaf(p, v3, acc[qi][3]);
                }
            }
        } else {
            for (int s = 0; s < tile_len; ++s) {
                float v0, v1, v2, v3;
                unpack_u2_bf16(sv_u2[s * kRowStrideU2 + lane], v0, v1, v2, v3);
                #pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const float p = s_p[q_base + qi][s];
                    acc[qi][0] = fmaf(p, v0, acc[qi][0]);
                    acc[qi][1] = fmaf(p, v1, acc[qi][1]);
                    acc[qi][2] = fmaf(p, v2, acc[qi][2]);
                    acc[qi][3] = fmaf(p, v3, acc[qi][3]);
                }
            }
        }

        stage = (stage == 2) ? 0 : (stage + 1);
    }

    cp_async_wait_group<0>();

    // Store per-Q-head FP32 split_m, split_l, split_acc
    const int q_base_global = kv_h * 16 + warp * 4;
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int sl_idx = (q_base_global + qi) * num_splits + split_id;
        if (lane == 0) {
            split_m[sl_idx] = m_q[qi];
            split_l[sl_idx] = l_q[qi];
        }
        float4* dst = reinterpret_cast<float4*>(split_acc + static_cast<int64_t>(sl_idx) * 128) + lane;
        *dst = make_float4(acc[qi][0], acc[qi][1], acc[qi][2], acc[qi][3]);
    }
}

// FlashDecoding Stage 2: exact FP32 log-sum-exp combine across num_splits (<= 128) per Q head.
__global__ void gqa_flash_decode_combine_kernel(const float* __restrict__ split_m,
                                                const float* __restrict__ split_l,
                                                const float* __restrict__ split_acc,
                                                bf16_t* __restrict__ out,
                                                int num_splits) {
    const int q_h = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;   // 0..3
    const int lane = d & 31;

    __shared__ float sw[128];
    __shared__ float wm[4];
    __shared__ float wl[4];

    const bool valid_s = (d < num_splits);
    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    if (valid_s) {
        m_val = split_m[q_h * num_splits + d];
        l_val = split_l[q_h * num_splits + d];
    }

    float w_max = (valid_s && l_val > 0.0f) ? m_val : -FLT_MAX;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
    }
    if (lane == 0) wm[warp] = w_max;
    __syncthreads();

    const float m_max = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));

    float lw = 0.0f;
    if (valid_s) {
        const float w = (l_val > 0.0f) ? expf(m_val - m_max) : 0.0f;
        sw[d] = w;
        lw = l_val * w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lw += __shfl_xor_sync(0xffffffffu, lw, off);
    }
    if (lane == 0) wl[warp] = lw;
    __syncthreads();

    const float sum_l = wl[0] + wl[1] + wl[2] + wl[3];
    float sum_acc = 0.0f;
    const int64_t base = static_cast<int64_t>(q_h) * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        const float w = sw[s];
        if (w > 0.0f) {
            sum_acc = fmaf(split_acc[(base + s) * 128 + d], w, sum_acc);
        }
    }

    out[static_cast<int64_t>(q_h) * 128 + d] = __float2bfloat16(sum_acc / sum_l);
}

bool g_attn_carveout_initialized = false;

} // namespace

void init_attention_kernels() {
    if (!g_attn_carveout_initialized) {
        CUDA_CHECK(cudaFuncSetAttribute(
            gqa_flash_decode_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        g_attn_carveout_initialized = true;
    }
}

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
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16 || num_splits <= 0 || num_splits > 128) {
        throw std::runtime_error("gqa_flash_decode_bf16: invalid geometry or num_splits");
    }
    if (!g_attn_carveout_initialized) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            init_attention_kernels();
        }
    }
    dim3 grid1(n_kv_heads, num_splits);
    gqa_flash_decode_splitk_kernel<<<grid1, 128, 0, stream>>>(
        q, k_cache, v_cache, d_past_len, max_seq_len, num_splits, scale, d_split_m, d_split_l, d_split_acc);
    CUDA_CHECK(cudaGetLastError());
    gqa_flash_decode_combine_kernel<<<n_q_heads, 128, 0, stream>>>(
        d_split_m, d_split_l, d_split_acc, out, num_splits);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
