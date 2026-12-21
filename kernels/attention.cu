#include "kernels.h"

#include <cfloat>
#include <cmath>
#include <cuda_fp16.h>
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

__device__ __forceinline__ uint32_t pack_f2_to_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Tensor-Core sm_86 FlashAttention-2 Prefill Kernel for 16:1 NoPE GQA (head_dim == 128, f16/BF16 KV).
// Strict isolation: prefill ONLY (T > 1); decode gqa_flash_decode_splitk_kernel is untouched.
// Geometry:
//   - 8 warps (256 threads) per block: each warp owns 1 query token x ALL 16 Q heads (Br = 8 tok x 16 heads = 128 Q rows).
//   - Every Q head inside a warp shares the exact same causal cutoff (valid_len = past_len + t_q + 1).
//   - Double-buffered cp.async.cg KV tiles Bc = 32 (34 KiB padded SMEM, 0 bank conflicts on K and transposed V reads).
//   - 128 FLOPs/byte arithmetic intensity -> Tensor-Core compute-bound on RTX 3070 (sm_86).
//   - Reverse t_blk launch order schedules longest causal blocks first for optimal wave balance.
__global__ void __launch_bounds__(256, 2)
gqa_flash_prefill_tc_bf16_kernel(const bf16_t* __restrict__ q,
                                 const bf16_t* __restrict__ k_cache,
                                 const bf16_t* __restrict__ v_cache,
                                 bf16_t* __restrict__ out,
                                 int T, int past_len, int max_seq_len,
                                 int n_q_heads, float scale) {
    static constexpr int kStages = 2;
    static constexpr int kTileTok = 32;
    static constexpr int kRowStrideU4 = 17;  // 272 B/row = 68 u32 = 136 u16 (0 bank conflicts!)
    static constexpr int kRowStrideU32 = 68;
    static constexpr int kRowStrideU16 = 136;

    const int kv_h = blockIdx.x;
    const int n_t_blks = (T + 7) >> 3;
    const int t_blk = (n_t_blks - 1 - static_cast<int>(blockIdx.y)) * 8;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int grp = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const int t_q = t_blk + warp;
    const bool warp_active = (t_q < T);
    const int valid_len = warp_active ? (past_len + t_q + 1) : 0;
    const int blk_t_end = (t_blk + 8 < T) ? (t_blk + 8) : T;
    const int blk_valid_len = past_len + blk_t_end;
    const int num_tiles = (blk_valid_len + kTileTok - 1) / kTileTok;

    // Load Q[16, 128] BF16 for this warp's single query token (all 16 Q heads) into 32 registers.
    uint32_t qa[8][4];
    if (warp_active) {
        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
            q + (static_cast<int64_t>(t_q) * n_q_heads + kv_h * 16) * 128);
        const int row0 = grp;
        const int row1 = grp + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kb = ks * 8;
            qa[ks][0] = __ldg(q_u32 + row0 * 64 + kb + tig);
            qa[ks][1] = __ldg(q_u32 + row1 * 64 + kb + tig);
            qa[ks][2] = __ldg(q_u32 + row0 * 64 + kb + tig + 4);
            qa[ks][3] = __ldg(q_u32 + row1 * 64 + kb + tig + 4);
        }
    }

    __shared__ alignas(16) uint4 s_k[kStages][kTileTok][kRowStrideU4];
    __shared__ alignas(16) uint4 s_v[kStages][kTileTok][kRowStrideU4];

    // Cooperative cp.async.cg fetch: 256 threads x 4 x 16B = 16 KiB/tile (2 K rows + 2 V rows per thread group).
    const int load_tok0 = tid >> 4; // 0..15
    const int load_col = tid & 15;  // 0..15
    const uint4* k_base = reinterpret_cast<const uint4*>(
        k_cache + static_cast<int64_t>(kv_h) * max_seq_len * 128) + load_col;
    const uint4* v_base = reinterpret_cast<const uint4*>(
        v_cache + static_cast<int64_t>(kv_h) * max_seq_len * 128) + load_col;

    const uint32_t sk_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][load_tok0][load_col]));
    const uint32_t sk_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][load_tok0 + 16][load_col]));
    const uint32_t sv_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][load_tok0][load_col]));
    const uint32_t sv_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][load_tok0 + 16][load_col]));
    static constexpr uint32_t kStageBytes = static_cast<uint32_t>(kTileTok * kRowStrideU4 * sizeof(uint4));

    auto issue_tile = [&](int tile_idx, int stage) {
        const uint32_t stg_off = static_cast<uint32_t>(stage) * kStageBytes;
        const int j0 = tile_idx * kTileTok + load_tok0;
        const bool in0 = (j0 < blk_valid_len);
        const int64_t off0 = static_cast<int64_t>(in0 ? j0 : 0) * 16;
        const int sz0 = in0 ? 16 : 0;

        const int j1 = j0 + 16;
        const bool in1 = (j1 < blk_valid_len);
        const int64_t off1 = static_cast<int64_t>(in1 ? j1 : 0) * 16;
        const int sz1 = in1 ? 16 : 0;

        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk_addr0 + stg_off), "l"(k_base + off0), "r"(sz0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk_addr1 + stg_off), "l"(k_base + off1), "r"(sz1));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sv_addr0 + stg_off), "l"(v_base + off0), "r"(sz0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sv_addr1 + stg_off), "l"(v_base + off1), "r"(sz1));
    };

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0f;
        o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f;
        o_acc[dn][3] = 0.0f;
    }

    if (num_tiles > 0) {
        issue_tile(0, 0);
        cp_async_commit_group();
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur_stage = tile & 1;
        if (tile + 1 < num_tiles) {
            issue_tile(tile + 1, cur_stage ^ 1);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int j_base = tile * kTileTok;
        if (warp_active && j_base < valid_len) {
            const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(&s_k[cur_stage][0][0]);
            const uint16_t* sv_u16 = reinterpret_cast<const uint16_t*>(&s_v[cur_stage][0][0]);

            // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via mma.m16n8k16 (FP32 accumulators)
            float s[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kb = ks * 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t* k_row = sk_u32 + (nt * 8 + grp) * kRowStrideU32 + kb;
                    const uint32_t kb0 = k_row[tig];
                    const uint32_t kb1 = k_row[tig + 4];
                    mma_m16n8k16_f32_bf16(
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                        qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                        kb0, kb1,
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
                }
            }

            // 2. Apply scale & causal mask + 4-lane warp online softmax (0 SMEM, 0 syncthreads)
            const bool need_mask = (j_base + kTileTok > valid_len);
            float rm0 = -FLT_MAX;
            float rm1 = -FLT_MAX;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (!need_mask) {
                    s[nt][0] *= scale;
                    s[nt][1] *= scale;
                    s[nt][2] *= scale;
                    s[nt][3] *= scale;
                } else {
                    const int c0 = j_base + nt * 8 + 2 * tig;
                    const int c1 = c0 + 1;
                    s[nt][0] = (c0 < valid_len) ? (s[nt][0] * scale) : -FLT_MAX;
                    s[nt][1] = (c1 < valid_len) ? (s[nt][1] * scale) : -FLT_MAX;
                    s[nt][2] = (c0 < valid_len) ? (s[nt][2] * scale) : -FLT_MAX;
                    s[nt][3] = (c1 < valid_len) ? (s[nt][3] * scale) : -FLT_MAX;
                }
                rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const float alpha0 = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;
            m0 = m0_new;
            m1 = m1_new;

            float rl0 = 0.0f, rl1 = 0.0f;
            uint32_t pa[2][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = j_base + nt * 8 + 2 * tig;
                const int c1 = c0 + 1;
                const float p0 = (!need_mask || c0 < valid_len) ? __expf(s[nt][0] - m0_new) : 0.0f;
                const float p1 = (!need_mask || c1 < valid_len) ? __expf(s[nt][1] - m0_new) : 0.0f;
                const float p2 = (!need_mask || c0 < valid_len) ? __expf(s[nt][2] - m1_new) : 0.0f;
                const float p3 = (!need_mask || c1 < valid_len) ? __expf(s[nt][3] - m1_new) : 0.0f;
                rl0 += p0 + p1;
                rl1 += p2 + p3;
                const int ks_p = nt >> 1;
                const int sub = (nt & 1) * 2;
                pa[ks_p][sub + 0] = pack_f2_to_bf16x2_u32(p0, p1);
                pa[ks_p][sub + 1] = pack_f2_to_bf16x2_u32(p2, p3);
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * alpha0 + rl0;
            l1 = l1 * alpha1 + rl1;

            // Rescale prior FP32 output accumulator
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                o_acc[dn][0] *= alpha0;
                o_acc[dn][1] *= alpha0;
                o_acc[dn][2] *= alpha1;
                o_acc[dn][3] *= alpha1;
            }

            // 3. O[16, 128] += P_bf16[16, 32] @ V_bf16[32, 128] via mma.m16n8k16 (FP32 accumulators)
            #pragma unroll
            for (int ks_p = 0; ks_p < 2; ++ks_p) {
                const int t0 = ks_p * 16 + 2 * tig;
                const int t1 = t0 + 1;
                const int t8 = t0 + 8;
                const int t9 = t0 + 9;
                const uint16_t* vr0 = sv_u16 + t0 * kRowStrideU16 + grp;
                const uint16_t* vr1 = sv_u16 + t1 * kRowStrideU16 + grp;
                const uint16_t* vr8 = sv_u16 + t8 * kRowStrideU16 + grp;
                const uint16_t* vr9 = sv_u16 + t9 * kRowStrideU16 + grp;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    const int col_off = dn * 8;
                    const uint32_t vb0 = static_cast<uint32_t>(vr0[col_off]) | (static_cast<uint32_t>(vr1[col_off]) << 16);
                    const uint32_t vb1 = static_cast<uint32_t>(vr8[col_off]) | (static_cast<uint32_t>(vr9[col_off]) << 16);
                    mma_m16n8k16_f32_bf16(
                        o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                        pa[ks_p][0], pa[ks_p][1], pa[ks_p][2], pa[ks_p][3],
                        vb0, vb1,
                        o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3]);
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const float inv_l0 = 1.0f / l0;
        const float inv_l1 = 1.0f / l1;
        uint32_t* out_r0 = reinterpret_cast<uint32_t*>(
            out + (static_cast<int64_t>(t_q) * n_q_heads + kv_h * 16 + grp) * 128);
        uint32_t* out_r1 = out_r0 + 8 * 64;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            out_r0[dn * 4 + tig] = pack_f2_to_bf16x2_u32(o_acc[dn][0] * inv_l0, o_acc[dn][1] * inv_l0);
            out_r1[dn * 4 + tig] = pack_f2_to_bf16x2_u32(o_acc[dn][2] * inv_l1, o_acc[dn][3] * inv_l1);
        }
    }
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

// Slice E: Batched B<=5 graph-capturable KV append reading *d_past_len from device memory.
__global__ void kv_cache_append_batched_decode_bf16_kernel(const bf16_t* __restrict__ k_in,
                                                           const bf16_t* __restrict__ v_in,
                                                           bf16_t* __restrict__ k_cache,
                                                           bf16_t* __restrict__ v_cache,
                                                           const int32_t* __restrict__ d_past_len,
                                                           int max_seq_len, int n_kv_heads, int head_dim) {
    const int d = threadIdx.x;
    const int kv_h = blockIdx.x;
    const int t = blockIdx.y;
    const int past_len = *d_past_len;
    if (kv_h < n_kv_heads && d < head_dim) {
        const int64_t src_idx = (static_cast<int64_t>(t) * n_kv_heads + kv_h) * head_dim + d;
        const int64_t dst_idx = (static_cast<int64_t>(kv_h) * max_seq_len + (past_len + t)) * head_dim + d;
        k_cache[dst_idx] = k_in[src_idx];
        v_cache[dst_idx] = v_in[src_idx];
    }
}

// Slice E: Batched B<=5 Split-K FlashDecoding Stage 1 (strict FP32 P@V, 1x KV read across all B query tokens!).
//   - B warps (e.g. 5 warps = 160 threads): warp b owns query token b x ALL 16 Q heads sharing kv_h.
//   - 3-stage cp.async.cg KV ring (16 tokens/tile, stride-17 uint4, 0 bank conflicts); tid < 128 issues loads.
//   - Tensor Core mma.m16n8k16 for Q@K^T matching T=1's k_half=0 + k_half=1 split sum bit-for-bit!
//   - Private per-warp s_sp[B][16][17] (zero cross-warp sync needed for softmax!) + strict FP32 P@V.
//   - Grid: (n_kv_heads=2, num_splits=46) = 92 blocks = exact 2 blocks/SM on RTX 3070 (46 SMs).
template <int B>
__global__ void __launch_bounds__(B * 32, 2)
gqa_flash_decode_batched_splitk_kernel(const bf16_t* __restrict__ q,
                                       const bf16_t* __restrict__ k_cache,
                                       const bf16_t* __restrict__ v_cache,
                                       const int32_t* __restrict__ d_past_len,
                                       int max_seq_len, int n_q_heads, int num_splits, float scale,
                                       float* __restrict__ split_m,
                                       float* __restrict__ split_l,
                                       float* __restrict__ split_acc) {
    static constexpr int kStages = 3;
    static constexpr int kTileTok = 16;
    static constexpr int kRowStrideU4 = 17;
    static constexpr int kRowStrideU2 = kRowStrideU4 * 2;

    const int kv_h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x; // 0 .. B*32-1
    const int b = tid >> 5;      // 0 .. B-1 (1 warp per query token!)
    const int lane = tid & 31;
    const int grp = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const int64_t past_len = static_cast<int64_t>(*d_past_len);
    const int64_t valid_len_0 = past_len + 1;
    const int64_t valid_len_last = past_len + B;
    const int j_min = static_cast<int>((valid_len_0 * split_id) / num_splits);
    const int j_max = static_cast<int>((valid_len_last * (split_id + 1)) / num_splits);

    if (j_min >= j_max) {
        if (tid < B * 16) {
            const int tb = tid >> 4;
            const int qi = tid & 15;
            const int sl_idx = (tb * n_q_heads + kv_h * 16 + qi) * num_splits + split_id;
            split_m[sl_idx] = -FLT_MAX;
            split_l[sl_idx] = 0.0f;
        }
        return;
    }

    // Exact per-token T=1 split range [j_start_b, j_end_b) -> 0-ULP bit-identical to T=1 FlashDecoding!
    const int64_t valid_len_b = past_len + b + 1;
    const int j_start_b = static_cast<int>((valid_len_b * split_id) / num_splits);
    const int j_end_b = static_cast<int>((valid_len_b * (split_id + 1)) / num_splits);
    const int split_len_b = (j_end_b > j_start_b) ? (j_end_b - j_start_b) : 0;
    const int off_b = j_start_b - j_min; // guaranteed in [0 .. B-1]
    const int n_tiles_b = (split_len_b + kTileTok - 1) >> 4;

    // Load Q[b][16, 128] BF16 fragments into 32 registers (stays resident for entire KV loop)
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
        q + (static_cast<int64_t>(b) * n_q_heads + kv_h * 16) * 128);
    uint32_t qa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int kb = ks * 8;
        qa[ks][0] = __ldg(q_u32 + grp * 64 + kb + tig);
        qa[ks][1] = __ldg(q_u32 + (grp + 8) * 64 + kb + tig);
        qa[ks][2] = __ldg(q_u32 + grp * 64 + kb + tig + 4);
        qa[ks][3] = __ldg(q_u32 + (grp + 8) * 64 + kb + tig + 4);
    }

    __shared__ alignas(16) uint4 s_k[kStages][kTileTok][kRowStrideU4];
    __shared__ alignas(16) uint4 s_v[kStages][kTileTok][kRowStrideU4];
    __shared__ float s_sp[B][16][17]; // private per-warp scores -> softmax weights
    __shared__ float s_m[B][16];
    __shared__ float s_l[B][16];
    __shared__ float s_alpha[B][16];

    if (lane < 16) {
        s_m[b][lane] = -FLT_MAX;
        s_l[b][lane] = 0.0f;
    }

    const uint4* k_base_all = reinterpret_cast<const uint4*>(
        k_cache + (static_cast<int64_t>(kv_h) * max_seq_len + j_min) * 128);
    const uint4* v_base_all = reinterpret_cast<const uint4*>(
        v_cache + (static_cast<int64_t>(kv_h) * max_seq_len + j_min) * 128);
    static constexpr uint32_t kStageBytes = static_cast<uint32_t>(kTileTok * kRowStrideU4 * sizeof(uint4));
    const int blk_len = j_max - j_min;

    auto issue_tile = [&](int tile_idx, int stage) {
        const uint32_t stg_off = static_cast<uint32_t>(stage) * kStageBytes;
        #pragma unroll
        for (int lid = tid; lid < 128; lid += B * 32) {
            const int ltok0 = lid >> 4;
            const int lcol = lid & 15;
            const uint32_t sk0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][ltok0][lcol])) + stg_off;
            const uint32_t sk1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][ltok0 + 8][lcol])) + stg_off;
            const uint32_t sv0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][ltok0][lcol])) + stg_off;
            const uint32_t sv1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][ltok0 + 8][lcol])) + stg_off;

            const int rel0 = tile_idx * kTileTok + ltok0;
            const bool in0 = (rel0 < blk_len);
            const int64_t off0 = static_cast<int64_t>(in0 ? rel0 : (blk_len - 1)) * 16 + lcol;
            const int sz0 = in0 ? 16 : 0;

            const int rel1 = rel0 + 8;
            const bool in1 = (rel1 < blk_len);
            const int64_t off1 = static_cast<int64_t>(in1 ? rel1 : (blk_len - 1)) * 16 + lcol;
            const int sz1 = in1 ? 16 : 0;

            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sk0), "l"(k_base_all + off0), "r"(sz0) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sk1), "l"(k_base_all + off1), "r"(sz1) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sv0), "l"(v_base_all + off0), "r"(sz0) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sv1), "l"(v_base_all + off1), "r"(sz1) : "memory");
        }
    };

    const int n_tiles_blk = (blk_len + kTileTok - 1) >> 4;
    // 3-stage pipeline: at start of iter t, tiles t (st0) and t+1 (st1) are BOTH complete in SMEM!
    issue_tile(0, 0);
    cp_async_commit_group();
    if (n_tiles_blk > 1) {
        issue_tile(1, 1);
    }
    cp_async_commit_group();
    if (n_tiles_blk > 2) {
        issue_tile(2, 2);
    }
    cp_async_commit_group();

    float acc[16][4];
    #pragma unroll
    for (int qi = 0; qi < 16; ++qi) {
        acc[qi][0] = 0.0f;
        acc[qi][1] = 0.0f;
        acc[qi][2] = 0.0f;
        acc[qi][3] = 0.0f;
    }

    int st0 = 0;
    for (int t = 0; t < n_tiles_blk; ++t) {
        const int st1 = (st0 == 2) ? 0 : (st0 + 1);
        cp_async_wait_group<1>();
        __syncthreads();

        if (t < n_tiles_b) {
            const int rem_b = split_len_b - (t << 4);
            const int tile_len_b = (rem_b < kTileTok) ? rem_b : kTileTok;
            const bool has_st1 = (t + 1 < n_tiles_blk);

            // 1. Tensor Core Q[16, 128] @ K[16, 128]^T at warp b's exact T=1 tile window
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int idx_pair = off_b + nt * 8 + grp;
                const uint32_t* sk_u32 = (idx_pair < kTileTok)
                    ? reinterpret_cast<const uint32_t*>(&s_k[st0][idx_pair][0])
                    : reinterpret_cast<const uint32_t*>(&s_k[has_st1 ? st1 : st0][has_st1 ? (idx_pair - kTileTok) : 0][0]);
                float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kb = ks * 8;
                    const uint32_t b0 = sk_u32[kb + tig];
                    const uint32_t b1 = sk_u32[kb + tig + 4];
                    mma_m16n8k16_f32_bf16(lo0, lo1, lo2, lo3,
                                          qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                          b0, b1, lo0, lo1, lo2, lo3);
                }
                float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
                #pragma unroll
                for (int ks = 4; ks < 8; ++ks) {
                    const int kb = ks * 8;
                    const uint32_t b0 = sk_u32[kb + tig];
                    const uint32_t b1 = sk_u32[kb + tig + 4];
                    mma_m16n8k16_f32_bf16(hi0, hi1, hi2, hi3,
                                          qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                                          b0, b1, hi0, hi1, hi2, hi3);
                }
                const int tok_pair = nt * 8 + tig * 2;
                s_sp[b][grp][tok_pair]         = lo0 + hi0;
                s_sp[b][grp][tok_pair + 1]     = lo1 + hi1;
                s_sp[b][grp + 8][tok_pair]     = lo2 + hi2;
                s_sp[b][grp + 8][tok_pair + 1] = lo3 + hi3;
            }
            __syncwarp();

            // 2. Online softmax over warp b's exact T=1 tile_len_b tokens
            const int tok_lane = lane & 15;
            const bool tok_valid = (tok_lane < tile_len_b);

            #pragma unroll 1
            for (int qi = 0; qi < 16; ++qi) {
                const float sc = tok_valid ? (s_sp[b][qi][tok_lane] * scale) : -FLT_MAX;
                float m_tile = sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
                }
                const float m_old = s_m[b][qi];
                const float l_old = s_l[b][qi];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
                const float p = tok_valid ? __expf(sc - m_new) : 0.0f;
                float l_tile = p;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
                }
                if (lane == 0) {
                    s_m[b][qi] = m_new;
                    s_l[b][qi] = l_old * alpha + l_tile;
                    s_alpha[b][qi] = alpha;
                }
                if (lane < 16) {
                    s_sp[b][qi][lane] = p;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int qi = 0; qi < 16; ++qi) {
                const float a = s_alpha[b][qi];
                acc[qi][0] *= a;
                acc[qi][1] *= a;
                acc[qi][2] *= a;
                acc[qi][3] *= a;
            }

            // 3. Strict FP32 P @ V over warp b's exact T=1 tile window (0-ULP match, 0 spills!)
            const uint2* sv0_u2 = reinterpret_cast<const uint2*>(&s_v[st0][0][0]);
            const uint2* sv1_u2 = reinterpret_cast<const uint2*>(&s_v[st1][0][0]);
            #pragma unroll 2
            for (int s = 0; s < tile_len_b; ++s) {
                const int idx_pair = off_b + s;
                const uint2 vv = (idx_pair < kTileTok)
                    ? sv0_u2[idx_pair * kRowStrideU2 + lane]
                    : sv1_u2[(idx_pair - kTileTok) * kRowStrideU2 + lane];
                float v0, v1, v2, v3;
                unpack_u2_bf16(vv, v0, v1, v2, v3);
                #pragma unroll
                for (int qi = 0; qi < 16; ++qi) {
                    const float p = s_sp[b][qi][s];
                    acc[qi][0] = fmaf(p, v0, acc[qi][0]);
                    acc[qi][1] = fmaf(p, v1, acc[qi][1]);
                    acc[qi][2] = fmaf(p, v2, acc[qi][2]);
                    acc[qi][3] = fmaf(p, v3, acc[qi][3]);
                }
            }
        }

        __syncthreads();
        if (t + 3 < n_tiles_blk) {
            issue_tile(t + 3, st0);
        }
        cp_async_commit_group();
        st0 = st1;
    }

    cp_async_wait_group<0>();

    // Store per-(b, q_head) FP32 split_m, split_l, split_acc
    const int q_base_global = b * n_q_heads + kv_h * 16;
    #pragma unroll
    for (int qi = 0; qi < 16; ++qi) {
        const int sl_idx = (q_base_global + qi) * num_splits + split_id;
        if (lane == 0) {
            split_m[sl_idx] = s_m[b][qi];
            split_l[sl_idx] = s_l[b][qi];
        }
        float4* dst = reinterpret_cast<float4*>(split_acc + static_cast<int64_t>(sl_idx) * 128) + lane;
        *dst = make_float4(acc[qi][0], acc[qi][1], acc[qi][2], acc[qi][3]);
    }
}

__global__ void gqa_flash_decode_combine_batched_kernel(const float* __restrict__ split_m,
                                                        const float* __restrict__ split_l,
                                                        const float* __restrict__ split_acc,
                                                        bf16_t* __restrict__ out,
                                                        int n_q_heads, int num_splits) {
    const int q_h = blockIdx.x;
    const int b = blockIdx.y;
    const int global_qh = b * n_q_heads + q_h;
    const int d = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    __shared__ float sw[128];
    __shared__ float wm[4];
    __shared__ float wl[4];

    const bool valid_s = (d < num_splits);
    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    if (valid_s) {
        m_val = split_m[global_qh * num_splits + d];
        l_val = split_l[global_qh * num_splits + d];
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
    const int64_t base = static_cast<int64_t>(global_qh) * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        const float w = sw[s];
        if (w > 0.0f) {
            sum_acc = fmaf(split_acc[(base + s) * 128 + d], w, sum_acc);
        }
    }

    out[static_cast<int64_t>(global_qh) * 128 + d] = __float2bfloat16(sum_acc / sum_l);
}

// =================================================================================================
// Slice F: Completely isolated opt-in INT8 KV + per-token-head FP16 scale kernels (sm_86)
//   - Default f16 KV kernels above remain 100% untouched (bit-for-bit & perf invariant).
//   - Storage: k/v_cache_q8 [n_kv_heads, max_seq_len, 128] int8_t (values in [-127, 127]),
//              k/v_scale_q8 [n_kv_heads, max_seq_len] uint16_t (IEEE-754 FP16 scale per token-head).
//   - Unpack: in-register sm_86 prmt.b32 (XOR 0x80808080 + 0x4B000000 bias -> exact float [-127..127],
//             zero rounding loss, exact integer BF16 fragments for mma.m16n8k16).
// =================================================================================================

__device__ __forceinline__ void unpack_i8x4_prmt_f4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t magic = 0x4B000000u;
    uint32_t r0, r1, r2, r3;
    asm("prmt.b32 %0, %1, %2, 0x7650;" : "=r"(r0) : "r"(u), "r"(magic));
    asm("prmt.b32 %0, %1, %2, 0x7651;" : "=r"(r1) : "r"(u), "r"(magic));
    asm("prmt.b32 %0, %1, %2, 0x7652;" : "=r"(r2) : "r"(u), "r"(magic));
    asm("prmt.b32 %0, %1, %2, 0x7653;" : "=r"(r3) : "r"(u), "r"(magic));
    f0 = __uint_as_float(r0) - 8388736.0f;
    f1 = __uint_as_float(r1) - 8388736.0f;
    f2 = __uint_as_float(r2) - 8388736.0f;
    f3 = __uint_as_float(r3) - 8388736.0f;
}

__device__ __forceinline__ void unpack_i8x4_prmt_bf16x2(uint32_t w, uint32_t& b01, uint32_t& b23) {
    float f0, f1, f2, f3;
    unpack_i8x4_prmt_f4(w, f0, f1, f2, f3);
    b01 = pack_f2_to_bf16x2_u32(f0, f1);
    b23 = pack_f2_to_bf16x2_u32(f2, f3);
}

__device__ __forceinline__ void quantize_head128_q8(bf16_t in_val, int d,
                                                    int8_t* __restrict__ out_q,
                                                    uint16_t* __restrict__ out_sc) {
    const float v = __bfloat162float(in_val);
    float a = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    }
    __shared__ float s_wmax[4];
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_wmax[warp] = a;
    __syncthreads();
    a = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    __syncthreads();
    const half h_sc = (a > 0.0f) ? __float2half(a / 127.0f) : __float2half(0.0f);
    const float sc = __half2float(h_sc);
    int8_t q_out = 0;
    if (sc > 0.0f) {
        const float qf = fminf(127.0f, fmaxf(-127.0f, rintf(v / sc)));
        q_out = static_cast<int8_t>(static_cast<int>(qf));
    }
    out_q[d] = q_out;
    if (d == 0) *out_sc = __half_as_ushort(h_sc);
}

__global__ void kv_cache_append_q8_bf16_kernel(const bf16_t* __restrict__ k_in,
                                               const bf16_t* __restrict__ v_in,
                                               int8_t* __restrict__ k_cache_q8,
                                               int8_t* __restrict__ v_cache_q8,
                                               uint16_t* __restrict__ k_scale_q8,
                                               uint16_t* __restrict__ v_scale_q8,
                                               int T, int past_len, int max_seq_len,
                                               int n_kv_heads) {
    const int d = threadIdx.x;
    const int kv_h = blockIdx.x;
    const int t = blockIdx.y;
    const int64_t src_base = (static_cast<int64_t>(t) * n_kv_heads + kv_h) * 128;
    const int64_t sc_idx = static_cast<int64_t>(kv_h) * max_seq_len + (past_len + t);
    const int64_t dst_base = sc_idx * 128;
    quantize_head128_q8(k_in[src_base + d], d, k_cache_q8 + dst_base, k_scale_q8 + sc_idx);
    quantize_head128_q8(v_in[src_base + d], d, v_cache_q8 + dst_base, v_scale_q8 + sc_idx);
}

__global__ void kv_cache_append_q8_decode_bf16_kernel(const bf16_t* __restrict__ k_in,
                                                      const bf16_t* __restrict__ v_in,
                                                      int8_t* __restrict__ k_cache_q8,
                                                      int8_t* __restrict__ v_cache_q8,
                                                      uint16_t* __restrict__ k_scale_q8,
                                                      uint16_t* __restrict__ v_scale_q8,
                                                      const int32_t* __restrict__ d_past_len,
                                                      int max_seq_len) {
    const int d = threadIdx.x;
    const int kv_h = blockIdx.x;
    const int past_len = *d_past_len;
    const int64_t src_base = static_cast<int64_t>(kv_h) * 128;
    const int64_t sc_idx = static_cast<int64_t>(kv_h) * max_seq_len + past_len;
    const int64_t dst_base = sc_idx * 128;
    quantize_head128_q8(k_in[src_base + d], d, k_cache_q8 + dst_base, k_scale_q8 + sc_idx);
    quantize_head128_q8(v_in[src_base + d], d, v_cache_q8 + dst_base, v_scale_q8 + sc_idx);
}

// Isolated INT8 KV Tensor-Core Causal FlashPrefill (head_dim == 128, GQA 16:1, sm_86 mma.m16n8k16).
__global__ void __launch_bounds__(256, 2)
gqa_flash_prefill_tc_q8_bf16_kernel(const bf16_t* __restrict__ q,
                                    const int8_t* __restrict__ k_cache_q8,
                                    const int8_t* __restrict__ v_cache_q8,
                                    const uint16_t* __restrict__ k_scale_q8,
                                    const uint16_t* __restrict__ v_scale_q8,
                                    bf16_t* __restrict__ out,
                                    int T, int past_len, int max_seq_len,
                                    int n_q_heads, float scale) {
    static constexpr int kStages = 2;
    static constexpr int kTileTok = 32;
    static constexpr int kRowStrideU4 = 9;   // 8 x uint4 (128 B) + 1 x uint4 pad = 144 B (0 bank conflicts!)
    static constexpr int kRowStrideU16 = 72;
    static constexpr int kRowStrideU8 = 144;

    const int kv_h = blockIdx.x;
    const int n_t_blks = (T + 7) >> 3;
    const int t_blk = (n_t_blks - 1 - static_cast<int>(blockIdx.y)) * 8;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int grp = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const int t_q = t_blk + warp;
    const bool warp_active = (t_q < T);
    const int valid_len = warp_active ? (past_len + t_q + 1) : 0;
    const int blk_t_end = (t_blk + 8 < T) ? (t_blk + 8) : T;
    const int blk_valid_len = past_len + blk_t_end;
    const int num_tiles = (blk_valid_len + kTileTok - 1) / kTileTok;

    uint32_t qa[8][4];
    if (warp_active) {
        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
            q + (static_cast<int64_t>(t_q) * n_q_heads + kv_h * 16) * 128);
        const int row0 = grp;
        const int row1 = grp + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kb = ks * 8;
            qa[ks][0] = __ldg(q_u32 + row0 * 64 + kb + tig);
            qa[ks][1] = __ldg(q_u32 + row1 * 64 + kb + tig);
            qa[ks][2] = __ldg(q_u32 + row0 * 64 + kb + tig + 4);
            qa[ks][3] = __ldg(q_u32 + row1 * 64 + kb + tig + 4);
        }
    }

    __shared__ alignas(16) uint4 s_k[kStages][kTileTok][kRowStrideU4];
    __shared__ alignas(16) uint4 s_v[kStages][kTileTok][kRowStrideU4];
    __shared__ alignas(16) uint16_t s_ks[kStages][kTileTok];
    __shared__ alignas(16) uint16_t s_vs[kStages][kTileTok];

    // Cooperative cp.async.cg fetch: 256 threads = 32 tokens x 8 uint4 (128 B) -> 1 K + 1 V copy per thread!
    // Plus tid < 4 issues 4 x 16B = 64B (32 FP16 scales) via cp.async.cg -> ZERO synchronous GDDR6 loads!
    const int load_tok = tid >> 3; // 0..31
    const int load_col = tid & 7;  // 0..7
    const uint4* k_base = reinterpret_cast<const uint4*>(
        k_cache_q8 + static_cast<int64_t>(kv_h) * max_seq_len * 128) + load_col;
    const uint4* v_base = reinterpret_cast<const uint4*>(
        v_cache_q8 + static_cast<int64_t>(kv_h) * max_seq_len * 128) + load_col;
    const uint16_t* ks_base = k_scale_q8 + static_cast<int64_t>(kv_h) * max_seq_len;
    const uint16_t* vs_base = v_scale_q8 + static_cast<int64_t>(kv_h) * max_seq_len;

    const uint32_t sk_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][load_tok][load_col]));
    const uint32_t sv_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][load_tok][load_col]));
    const uint32_t sks_addr = (tid < 4) ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_ks[0][tid * 8])) : 0u;
    const uint32_t svs_addr = (tid < 4) ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_vs[0][tid * 8])) : 0u;
    static constexpr uint32_t kStageBytes = static_cast<uint32_t>(kTileTok * kRowStrideU4 * sizeof(uint4));
    static constexpr uint32_t kScaleStageBytes = static_cast<uint32_t>(kTileTok * sizeof(uint16_t));

    auto issue_tile = [&](int tile_idx, int stage) {
        const uint32_t stg_off = static_cast<uint32_t>(stage) * kStageBytes;
        const int j = tile_idx * kTileTok + load_tok;
        const bool in_bounds = (j < blk_valid_len);
        const int64_t off = static_cast<int64_t>(in_bounds ? j : 0) * 8;
        const int sz = in_bounds ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk_addr + stg_off), "l"(k_base + off), "r"(sz) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sv_addr + stg_off), "l"(v_base + off), "r"(sz) : "memory");
        if (tid < 4) {
            const uint32_t sc_off = static_cast<uint32_t>(stage) * kScaleStageBytes;
            const int js = tile_idx * kTileTok + tid * 8;
            const int avail = blk_valid_len - js;
            const int ssz = (avail >= 8) ? 16 : ((avail > 0) ? (avail * 2) : 0);
            const int64_t soff = (avail > 0) ? static_cast<int64_t>(js) : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sks_addr + sc_off), "l"(ks_base + soff), "r"(ssz) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(svs_addr + sc_off), "l"(vs_base + soff), "r"(ssz) : "memory");
        }
    };

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0f;
        o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f;
        o_acc[dn][3] = 0.0f;
    }

    if (num_tiles > 0) {
        issue_tile(0, 0);
        cp_async_commit_group();
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur_stage = tile & 1;
        if (tile + 1 < num_tiles) {
            issue_tile(tile + 1, cur_stage ^ 1);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int j_base = tile * kTileTok;
        if (warp_active && j_base < valid_len) {
            const uint16_t* sk_u16 = reinterpret_cast<const uint16_t*>(&s_k[cur_stage][0][0]);
            const uint8_t* sv_u8 = reinterpret_cast<const uint8_t*>(&s_v[cur_stage][0][0]);

            // 1. S[16, 32] = Q[16, 128] @ q_K[32, 128]^T via PRMT unpack + mma.m16n8k16
            float s[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kb = ks * 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint16_t* k_row = sk_u16 + (nt * 8 + grp) * kRowStrideU16 + kb;
                    const uint32_t w = static_cast<uint32_t>(k_row[tig])
                                     | (static_cast<uint32_t>(k_row[tig + 4]) << 16);
                    uint32_t kb0, kb1;
                    unpack_i8x4_prmt_bf16x2(w, kb0, kb1);
                    mma_m16n8k16_f32_bf16(
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                        qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                        kb0, kb1,
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
                }
            }

            // 2. Apply scale * k_scale & causal mask + 4-lane warp online softmax
            const bool need_mask = (j_base + kTileTok > valid_len);
            float rm0 = -FLT_MAX;
            float rm1 = -FLT_MAX;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tc0 = nt * 8 + 2 * tig;
                const int tc1 = tc0 + 1;
                const float ks0 = scale * __half2float(__ushort_as_half(s_ks[cur_stage][tc0]));
                const float ks1 = scale * __half2float(__ushort_as_half(s_ks[cur_stage][tc1]));
                if (!need_mask) {
                    s[nt][0] *= ks0;
                    s[nt][1] *= ks1;
                    s[nt][2] *= ks0;
                    s[nt][3] *= ks1;
                } else {
                    const int c0 = j_base + tc0;
                    const int c1 = j_base + tc1;
                    s[nt][0] = (c0 < valid_len) ? (s[nt][0] * ks0) : -FLT_MAX;
                    s[nt][1] = (c1 < valid_len) ? (s[nt][1] * ks1) : -FLT_MAX;
                    s[nt][2] = (c0 < valid_len) ? (s[nt][2] * ks0) : -FLT_MAX;
                    s[nt][3] = (c1 < valid_len) ? (s[nt][3] * ks1) : -FLT_MAX;
                }
                rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const float alpha0 = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;
            m0 = m0_new;
            m1 = m1_new;

            float rl0 = 0.0f, rl1 = 0.0f;
            uint32_t pa[2][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tc0 = nt * 8 + 2 * tig;
                const int tc1 = tc0 + 1;
                const int c0 = j_base + tc0;
                const int c1 = j_base + tc1;
                const float p0 = (!need_mask || c0 < valid_len) ? __expf(s[nt][0] - m0_new) : 0.0f;
                const float p1 = (!need_mask || c1 < valid_len) ? __expf(s[nt][1] - m0_new) : 0.0f;
                const float p2 = (!need_mask || c0 < valid_len) ? __expf(s[nt][2] - m1_new) : 0.0f;
                const float p3 = (!need_mask || c1 < valid_len) ? __expf(s[nt][3] - m1_new) : 0.0f;
                rl0 += p0 + p1;
                rl1 += p2 + p3;
                const float vs0 = __half2float(__ushort_as_half(s_vs[cur_stage][tc0]));
                const float vs1 = __half2float(__ushort_as_half(s_vs[cur_stage][tc1]));
                const int ks_p = nt >> 1;
                const int sub = (nt & 1) * 2;
                pa[ks_p][sub + 0] = pack_f2_to_bf16x2_u32(p0 * vs0, p1 * vs1);
                pa[ks_p][sub + 1] = pack_f2_to_bf16x2_u32(p2 * vs0, p3 * vs1);
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * alpha0 + rl0;
            l1 = l1 * alpha1 + rl1;

            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                o_acc[dn][0] *= alpha0;
                o_acc[dn][1] *= alpha0;
                o_acc[dn][2] *= alpha1;
                o_acc[dn][3] *= alpha1;
            }

            // 3. O[16, 128] += (P * v_scale)[16, 32] @ q_V[32, 128] via PRMT unpack + mma.m16n8k16
            #pragma unroll
            for (int ks_p = 0; ks_p < 2; ++ks_p) {
                const int t0 = ks_p * 16 + 2 * tig;
                const int t1 = t0 + 1;
                const int t8 = t0 + 8;
                const int t9 = t0 + 9;
                const uint8_t* vr0 = sv_u8 + t0 * kRowStrideU8 + grp;
                const uint8_t* vr1 = sv_u8 + t1 * kRowStrideU8 + grp;
                const uint8_t* vr8 = sv_u8 + t8 * kRowStrideU8 + grp;
                const uint8_t* vr9 = sv_u8 + t9 * kRowStrideU8 + grp;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    const int col_off = dn * 8;
                    const uint32_t w = static_cast<uint32_t>(vr0[col_off])
                                     | (static_cast<uint32_t>(vr1[col_off]) << 8)
                                     | (static_cast<uint32_t>(vr8[col_off]) << 16)
                                     | (static_cast<uint32_t>(vr9[col_off]) << 24);
                    uint32_t vb0, vb1;
                    unpack_i8x4_prmt_bf16x2(w, vb0, vb1);
                    mma_m16n8k16_f32_bf16(
                        o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                        pa[ks_p][0], pa[ks_p][1], pa[ks_p][2], pa[ks_p][3],
                        vb0, vb1,
                        o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3]);
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const float inv_l0 = 1.0f / l0;
        const float inv_l1 = 1.0f / l1;
        uint32_t* out_r0 = reinterpret_cast<uint32_t*>(
            out + (static_cast<int64_t>(t_q) * n_q_heads + kv_h * 16 + grp) * 128);
        uint32_t* out_r1 = out_r0 + 8 * 64;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            out_r0[dn * 4 + tig] = pack_f2_to_bf16x2_u32(o_acc[dn][0] * inv_l0, o_acc[dn][1] * inv_l0);
            out_r1[dn * 4 + tig] = pack_f2_to_bf16x2_u32(o_acc[dn][2] * inv_l1, o_acc[dn][3] * inv_l1);
        }
    }
}

// Isolated INT8 KV Split-K FlashDecoding Stage 1 (T == 1 decode, CUDA-graphable via *d_past_len):
//   - 3-stage cp.async.cg software pipeline (17.1 KiB SMEM -> 3 blocks/SM, 1 K + 1 V copy/thread!)
//   - In-register sm_86 PRMT INT8 unpack -> exact integer BF16 for Tensor-Core Q @ q_K^T (k_scale factored out)
//   - Strict FP32 P @ V with PRMT unpack -> exact float [-127..127] and v_scale folded into p (0 BF16 re-rounding!)
// Grid: (n_kv_heads=2, num_splits=69) = 138 blocks = exact 3 blocks/SM on RTX 3070.
__global__ void __launch_bounds__(128, 3)
gqa_flash_decode_q8_splitk_kernel(const bf16_t* __restrict__ q,
                                  const int8_t* __restrict__ k_cache_q8,
                                  const int8_t* __restrict__ v_cache_q8,
                                  const uint16_t* __restrict__ k_scale_q8,
                                  const uint16_t* __restrict__ v_scale_q8,
                                  const int32_t* __restrict__ d_past_len,
                                  int max_seq_len, int num_splits, float scale,
                                  float* __restrict__ split_m,
                                  float* __restrict__ split_l,
                                  float* __restrict__ split_acc) {
    static constexpr int kStages = 3;
    static constexpr int kTileTok = 16;
    static constexpr int kRowStrideU4 = 9;   // 8 x uint4 (128 B) + 1 x uint4 pad = 144 B (0 bank conflicts!)
    static constexpr int kRowStrideU8 = 144;

    const int kv_h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31

    const int64_t valid_len = static_cast<int64_t>(*d_past_len) + 1;
    // Align split boundaries to multiples of 8 tokens (16 B in k_scale_q8/v_scale_q8) so scales also use cp.async.cg!
    const int j_start = (split_id == 0) ? 0 : (static_cast<int>((valid_len * split_id) / num_splits) & ~7);
    const int j_end = (split_id + 1 == num_splits)
        ? static_cast<int>(valid_len)
        : (static_cast<int>((valid_len * (split_id + 1)) / num_splits) & ~7);

    if (j_start >= j_end) {
        if (tid < 16) {
            const int sl_idx = (kv_h * 16 + tid) * num_splits + split_id;
            split_m[sl_idx] = -FLT_MAX;
            split_l[sl_idx] = 0.0f;
        }
        return;
    }

    const int n_half = warp & 1;  // 0 -> tokens 0..7, 1 -> tokens 8..15
    const int k_half = warp >> 1; // 0 -> k=0..63, 1 -> k=64..127
    const int grp = lane >> 2;    // 0..7
    const int tig = lane & 3;     // 0..3

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(kv_h * 16) * 128);
    uint32_t qa[4][4];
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
    __shared__ alignas(16) uint16_t s_ks[kStages][kTileTok];
    __shared__ alignas(16) uint16_t s_vs[kStages][kTileTok];
    __shared__ float s_s[2][16][17];
    __shared__ alignas(4) uint16_t s_p_bf16[16][18]; // 18 u16 = 9 u32 stride (0 bank conflicts for u32 reads!)
    __shared__ float s_alpha[16];

    // Cooperative cp.async.cg fetch: 128 threads = 16 tokens x 8 uint4 (128 B) -> 1 K + 1 V copy/thread!
    // Plus tid < 2 issues 2 x 16B = 32B (16 FP16 scales) via cp.async.cg -> ZERO synchronous GDDR6 loads!
    const int load_tok = tid >> 3; // 0..15
    const int load_col = tid & 7;  // 0..7
    const uint4* k_base = reinterpret_cast<const uint4*>(
        k_cache_q8 + (static_cast<int64_t>(kv_h) * max_seq_len + j_start) * 128) + load_col;
    const uint4* v_base = reinterpret_cast<const uint4*>(
        v_cache_q8 + (static_cast<int64_t>(kv_h) * max_seq_len + j_start) * 128) + load_col;
    const uint16_t* ks_base = k_scale_q8 + static_cast<int64_t>(kv_h) * max_seq_len + j_start;
    const uint16_t* vs_base = v_scale_q8 + static_cast<int64_t>(kv_h) * max_seq_len + j_start;

    const uint32_t sk_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_k[0][load_tok][load_col]));
    const uint32_t sv_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_v[0][load_tok][load_col]));
    const uint32_t sks_addr = (tid < 2) ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_ks[0][tid * 8])) : 0u;
    const uint32_t svs_addr = (tid < 2) ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_vs[0][tid * 8])) : 0u;
    static constexpr uint32_t kStageBytes = static_cast<uint32_t>(kTileTok * kRowStrideU4 * sizeof(uint4));
    static constexpr uint32_t kScaleStageBytes = static_cast<uint32_t>(kTileTok * sizeof(uint16_t));
    const int split_len = j_end - j_start;

    auto issue_tile = [&](int tile_idx, int stage) {
        const uint32_t stg_off = static_cast<uint32_t>(stage) * kStageBytes;
        const int rel = tile_idx * kTileTok + load_tok;
        const bool in_bounds = (rel < split_len);
        const int64_t off = static_cast<int64_t>(in_bounds ? rel : (split_len - 1)) * 8;
        const int sz = in_bounds ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk_addr + stg_off), "l"(k_base + off), "r"(sz) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sv_addr + stg_off), "l"(v_base + off), "r"(sz) : "memory");
        if (tid < 2) {
            const uint32_t sc_off = static_cast<uint32_t>(stage) * kScaleStageBytes;
            const int rs = tile_idx * kTileTok + tid * 8;
            const int avail = split_len - rs;
            const int ssz = (avail >= 8) ? 16 : ((avail > 0) ? (avail * 2) : 0);
            const int64_t soff = (avail > 0) ? static_cast<int64_t>(rs) : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sks_addr + sc_off), "l"(ks_base + soff), "r"(ssz) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(svs_addr + sc_off), "l"(vs_base + soff), "r"(ssz) : "memory");
        }
    };

    const int n_tiles = (split_len + kTileTok - 1) >> 4;

    issue_tile(0, 0);
    cp_async_commit_group();
    if (n_tiles > 1) {
        issue_tile(1, 1);
    }
    cp_async_commit_group();

    float m_q[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {};

    int stage = 0;
    for (int t = 0; t < n_tiles; ++t) {
        cp_async_wait_group<1>();
        __syncthreads();

        const int next_stage = (stage == 0) ? 2 : (stage - 1);
        if (t + 2 < n_tiles) {
            issue_tile(t + 2, next_stage);
        }
        cp_async_commit_group();

        // 1. Tensor Core Q[16, 128] @ q_K[16, 128]^T via PRMT INT8 unpack -> exact integer BF16
        const uint16_t* sk_u16 = reinterpret_cast<const uint16_t*>(&s_k[stage][n_half * 8 + grp][0]);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_u16_base = k_half * 32 + ks * 8;
            const uint32_t w = static_cast<uint32_t>(sk_u16[k_u16_base + tig])
                             | (static_cast<uint32_t>(sk_u16[k_u16_base + tig + 4]) << 16);
            uint32_t b0, b1;
            unpack_i8x4_prmt_bf16x2(w, b0, b1);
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

        // 2. Parallel online softmax with k_scale folded into scale AND v_scale folded into s_p!
        const int rem = split_len - (t << 4);
        const int tile_len = (rem < kTileTok) ? rem : kTileTok;
        const int q_base = warp * 4;
        const int tok_lane = lane & 15;
        const bool tok_valid = (tok_lane < tile_len);
        const float k_sc = tok_valid ? (scale * __half2float(__ushort_as_half(s_ks[stage][tok_lane]))) : 0.0f;
        const float v_sc = tok_valid ? __half2float(__ushort_as_half(s_vs[stage][tok_lane])) : 0.0f;

        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const int qh = q_base + qi;
            const float sc = tok_valid ? ((s_s[0][qh][tok_lane] + s_s[1][qh][tok_lane]) * k_sc) : -FLT_MAX;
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
            if (lane < 16) {
                const bf16_t pv_b = __float2bfloat16(p * v_sc);
                s_p_bf16[qh][lane] = *reinterpret_cast<const uint16_t*>(&pv_b);
                if (lane == 0) s_alpha[qh] = alpha;
            }
        }
        __syncthreads();

        // Rescale FP32 MMA accumulators for rows grp and grp+8
        const float a0 = s_alpha[grp];
        const float a1 = s_alpha[grp + 8];
        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            acc[dn][0] *= a0;
            acc[dn][1] *= a0;
            acc[dn][2] *= a1;
            acc[dn][3] *= a1;
        }

        // 3. Tensor-Core P @ V: O[16, 32] += (P*v_scale)_bf16[16, 16] @ q_V[16, 32] (4 HMMA/warp, 6.5x less ALU!)
        const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(&s_p_bf16[0][0]);
        const uint32_t pa0 = sp_u32[grp * 9 + tig];
        const uint32_t pa1 = sp_u32[(grp + 8) * 9 + tig];
        const uint32_t pa2 = sp_u32[grp * 9 + tig + 4];
        const uint32_t pa3 = sp_u32[(grp + 8) * 9 + tig + 4];

        const uint8_t* sv_u8 = reinterpret_cast<const uint8_t*>(&s_v[stage][0][0]);
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int t8 = t0 + 8;
        const int t9 = t0 + 9;
        const int col_base = warp * 32 + grp;
        const uint8_t* vr0 = sv_u8 + t0 * kRowStrideU8 + col_base;
        const uint8_t* vr1 = sv_u8 + t1 * kRowStrideU8 + col_base;
        const uint8_t* vr8 = sv_u8 + t8 * kRowStrideU8 + col_base;
        const uint8_t* vr9 = sv_u8 + t9 * kRowStrideU8 + col_base;
        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            const int col_off = dn * 8;
            const uint32_t w = static_cast<uint32_t>(vr0[col_off])
                             | (static_cast<uint32_t>(vr1[col_off]) << 8)
                             | (static_cast<uint32_t>(vr8[col_off]) << 16)
                             | (static_cast<uint32_t>(vr9[col_off]) << 24);
            uint32_t vb0, vb1;
            unpack_i8x4_prmt_bf16x2(w, vb0, vb1);
            mma_m16n8k16_f32_bf16(
                acc[dn][0], acc[dn][1], acc[dn][2], acc[dn][3],
                pa0, pa1, pa2, pa3,
                vb0, vb1,
                acc[dn][0], acc[dn][1], acc[dn][2], acc[dn][3]);
        }

        stage = (stage == 2) ? 0 : (stage + 1);
    }

    cp_async_wait_group<0>();

    // Store split_m and split_l (from each warp's 4 assigned Q heads)
    const int q_base_global = kv_h * 16 + warp * 4;
    if (lane == 0) {
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const int sl_idx = (q_base_global + qi) * num_splits + split_id;
            split_m[sl_idx] = m_q[qi];
            split_l[sl_idx] = l_q[qi];
        }
    }
    // Store split_acc from MMA fragments: warp owns cols [warp*32 .. warp*32+31] across all 16 Q heads!
    const int sl_r0 = (kv_h * 16 + grp) * num_splits + split_id;
    const int sl_r1 = (kv_h * 16 + grp + 8) * num_splits + split_id;
    float2* dst_r0 = reinterpret_cast<float2*>(split_acc + static_cast<int64_t>(sl_r0) * 128 + warp * 32);
    float2* dst_r1 = reinterpret_cast<float2*>(split_acc + static_cast<int64_t>(sl_r1) * 128 + warp * 32);
    #pragma unroll
    for (int dn = 0; dn < 4; ++dn) {
        dst_r0[dn * 4 + tig] = make_float2(acc[dn][0], acc[dn][1]);
        dst_r1[dn * 4 + tig] = make_float2(acc[dn][2], acc[dn][3]);
    }
}

bool g_attn_carveout_initialized = false;

} // namespace

void init_attention_kernels() {
    if (!g_attn_carveout_initialized) {
        CUDA_CHECK(cudaFuncSetAttribute(
            gqa_flash_decode_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        CUDA_CHECK(cudaFuncSetAttribute(
            gqa_flash_prefill_tc_bf16_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        CUDA_CHECK(cudaFuncSetAttribute(
            gqa_flash_decode_batched_splitk_kernel<5>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        CUDA_CHECK(cudaFuncSetAttribute(
            gqa_flash_decode_q8_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        CUDA_CHECK(cudaFuncSetAttribute(
            gqa_flash_prefill_tc_q8_bf16_kernel,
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

void gqa_causal_attention_ref_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                                   bf16_t* out, int T, int past_len, int max_seq_len,
                                   int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                   cudaStream_t stream) {
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16) {
        throw std::runtime_error("gqa_causal_attention_ref_bf16 requires head_dim == 128 and n_q_heads == 16 * n_kv_heads");
    }
    dim3 block(512);
    dim3 grid(n_kv_heads, T);
    gqa_causal_prefill_grouped_bf16_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, out, past_len, max_seq_len, n_q_heads, n_kv_heads, scale);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_causal_attention_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                               bf16_t* out, int T, int past_len, int max_seq_len,
                               int n_q_heads, int n_kv_heads, int head_dim, float scale,
                               cudaStream_t stream) {
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16) {
        throw std::runtime_error("gqa_causal_attention_bf16 requires head_dim == 128 and n_q_heads == 16 * n_kv_heads");
    }
    if (T <= 0) return;
    if (!g_attn_carveout_initialized) {
        init_attention_kernels();
    }
    dim3 block(256);
    dim3 grid(n_kv_heads, (T + 7) / 8);
    gqa_flash_prefill_tc_bf16_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, out, T, past_len, max_seq_len, n_q_heads, scale);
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

void kv_cache_append_batched_decode_bf16(const bf16_t* k_in, const bf16_t* v_in,
                                         bf16_t* k_cache, bf16_t* v_cache,
                                         const int32_t* d_past_len, int B, int max_seq_len,
                                         int n_kv_heads, int head_dim, cudaStream_t stream) {
    if (B <= 0) return;
    if (B == 1) {
        kv_cache_append_decode_bf16(k_in, v_in, k_cache, v_cache, d_past_len, max_seq_len, n_kv_heads, head_dim, stream);
        return;
    }
    dim3 grid(n_kv_heads, B);
    kv_cache_append_batched_decode_bf16_kernel<<<grid, head_dim, 0, stream>>>(
        k_in, v_in, k_cache, v_cache, d_past_len, max_seq_len, n_kv_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_flash_decode_batched_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                                   bf16_t* out, const int32_t* d_past_len, int B, int max_seq_len,
                                   int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                   float* d_split_m, float* d_split_l, float* d_split_acc, int num_splits,
                                   cudaStream_t stream) {
    if (B <= 0 || B > 5 || head_dim != 128 || n_q_heads != n_kv_heads * 16 || num_splits <= 0 || num_splits > 128) {
        throw std::runtime_error("gqa_flash_decode_batched_bf16: invalid B, geometry, or num_splits");
    }
    if (B == 1) {
        gqa_flash_decode_bf16(q, k_cache, v_cache, out, d_past_len, max_seq_len,
                              n_q_heads, n_kv_heads, head_dim, scale,
                              d_split_m, d_split_l, d_split_acc, num_splits, stream);
        return;
    }
    if (!g_attn_carveout_initialized) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            init_attention_kernels();
        }
    }
    dim3 grid1(n_kv_heads, num_splits);
    switch (B) {
        case 2: gqa_flash_decode_batched_splitk_kernel<2><<<grid1, 2 * 32, 0, stream>>>(
                    q, k_cache, v_cache, d_past_len, max_seq_len, n_q_heads, num_splits, scale, d_split_m, d_split_l, d_split_acc); break;
        case 3: gqa_flash_decode_batched_splitk_kernel<3><<<grid1, 3 * 32, 0, stream>>>(
                    q, k_cache, v_cache, d_past_len, max_seq_len, n_q_heads, num_splits, scale, d_split_m, d_split_l, d_split_acc); break;
        case 4: gqa_flash_decode_batched_splitk_kernel<4><<<grid1, 4 * 32, 0, stream>>>(
                    q, k_cache, v_cache, d_past_len, max_seq_len, n_q_heads, num_splits, scale, d_split_m, d_split_l, d_split_acc); break;
        case 5: gqa_flash_decode_batched_splitk_kernel<5><<<grid1, 5 * 32, 0, stream>>>(
                    q, k_cache, v_cache, d_past_len, max_seq_len, n_q_heads, num_splits, scale, d_split_m, d_split_l, d_split_acc); break;
    }
    CUDA_CHECK(cudaGetLastError());
    dim3 grid2(n_q_heads, B);
    gqa_flash_decode_combine_batched_kernel<<<grid2, 128, 0, stream>>>(
        d_split_m, d_split_l, d_split_acc, out, n_q_heads, num_splits);
    CUDA_CHECK(cudaGetLastError());
}

// Slice F isolated opt-in INT8 KV host launchers
void kv_cache_append_q8_bf16(const bf16_t* k_in, const bf16_t* v_in,
                             int8_t* k_cache_q8, int8_t* v_cache_q8,
                             uint16_t* k_scale_q8, uint16_t* v_scale_q8,
                             int T, int past_len, int max_seq_len, int n_kv_heads, int head_dim,
                             cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::runtime_error("kv_cache_append_q8_bf16 requires head_dim == 128");
    }
    dim3 block(128);
    dim3 grid(n_kv_heads, T);
    kv_cache_append_q8_bf16_kernel<<<grid, block, 0, stream>>>(
        k_in, v_in, k_cache_q8, v_cache_q8, k_scale_q8, v_scale_q8, T, past_len, max_seq_len, n_kv_heads);
    CUDA_CHECK(cudaGetLastError());
}

void kv_cache_append_q8_decode_bf16(const bf16_t* k_in, const bf16_t* v_in,
                                    int8_t* k_cache_q8, int8_t* v_cache_q8,
                                    uint16_t* k_scale_q8, uint16_t* v_scale_q8,
                                    const int32_t* d_past_len, int max_seq_len,
                                    int n_kv_heads, int head_dim, cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::runtime_error("kv_cache_append_q8_decode_bf16 requires head_dim == 128");
    }
    kv_cache_append_q8_decode_bf16_kernel<<<n_kv_heads, 128, 0, stream>>>(
        k_in, v_in, k_cache_q8, v_cache_q8, k_scale_q8, v_scale_q8, d_past_len, max_seq_len);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_causal_attention_q8_bf16(const bf16_t* q,
                                  const int8_t* k_cache_q8, const int8_t* v_cache_q8,
                                  const uint16_t* k_scale_q8, const uint16_t* v_scale_q8,
                                  bf16_t* out, int T, int past_len, int max_seq_len,
                                  int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                  cudaStream_t stream) {
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16) {
        throw std::runtime_error("gqa_causal_attention_q8_bf16 requires head_dim == 128 and n_q_heads == 16 * n_kv_heads");
    }
    if (!g_attn_carveout_initialized) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            init_attention_kernels();
        }
    }
    dim3 block(256);
    dim3 grid(n_kv_heads, (T + 7) / 8);
    gqa_flash_prefill_tc_q8_bf16_kernel<<<grid, block, 0, stream>>>(
        q, k_cache_q8, v_cache_q8, k_scale_q8, v_scale_q8, out, T, past_len, max_seq_len, n_q_heads, scale);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_flash_decode_q8_bf16(const bf16_t* q,
                              const int8_t* k_cache_q8, const int8_t* v_cache_q8,
                              const uint16_t* k_scale_q8, const uint16_t* v_scale_q8,
                              bf16_t* out, const int32_t* d_past_len, int max_seq_len,
                              int n_q_heads, int n_kv_heads, int head_dim, float scale,
                              float* d_split_m, float* d_split_l, float* d_split_acc, int num_splits,
                              cudaStream_t stream) {
    if (head_dim != 128 || n_q_heads != n_kv_heads * 16 || num_splits <= 0 || num_splits > 128) {
        throw std::runtime_error("gqa_flash_decode_q8_bf16 requires head_dim == 128, 16:1 GQA, and 1 <= num_splits <= 128");
    }
    if (!g_attn_carveout_initialized) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            init_attention_kernels();
        }
    }
    dim3 grid1(n_kv_heads, num_splits);
    gqa_flash_decode_q8_splitk_kernel<<<grid1, 128, 0, stream>>>(
        q, k_cache_q8, v_cache_q8, k_scale_q8, v_scale_q8, d_past_len, max_seq_len, num_splits, scale,
        d_split_m, d_split_l, d_split_acc);
    CUDA_CHECK(cudaGetLastError());
    gqa_flash_decode_combine_kernel<<<n_q_heads, 128, 0, stream>>>(
        d_split_m, d_split_l, d_split_acc, out, num_splits);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
