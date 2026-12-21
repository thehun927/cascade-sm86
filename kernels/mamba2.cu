#include "kernels.h"

#include <cmath>
#include <stdexcept>

namespace cascade {
namespace kernels {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum_m2(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16_m2(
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

__device__ __forceinline__ void mma_m16n8k8_f32_tf32_m2(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t f32_to_tf32_rna(float v) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ void split_f32_to_tf32_hilo(float v, uint32_t& hi, uint32_t& lo) {
    hi = f32_to_tf32_rna(v);
    lo = f32_to_tf32_rna(v - __uint_as_float(hi));
}

// Chunkwise Tensor-Core Mamba-2 SSD Prefill Scan (sm_86 mma.m16n8k16 BF16 + mma.m16n8k8 TF32-2x, Q=32).
// Preserves:
//   - Bit-exact BF16 dt boundaries (dt_sum = bf16(dt_raw + dt_bias), dt = bf16(softplus(dt_sum))).
//   - FP64 cumulative log-decay prefix sum s_cs[32] (eliminates exponent cancellation).
//   - 100% strict FP32 inter-chunk state carry H_carry[64, 128] (kept in registers across chunks!).
//   - Exact BF16 mma.m16n8k16 for CB = C @ B^T (both already exact BF16), and 2-term TF32 (hi + lo,
//     ~21-bit effective significand, near IEEE-FP32!) for Y_off, Y_diag, and dH contractions so all
//     23 layers (including slow-decay pre-attention layers) match sequential T=1 decode to ~1e-6!
// Grid: (n_heads = 64, 2 p_halves) = 128 blocks; Block: 128 threads (4 warps); SMEM: ~37.5 KiB -> 2 blocks/SM.
__global__ void __launch_bounds__(128, 2)
mamba2_ssm_scan_tc_f32_d128_kernel(const float* __restrict__ xbc,
                                   const bf16_t* __restrict__ in_proj,
                                   const float* __restrict__ dt_bias,
                                   const float* __restrict__ ssm_a,
                                   const float* __restrict__ ssm_d,
                                   float* __restrict__ ssm_state,
                                   float* __restrict__ y_out,
                                   int T, int d_in_proj, int d_inner, int conv_dim,
                                   int n_heads, int head_dim, int n_groups) {
    static constexpr int kQ = 32;
    static constexpr int kP = 32;        // head_dim / 2 per block
    static constexpr int kN = 128;
    static constexpr int kNStrU16 = 136; // 68 u32 (0 bank conflicts)
    static constexpr int kNStrU32 = 68;
    static constexpr int kQStrU16 = 40;
    static constexpr int kHStrF32 = 132; // +4 float pad (0 bank conflicts)
    static constexpr int kQStrF32 = 36;  // +4 float pad (0 bank conflicts)

    const int h = blockIdx.x;        // 0..63
    const int p_half = blockIdx.y;   // 0..1
    const int p_base = p_half * kP;  // 0 or 32
    const int heads_per_group = n_heads / n_groups;
    const int g = h / heads_per_group;

    const int tid = threadIdx.x;     // 0..127
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;       // 0..31
    const int grp = lane >> 2;       // 0..7
    const int tig = lane & 3;        // 0..3

    const int wp = warp >> 1;        // 0..1
    const int wn = warp & 1;         // 0..1

    const float A_h = ssm_a[h];
    const float D_h = ssm_d[h];
    const float dt_b = dt_bias[h];

    const int dt_col = d_inner + conv_dim + h;
    const int b_base = d_inner + g * kN;
    const int c_base = d_inner + n_groups * kN + g * kN;
    const int hp_base = h * head_dim + p_base;

    // Load initial FP32 ssm_state[p_base..p_base+31, 0..127] directly into 32 registers/thread
    float h_reg[8][4];
    {
        const int p0 = wp * 16 + grp;
        const int p1 = p0 + 8;
        const float* st_r0 = ssm_state + static_cast<int64_t>(hp_base + p0) * kN;
        const float* st_r1 = ssm_state + static_cast<int64_t>(hp_base + p1) * kN;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n0 = wn * 64 + nt * 8 + 2 * tig;
            h_reg[nt][0] = st_r0[n0];
            h_reg[nt][1] = st_r0[n0 + 1];
            h_reg[nt][2] = st_r1[n0];
            h_reg[nt][3] = st_r1[n0 + 1];
        }
    }

    __shared__ alignas(16) uint16_t s_B[kQ][kNStrU16];
    __shared__ alignas(16) uint16_t s_C[kQ][kNStrU16];
    __shared__ alignas(16) uint16_t s_X[kQ][kQStrU16];
    __shared__ float s_dt[kQ];
    __shared__ double s_cs[kQ];
    __shared__ float s_exp_cs[kQ];
    __shared__ float s_exp_tail[kQ];

    // Phase-shared exact FP32 scratch union (16,896 B max -> ~37.5 KiB total SMEM!)
    __shared__ alignas(16) union {
        float H[kP][kHStrF32];
        struct {
            float m[kQ][kQStrF32];
            float xs[kP][kQStrF32];
        } P2;
    } su;

    for (int t0 = 0; t0 < T; t0 += kQ) {
        const int L = (T - t0 < kQ) ? (T - t0) : kQ;

        // 1. Load chunk dt, X, B, C into SMEM (exact BF16 boundaries)
        if (tid < kQ) {
            if (tid < L) {
                const float dt_raw = __bfloat162float(in_proj[static_cast<int64_t>(t0 + tid) * d_in_proj + dt_col]);
                const float dt_sum = __bfloat162float(__float2bfloat16(dt_raw + dt_b));
                s_dt[tid] = __bfloat162float(__float2bfloat16(softplus_f32(dt_sum)));
            } else {
                s_dt[tid] = 0.0f;
            }
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int t = idx >> 5;
            const int p = idx & 31;
            uint16_t bits = 0;
            if (t < L) {
                const __nv_bfloat16 bv = __float2bfloat16(xbc[static_cast<int64_t>(t0 + t) * conv_dim + hp_base + p]);
                bits = *reinterpret_cast<const uint16_t*>(&bv);
            }
            s_X[t][p] = bits;
        }
        {
            const int r_in4 = tid >> 5;
            const int c4 = (tid & 31) * 4;
            #pragma unroll
            for (int r0 = 0; r0 < kQ; r0 += 4) {
                const int t = r0 + r_in4;
                if (t < L) {
                    const float* xbc_t = xbc + static_cast<int64_t>(t0 + t) * conv_dim;
                    const float4 bv4 = *reinterpret_cast<const float4*>(xbc_t + b_base + c4);
                    const float4 cv4 = *reinterpret_cast<const float4*>(xbc_t + c_base + c4);
                    const __nv_bfloat162 b01 = __floats2bfloat162_rn(bv4.x, bv4.y);
                    const __nv_bfloat162 b23 = __floats2bfloat162_rn(bv4.z, bv4.w);
                    const __nv_bfloat162 c01 = __floats2bfloat162_rn(cv4.x, cv4.y);
                    const __nv_bfloat162 c23 = __floats2bfloat162_rn(cv4.z, cv4.w);
                    uint2 bu2, cu2;
                    bu2.x = *reinterpret_cast<const uint32_t*>(&b01);
                    bu2.y = *reinterpret_cast<const uint32_t*>(&b23);
                    cu2.x = *reinterpret_cast<const uint32_t*>(&c01);
                    cu2.y = *reinterpret_cast<const uint32_t*>(&c23);
                    *reinterpret_cast<uint2*>(&s_B[t][c4]) = bu2;
                    *reinterpret_cast<uint2*>(&s_C[t][c4]) = cu2;
                } else {
                    *reinterpret_cast<uint2*>(&s_B[t][c4]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(&s_C[t][c4]) = make_uint2(0, 0);
                }
            }
        }
        if (warp == 0) {
            double v = 0.0;
            if (lane < L) {
                const float x_da = s_dt[lane] * A_h;
                const float dA_f32 = expf(x_da);
                if (dA_f32 == 1.0f) {
                    v = 0.0;
                } else if (dA_f32 > 1e-30f) {
                    v = log(static_cast<double>(dA_f32));
                } else {
                    v = static_cast<double>(x_da);
                }
            }
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const double prev = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= off) v += prev;
            }
            s_cs[lane] = v;
            s_exp_cs[lane] = expf(static_cast<float>(v));
            const double cs_last = __shfl_sync(0xffffffffu, v, L - 1);
            s_exp_tail[lane] = (lane < L) ? (s_dt[lane] * expf(static_cast<float>(cs_last - v))) : 0.0f;
        }

        // 2. Phase 1: Stage exact FP32 H_prev[32, 128] into su.H and compute Y_off = exp(cs) * (C @ H_prev^T)
        //    using exact TF32 C (BF16 << 16) x 2-term TF32 (hi + lo) H_prev (~21-bit significand!)
        {
            const int p0 = wp * 16 + grp;
            const int p1 = p0 + 8;
            float* hr0 = &su.H[p0][0];
            float* hr1 = &su.H[p1][0];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n0 = wn * 64 + nt * 8 + 2 * tig;
                hr0[n0]     = h_reg[nt][0];
                hr0[n0 + 1] = h_reg[nt][1];
                hr1[n0]     = h_reg[nt][2];
                hr1[n0 + 1] = h_reg[nt][3];
            }
        }
        __syncthreads();

        const int wt = wp;
        const int wp_y = wn;
        float y_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        {
            const int r0 = wt * 16 + grp;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) { // k8 steps across N=128
                const int kb = ks * 8;
                const uint32_t ca0 = static_cast<uint32_t>(s_C[r0][kb + tig]) << 16;
                const uint32_t ca1 = static_cast<uint32_t>(s_C[r1][kb + tig]) << 16;
                const uint32_t ca2 = static_cast<uint32_t>(s_C[r0][kb + tig + 4]) << 16;
                const uint32_t ca3 = static_cast<uint32_t>(s_C[r1][kb + tig + 4]) << 16;
                #pragma unroll
                for (int pn = 0; pn < 2; ++pn) {
                    const int p_row = wp_y * 16 + pn * 8 + grp;
                    uint32_t h0_hi, h0_lo, h1_hi, h1_lo;
                    split_f32_to_tf32_hilo(su.H[p_row][kb + tig], h0_hi, h0_lo);
                    split_f32_to_tf32_hilo(su.H[p_row][kb + tig + 4], h1_hi, h1_lo);
                    mma_m16n8k8_f32_tf32_m2(
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3],
                        ca0, ca1, ca2, ca3, h0_hi, h1_hi,
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3]);
                    mma_m16n8k8_f32_tf32_m2(
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3],
                        ca0, ca1, ca2, ca3, h0_lo, h1_lo,
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3]);
                }
            }
            const float e0 = s_exp_cs[r0];
            const float e1 = s_exp_cs[r1];
            #pragma unroll
            for (int pn = 0; pn < 2; ++pn) {
                y_acc[pn][0] *= e0;
                y_acc[pn][1] *= e0;
                y_acc[pn][2] *= e1;
                y_acc[pn][3] *= e1;
            }
        }
        __syncthreads();

        // 3. Phase 2a: CB[32, 32] = C @ B^T (exact BF16 mma.m16n8k16) -> FP32 su.P2.m & su.P2.xs
        {
            const uint32_t* sC_u32 = reinterpret_cast<const uint32_t*>(&s_C[0][0]);
            const uint32_t* sB_u32 = reinterpret_cast<const uint32_t*>(&s_B[0][0]);
            const int r0 = wt * 16 + grp;
            const int r1 = r0 + 8;
            float cb[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kb = ks * 8;
                const uint32_t ca0 = sC_u32[r0 * kNStrU32 + kb + tig];
                const uint32_t ca1 = sC_u32[r1 * kNStrU32 + kb + tig];
                const uint32_t ca2 = sC_u32[r0 * kNStrU32 + kb + tig + 4];
                const uint32_t ca3 = sC_u32[r1 * kNStrU32 + kb + tig + 4];
                #pragma unroll
                for (int sn = 0; sn < 2; ++sn) {
                    const int s_row = wn * 16 + sn * 8 + grp;
                    const uint32_t bb0 = sB_u32[s_row * kNStrU32 + kb + tig];
                    const uint32_t bb1 = sB_u32[s_row * kNStrU32 + kb + tig + 4];
                    mma_m16n8k16_f32_bf16_m2(
                        cb[sn][0], cb[sn][1], cb[sn][2], cb[sn][3],
                        ca0, ca1, ca2, ca3, bb0, bb1,
                        cb[sn][0], cb[sn][1], cb[sn][2], cb[sn][3]);
                }
            }
            const double cs_r0 = s_cs[r0];
            const double cs_r1 = s_cs[r1];
            #pragma unroll
            for (int sn = 0; sn < 2; ++sn) {
                const int s0 = wn * 16 + sn * 8 + 2 * tig;
                const int s1 = s0 + 1;
                su.P2.m[r0][s0] = (s0 <= r0 && r0 < L) ? (expf(static_cast<float>(cs_r0 - s_cs[s0])) * s_dt[s0] * cb[sn][0]) : 0.0f;
                su.P2.m[r0][s1] = (s1 <= r0 && r0 < L) ? (expf(static_cast<float>(cs_r0 - s_cs[s1])) * s_dt[s1] * cb[sn][1]) : 0.0f;
                su.P2.m[r1][s0] = (s0 <= r1 && r1 < L) ? (expf(static_cast<float>(cs_r1 - s_cs[s0])) * s_dt[s0] * cb[sn][2]) : 0.0f;
                su.P2.m[r1][s1] = (s1 <= r1 && r1 < L) ? (expf(static_cast<float>(cs_r1 - s_cs[s1])) * s_dt[s1] * cb[sn][3]) : 0.0f;
            }
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int p = idx >> 5;
            const int s = idx & 31;
            const __nv_bfloat16 xv = *reinterpret_cast<const __nv_bfloat16*>(&s_X[s][p]);
            su.P2.xs[p][s] = __bfloat162float(xv) * s_exp_tail[s];
        }
        __syncthreads();

        // 4. Phase 2b: Y_diag = M @ X (2-term TF32 M x exact TF32 X) -> store y_out + D*x!
        {
            const int r0 = wt * 16 + grp;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) { // k8 steps across Q=32
                const int kb = ks * 8;
                uint32_t mh0, ml0, mh1, ml1, mh2, ml2, mh3, ml3;
                split_f32_to_tf32_hilo(su.P2.m[r0][kb + tig], mh0, ml0);
                split_f32_to_tf32_hilo(su.P2.m[r1][kb + tig], mh1, ml1);
                split_f32_to_tf32_hilo(su.P2.m[r0][kb + tig + 4], mh2, ml2);
                split_f32_to_tf32_hilo(su.P2.m[r1][kb + tig + 4], mh3, ml3);
                #pragma unroll
                for (int pn = 0; pn < 2; ++pn) {
                    const int p_col = wp_y * 16 + pn * 8 + grp;
                    const uint32_t xb0 = static_cast<uint32_t>(s_X[kb + tig][p_col]) << 16;
                    const uint32_t xb1 = static_cast<uint32_t>(s_X[kb + tig + 4][p_col]) << 16;
                    mma_m16n8k8_f32_tf32_m2(
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3],
                        mh0, mh1, mh2, mh3, xb0, xb1,
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3]);
                    mma_m16n8k8_f32_tf32_m2(
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3],
                        ml0, ml1, ml2, ml3, xb0, xb1,
                        y_acc[pn][0], y_acc[pn][1], y_acc[pn][2], y_acc[pn][3]);
                }
            }
            #pragma unroll
            for (int pn = 0; pn < 2; ++pn) {
                const int c0 = wp_y * 16 + pn * 8 + 2 * tig;
                const int c1 = c0 + 1;
                if (r0 < L) {
                    const float x00 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&s_X[r0][c0]));
                    const float x01 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&s_X[r0][c1]));
                    float* dst0 = y_out + static_cast<int64_t>(t0 + r0) * d_inner + hp_base;
                    dst0[c0] = y_acc[pn][0] + D_h * x00;
                    dst0[c1] = y_acc[pn][1] + D_h * x01;
                }
                if (r1 < L) {
                    const float x10 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&s_X[r1][c0]));
                    const float x11 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&s_X[r1][c1]));
                    float* dst1 = y_out + static_cast<int64_t>(t0 + r1) * d_inner + hp_base;
                    dst1[c0] = y_acc[pn][2] + D_h * x10;
                    dst1[c1] = y_acc[pn][3] + D_h * x11;
                }
            }
        }

        // 5. Phase 2c: Strict FP32 inter-chunk state carry H_carry = fmaf(H_carry, chunk_decay, dH)!
        // CRITICAL sm_86 INVARIANT: mma.sync.aligned truncates (RZ) its C accumulator! Never pass persistent
        // h_reg directly as C into mma (causes systematic -7e-7/chunk RZ shrinkage on slow-decay heads!).
        // Accumulate dH into zero-initialized local dh[4], then update h_reg with IEEE-754 RN fmaf().
        {
            const float chunk_decay = s_exp_cs[L - 1];
            const int p0 = wp * 16 + grp;
            const int p1 = p0 + 8;
            uint32_t xh[4][4], xl[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kb = ks * 8;
                split_f32_to_tf32_hilo(su.P2.xs[p0][kb + tig], xh[ks][0], xl[ks][0]);
                split_f32_to_tf32_hilo(su.P2.xs[p1][kb + tig], xh[ks][1], xl[ks][1]);
                split_f32_to_tf32_hilo(su.P2.xs[p0][kb + tig + 4], xh[ks][2], xl[ks][2]);
                split_f32_to_tf32_hilo(su.P2.xs[p1][kb + tig + 4], xh[ks][3], xl[ks][3]);
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f;
                const int n_col = wn * 64 + nt * 8 + grp;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kb = ks * 8;
                    const uint32_t bb0 = static_cast<uint32_t>(s_B[kb + tig][n_col]) << 16;
                    const uint32_t bb1 = static_cast<uint32_t>(s_B[kb + tig + 4][n_col]) << 16;
                    mma_m16n8k8_f32_tf32_m2(
                        dh0, dh1, dh2, dh3,
                        xh[ks][0], xh[ks][1], xh[ks][2], xh[ks][3], bb0, bb1,
                        dh0, dh1, dh2, dh3);
                    mma_m16n8k8_f32_tf32_m2(
                        dh0, dh1, dh2, dh3,
                        xl[ks][0], xl[ks][1], xl[ks][2], xl[ks][3], bb0, bb1,
                        dh0, dh1, dh2, dh3);
                }
                h_reg[nt][0] = fmaf(h_reg[nt][0], chunk_decay, dh0);
                h_reg[nt][1] = fmaf(h_reg[nt][1], chunk_decay, dh1);
                h_reg[nt][2] = fmaf(h_reg[nt][2], chunk_decay, dh2);
                h_reg[nt][3] = fmaf(h_reg[nt][3], chunk_decay, dh3);
            }
        }
        __syncthreads();
    }

    // Store final FP32 ssm_state back to global memory
    {
        const int p0 = wp * 16 + grp;
        const int p1 = p0 + 8;
        float* st_r0 = ssm_state + static_cast<int64_t>(hp_base + p0) * kN;
        float* st_r1 = ssm_state + static_cast<int64_t>(hp_base + p1) * kN;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n0 = wn * 64 + nt * 8 + 2 * tig;
            st_r0[n0]     = h_reg[nt][0];
            st_r0[n0 + 1] = h_reg[nt][1];
            st_r1[n0]     = h_reg[nt][2];
            st_r1[n0 + 1] = h_reg[nt][3];
        }
    }
}

// Causal depthwise conv1d (kernel=4, groups=6144) + bias + SiLU + 4-slot conv_state update.
// One thread per channel c in [0..conv_dim-1]; handles arbitrary T >= 1 sequentially.
// Template WRITE_STATE=false supports read-only speculative verify (Slice E, 0-ULP ReplaySSM, iamwavecut/ninfer-all).
template <bool WRITE_STATE = true, bool WRITE_Y = true>
__global__ void mamba2_conv1d_silu_k4_kernel(const bf16_t* __restrict__ in_proj,
                                             const float* __restrict__ conv_w,
                                             const float* __restrict__ conv_b,
                                             float* __restrict__ conv_state,
                                             float* __restrict__ xbc_out,
                                             int T, int d_in_proj, int d_inner, int conv_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    const float bias = conv_b[c];

    float s0 = conv_state[c * 4 + 0];
    float s1 = conv_state[c * 4 + 1];
    float s2 = conv_state[c * 4 + 2];
    float s3 = conv_state[c * 4 + 3];

    for (int t = 0; t < T; ++t) {
        const float x_new = __bfloat162float(in_proj[static_cast<int64_t>(t) * d_in_proj + d_inner + c]);
        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = x_new;

        if constexpr (WRITE_Y) {
            const float acc = bias + s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            // Match HF causal_conv1d_fn / causal_conv1d_update BF16 boundaries (conv1d -> BF16 -> SiLU -> BF16).
            const float conv_bf16 = __bfloat162float(__float2bfloat16(acc));
            xbc_out[static_cast<int64_t>(t) * conv_dim + c] = __bfloat162float(__float2bfloat16(silu_f32(conv_bf16)));
        }
    }

    if constexpr (WRITE_STATE) {
        conv_state[c * 4 + 0] = s0;
        conv_state[c * 4 + 1] = s1;
        conv_state[c * 4 + 2] = s2;
        conv_state[c * 4 + 3] = s3;
    }
}

// Unified FP32 selective state space scan (d_state == 128 = 4 * 32).
// 1 warp (32 lanes) per (head, head_dim) pair; 4 warps (128 threads) per block.
// State layout: ssm_state[(h * head_dim + p) * 128 + n], strictly FP32.
// Template WRITE_STATE=false supports read-only verify; WRITE_Y=false supports zero-copy ReplaySSM commit.
template <bool WRITE_STATE = true, bool WRITE_Y = true>
__global__ void mamba2_ssm_scan_f32_d128_kernel(const float* __restrict__ xbc,
                                                const bf16_t* __restrict__ in_proj,
                                                const float* __restrict__ dt_bias,
                                                const float* __restrict__ ssm_a,
                                                const float* __restrict__ ssm_d,
                                                float* __restrict__ ssm_state,
                                                float* __restrict__ y_out,
                                                int T, int d_in_proj, int d_inner, int conv_dim,
                                                int n_heads, int head_dim, int n_groups) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hp = blockIdx.x * 4 + warp_in_blk; // 0 .. d_inner-1
    if (hp >= d_inner) return;

    const int h = hp / head_dim;
    const int heads_per_group = n_heads / n_groups;
    const int g = h / heads_per_group;

    const float A_h = ssm_a[h];
    const float D_h = ssm_d[h];
    const float dt_b = dt_bias[h];

    float* st_row = ssm_state + static_cast<int64_t>(hp) * 128;
    float s0 = st_row[0 * 32 + lane];
    float s1 = st_row[1 * 32 + lane];
    float s2 = st_row[2 * 32 + lane];
    float s3 = st_row[3 * 32 + lane];

    const int dt_col = d_inner + conv_dim + h;
    const int b_base = d_inner + g * 128;
    const int c_base = d_inner + n_groups * 128 + g * 128;

    for (int t = 0; t < T; ++t) {
        const float dt_raw = __bfloat162float(in_proj[static_cast<int64_t>(t) * d_in_proj + dt_col]);
        // Match HF mamba2_chunk_scan / mamba2_selective_state_update BF16 dt+bias -> softplus -> BF16.
        const float dt_sum = __bfloat162float(__float2bfloat16(dt_raw + dt_b));
        const float dt = __bfloat162float(__float2bfloat16(softplus_f32(dt_sum)));
        const float dA = expf(dt * A_h);

        const float* xbc_t = xbc + static_cast<int64_t>(t) * conv_dim;
        const float x_val = xbc_t[hp];
        const float x_dt = x_val * dt;

        const float* B_ptr = xbc_t + b_base;

        s0 = s0 * dA + x_dt * B_ptr[0 * 32 + lane];
        s1 = s1 * dA + x_dt * B_ptr[1 * 32 + lane];
        s2 = s2 * dA + x_dt * B_ptr[2 * 32 + lane];
        s3 = s3 * dA + x_dt * B_ptr[3 * 32 + lane];

        if constexpr (WRITE_Y) {
            const float* C_ptr = xbc_t + c_base;
            float sum = s0 * C_ptr[0 * 32 + lane]
                      + s1 * C_ptr[1 * 32 + lane]
                      + s2 * C_ptr[2 * 32 + lane]
                      + s3 * C_ptr[3 * 32 + lane];
            sum = warp_reduce_sum_m2(sum);

            if (lane == 0) {
                y_out[static_cast<int64_t>(t) * d_inner + hp] = sum + D_h * x_val;
            }
        }
    }

    if constexpr (WRITE_STATE) {
        st_row[0 * 32 + lane] = s0;
        st_row[1 * 32 + lane] = s1;
        st_row[2 * 32 + lane] = s2;
        st_row[3 * 32 + lane] = s3;
    }
}

// NemotronHRMSNormGated (norm_before_gate = False):
//   y_gated = y * silu(z)  (in FP32)
//   RMSNorm independently per group of size (d_inner / n_groups = 512)
//   multiply by norm_w and cast to BF16.
__global__ void mamba2_gated_group_rmsnorm_kernel(const float* __restrict__ y_in,
                                                  const bf16_t* __restrict__ in_proj,
                                                  const float* __restrict__ norm_w,
                                                  bf16_t* __restrict__ out,
                                                  int d_in_proj, int d_inner, int group_size, float eps) {
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int base = g * group_size;
    const float* y_row = y_in + static_cast<int64_t>(t) * d_inner + base;
    const bf16_t* z_row = in_proj + static_cast<int64_t>(t) * d_in_proj + base;
    const float* w_row = norm_w + base;
    bf16_t* out_row = out + static_cast<int64_t>(t) * d_inner + base;

    // Cache gated values in shared memory (group_size == 512 floats = 2 KiB)
    __shared__ float s_yg[512];
    __shared__ float warp_sums[8];
    __shared__ float s_inv_rms;

    float sq = 0.0f;
    for (int j = tid; j < group_size; j += blockDim.x) {
        const float z_val = __bfloat162float(z_row[j]);
        const float yg = y_row[j] * silu_f32(z_val);
        s_yg[j] = yg;
        sq += yg * yg;
    }
    sq = warp_reduce_sum_m2(sq);
    if (lane == 0) {
        warp_sums[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum_m2(total);
        if (lane == 0) {
            s_inv_rms = rsqrtf(total / static_cast<float>(group_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int j = tid; j < group_size; j += blockDim.x) {
        out_row[j] = __float2bfloat16(w_row[j] * (s_yg[j] * inv_rms));
    }
}

} // namespace

void mamba2_conv1d_silu(const bf16_t* in_proj, const float* conv_w, const float* conv_b,
                        float* conv_state, float* xbc_out,
                        int T, int d_in_proj, int d_inner, int conv_dim, int conv_kernel,
                        cudaStream_t stream) {
    if (conv_kernel != 4) {
        throw std::runtime_error("mamba2_conv1d_silu requires conv_kernel == 4");
    }
    const int threads = 256;
    const int blocks = (conv_dim + threads - 1) / threads;
    mamba2_conv1d_silu_k4_kernel<true, true><<<blocks, threads, 0, stream>>>(
        in_proj, conv_w, conv_b, conv_state, xbc_out, T, d_in_proj, d_inner, conv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void mamba2_conv1d_silu_ro(const bf16_t* in_proj, const float* conv_w, const float* conv_b,
                           const float* conv_state, float* xbc_out,
                           int T, int d_in_proj, int d_inner, int conv_dim, int conv_kernel,
                           cudaStream_t stream) {
    if (conv_kernel != 4) {
        throw std::runtime_error("mamba2_conv1d_silu_ro requires conv_kernel == 4");
    }
    const int threads = 256;
    const int blocks = (conv_dim + threads - 1) / threads;
    mamba2_conv1d_silu_k4_kernel<false, true><<<blocks, threads, 0, stream>>>(
        in_proj, conv_w, conv_b, const_cast<float*>(conv_state), xbc_out, T, d_in_proj, d_inner, conv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void init_mamba_kernels() {
    static bool done = false;
    if (done) return;
    CUDA_CHECK(cudaFuncSetAttribute(mamba2_ssm_scan_tc_f32_d128_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    done = true;
}

void mamba2_ssm_scan_seq_f32(const float* xbc, const bf16_t* in_proj,
                             const float* dt_bias, const float* ssm_a, const float* ssm_d,
                             float* ssm_state, float* y_out,
                             int T, int d_in_proj, int d_inner, int conv_dim,
                             int n_heads, int head_dim, int d_state, int n_groups,
                             cudaStream_t stream) {
    if (d_state != 128) {
        throw std::runtime_error("mamba2_ssm_scan_seq_f32 requires d_state == 128");
    }
    const int blocks = (d_inner + 3) / 4;
    mamba2_ssm_scan_f32_d128_kernel<true, true><<<blocks, 128, 0, stream>>>(
        xbc, in_proj, dt_bias, ssm_a, ssm_d, ssm_state, y_out,
        T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, n_groups);
    CUDA_CHECK(cudaGetLastError());
}

void mamba2_ssm_scan_seq_ro_f32(const float* xbc, const bf16_t* in_proj,
                                const float* dt_bias, const float* ssm_a, const float* ssm_d,
                                const float* ssm_state, float* y_out,
                                int T, int d_in_proj, int d_inner, int conv_dim,
                                int n_heads, int head_dim, int d_state, int n_groups,
                                cudaStream_t stream) {
    if (d_state != 128) {
        throw std::runtime_error("mamba2_ssm_scan_seq_ro_f32 requires d_state == 128");
    }
    const int blocks = (d_inner + 3) / 4;
    mamba2_ssm_scan_f32_d128_kernel<false, true><<<blocks, 128, 0, stream>>>(
        xbc, in_proj, dt_bias, ssm_a, ssm_d, const_cast<float*>(ssm_state), y_out,
        T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, n_groups);
    CUDA_CHECK(cudaGetLastError());
}

void mamba2_ssm_scan_commit_f32(const float* xbc, const bf16_t* in_proj,
                                const float* dt_bias, const float* ssm_a, const float* ssm_d,
                                float* ssm_state,
                                int T, int d_in_proj, int d_inner, int conv_dim,
                                int n_heads, int head_dim, int d_state, int n_groups,
                                cudaStream_t stream) {
    if (d_state != 128) {
        throw std::runtime_error("mamba2_ssm_scan_commit_f32 requires d_state == 128");
    }
    const int blocks = (d_inner + 3) / 4;
    mamba2_ssm_scan_f32_d128_kernel<true, false><<<blocks, 128, 0, stream>>>(
        xbc, in_proj, dt_bias, ssm_a, ssm_d, ssm_state, nullptr,
        T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, n_groups);
    CUDA_CHECK(cudaGetLastError());
}

void mamba2_ssm_scan_tc_f32(const float* xbc, const bf16_t* in_proj,
                            const float* dt_bias, const float* ssm_a, const float* ssm_d,
                            float* ssm_state, float* y_out,
                            int T, int d_in_proj, int d_inner, int conv_dim,
                            int n_heads, int head_dim, int d_state, int n_groups,
                            cudaStream_t stream) {
    if (d_state != 128 || head_dim != 64 || (n_heads % n_groups) != 0) {
        throw std::runtime_error("mamba2_ssm_scan_tc_f32 requires d_state==128, head_dim==64");
    }
    init_mamba_kernels();
    dim3 grid(n_heads, 2);
    mamba2_ssm_scan_tc_f32_d128_kernel<<<grid, 128, 0, stream>>>(
        xbc, in_proj, dt_bias, ssm_a, ssm_d, ssm_state, y_out,
        T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, n_groups);
    CUDA_CHECK(cudaGetLastError());
}

void mamba2_ssm_scan_f32(const float* xbc, const bf16_t* in_proj,
                         const float* dt_bias, const float* ssm_a, const float* ssm_d,
                         float* ssm_state, float* y_out,
                         int T, int d_in_proj, int d_inner, int conv_dim,
                         int n_heads, int head_dim, int d_state, int n_groups,
                         cudaStream_t stream) {
    if (T >= 32 && d_state == 128 && head_dim == 64 && (n_heads % n_groups) == 0) {
        mamba2_ssm_scan_tc_f32(xbc, in_proj, dt_bias, ssm_a, ssm_d, ssm_state, y_out,
                               T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, d_state, n_groups, stream);
        return;
    }
    mamba2_ssm_scan_seq_f32(xbc, in_proj, dt_bias, ssm_a, ssm_d, ssm_state, y_out,
                            T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, d_state, n_groups, stream);
}

void mamba2_gated_group_rmsnorm(const float* y_in, const bf16_t* in_proj, const float* norm_w,
                                bf16_t* out, int T, int d_in_proj, int d_inner, int n_groups, float eps,
                                cudaStream_t stream) {
    const int group_size = d_inner / n_groups;
    if (group_size > 512) {
        throw std::runtime_error("mamba2_gated_group_rmsnorm: group_size > 512 not supported");
    }
    dim3 grid(n_groups, T);
    mamba2_gated_group_rmsnorm_kernel<<<grid, 256, 0, stream>>>(
        y_in, in_proj, norm_w, out, d_in_proj, d_inner, group_size, eps);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
