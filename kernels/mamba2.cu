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

// Causal depthwise conv1d (kernel=4, groups=6144) + bias + SiLU + 4-slot conv_state update.
// One thread per channel c in [0..conv_dim-1]; handles arbitrary T >= 1 sequentially.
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

        const float acc = bias + s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        // Match HF causal_conv1d_fn / causal_conv1d_update BF16 boundaries (conv1d -> BF16 -> SiLU -> BF16).
        const float conv_bf16 = __bfloat162float(__float2bfloat16(acc));
        xbc_out[static_cast<int64_t>(t) * conv_dim + c] = __bfloat162float(__float2bfloat16(silu_f32(conv_bf16)));
    }

    conv_state[c * 4 + 0] = s0;
    conv_state[c * 4 + 1] = s1;
    conv_state[c * 4 + 2] = s2;
    conv_state[c * 4 + 3] = s3;
}

// Unified FP32 selective state space scan (d_state == 128 = 4 * 32).
// 1 warp (32 lanes) per (head, head_dim) pair; 4 warps (128 threads) per block.
// State layout: ssm_state[(h * head_dim + p) * 128 + n], strictly FP32.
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
        const float* C_ptr = xbc_t + c_base;

        s0 = s0 * dA + x_dt * B_ptr[0 * 32 + lane];
        s1 = s1 * dA + x_dt * B_ptr[1 * 32 + lane];
        s2 = s2 * dA + x_dt * B_ptr[2 * 32 + lane];
        s3 = s3 * dA + x_dt * B_ptr[3 * 32 + lane];

        float sum = s0 * C_ptr[0 * 32 + lane]
                  + s1 * C_ptr[1 * 32 + lane]
                  + s2 * C_ptr[2 * 32 + lane]
                  + s3 * C_ptr[3 * 32 + lane];
        sum = warp_reduce_sum_m2(sum);

        if (lane == 0) {
            y_out[static_cast<int64_t>(t) * d_inner + hp] = sum + D_h * x_val;
        }
    }

    st_row[0 * 32 + lane] = s0;
    st_row[1 * 32 + lane] = s1;
    st_row[2 * 32 + lane] = s2;
    st_row[3 * 32 + lane] = s3;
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
    mamba2_conv1d_silu_k4_kernel<<<blocks, threads, 0, stream>>>(
        in_proj, conv_w, conv_b, conv_state, xbc_out, T, d_in_proj, d_inner, conv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void mamba2_ssm_scan_f32(const float* xbc, const bf16_t* in_proj,
                         const float* dt_bias, const float* ssm_a, const float* ssm_d,
                         float* ssm_state, float* y_out,
                         int T, int d_in_proj, int d_inner, int conv_dim,
                         int n_heads, int head_dim, int d_state, int n_groups,
                         cudaStream_t stream) {
    if (d_state != 128) {
        throw std::runtime_error("mamba2_ssm_scan_f32 requires d_state == 128");
    }
    const int blocks = (d_inner + 3) / 4;
    mamba2_ssm_scan_f32_d128_kernel<<<blocks, 128, 0, stream>>>(
        xbc, in_proj, dt_bias, ssm_a, ssm_d, ssm_state, y_out,
        T, d_in_proj, d_inner, conv_dim, n_heads, head_dim, n_groups);
    CUDA_CHECK(cudaGetLastError());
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
