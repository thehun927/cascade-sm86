#include "kernels.h"

#include <stdexcept>

namespace cascade {
namespace kernels {

namespace {

__device__ __forceinline__ float dot_u4_bf16(uint4 x4, uint4 w4) {
    float s = 0.0f;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x4);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(xb[i]);
        const float2 wf = __bfloat1622float2(wb[i]);
        s = fmaf(xf.x, wf.x, s);
        s = fmaf(xf.y, wf.y, s);
    }
    return s;
}

// Coalesced sm_86 BF16 GEMV (T == 1, strict FP32 accumulation, 0 Split-K BF16 reduction):
//   Y[N] = X[K] @ W[N, K]^T (optional fused BF16 relu2, optional fused residual add, optional FP32 output).
//   8 warps/block x 2 rows/warp = 16 rows/block; s_x stored as uint4 (8 BF16s) -> 0 bank conflicts on LDS.128!
template <int WARPS_PER_BLOCK, bool FUSE_RELU2, bool FUSE_RESIDUAL, bool OUT_F32>
__global__ void gemv_bf16_sm86_kernel(const bf16_t* __restrict__ x,
                                      const bf16_t* __restrict__ w,
                                      const bf16_t* __restrict__ residual,
                                      void* __restrict__ y_out,
                                      int N, int K_vec8) {
    extern __shared__ uint4 s_x_u4[]; // [K_vec8]
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < K_vec8; i += blockDim.x) {
        s_x_u4[i] = __ldg(x_u4 + i);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has_r1 = (row1 < N);

    const uint4* w_r0 = reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row0) * K_vec8;
    const uint4* w_r1 = has_r1 ? (w_r0 + K_vec8) : w_r0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int k = lane; k < K_vec8; k += 32) {
        const uint4 xv = s_x_u4[k];
        const uint4 w0 = __ldg(w_r0 + k);
        const uint4 w1 = __ldg(w_r1 + k);
        acc0 += dot_u4_bf16(xv, w0);
        acc1 += dot_u4_bf16(xv, w1);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }

    if (lane == 0) {
        auto write_row = [&](int r, float val) {
            if constexpr (OUT_F32) {
                static_cast<float*>(y_out)[r] = val;
            } else {
                bf16_t* yb = static_cast<bf16_t*>(y_out);
                if constexpr (FUSE_RELU2) {
                    const float bf = __bfloat162float(__float2bfloat16(val));
                    yb[r] = __float2bfloat16((bf > 0.0f) ? (bf * bf) : 0.0f);
                } else if constexpr (FUSE_RESIDUAL) {
                    const float bf = __bfloat162float(__float2bfloat16(val));
                    const float res = __bfloat162float(residual[r]);
                    yb[r] = __float2bfloat16(res + bf);
                } else {
                    yb[r] = __float2bfloat16(val);
                }
            }
        };
        write_row(row0, acc0);
        if (has_r1) write_row(row1, acc1);
    }
}

// Fused BF16-input x FP32-weight -> FP32-output GEMV for T == 1 MoE router (eliminates cast_bf16_to_f32 + cublasSgemm).
// Grid: (N / 4) = 32 blocks (for N=128), 4 warps/block = 1 warp/row, coalesced float4 LDG.E.128 on W_f32!
__global__ void gemv_bf16_f32w_to_f32_kernel(const bf16_t* __restrict__ x_bf16,
                                             const float* __restrict__ w_f32,
                                             float* __restrict__ y_f32,
                                             int N, int K) {
    extern __shared__ float s_x[]; // [K]
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        s_x[i] = __bfloat162float(x_bf16[i]);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<int64_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(s_x);

    float acc = 0.0f;
    for (int k = lane; k < K4; k += 32) {
        const float4 xv = x4[k];
        const float4 wv = __ldg(w4 + k);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y_f32[row] = acc;
    }
}

// Slice E: Batched B<=5 BF16 GEMV reading W ONCE across B rows with IDENTICAL per-row FP32 reduction order to T=1.
template <int WARPS_PER_BLOCK, int B, bool FUSE_RELU2, bool FUSE_RESIDUAL, bool OUT_F32>
__global__ void gemv_bf16_batched_sm86_kernel(const bf16_t* __restrict__ x,
                                              const bf16_t* __restrict__ w,
                                              const bf16_t* __restrict__ residual,
                                              void* __restrict__ y_out,
                                              int N, int K_vec8) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const uint4* w_r = reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row) * K_vec8;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    for (int k = lane; k < K_vec8; k += 32) {
        const uint4 wv = __ldg(w_r + k);
        #pragma unroll
        for (int m = 0; m < B; ++m) {
            const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * K_vec8 + k);
            acc[m] += dot_u4_bf16(xv, wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < B; ++m) {
            const int64_t idx = static_cast<int64_t>(m) * N + row;
            if constexpr (OUT_F32) {
                static_cast<float*>(y_out)[idx] = acc[m];
            } else {
                bf16_t* yb = static_cast<bf16_t*>(y_out);
                if constexpr (FUSE_RELU2) {
                    const float bf = __bfloat162float(__float2bfloat16(acc[m]));
                    yb[idx] = __float2bfloat16((bf > 0.0f) ? (bf * bf) : 0.0f);
                } else if constexpr (FUSE_RESIDUAL) {
                    const float bf = __bfloat162float(__float2bfloat16(acc[m]));
                    const float res = __bfloat162float(residual[idx]);
                    yb[idx] = __float2bfloat16(res + bf);
                } else {
                    yb[idx] = __float2bfloat16(acc[m]);
                }
            }
        }
    }
}

// Slice E: Batched B<=5 MoE router (BF16 x FP32 -> FP32) reading W_f32 ONCE with 0-ULP T=1 reduction order.
template <int B>
__global__ void gemv_bf16_f32w_to_f32_batched_kernel(const bf16_t* __restrict__ x_bf16,
                                                     const float* __restrict__ w_f32,
                                                     float* __restrict__ y_f32,
                                                     int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<int64_t>(row) * K);
    const uint2* x_u2 = reinterpret_cast<const uint2*>(x_bf16);

    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    for (int k = lane; k < K4; k += 32) {
        const float4 wv = __ldg(w4 + k);
        #pragma unroll
        for (int m = 0; m < B; ++m) {
            const uint2 raw = __ldg(x_u2 + static_cast<int64_t>(m) * K4 + k);
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            acc[m] = fmaf(f01.x, wv.x, acc[m]);
            acc[m] = fmaf(f01.y, wv.y, acc[m]);
            acc[m] = fmaf(f23.x, wv.z, acc[m]);
            acc[m] = fmaf(f23.y, wv.w, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], offset);
        }
        if (lane == 0) {
            y_f32[static_cast<int64_t>(m) * N + row] = acc[m];
        }
    }
}

} // namespace

__global__ void scaffold_ping_kernel(int* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = 86;
    }
}

int scaffold_ping() {
    int* d_out = nullptr;
    int h_out = 0;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
    scaffold_ping_kernel<<<1, 1>>>(d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    return h_out;
}

// Row-major Y[T, N] = X[T, K] @ W[N, K]^T
void linear_bf16(cublasHandle_t handle, const bf16_t* x, const bf16_t* w, bf16_t* y, int T, int N, int K) {
    linear_bf16_ldc(handle, x, w, y, T, N, K, N);
}

void linear_bf16_ldc(cublasHandle_t handle, const bf16_t* x, const bf16_t* w, bf16_t* y, int T, int N, int K, int ldc) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, T, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "linear_bf16_ldc FAILED: st=%d T=%d N=%d K=%d ldc=%d x=%p w=%p y=%p\n",
                     static_cast<int>(st), T, N, K, ldc, static_cast<const void*>(x), static_cast<const void*>(w), static_cast<void*>(y));
        CUBLAS_CHECK(st);
    }
}

// Row-major Y_f32[T, N] = X_bf16[T, K] @ W_bf16[N, K]^T (FP32 output for LM head)
void linear_bf16_to_f32(cublasHandle_t handle, const bf16_t* x, const bf16_t* w, float* y, int T, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, T, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));
}

// Row-major Y_f32[T, N] = X_f32[T, K] @ W_f32[N, K]^T (exact FP32 for MoE router)
void linear_f32(cublasHandle_t handle, const float* x, const float* w, float* y, int T, int N, int K) {
    linear_f32_ldc(handle, x, w, y, T, N, K, N);
}

void linear_f32_ldc(cublasHandle_t handle, const float* x, const float* w, float* y, int T, int N, int K, int ldc) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, T, K,
        &alpha,
        w, K,
        x, K,
        &beta,
        y, ldc));
}

void gemv_bf16_sm86(const bf16_t* x, const bf16_t* w, bf16_t* y, int N, int K,
                    bool fuse_relu2, const bf16_t* residual, cudaStream_t stream) {
    if ((K % 8) != 0) {
        throw std::runtime_error("gemv_bf16_sm86 requires K % 8 == 0");
    }
    constexpr int kWarps = 8;
    constexpr int kRows = kWarps * 2;
    const int K_vec8 = K >> 3;
    const size_t smem = static_cast<size_t>(K_vec8) * sizeof(uint4);
    const int grid = (N + kRows - 1) / kRows;
    if (fuse_relu2) {
        gemv_bf16_sm86_kernel<kWarps, true, false, false><<<grid, kWarps * 32, smem, stream>>>(x, w, nullptr, y, N, K_vec8);
    } else if (residual != nullptr) {
        gemv_bf16_sm86_kernel<kWarps, false, true, false><<<grid, kWarps * 32, smem, stream>>>(x, w, residual, y, N, K_vec8);
    } else {
        gemv_bf16_sm86_kernel<kWarps, false, false, false><<<grid, kWarps * 32, smem, stream>>>(x, w, nullptr, y, N, K_vec8);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_to_f32_sm86(const bf16_t* x, const bf16_t* w, float* y, int N, int K, cudaStream_t stream) {
    if ((K % 8) != 0) {
        throw std::runtime_error("gemv_bf16_to_f32_sm86 requires K % 8 == 0");
    }
    constexpr int kWarps = 8;
    constexpr int kRows = kWarps * 2;
    const int K_vec8 = K >> 3;
    const size_t smem = static_cast<size_t>(K_vec8) * sizeof(uint4);
    const int grid = (N + kRows - 1) / kRows;
    gemv_bf16_sm86_kernel<kWarps, false, false, true><<<grid, kWarps * 32, smem, stream>>>(x, w, nullptr, y, N, K_vec8);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_f32w_to_f32_sm86(const bf16_t* x_bf16, const float* w_f32, float* y_f32,
                                int N, int K, cudaStream_t stream) {
    if ((K % 4) != 0) {
        throw std::runtime_error("gemv_bf16_f32w_to_f32_sm86 requires K % 4 == 0");
    }
    const int grid = (N + 3) / 4;
    const size_t smem = static_cast<size_t>(K) * sizeof(float);
    gemv_bf16_f32w_to_f32_kernel<<<grid, 128, smem, stream>>>(x_bf16, w_f32, y_f32, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_batched_sm86(const bf16_t* x, const bf16_t* w, bf16_t* y, int B, int N, int K,
                            bool fuse_relu2, const bf16_t* residual, cudaStream_t stream) {
    if (B <= 0 || B > 5 || (K % 8) != 0) {
        throw std::runtime_error("gemv_bf16_batched_sm86: invalid B or K");
    }
    if (B == 1) {
        gemv_bf16_sm86(x, w, y, N, K, fuse_relu2, residual, stream);
        return;
    }
    constexpr int kWarps = 4;
    const int K_vec8 = K >> 3;
    const int grid = (N + kWarps - 1) / kWarps;
    auto dispatch = [&](auto tag) {
        constexpr int kB = decltype(tag)::value;
        if (fuse_relu2) {
            gemv_bf16_batched_sm86_kernel<kWarps, kB, true, false, false><<<grid, kWarps * 32, 0, stream>>>(x, w, nullptr, y, N, K_vec8);
        } else if (residual != nullptr) {
            gemv_bf16_batched_sm86_kernel<kWarps, kB, false, true, false><<<grid, kWarps * 32, 0, stream>>>(x, w, residual, y, N, K_vec8);
        } else {
            gemv_bf16_batched_sm86_kernel<kWarps, kB, false, false, false><<<grid, kWarps * 32, 0, stream>>>(x, w, nullptr, y, N, K_vec8);
        }
    };
    switch (B) {
        case 2: dispatch(std::integral_constant<int, 2>{}); break;
        case 3: dispatch(std::integral_constant<int, 3>{}); break;
        case 4: dispatch(std::integral_constant<int, 4>{}); break;
        case 5: dispatch(std::integral_constant<int, 5>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_to_f32_batched_sm86(const bf16_t* x, const bf16_t* w, float* y, int B, int N, int K,
                                   cudaStream_t stream) {
    if (B <= 0 || B > 5 || (K % 8) != 0) {
        throw std::runtime_error("gemv_bf16_to_f32_batched_sm86: invalid B or K");
    }
    if (B == 1) {
        gemv_bf16_to_f32_sm86(x, w, y, N, K, stream);
        return;
    }
    constexpr int kWarps = 4;
    const int K_vec8 = K >> 3;
    const int grid = (N + kWarps - 1) / kWarps;
    switch (B) {
        case 2: gemv_bf16_batched_sm86_kernel<kWarps, 2, false, false, true><<<grid, kWarps * 32, 0, stream>>>(x, w, nullptr, y, N, K_vec8); break;
        case 3: gemv_bf16_batched_sm86_kernel<kWarps, 3, false, false, true><<<grid, kWarps * 32, 0, stream>>>(x, w, nullptr, y, N, K_vec8); break;
        case 4: gemv_bf16_batched_sm86_kernel<kWarps, 4, false, false, true><<<grid, kWarps * 32, 0, stream>>>(x, w, nullptr, y, N, K_vec8); break;
        case 5: gemv_bf16_batched_sm86_kernel<kWarps, 5, false, false, true><<<grid, kWarps * 32, 0, stream>>>(x, w, nullptr, y, N, K_vec8); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_f32w_to_f32_batched_sm86(const bf16_t* x_bf16, const float* w_f32, float* y_f32,
                                        int B, int N, int K, cudaStream_t stream) {
    if (B <= 0 || B > 5 || (K % 4) != 0) {
        throw std::runtime_error("gemv_bf16_f32w_to_f32_batched_sm86: invalid B or K");
    }
    if (B == 1) {
        gemv_bf16_f32w_to_f32_sm86(x_bf16, w_f32, y_f32, N, K, stream);
        return;
    }
    const int grid = (N + 3) / 4;
    switch (B) {
        case 2: gemv_bf16_f32w_to_f32_batched_kernel<2><<<grid, 128, 0, stream>>>(x_bf16, w_f32, y_f32, N, K); break;
        case 3: gemv_bf16_f32w_to_f32_batched_kernel<3><<<grid, 128, 0, stream>>>(x_bf16, w_f32, y_f32, N, K); break;
        case 4: gemv_bf16_f32w_to_f32_batched_kernel<4><<<grid, 128, 0, stream>>>(x_bf16, w_f32, y_f32, N, K); break;
        case 5: gemv_bf16_f32w_to_f32_batched_kernel<5><<<grid, 128, 0, stream>>>(x_bf16, w_f32, y_f32, N, K); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernels
} // namespace cascade
