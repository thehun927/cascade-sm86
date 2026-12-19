#include "kernels.h"

namespace cascade {
namespace kernels {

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
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F_PEDANTIC,
        CUBLAS_GEMM_DEFAULT));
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
        CUBLAS_COMPUTE_32F_PEDANTIC,
        CUBLAS_GEMM_DEFAULT));
}

// Row-major Y_f32[T, N] = X_f32[T, K] @ W_f32[N, K]^T (exact FP32 for MoE router)
void linear_f32(cublasHandle_t handle, const float* x, const float* w, float* y, int T, int N, int K) {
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
        y, N));
}

} // namespace kernels
} // namespace cascade
