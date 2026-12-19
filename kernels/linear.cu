#include "kernels.h"

#include <stdexcept>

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

void linear_bf16(cublasHandle_t /*handle*/, const bf16_t* /*x*/, const bf16_t* /*w*/, bf16_t* /*y*/, int /*T*/, int /*N*/, int /*K*/) {
    throw std::runtime_error("linear_bf16 not implemented yet (Step 3 scaffold)");
}

void linear_bf16_to_f32(cublasHandle_t /*handle*/, const bf16_t* /*x*/, const bf16_t* /*w*/, float* /*y*/, int /*T*/, int /*N*/, int /*K*/) {
    throw std::runtime_error("linear_bf16_to_f32 not implemented yet (Step 3 scaffold)");
}

void linear_f32(cublasHandle_t /*handle*/, const float* /*x*/, const float* /*w*/, float* /*y*/, int /*T*/, int /*N*/, int /*K*/) {
    throw std::runtime_error("linear_f32 not implemented yet (Step 3 scaffold)");
}

} // namespace kernels
} // namespace cascade
