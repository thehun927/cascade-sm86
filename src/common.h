#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cascade {

using bf16_t = __nv_bfloat16;

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _err = (expr);                                                       \
        if (_err != cudaSuccess) {                                                       \
            char _buf[512];                                                              \
            std::snprintf(_buf, sizeof(_buf), "CUDA error at %s:%d (%s): %s",            \
                          __FILE__, __LINE__, #expr, cudaGetErrorString(_err));          \
            throw std::runtime_error(_buf);                                              \
        }                                                                                \
    } while (0)

#define CUBLAS_CHECK(expr)                                                               \
    do {                                                                                 \
        cublasStatus_t _st = (expr);                                                     \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                              \
            char _buf[512];                                                              \
            std::snprintf(_buf, sizeof(_buf), "cuBLAS error at %s:%d (%s): status=%d",   \
                          __FILE__, __LINE__, #expr, static_cast<int>(_st));             \
            throw std::runtime_error(_buf);                                              \
        }                                                                                \
    } while (0)

template <typename T>
inline std::vector<T> read_raw_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open raw file for reading: " + path);
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(T)) != 0) {
        throw std::runtime_error("Unexpected raw file size in " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed reading raw file: " + path);
    }
    return out;
}

template <typename T>
inline void write_raw_file(const std::string& path, const T* data, size_t count) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open raw file for writing: " + path);
    }
    if (count > 0) {
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    }
    if (!ofs) {
        throw std::runtime_error("Failed writing raw file: " + path);
    }
}

} // namespace cascade
