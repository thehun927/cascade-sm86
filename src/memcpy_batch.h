#pragma once

#include "common.h"

#include <cstddef>

namespace cascade {

// Submits a batch of independent H2D/D2D/D2H async copies in one CUDA 13 runtime call,
// falling back transparently to individual cudaMemcpyAsync calls when unavailable or refused.
inline void memcpy_batch_h2d_async(void* const* dsts, const void* const* srcs,
                                   const size_t* lens, size_t count, cudaStream_t stream) {
    if (count == 0) return;
#if CUDART_VERSION >= 13000
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrs_from = 0;
    if (cudaMemcpyBatchAsync(dsts, srcs, lens, count, &attrs, &attrs_from, 1, stream) == cudaSuccess) {
        return;
    }
    (void)cudaGetLastError();
#endif
    for (size_t i = 0; i < count; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyHostToDevice, stream));
    }
}

} // namespace cascade
