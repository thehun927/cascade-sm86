#include "kernels.h"

#include <stdexcept>

namespace cascade {
namespace kernels {

void embedding_lookup_bf16(const bf16_t* /*table*/, const int32_t* /*token_ids*/, bf16_t* /*out*/, int /*T*/, int /*hidden_size*/) {
    throw std::runtime_error("embedding_lookup_bf16 not implemented yet (Step 3 scaffold)");
}

void rms_norm_bf16(const bf16_t* /*x*/, const float* /*w*/, bf16_t* /*out*/, int /*T*/, int /*hidden_size*/, float /*eps*/) {
    throw std::runtime_error("rms_norm_bf16 not implemented yet (Step 3 scaffold)");
}

void add_residual_bf16(const bf16_t* /*a*/, const bf16_t* /*b*/, bf16_t* /*out*/, int64_t /*n*/) {
    throw std::runtime_error("add_residual_bf16 not implemented yet (Step 3 scaffold)");
}

void cast_bf16_to_f32(const bf16_t* /*in*/, float* /*out*/, int64_t /*n*/) {
    throw std::runtime_error("cast_bf16_to_f32 not implemented yet (Step 3 scaffold)");
}

void cast_f32_to_bf16(const float* /*in*/, bf16_t* /*out*/, int64_t /*n*/) {
    throw std::runtime_error("cast_f32_to_bf16 not implemented yet (Step 3 scaffold)");
}

} // namespace kernels
} // namespace cascade
