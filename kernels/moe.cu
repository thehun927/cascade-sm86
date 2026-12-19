#include "kernels.h"

#include <stdexcept>

namespace cascade {
namespace kernels {

void moe_router_topk_f32(const float* /*router_logits*/, const float* /*corr_bias*/,
                         int32_t* /*topk_indices*/, float* /*topk_weights*/,
                         int /*T*/, int /*n_experts*/, int /*top_k*/, float /*scale*/) {
    throw std::runtime_error("moe_router_topk_f32 not implemented yet (Step 3 scaffold)");
}

void relu2_bf16_inplace(bf16_t* /*x*/, int64_t /*n*/) {
    throw std::runtime_error("relu2_bf16_inplace not implemented yet (Step 3 scaffold)");
}

void scale_add_bf16_to_f32(const bf16_t* /*src*/, float /*scale*/, float* /*dst*/, int /*n*/) {
    throw std::runtime_error("scale_add_bf16_to_f32 not implemented yet (Step 3 scaffold)");
}

} // namespace kernels
} // namespace cascade
