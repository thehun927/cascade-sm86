#include "kernels.h"

#include <stdexcept>

namespace cascade {
namespace kernels {

void mamba2_conv1d_silu(const bf16_t* /*in_proj*/, const float* /*conv_w*/, const float* /*conv_b*/,
                        float* /*conv_state*/, float* /*xbc_out*/,
                        int /*T*/, int /*d_in_proj*/, int /*d_inner*/, int /*conv_dim*/, int /*conv_kernel*/) {
    throw std::runtime_error("mamba2_conv1d_silu not implemented yet (Step 3 scaffold)");
}

void mamba2_ssm_scan_f32(const float* /*xbc*/, const bf16_t* /*in_proj*/,
                         const float* /*dt_bias*/, const float* /*ssm_a*/, const float* /*ssm_d*/,
                         float* /*ssm_state*/, float* /*y_out*/,
                         int /*T*/, int /*d_in_proj*/, int /*d_inner*/, int /*conv_dim*/,
                         int /*n_heads*/, int /*head_dim*/, int /*d_state*/, int /*n_groups*/) {
    throw std::runtime_error("mamba2_ssm_scan_f32 not implemented yet (Step 3 scaffold)");
}

void mamba2_gated_group_rmsnorm(const float* /*y_in*/, const bf16_t* /*in_proj*/, const float* /*norm_w*/,
                                bf16_t* /*out*/, int /*T*/, int /*d_in_proj*/, int /*d_inner*/, int /*n_groups*/, float /*eps*/) {
    throw std::runtime_error("mamba2_gated_group_rmsnorm not implemented yet (Step 3 scaffold)");
}

} // namespace kernels
} // namespace cascade
