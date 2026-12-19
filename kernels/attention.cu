#include "kernels.h"

#include <stdexcept>

namespace cascade {
namespace kernels {

void kv_cache_append_bf16(const bf16_t* /*k_in*/, const bf16_t* /*v_in*/,
                          bf16_t* /*k_cache*/, bf16_t* /*v_cache*/,
                          int /*T*/, int /*past_len*/, int /*max_seq_len*/, int /*n_kv_heads*/, int /*head_dim*/) {
    throw std::runtime_error("kv_cache_append_bf16 not implemented yet (Step 3 scaffold)");
}

void gqa_causal_attention_bf16(const bf16_t* /*q*/, const bf16_t* /*k_cache*/, const bf16_t* /*v_cache*/,
                               bf16_t* /*out*/, int /*T*/, int /*past_len*/, int /*max_seq_len*/,
                               int /*n_q_heads*/, int /*n_kv_heads*/, int /*head_dim*/, float /*scale*/) {
    throw std::runtime_error("gqa_causal_attention_bf16 not implemented yet (Step 3 scaffold)");
}

} // namespace kernels
} // namespace cascade
