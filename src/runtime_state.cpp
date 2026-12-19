#include "runtime_state.h"

#include <stdexcept>

namespace cascade {

RuntimeState::~RuntimeState() {
    release();
}

void RuntimeState::allocate(const ModelConfig& /*cfg*/, int /*max_seq_len*/) {
    throw std::runtime_error("RuntimeState::allocate not implemented yet (Step 3 scaffold)");
}

void RuntimeState::reset() {
    throw std::runtime_error("RuntimeState::reset not implemented yet (Step 3 scaffold)");
}

void RuntimeState::release() {
    d_k_cache.clear();
    d_v_cache.clear();
    d_conv_state.clear();
    d_ssm_state.clear();
    attn_pos_.clear();
    max_seq_len_ = 0;
    vram_bytes_ = 0;
}

} // namespace cascade
