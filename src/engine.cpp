#include "engine.h"

#include <stdexcept>

namespace cascade {

CascadeEngine::~CascadeEngine() {
    release();
}

void CascadeEngine::init(const ModelWeights& /*weights*/, int /*max_seq_len*/, int /*max_chunk_tokens*/) {
    throw std::runtime_error("CascadeEngine::init not implemented yet (Step 3 scaffold)");
}

void CascadeEngine::reset_state() {
    throw std::runtime_error("CascadeEngine::reset_state not implemented yet (Step 3 scaffold)");
}

void CascadeEngine::release() {
    if (cublas_ != nullptr) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    state_.release();
    weights_ = nullptr;
    max_chunk_tokens_ = 0;
}

void CascadeEngine::forward_embeddings(const int32_t* /*h_token_ids*/, int /*T*/, bf16_t* /*d_out*/) {
    throw std::runtime_error("forward_embeddings not implemented yet");
}

void CascadeEngine::forward_attention_layer(int /*layer_idx*/, const bf16_t* /*d_x_in*/, int /*T*/, bf16_t* /*d_x_out*/) {
    throw std::runtime_error("forward_attention_layer not implemented yet");
}

void CascadeEngine::forward_moe_layer(int /*layer_idx*/, const bf16_t* /*d_x_in*/, int /*T*/, bf16_t* /*d_x_out*/, MoeDebugOut* /*dbg*/) {
    throw std::runtime_error("forward_moe_layer not implemented yet");
}

void CascadeEngine::forward_mamba_layer(int /*layer_idx*/, const bf16_t* /*d_x_in*/, int /*T*/, bf16_t* /*d_x_out*/) {
    throw std::runtime_error("forward_mamba_layer not implemented yet");
}

void CascadeEngine::forward_lm_head(const bf16_t* /*d_x_in*/, int /*T*/, bool /*last_only*/, bf16_t* /*d_norm_out*/, float* /*d_logits_out*/) {
    throw std::runtime_error("forward_lm_head not implemented yet");
}

} // namespace cascade
