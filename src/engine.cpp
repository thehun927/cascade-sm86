#include "engine.h"
#include "kernels.h"

#include <stdexcept>

namespace cascade {

CascadeEngine::~CascadeEngine() {
    release();
}

void CascadeEngine::init(const ModelWeights& weights, int max_seq_len, int max_chunk_tokens) {
    release();
    weights_ = &weights;
    max_chunk_tokens_ = max_chunk_tokens;

    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));

    state_.allocate(weights_->config(), max_seq_len);

    const int H = weights_->config().hidden_size;
    auto alloc = [&](auto** ptr, size_t count) {
        const size_t nbytes = count * sizeof(**ptr);
        CUDA_CHECK(cudaMalloc(ptr, nbytes));
        workspace_bytes_ += nbytes;
    };

    alloc(&d_token_ids_, static_cast<size_t>(max_chunk_tokens_));
    alloc(&d_norm_buf_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_mixer_out_, static_cast<size_t>(max_chunk_tokens_) * H);
}

void CascadeEngine::reset_state() {
    state_.reset();
}

void CascadeEngine::release() {
    if (d_token_ids_) { cudaFree(d_token_ids_); d_token_ids_ = nullptr; }
    if (d_norm_buf_) { cudaFree(d_norm_buf_); d_norm_buf_ = nullptr; }
    if (d_mixer_out_) { cudaFree(d_mixer_out_); d_mixer_out_ = nullptr; }
    workspace_bytes_ = 0;
    if (cublas_ != nullptr) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    state_.release();
    weights_ = nullptr;
    max_chunk_tokens_ = 0;
}

void CascadeEngine::forward_embeddings(const int32_t* h_token_ids, int T, bf16_t* d_out) {
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_embeddings: invalid T");
    }
    if (!weights_->d_embeddings) {
        throw std::runtime_error("forward_embeddings: embeddings weight not loaded");
    }
    CUDA_CHECK(cudaMemcpy(d_token_ids_, h_token_ids, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));
    kernels::embedding_lookup_bf16(weights_->d_embeddings, d_token_ids_, d_out, T, weights_->config().hidden_size);
}

void CascadeEngine::forward_attention_layer(int /*layer_idx*/, const bf16_t* /*d_x_in*/, int /*T*/, bf16_t* /*d_x_out*/) {
    throw std::runtime_error("forward_attention_layer not implemented yet (Step 4b)");
}

void CascadeEngine::forward_moe_layer(int /*layer_idx*/, const bf16_t* /*d_x_in*/, int /*T*/, bf16_t* /*d_x_out*/, MoeDebugOut* /*dbg*/) {
    throw std::runtime_error("forward_moe_layer not implemented yet (Step 4c)");
}

void CascadeEngine::forward_mamba_layer(int /*layer_idx*/, const bf16_t* /*d_x_in*/, int /*T*/, bf16_t* /*d_x_out*/) {
    throw std::runtime_error("forward_mamba_layer not implemented yet (Step 4e)");
}

void CascadeEngine::forward_lm_head(const bf16_t* d_x_in, int T, bool last_only, bf16_t* d_norm_out, float* d_logits_out) {
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_lm_head: invalid T");
    }
    if (!weights_->d_norm_f || !weights_->d_lm_head) {
        throw std::runtime_error("forward_lm_head: norm_f or lm_head weight not loaded");
    }
    const auto& cfg = weights_->config();
    bf16_t* norm_dst = d_norm_out ? d_norm_out : d_norm_buf_;
    kernels::rms_norm_bf16(d_x_in, weights_->d_norm_f, norm_dst, T, cfg.hidden_size, cfg.rms_norm_eps);

    if (d_logits_out != nullptr) {
        if (last_only) {
            const bf16_t* last_row = norm_dst + static_cast<int64_t>(T - 1) * cfg.hidden_size;
            kernels::linear_bf16_to_f32(cublas_, last_row, weights_->d_lm_head, d_logits_out, 1, cfg.vocab_size, cfg.hidden_size);
        } else {
            kernels::linear_bf16_to_f32(cublas_, norm_dst, weights_->d_lm_head, d_logits_out, T, cfg.vocab_size, cfg.hidden_size);
        }
    }
}

} // namespace cascade
