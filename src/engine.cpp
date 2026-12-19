#include "engine.h"
#include "kernels.h"

#include <cmath>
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
    CUBLAS_CHECK(cublasSetMathMode(
        cublas_,
        static_cast<cublasMath_t>(CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));

    state_.allocate(weights_->config(), max_seq_len);

    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    auto alloc = [&](auto** ptr, size_t count) {
        const size_t nbytes = count * sizeof(**ptr);
        CUDA_CHECK(cudaMalloc(ptr, nbytes));
        workspace_bytes_ += nbytes;
    };

    alloc(&d_token_ids_, static_cast<size_t>(max_chunk_tokens_));
    alloc(&d_norm_buf_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_mixer_out_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_q_, static_cast<size_t>(max_chunk_tokens_) * q_dim);
    alloc(&d_k_, static_cast<size_t>(max_chunk_tokens_) * kv_dim);
    alloc(&d_v_, static_cast<size_t>(max_chunk_tokens_) * kv_dim);
    alloc(&d_attn_out_, static_cast<size_t>(max_chunk_tokens_) * q_dim);
}

void CascadeEngine::reset_state() {
    state_.reset();
}

void CascadeEngine::release() {
    if (d_token_ids_) { cudaFree(d_token_ids_); d_token_ids_ = nullptr; }
    if (d_norm_buf_) { cudaFree(d_norm_buf_); d_norm_buf_ = nullptr; }
    if (d_mixer_out_) { cudaFree(d_mixer_out_); d_mixer_out_ = nullptr; }
    if (d_q_) { cudaFree(d_q_); d_q_ = nullptr; }
    if (d_k_) { cudaFree(d_k_); d_k_ = nullptr; }
    if (d_v_) { cudaFree(d_v_); d_v_ = nullptr; }
    if (d_attn_out_) { cudaFree(d_attn_out_); d_attn_out_ = nullptr; }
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

void CascadeEngine::forward_attention_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    if (lw.type != LayerType::Attention || !lw.d_q_proj) {
        throw std::runtime_error("forward_attention_layer: invalid or unloaded attention layer " + std::to_string(layer_idx));
    }
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_attention_layer: invalid T");
    }

    const int attn_slot = cfg.layer_type_slot[layer_idx];
    const int past_len = state_.attn_seq_len(attn_slot);
    if (past_len + T > state_.max_seq_len()) {
        throw std::runtime_error("forward_attention_layer: KV cache overflow");
    }

    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    // 1. Pre-RMSNorm
    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, T, H, cfg.rms_norm_eps);

    // 2. Q, K, V projections (NoPE — no RoPE applied)
    kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_q_proj, d_q_, T, q_dim, H);
    kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_k_proj, d_k_, T, kv_dim, H);
    kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_v_proj, d_v_, T, kv_dim, H);

    // 3. Append K, V into layer KV cache
    bf16_t* k_cache = state_.d_k_cache[attn_slot];
    bf16_t* v_cache = state_.d_v_cache[attn_slot];
    kernels::kv_cache_append_bf16(d_k_, d_v_, k_cache, v_cache, T, past_len, state_.max_seq_len(), cfg.num_key_value_heads, cfg.head_dim);

    // 4. Causal GQA attention
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    kernels::gqa_causal_attention_bf16(
        d_q_, k_cache, v_cache, d_attn_out_, T, past_len, state_.max_seq_len(),
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, scale);

    state_.set_attn_seq_len(attn_slot, past_len + T);

    // 5. Output projection + BF16 residual add
    kernels::linear_bf16(cublas_, d_attn_out_, lw.d_o_proj, d_mixer_out_, T, H, q_dim);
    kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H);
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
