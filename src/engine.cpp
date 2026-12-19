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

    // MoE workspace & BF16 staging buffers
    alloc(&d_norm_f32_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_router_logits_, static_cast<size_t>(max_chunk_tokens_) * cfg.n_routed_experts);
    alloc(&d_topk_indices_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc(&d_topk_weights_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc(&d_exp_w_up_, static_cast<size_t>(cfg.moe_intermediate_size) * H);
    alloc(&d_exp_w_down_, static_cast<size_t>(H) * cfg.moe_intermediate_size);
    alloc(&d_exp_in_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_exp_mid_, static_cast<size_t>(max_chunk_tokens_) * cfg.moe_intermediate_size);
    alloc(&d_exp_out_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_routed_f32_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_exp_tok_idx_, static_cast<size_t>(max_chunk_tokens_));
    alloc(&d_exp_tok_w_, static_cast<size_t>(max_chunk_tokens_));
    alloc(&d_shared_mid_, static_cast<size_t>(max_chunk_tokens_) * cfg.moe_shared_expert_intermediate_size);
    alloc(&d_shared_out_, static_cast<size_t>(max_chunk_tokens_) * H);

    // Mamba-2 workspace buffers
    alloc(&d_ssm_proj_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_in_proj_dim);
    alloc(&d_ssm_xbc_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_conv_dim);
    alloc(&d_ssm_y_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_d_inner);
    alloc(&d_ssm_normed_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_d_inner);
}

void CascadeEngine::reset_state() {
    state_.reset();
}

void CascadeEngine::release() {
    auto free_ptr = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    free_ptr(d_token_ids_);
    free_ptr(d_norm_buf_);
    free_ptr(d_mixer_out_);
    free_ptr(d_q_);
    free_ptr(d_k_);
    free_ptr(d_v_);
    free_ptr(d_attn_out_);
    free_ptr(d_norm_f32_);
    free_ptr(d_router_logits_);
    free_ptr(d_topk_indices_);
    free_ptr(d_topk_weights_);
    free_ptr(d_exp_w_up_);
    free_ptr(d_exp_w_down_);
    free_ptr(d_exp_in_);
    free_ptr(d_exp_mid_);
    free_ptr(d_exp_out_);
    free_ptr(d_routed_f32_);
    free_ptr(d_exp_tok_idx_);
    free_ptr(d_exp_tok_w_);
    free_ptr(d_shared_mid_);
    free_ptr(d_shared_out_);
    free_ptr(d_ssm_proj_);
    free_ptr(d_ssm_xbc_);
    free_ptr(d_ssm_y_);
    free_ptr(d_ssm_normed_);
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

void CascadeEngine::forward_moe_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out, MoeDebugOut* dbg) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    if (lw.type != LayerType::MoE || !lw.d_gate_weight) {
        throw std::runtime_error("forward_moe_layer: invalid or unloaded MoE layer " + std::to_string(layer_idx));
    }
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_moe_layer: invalid T");
    }

    const int H = cfg.hidden_size;
    const int E = cfg.n_routed_experts;
    const int K = cfg.num_experts_per_tok;
    const int I_exp = cfg.moe_intermediate_size;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;

    // 1. Pre-RMSNorm
    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, T, H, cfg.rms_norm_eps);

    // 2. FP32 Router linear + sigmoid + e_score_correction_bias top-6 selection + normalized scaling (2.5)
    kernels::cast_bf16_to_f32(d_norm_buf_, d_norm_f32_, static_cast<int64_t>(T) * H);
    kernels::linear_f32(cublas_, d_norm_f32_, lw.d_gate_weight, d_router_logits_, T, E, H);
    kernels::moe_router_topk_f32(
        d_router_logits_, lw.d_e_score_correction_bias, d_topk_indices_, d_topk_weights_,
        T, E, K, cfg.routed_scaling_factor);

    std::vector<int32_t> h_idx(static_cast<size_t>(T) * K);
    std::vector<float> h_w(static_cast<size_t>(T) * K);
    CUDA_CHECK(cudaMemcpy(h_idx.data(), d_topk_indices_, h_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w.data(), d_topk_weights_, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (dbg != nullptr) {
        dbg->router_logits.resize(static_cast<size_t>(T) * E);
        CUDA_CHECK(cudaMemcpy(dbg->router_logits.data(), d_router_logits_,
                              dbg->router_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        dbg->topk_indices = h_idx;
        dbg->topk_weights = h_w;
    }

    // 3. Routed experts grouped by active expert ID (FP32 accumulation across top-6, consistent prefill & decode)
    std::vector<std::vector<int32_t>> bucket_tok(E);
    std::vector<std::vector<float>> bucket_w(E);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            const int e = h_idx[t * K + k];
            bucket_tok[e].push_back(t);
            bucket_w[e].push_back(h_w[t * K + k]);
        }
    }

    CUDA_CHECK(cudaMemset(d_routed_f32_, 0, static_cast<size_t>(T) * H * sizeof(float)));
    const size_t exp_w_bytes = static_cast<size_t>(I_exp) * H * sizeof(bf16_t);

    for (int e = 0; e < E; ++e) {
        const int M = static_cast<int>(bucket_tok[e].size());
        if (M == 0) continue;

        CUDA_CHECK(cudaMemcpy(d_exp_tok_idx_, bucket_tok[e].data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp_tok_w_, bucket_w[e].data(), static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp_w_up_, lw.h_expert_up[e], exp_w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp_w_down_, lw.h_expert_down[e], exp_w_bytes, cudaMemcpyHostToDevice));

        kernels::moe_gather_tokens_bf16(d_norm_buf_, d_exp_tok_idx_, d_exp_in_, M, H);
        kernels::linear_bf16(cublas_, d_exp_in_, d_exp_w_up_, d_exp_mid_, M, I_exp, H);
        kernels::relu2_bf16_inplace(d_exp_mid_, static_cast<int64_t>(M) * I_exp);
        kernels::linear_bf16(cublas_, d_exp_mid_, d_exp_w_down_, d_exp_out_, M, H, I_exp);
        kernels::moe_scatter_weighted_add_bf16_to_f32(d_exp_out_, d_exp_tok_idx_, d_exp_tok_w_, d_routed_f32_, M, H);
    }

    kernels::cast_f32_to_bf16(d_routed_f32_, d_mixer_out_, static_cast<int64_t>(T) * H);

    // 4. Shared expert (always active, non-gated relu2, scale 1.0)
    kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_shared_up, d_shared_mid_, T, I_sh, H);
    kernels::relu2_bf16_inplace(d_shared_mid_, static_cast<int64_t>(T) * I_sh);
    kernels::linear_bf16(cublas_, d_shared_mid_, lw.d_shared_down, d_shared_out_, T, H, I_sh);

    // 5. Combine routed + shared + block residual (BF16)
    kernels::add_residual_bf16(d_mixer_out_, d_shared_out_, d_mixer_out_, static_cast<int64_t>(T) * H);
    kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H);
}

void CascadeEngine::forward_mamba_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    if (lw.type != LayerType::Mamba2 || !lw.d_ssm_in) {
        throw std::runtime_error("forward_mamba_layer: invalid or unloaded Mamba-2 layer " + std::to_string(layer_idx));
    }
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_mamba_layer: invalid T");
    }

    const int mslot = cfg.layer_type_slot[layer_idx];
    const int H = cfg.hidden_size;

    // 1. Pre-RMSNorm
    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, T, H, cfg.rms_norm_eps);

    // 2. Input projection [T, 2688] -> [T, 10304] = [z: 4096 | xBC: 6144 | dt_raw: 64]
    kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_ssm_in, d_ssm_proj_, T, cfg.mamba_in_proj_dim, H);

    // 3. Causal depthwise conv1d (K=4, groups=6144) + bias + SiLU + 4-slot conv_state update
    kernels::mamba2_conv1d_silu(
        d_ssm_proj_, lw.d_conv1d_w, lw.d_conv1d_b,
        state_.d_conv_state[mslot], d_ssm_xbc_,
        T, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel);

    // 4. Unified FP32 selective state space scan + D skip connection
    kernels::mamba2_ssm_scan_f32(
        d_ssm_xbc_, d_ssm_proj_,
        lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
        state_.d_ssm_state[mslot], d_ssm_y_,
        T, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
        cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups);

    // 5. Gated group RMSNorm (norm_before_gate = False: gate BEFORE group RMSNorm)
    kernels::mamba2_gated_group_rmsnorm(
        d_ssm_y_, d_ssm_proj_, lw.d_ssm_norm, d_ssm_normed_,
        T, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.n_groups, cfg.rms_norm_eps);

    // 6. Output projection [T, 4096] -> [T, 2688] + BF16 residual add
    kernels::linear_bf16(cublas_, d_ssm_normed_, lw.d_ssm_out, d_mixer_out_, T, H, cfg.mamba_d_inner);
    kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H);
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
