#include "runtime_state.h"

#include <stdexcept>

namespace cascade {

RuntimeState::~RuntimeState() {
    release();
}

void RuntimeState::allocate(const ModelConfig& cfg, int max_seq_len, bool kv_int8) {
    release();
    cfg_ = cfg;
    max_seq_len_ = max_seq_len;
    kv_int8_ = kv_int8;

    const size_t kv_elems = static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_len_ * cfg_.head_dim;
    attn_pos_.assign(cfg_.num_attn_layers, 0);
    if (!kv_int8_) {
        const size_t kv_bytes = kv_elems * sizeof(bf16_t);
        d_k_cache.resize(cfg_.num_attn_layers, nullptr);
        d_v_cache.resize(cfg_.num_attn_layers, nullptr);
        for (int i = 0; i < cfg_.num_attn_layers; ++i) {
            CUDA_CHECK(cudaMalloc(&d_k_cache[i], kv_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_cache[i], kv_bytes));
            vram_bytes_ += 2 * kv_bytes;
        }
    } else {
        const size_t kv_q8_bytes = kv_elems * sizeof(int8_t);
        const size_t kv_sc_bytes = static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_len_ * sizeof(uint16_t);
        d_k_cache_q8.resize(cfg_.num_attn_layers, nullptr);
        d_v_cache_q8.resize(cfg_.num_attn_layers, nullptr);
        d_k_scale_q8.resize(cfg_.num_attn_layers, nullptr);
        d_v_scale_q8.resize(cfg_.num_attn_layers, nullptr);
        for (int i = 0; i < cfg_.num_attn_layers; ++i) {
            CUDA_CHECK(cudaMalloc(&d_k_cache_q8[i], kv_q8_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_cache_q8[i], kv_q8_bytes));
            CUDA_CHECK(cudaMalloc(&d_k_scale_q8[i], kv_sc_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_scale_q8[i], kv_sc_bytes));
            vram_bytes_ += 2 * (kv_q8_bytes + kv_sc_bytes);
        }
    }

    const size_t conv_bytes = static_cast<size_t>(cfg_.mamba_conv_dim) * cfg_.conv_kernel * sizeof(float);
    const size_t ssm_bytes = static_cast<size_t>(cfg_.mamba_num_heads) * cfg_.mamba_head_dim * cfg_.ssm_state_size * sizeof(float);
    d_conv_state.resize(cfg_.num_mamba_layers, nullptr);
    d_ssm_state.resize(cfg_.num_mamba_layers, nullptr);
    for (int i = 0; i < cfg_.num_mamba_layers; ++i) {
        CUDA_CHECK(cudaMalloc(&d_conv_state[i], conv_bytes));
        CUDA_CHECK(cudaMalloc(&d_ssm_state[i], ssm_bytes));
        vram_bytes_ += conv_bytes + ssm_bytes;
    }

    reset();
}

void RuntimeState::reset() {
    if (!kv_int8_) {
        const size_t kv_bytes = static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_len_ * cfg_.head_dim * sizeof(bf16_t);
        for (int i = 0; i < cfg_.num_attn_layers; ++i) {
            if (d_k_cache[i]) CUDA_CHECK(cudaMemset(d_k_cache[i], 0, kv_bytes));
            if (d_v_cache[i]) CUDA_CHECK(cudaMemset(d_v_cache[i], 0, kv_bytes));
            attn_pos_[i] = 0;
        }
    } else {
        const size_t kv_q8_bytes = static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_len_ * cfg_.head_dim * sizeof(int8_t);
        const size_t kv_sc_bytes = static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_len_ * sizeof(uint16_t);
        for (int i = 0; i < cfg_.num_attn_layers; ++i) {
            if (d_k_cache_q8[i]) CUDA_CHECK(cudaMemset(d_k_cache_q8[i], 0, kv_q8_bytes));
            if (d_v_cache_q8[i]) CUDA_CHECK(cudaMemset(d_v_cache_q8[i], 0, kv_q8_bytes));
            if (d_k_scale_q8[i]) CUDA_CHECK(cudaMemset(d_k_scale_q8[i], 0, kv_sc_bytes));
            if (d_v_scale_q8[i]) CUDA_CHECK(cudaMemset(d_v_scale_q8[i], 0, kv_sc_bytes));
            attn_pos_[i] = 0;
        }
    }
    const size_t conv_bytes = static_cast<size_t>(cfg_.mamba_conv_dim) * cfg_.conv_kernel * sizeof(float);
    const size_t ssm_bytes = static_cast<size_t>(cfg_.mamba_num_heads) * cfg_.mamba_head_dim * cfg_.ssm_state_size * sizeof(float);
    for (int i = 0; i < cfg_.num_mamba_layers; ++i) {
        if (d_conv_state[i]) CUDA_CHECK(cudaMemset(d_conv_state[i], 0, conv_bytes));
        if (d_ssm_state[i]) CUDA_CHECK(cudaMemset(d_ssm_state[i], 0, ssm_bytes));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void RuntimeState::release() {
    for (auto* p : d_k_cache) if (p) cudaFree(p);
    for (auto* p : d_v_cache) if (p) cudaFree(p);
    for (auto* p : d_k_cache_q8) if (p) cudaFree(p);
    for (auto* p : d_v_cache_q8) if (p) cudaFree(p);
    for (auto* p : d_k_scale_q8) if (p) cudaFree(p);
    for (auto* p : d_v_scale_q8) if (p) cudaFree(p);
    for (auto* p : d_conv_state) if (p) cudaFree(p);
    for (auto* p : d_ssm_state) if (p) cudaFree(p);
    d_k_cache.clear();
    d_v_cache.clear();
    d_k_cache_q8.clear();
    d_v_cache_q8.clear();
    d_k_scale_q8.clear();
    d_v_scale_q8.clear();
    d_conv_state.clear();
    d_ssm_state.clear();
    attn_pos_.clear();
    max_seq_len_ = 0;
    kv_int8_ = false;
    vram_bytes_ = 0;
}

} // namespace cascade
