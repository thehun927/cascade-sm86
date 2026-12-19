#pragma once

#include "common.h"
#include "model_config.h"
#include "runtime_state.h"
#include "safetensors_loader.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace cascade {

struct MoeDebugOut {
    std::vector<float> router_logits;  // [T, 128]
    std::vector<int32_t> topk_indices; // [T, 6]
    std::vector<float> topk_weights;   // [T, 6]
};

struct ForwardHooks {
    std::function<void(const bf16_t* d_emb, int T)> on_embeddings;
    std::function<void(int layer_idx, const bf16_t* d_out, int T, const MoeDebugOut* moe_dbg)> on_layer_out;
    std::function<void(const bf16_t* d_norm_f, int T)> on_norm_f;
    bool capture_moe_debug_for_layer[52] = {};
};

class CascadeEngine {
public:
    CascadeEngine() = default;
    ~CascadeEngine();

    CascadeEngine(const CascadeEngine&) = delete;
    CascadeEngine& operator=(const CascadeEngine&) = delete;

    void init(const ModelWeights& weights, int max_seq_len, int max_chunk_tokens = 512);
    void reset_state();
    void release();

    // Per-layer-type primitives (used directly in Step 4 bring-up AND full forward pass)
    void forward_embeddings(const int32_t* h_token_ids, int T, bf16_t* d_out);
    void forward_attention_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out);
    void forward_moe_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out, MoeDebugOut* dbg = nullptr);
    void forward_mamba_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out);
    void forward_lm_head(const bf16_t* d_x_in, int T, bool last_only, bf16_t* d_norm_out, float* d_logits_out);

    // Full 52-layer forward pass (supports arbitrary T via chunking).
    // Always writes last-token FP32 logits [vocab_size] to h_last_logits_out.
    // If out_mean_nll != nullptr and T > 1, computes exact mean cross-entropy NLL over shift_logits[:-1] vs token_ids[1:].
    void forward_tokens(const int32_t* h_token_ids, int T,
                        std::vector<float>& h_last_logits_out,
                        double* out_mean_nll = nullptr,
                        const ForwardHooks* hooks = nullptr);

    RuntimeState& state() { return state_; }
    const RuntimeState& state() const { return state_; }
    const ModelWeights& weights() const { return *weights_; }
    size_t workspace_vram_bytes() const { return workspace_bytes_; }

private:
    const ModelWeights* weights_ = nullptr;
    RuntimeState state_;
    cublasHandle_t cublas_ = nullptr;
    int max_chunk_tokens_ = 0;

    // Shared scratch buffers allocated once in init()
    int32_t* d_token_ids_ = nullptr; // [max_chunk_tokens]
    bf16_t* d_hidden_a_ = nullptr;   // [max_chunk_tokens, 2688]
    bf16_t* d_hidden_b_ = nullptr;   // [max_chunk_tokens, 2688]
    bf16_t* d_norm_buf_ = nullptr;   // [max_chunk_tokens, 2688]
    bf16_t* d_mixer_out_ = nullptr;  // [max_chunk_tokens, 2688]
    float* d_logits_slice_ = nullptr;// [32, 131072] FP32 (16 MiB)

    // Attention scratch buffers
    bf16_t* d_q_ = nullptr;          // [max_chunk_tokens, 4096]
    bf16_t* d_k_ = nullptr;          // [max_chunk_tokens, 256]
    bf16_t* d_v_ = nullptr;          // [max_chunk_tokens, 256]
    bf16_t* d_attn_out_ = nullptr;   // [max_chunk_tokens, 4096]

    // MoE scratch & BF16 active-expert staging buffers
    float* d_norm_f32_ = nullptr;      // [max_chunk_tokens, 2688]
    float* d_router_logits_ = nullptr; // [max_chunk_tokens, 128]
    int32_t* d_topk_indices_ = nullptr;// [max_chunk_tokens, 6]
    float* d_topk_weights_ = nullptr;  // [max_chunk_tokens, 6]
    bf16_t* d_exp_w_up_ = nullptr;     // [1856, 2688] (BF16 safetensors mode)
    bf16_t* d_exp_w_down_ = nullptr;   // [2688, 1856] (BF16 safetensors mode)
    uint8_t* d_exp_iq4_slab_ = nullptr;// [5,612,544 B] contiguous [up_proj | down_proj] (.c3k IQ4_NL mode)
    float* d_exp_w_f32_ = nullptr;     // [1856 * 2688] FP32 dequant scratch for M > 1 prefill GEMM (.c3k mode)
    float* d_exp_in_f32_ = nullptr;    // [max_chunk_tokens, 2688] (.c3k mode)
    float* d_exp_out_f32_ = nullptr;   // [max_chunk_tokens, 2688] (.c3k mode)
    bf16_t* d_exp_in_ = nullptr;       // [max_chunk_tokens, 2688]
    bf16_t* d_exp_mid_ = nullptr;      // [max_chunk_tokens, 1856]
    bf16_t* d_exp_out_ = nullptr;      // [max_chunk_tokens, 2688]
    int32_t* d_exp_tok_idx_ = nullptr; // [max_chunk_tokens]
    float* d_exp_tok_w_ = nullptr;     // [max_chunk_tokens]
    bf16_t* d_shared_mid_ = nullptr;   // [max_chunk_tokens, 3712]
    bf16_t* d_shared_out_ = nullptr;   // [max_chunk_tokens, 2688]

    // Mamba-2 scratch buffers
    bf16_t* d_ssm_proj_ = nullptr;     // [max_chunk_tokens, 10304]
    float* d_ssm_xbc_ = nullptr;       // [max_chunk_tokens, 6144]
    float* d_ssm_y_ = nullptr;         // [max_chunk_tokens, 4096]
    bf16_t* d_ssm_normed_ = nullptr;   // [max_chunk_tokens, 4096]

    size_t workspace_bytes_ = 0;
};

} // namespace cascade
