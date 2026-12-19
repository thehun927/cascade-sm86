#pragma once

#include "common.h"
#include "model_config.h"
#include "runtime_state.h"
#include "safetensors_loader.h"

#include <cstdint>
#include <vector>

namespace cascade {

struct MoeDebugOut {
    std::vector<float> router_logits;  // [T, 128]
    std::vector<int32_t> topk_indices; // [T, 6]
    std::vector<float> topk_weights;   // [T, 6]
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

    RuntimeState& state() { return state_; }
    const RuntimeState& state() const { return state_; }

private:
    const ModelWeights* weights_ = nullptr;
    RuntimeState state_;
    cublasHandle_t cublas_ = nullptr;
    int max_chunk_tokens_ = 0;
};

} // namespace cascade
