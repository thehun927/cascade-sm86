#pragma once

#include "common.h"
#include "model_config.h"

#include <cstddef>
#include <vector>

namespace cascade {

class RuntimeState {
public:
    RuntimeState() = default;
    ~RuntimeState();

    RuntimeState(const RuntimeState&) = delete;
    RuntimeState& operator=(const RuntimeState&) = delete;

    void allocate(const ModelConfig& cfg, int max_seq_len);
    void reset();
    void release();

    int max_seq_len() const { return max_seq_len_; }
    int attn_seq_len(int attn_slot) const { return attn_pos_[attn_slot]; }
    void set_attn_seq_len(int attn_slot, int pos) { attn_pos_[attn_slot] = pos; }
    size_t vram_bytes() const { return vram_bytes_; }

    // Attention KV caches: [num_attn_layers], each [2, max_seq_len, 128] BF16
    std::vector<bf16_t*> d_k_cache;
    std::vector<bf16_t*> d_v_cache;

    // Mamba-2 states: [num_mamba_layers]
    // conv_state: [6144, 4] FP32 (matches HF 4-slot conv_state layout)
    // ssm_state:  [64, 64, 128] FP32
    std::vector<float*> d_conv_state;
    std::vector<float*> d_ssm_state;

private:
    ModelConfig cfg_;
    int max_seq_len_ = 0;
    std::vector<int> attn_pos_;
    size_t vram_bytes_ = 0;
};

} // namespace cascade
