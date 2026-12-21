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

    void allocate(const ModelConfig& cfg, int max_seq_len, bool kv_int8 = false);
    void reset();
    void release();

    int max_seq_len() const { return max_seq_len_; }
    bool kv_int8() const { return kv_int8_; }
    int attn_seq_len(int attn_slot) const { return attn_pos_[attn_slot]; }
    void set_attn_seq_len(int attn_slot, int pos) { attn_pos_[attn_slot] = pos; }
    size_t vram_bytes() const { return vram_bytes_; }

    // Default f16/BF16 attention KV caches: [num_attn_layers], each [2, max_seq_len, 128] BF16 (allocated when !kv_int8)
    std::vector<bf16_t*> d_k_cache;
    std::vector<bf16_t*> d_v_cache;

    // Slice F opt-in INT8 KV caches (allocated ONLY when kv_int8 == true; 0 B when OFF):
    //   d_k_cache_q8 / d_v_cache_q8: [num_attn_layers], each [2, max_seq_len, 128] int8_t
    //   d_k_scale_q8 / d_v_scale_q8: [num_attn_layers], each [2, max_seq_len] FP16 scale bits (uint16_t)
    std::vector<int8_t*> d_k_cache_q8;
    std::vector<int8_t*> d_v_cache_q8;
    std::vector<uint16_t*> d_k_scale_q8;
    std::vector<uint16_t*> d_v_scale_q8;

    // Mamba-2 states: [num_mamba_layers]
    // conv_state: [6144, 4] FP32 (matches HF 4-slot conv_state layout)
    // ssm_state:  [64, 64, 128] FP32
    std::vector<float*> d_conv_state;
    std::vector<float*> d_ssm_state;

private:
    ModelConfig cfg_;
    int max_seq_len_ = 0;
    bool kv_int8_ = false;
    std::vector<int> attn_pos_;
    size_t vram_bytes_ = 0;
};

} // namespace cascade
