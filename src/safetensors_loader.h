#pragma once

#include "common.h"
#include "model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cascade {

struct MmapShard {
    int fd = -1;
    void* addr = nullptr;
    size_t file_size = 0;
};

struct RegisteredHostSlab {
    void* addr = nullptr;
    size_t mmap_bytes = 0;
    size_t reg_bytes = 0;
    bool registered = false;
    bool hugepages_requested = false;
};

struct TensorSlice {
    const void* host_ptr = nullptr;
    size_t nbytes = 0;
    std::string dtype; // "BF16" or "F32"
    std::vector<int64_t> shape;
};

struct Iq4DeviceMatrix {
    const uint8_t* qs = nullptr;
    const uint16_t* scales = nullptr;
    bool valid() const { return qs != nullptr && scales != nullptr; }
};

struct Q8DeviceMatrix {
    const int8_t* qs = nullptr;
    const uint16_t* scales = nullptr;
    bool valid() const { return qs != nullptr && scales != nullptr; }
};

struct LayerWeights {
    LayerType type = LayerType::Mamba2;
    float* d_norm = nullptr; // [2688] FP32 (lossless upcast from BF16)

    // Attention (*) — either BF16 or IQ4_NL_SOA32 (Q/K strictly un-permuted)
    bool attn_is_iq4 = false;
    bf16_t* d_q_proj = nullptr; // [4096, 2688]
    bf16_t* d_k_proj = nullptr; // [256, 2688]
    bf16_t* d_v_proj = nullptr; // [256, 2688]
    bf16_t* d_o_proj = nullptr; // [2688, 4096]
    Iq4DeviceMatrix d_q_proj_iq4{};
    Iq4DeviceMatrix d_k_proj_iq4{};
    Iq4DeviceMatrix d_v_proj_iq4{};
    Iq4DeviceMatrix d_o_proj_iq4{};

    // MoE (E) — shared experts either BF16 or IQ4_NL_SOA32; router ALWAYS FP32
    bool shared_is_iq4 = false;
    float* d_gate_weight = nullptr;           // [128, 2688] FP32
    float* d_e_score_correction_bias = nullptr; // [128] FP32
    bf16_t* d_shared_up = nullptr;            // [3712, 2688]
    bf16_t* d_shared_down = nullptr;          // [2688, 3712]
    Iq4DeviceMatrix d_shared_up_iq4{};
    Iq4DeviceMatrix d_shared_down_iq4{};
    std::vector<const uint16_t*> h_expert_up;   // [128], host mmap BF16 [1856, 2688]
    std::vector<const uint16_t*> h_expert_down; // [128], host mmap BF16 [2688, 1856]
    std::vector<const uint8_t*> h_expert_iq4;   // [128], host mmap contiguous IQ4_NL_SOA32 [up_proj | down_proj] (5,612,544 B)
    std::vector<const uint8_t*> h_expert_shadow; // [128], optional tinker host RAM Q3_NL/Q2_NL shadow for CPU misses only

    // Mamba-2 (M)
    bool mamba_is_q8 = false;
    int mamba_in_q8_rows = 0;       // 10240 when dt[64] is BF16, 10304 if pure Q8
    bf16_t* d_ssm_in = nullptr;     // [10304, 2688]
    Q8DeviceMatrix d_ssm_in_q8{};   // [mamba_in_q8_rows, 2688] Q8_0_SOA32
    bf16_t* d_ssm_in_dt_bf16 = nullptr; // [64, 2688] BF16 exact dt rows [10240..10303]
    float* d_conv1d_w = nullptr;    // [6144, 4] FP32
    float* d_conv1d_b = nullptr;    // [6144] FP32
    float* d_dt_bias = nullptr;     // [64] FP32
    float* d_ssm_a = nullptr;       // [64] FP32 precomputed -expf(float(A_log))
    float* d_ssm_d = nullptr;       // [64] FP32
    float* d_ssm_norm = nullptr;    // [4096] FP32
    bf16_t* d_ssm_out = nullptr;    // [2688, 4096]
    Q8DeviceMatrix d_ssm_out_q8{};  // [2688, 4096] Q8_0_SOA32 (tinker probe only)
};

struct LoadOptions {
    bool load_embeddings = true;
    bool load_lm_head = true;
    bool load_all_layers = true;
    std::vector<int> only_layers; // used when load_all_layers == false
    bool pin_experts_host = false;    // allocate 15.39 GiB IQ4 routed-experts slab in CUDA pinned host RAM
    bool pin_embeddings_host = false; // keep 672 MiB embeddings table in pinned host RAM to free VRAM for hot-expert cache
    // Tinker sandbox probe flags (default OFF -> bit-exact shipped behavior)
    bool tinker_mamba_q8 = false;      // in-memory Q8_0_SOA32 Mamba probe (leaves .c3k files untouched)
    bool tinker_mamba_keep_dt_bf16 = true;
    int tinker_cpu_shadow_bits = 0;    // 0=off, 3=Q3_NL (3.50 bpw), 2=Q2_NL (2.50 bpw) host shadow for CPU misses
};

class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();

    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;

    void load_safetensors(const std::string& model_dir, const ModelConfig& cfg, const LoadOptions& opts = {});
    void load_c3k(const std::string& c3k_path, const LoadOptions& opts = {}, bool verify_core_checksums = true);
    void release();

    const ModelConfig& config() const { return cfg_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t pinned_host_bytes() const { return pinned_host_bytes_; }
    size_t num_indexed_tensors() const { return index_.size(); }
    bool experts_are_iq4() const { return experts_are_iq4_; }
    bool experts_are_pinned() const { return experts_are_pinned_; }
    bool embeddings_on_host() const { return h_embeddings_pinned != nullptr; }
    bool lm_head_is_q8() const { return d_lm_head_q8.valid(); }
    bool has_lm_head() const { return d_lm_head != nullptr || d_lm_head_q8.valid(); }
    bool has_quantized_core() const { return has_quantized_core_; }
    const std::string& core_quant_profile() const { return core_quant_profile_; }
    size_t expert_stride_bytes() const { return expert_stride_bytes_; }
    size_t expert_up_bytes() const { return expert_up_bytes_; }
    size_t expert_up_qs_bytes() const { return expert_up_qs_bytes_; }
    size_t expert_dn_qs_bytes() const { return expert_dn_qs_bytes_; }
    int cpu_shadow_bits() const { return cpu_shadow_bits_; }
    size_t shadow_up_qs_bytes() const { return shadow_up_qs_bytes_; }
    size_t shadow_up_bytes() const { return shadow_up_bytes_; }
    size_t shadow_dn_qs_bytes() const { return shadow_dn_qs_bytes_; }
    size_t shadow_stride_bytes() const { return shadow_stride_bytes_; }

    bf16_t* d_embeddings = nullptr;        // [131072, 2688] VRAM (if !embeddings_on_host)
    const uint16_t* h_embeddings_pinned = nullptr; // [131072, 2688] pinned host RAM (if embeddings_on_host)
    float* d_norm_f = nullptr;             // [2688] FP32
    bf16_t* d_lm_head = nullptr;           // [131072, 2688] BF16 (if !lm_head_is_q8)
    Q8DeviceMatrix d_lm_head_q8{};         // [131072, 2688] Q8_0_SOA32 (if lm_head_is_q8)
    std::vector<LayerWeights> layers;
    std::vector<const uint8_t*> all_h_expert_iq4; // [23 * 128] flat key-indexed pointers for cache seeding

private:
    ModelConfig cfg_;
    std::vector<MmapShard> shards_;
    std::unordered_map<std::string, TensorSlice> index_;
    std::vector<void*> gpu_allocs_;
    std::vector<void*> pinned_host_allocs_;
    std::vector<RegisteredHostSlab> registered_host_slabs_;
    size_t vram_bytes_ = 0;
    size_t pinned_host_bytes_ = 0;
    bool experts_are_iq4_ = false;
    bool experts_are_pinned_ = false;
    bool has_quantized_core_ = false;
    std::string core_quant_profile_ = "bf16_core";
    size_t expert_stride_bytes_ = 0;
    size_t expert_up_bytes_ = 0;
    size_t expert_up_qs_bytes_ = 0;
    size_t expert_dn_qs_bytes_ = 0;
    int cpu_shadow_bits_ = 0;
    size_t shadow_up_qs_bytes_ = 0;
    size_t shadow_up_bytes_ = 0;
    size_t shadow_dn_qs_bytes_ = 0;
    size_t shadow_stride_bytes_ = 0;
    std::vector<uint8_t> shadow_host_buf_;
};

} // namespace cascade
