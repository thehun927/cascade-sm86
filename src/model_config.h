#pragma once

#include <string>
#include <vector>

namespace cascade {

enum class LayerType : int {
    Mamba2 = 0,
    MoE = 1,
    Attention = 2,
};

struct ModelConfig {
    int num_hidden_layers = 52;
    int hidden_size = 2688;
    int vocab_size = 131072;
    float rms_norm_eps = 1e-5f;

    // Attention (NoPE GQA)
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;

    // MoE
    int n_routed_experts = 128;
    int num_experts_per_tok = 6;
    int n_shared_experts = 1;
    int moe_intermediate_size = 1856;
    int moe_shared_expert_intermediate_size = 3712;
    float routed_scaling_factor = 2.5f;
    bool norm_topk_prob = true;
    int n_group = 1;
    int topk_group = 1;

    // Mamba-2
    int mamba_num_heads = 64;
    int mamba_head_dim = 64;
    int mamba_d_inner = 4096;
    int ssm_state_size = 128;
    int n_groups = 8;
    int conv_kernel = 4;
    int chunk_size = 128;
    int mamba_conv_dim = 6144;
    int mamba_in_proj_dim = 10304;

    // Tokens
    int bos_token_id = 1;
    int eos_token_id = 11;
    int pad_token_id = 0;

    std::string hybrid_override_pattern;
    std::vector<LayerType> layer_types;
    std::vector<int> layer_type_slot; // index within its own layer family (0..22 for M/E, 0..5 for *)

    int num_mamba_layers = 23;
    int num_moe_layers = 23;
    int num_attn_layers = 6;
};

struct JsonValue;

ModelConfig parse_model_config_json(const JsonValue& root);
ModelConfig load_model_config(const std::string& model_dir);

} // namespace cascade
