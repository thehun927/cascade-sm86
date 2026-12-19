#include "model_config.h"
#include "json_min.h"

#include <stdexcept>

namespace cascade {

ModelConfig parse_model_config_json(const JsonValue& root) {
    ModelConfig cfg;

    cfg.num_hidden_layers = static_cast<int>(root.at("num_hidden_layers").int_val);
    cfg.hidden_size = static_cast<int>(root.at("hidden_size").int_val);
    cfg.vocab_size = static_cast<int>(root.at("vocab_size").int_val);
    cfg.rms_norm_eps = static_cast<float>(root.at("layer_norm_epsilon").num_val);

    cfg.num_attention_heads = static_cast<int>(root.at("num_attention_heads").int_val);
    cfg.num_key_value_heads = static_cast<int>(root.at("num_key_value_heads").int_val);
    cfg.head_dim = static_cast<int>(root.at("head_dim").int_val);

    cfg.n_routed_experts = static_cast<int>(root.at("n_routed_experts").int_val);
    cfg.num_experts_per_tok = static_cast<int>(root.at("num_experts_per_tok").int_val);
    cfg.n_shared_experts = static_cast<int>(root.at("n_shared_experts").int_val);
    cfg.moe_intermediate_size = static_cast<int>(root.at("moe_intermediate_size").int_val);
    cfg.moe_shared_expert_intermediate_size = static_cast<int>(root.at("moe_shared_expert_intermediate_size").int_val);
    cfg.routed_scaling_factor = static_cast<float>(root.at("routed_scaling_factor").num_val);
    cfg.norm_topk_prob = root.at("norm_topk_prob").bool_val;
    cfg.n_group = static_cast<int>(root.at("n_group").int_val);
    cfg.topk_group = static_cast<int>(root.at("topk_group").int_val);

    cfg.mamba_num_heads = static_cast<int>(root.at("mamba_num_heads").int_val);
    cfg.mamba_head_dim = static_cast<int>(root.at("mamba_head_dim").int_val);
    cfg.mamba_d_inner = cfg.mamba_num_heads * cfg.mamba_head_dim;
    cfg.ssm_state_size = static_cast<int>(root.at("ssm_state_size").int_val);
    cfg.n_groups = static_cast<int>(root.at("n_groups").int_val);
    cfg.conv_kernel = static_cast<int>(root.at("conv_kernel").int_val);
    cfg.chunk_size = static_cast<int>(root.at("chunk_size").int_val);
    cfg.mamba_conv_dim = cfg.mamba_d_inner + 2 * cfg.n_groups * cfg.ssm_state_size;
    cfg.mamba_in_proj_dim = cfg.mamba_d_inner + cfg.mamba_conv_dim + cfg.mamba_num_heads;

    cfg.bos_token_id = static_cast<int>(root.at("bos_token_id").int_val);
    cfg.eos_token_id = static_cast<int>(root.at("eos_token_id").int_val);
    cfg.pad_token_id = static_cast<int>(root.at("pad_token_id").int_val);

    cfg.hybrid_override_pattern = root.at("hybrid_override_pattern").str_val;
    if (static_cast<int>(cfg.hybrid_override_pattern.size()) != cfg.num_hidden_layers) {
        throw std::runtime_error("hybrid_override_pattern length mismatch with num_hidden_layers");
    }

    cfg.layer_types.clear();
    cfg.layer_type_slot.clear();
    cfg.layer_types.reserve(cfg.num_hidden_layers);
    cfg.layer_type_slot.reserve(cfg.num_hidden_layers);
    int n_m = 0, n_e = 0, n_a = 0;
    for (char c : cfg.hybrid_override_pattern) {
        if (c == 'M') {
            cfg.layer_types.push_back(LayerType::Mamba2);
            cfg.layer_type_slot.push_back(n_m++);
        } else if (c == 'E') {
            cfg.layer_types.push_back(LayerType::MoE);
            cfg.layer_type_slot.push_back(n_e++);
        } else if (c == '*') {
            cfg.layer_types.push_back(LayerType::Attention);
            cfg.layer_type_slot.push_back(n_a++);
        } else {
            throw std::runtime_error(std::string("Unsupported hybrid_override_pattern symbol: ") + c);
        }
    }
    cfg.num_mamba_layers = n_m;
    cfg.num_moe_layers = n_e;
    cfg.num_attn_layers = n_a;

    // Validate Cascade-3 invariants (per docs/phase2_audit.md)
    if (cfg.num_hidden_layers != 52 || cfg.hidden_size != 2688 || cfg.vocab_size != 131072 ||
        cfg.n_group != 1 || cfg.topk_group != 1 || cfg.n_shared_experts != 1 ||
        cfg.num_mamba_layers != 23 || cfg.num_moe_layers != 23 || cfg.num_attn_layers != 6) {
        throw std::runtime_error("Config does not match Cascade-3-30B-A3B invariants");
    }

    return cfg;
}

ModelConfig load_model_config(const std::string& model_dir) {
    return parse_model_config_json(parse_json_file(model_dir + "/config.json"));
}

} // namespace cascade
