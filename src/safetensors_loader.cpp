#include "safetensors_loader.h"
#include "json_min.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace cascade {

namespace {

inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void check_shape(const std::string& name, const TensorSlice& sl, const std::vector<int64_t>& exp_shape) {
    if (sl.shape != exp_shape) {
        throw std::runtime_error("Shape mismatch for tensor " + name);
    }
}

void check_dtype(const std::string& name, const TensorSlice& sl, const std::string& exp_dtype) {
    if (sl.dtype != exp_dtype) {
        throw std::runtime_error("Dtype mismatch for tensor " + name + ": got " + sl.dtype + ", expected " + exp_dtype);
    }
}

} // namespace

ModelWeights::~ModelWeights() {
    release();
}

void ModelWeights::release() {
    for (void* p : gpu_allocs_) {
        if (p != nullptr) {
            cudaFree(p);
        }
    }
    gpu_allocs_.clear();
    for (void* p : pinned_host_allocs_) {
        if (p != nullptr) {
            cudaFreeHost(p);
        }
    }
    pinned_host_allocs_.clear();
    for (const auto& sl : registered_host_slabs_) {
        if (sl.registered && sl.addr != nullptr) {
            cudaHostUnregister(sl.addr);
        }
        if (sl.addr != nullptr && sl.addr != MAP_FAILED) {
            munmap(sl.addr, sl.mmap_bytes);
        }
    }
    registered_host_slabs_.clear();
    for (auto& sh : shards_) {
        if (sh.addr != nullptr && sh.addr != MAP_FAILED) {
            munmap(sh.addr, sh.file_size);
        }
        if (sh.fd >= 0) {
            close(sh.fd);
        }
    }
    shards_.clear();
    index_.clear();
    layers.clear();
    all_h_expert_iq4.clear();
    d_embeddings = nullptr;
    h_embeddings_pinned = nullptr;
    d_norm_f = nullptr;
    d_lm_head = nullptr;
    d_lm_head_q8 = {};
    vram_bytes_ = 0;
    pinned_host_bytes_ = 0;
    experts_are_iq4_ = false;
    experts_are_pinned_ = false;
    has_quantized_core_ = false;
    core_quant_profile_ = "bf16_core";
    expert_stride_bytes_ = 0;
    expert_up_bytes_ = 0;
    expert_up_qs_bytes_ = 0;
    expert_dn_qs_bytes_ = 0;
    cpu_shadow_bits_ = 0;
    shadow_up_qs_bytes_ = 0;
    shadow_up_bytes_ = 0;
    shadow_dn_qs_bytes_ = 0;
    shadow_stride_bytes_ = 0;
    shadow_host_buf_.clear();
    shadow_host_buf_.shrink_to_fit();
}

void ModelWeights::load_safetensors(const std::string& model_dir, const ModelConfig& cfg, const LoadOptions& opts) {
    release();
    cfg_ = cfg;

    // 1. Parse model.safetensors.index.json and discover unique shard files
    const JsonValue idx_json = parse_json_file(model_dir + "/model.safetensors.index.json");
    const JsonValue& wmap = idx_json.at("weight_map");
    std::set<std::string> shard_names;
    for (const auto& kv : wmap.obj_val) {
        shard_names.insert(kv.second.str_val);
    }

    // 2. mmap every shard read-only and parse its safetensors header
    shards_.reserve(shard_names.size());
    index_.reserve(wmap.obj_val.size());

    for (const std::string& sname : shard_names) {
        const std::string spath = model_dir + "/" + sname;
        int fd = ::open(spath.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open shard: " + spath);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("fstat failed for shard: " + spath);
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("mmap failed for shard: " + spath);
        }
        // Hint random access because we only read active experts on demand
        ::madvise(addr, fsize, MADV_RANDOM);
        shards_.push_back(MmapShard{fd, addr, fsize});

        if (fsize < 8) {
            throw std::runtime_error("Corrupt safetensors shard (< 8 bytes): " + spath);
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, addr, sizeof(uint64_t));
        if (8 + hdr_len > fsize) {
            throw std::runtime_error("Invalid safetensors header length in " + spath);
        }
        const char* base = static_cast<const char*>(addr);
        std::string hdr_str(base + 8, static_cast<size_t>(hdr_len));
        const JsonValue hdr = parse_json(hdr_str);
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);

        for (const auto& kv : hdr.obj_val) {
            if (kv.first == "__metadata__") continue;
            const JsonValue& meta = kv.second;
            TensorSlice sl;
            sl.dtype = meta.at("dtype").str_val;
            for (const auto& dim : meta.at("shape").arr_val) {
                sl.shape.push_back(dim.int_val);
            }
            const auto& offs = meta.at("data_offsets").arr_val;
            if (offs.size() != 2) {
                throw std::runtime_error("Invalid data_offsets for " + kv.first);
            }
            const size_t start = static_cast<size_t>(offs[0].int_val);
            const size_t end = static_cast<size_t>(offs[1].int_val);
            if (end < start || data_base + end > fsize) {
                throw std::runtime_error("Out-of-bounds data_offsets for " + kv.first);
            }
            sl.host_ptr = base + data_base + start;
            sl.nbytes = end - start;
            index_.emplace(kv.first, std::move(sl));
        }
    }

    if (index_.size() != 6243) {
        throw std::runtime_error("Expected 6243 tensors in Cascade-3 checkpoint, found " + std::to_string(index_.size()));
    }

    auto get_slice = [&](const std::string& name) -> const TensorSlice& {
        auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("Missing required tensor: " + name);
        }
        return it->second;
    };

    auto upload_bf16 = [&](const std::string& name, const std::vector<int64_t>& exp_shape) -> bf16_t* {
        const TensorSlice& sl = get_slice(name);
        check_dtype(name, sl, "BF16");
        check_shape(name, sl, exp_shape);
        void* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, sl.nbytes));
        CUDA_CHECK(cudaMemcpy(d_ptr, sl.host_ptr, sl.nbytes, cudaMemcpyHostToDevice));
        gpu_allocs_.push_back(d_ptr);
        vram_bytes_ += sl.nbytes;
        return static_cast<bf16_t*>(d_ptr);
    };

    auto upload_as_f32 = [&](const std::string& name, const std::vector<int64_t>& exp_shape,
                             const std::string& exp_disk_dtype, bool neg_exp_transform = false) -> float* {
        const TensorSlice& sl = get_slice(name);
        check_dtype(name, sl, exp_disk_dtype);
        check_shape(name, sl, exp_shape);
        size_t numel = 1;
        for (int64_t d : exp_shape) numel *= static_cast<size_t>(d);

        std::vector<float> tmp(numel);
        if (exp_disk_dtype == "F32") {
            std::memcpy(tmp.data(), sl.host_ptr, numel * sizeof(float));
        } else if (exp_disk_dtype == "BF16") {
            const auto* src = static_cast<const uint16_t*>(sl.host_ptr);
            for (size_t i = 0; i < numel; ++i) {
                tmp[i] = bf16_bits_to_f32(src[i]);
            }
        } else {
            throw std::runtime_error("Unsupported disk dtype: " + exp_disk_dtype);
        }
        if (neg_exp_transform) {
            for (size_t i = 0; i < numel; ++i) {
                tmp[i] = -std::exp(tmp[i]);
            }
        }

        const size_t nbytes = numel * sizeof(float);
        void* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, nbytes));
        CUDA_CHECK(cudaMemcpy(d_ptr, tmp.data(), nbytes, cudaMemcpyHostToDevice));
        gpu_allocs_.push_back(d_ptr);
        vram_bytes_ += nbytes;
        return static_cast<float*>(d_ptr);
    };

    // 3. Upload global tensors
    if (opts.load_embeddings) {
        d_embeddings = upload_bf16("backbone.embeddings.weight", {cfg_.vocab_size, cfg_.hidden_size});
    }
    if (opts.load_lm_head) {
        d_norm_f = upload_as_f32("backbone.norm_f.weight", {cfg_.hidden_size}, "BF16");
        d_lm_head = upload_bf16("lm_head.weight", {cfg_.vocab_size, cfg_.hidden_size});
    }

    // Determine which layers to load into VRAM
    std::unordered_set<int> wanted;
    if (opts.load_all_layers) {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) wanted.insert(i);
    } else {
        for (int l : opts.only_layers) wanted.insert(l);
    }

    // 4. Upload per-layer core weights + bind host mmap pointers for routed experts
    layers.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lw = layers[i];
        lw.type = cfg_.layer_types[i];
        if (wanted.find(i) == wanted.end()) continue;

        const std::string pfx = "backbone.layers." + std::to_string(i) + ".";
        lw.d_norm = upload_as_f32(pfx + "norm.weight", {cfg_.hidden_size}, "BF16");

        if (lw.type == LayerType::Attention) {
            const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
            const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
            lw.d_q_proj = upload_bf16(pfx + "mixer.q_proj.weight", {q_dim, cfg_.hidden_size});
            lw.d_k_proj = upload_bf16(pfx + "mixer.k_proj.weight", {kv_dim, cfg_.hidden_size});
            lw.d_v_proj = upload_bf16(pfx + "mixer.v_proj.weight", {kv_dim, cfg_.hidden_size});
            lw.d_o_proj = upload_bf16(pfx + "mixer.o_proj.weight", {cfg_.hidden_size, q_dim});
        } else if (lw.type == LayerType::MoE) {
            lw.d_gate_weight = upload_as_f32(pfx + "mixer.gate.weight", {cfg_.n_routed_experts, cfg_.hidden_size}, "BF16");
            lw.d_e_score_correction_bias = upload_as_f32(pfx + "mixer.gate.e_score_correction_bias", {cfg_.n_routed_experts}, "F32");
            lw.d_shared_up = upload_bf16(pfx + "mixer.shared_experts.up_proj.weight", {cfg_.moe_shared_expert_intermediate_size, cfg_.hidden_size});
            lw.d_shared_down = upload_bf16(pfx + "mixer.shared_experts.down_proj.weight", {cfg_.hidden_size, cfg_.moe_shared_expert_intermediate_size});

            lw.h_expert_up.resize(cfg_.n_routed_experts, nullptr);
            lw.h_expert_down.resize(cfg_.n_routed_experts, nullptr);
            for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                const std::string ep = pfx + "mixer.experts." + std::to_string(e) + ".";
                const TensorSlice& s_up = get_slice(ep + "up_proj.weight");
                const TensorSlice& s_dn = get_slice(ep + "down_proj.weight");
                check_dtype(ep + "up_proj.weight", s_up, "BF16");
                check_shape(ep + "up_proj.weight", s_up, {cfg_.moe_intermediate_size, cfg_.hidden_size});
                check_dtype(ep + "down_proj.weight", s_dn, "BF16");
                check_shape(ep + "down_proj.weight", s_dn, {cfg_.hidden_size, cfg_.moe_intermediate_size});
                lw.h_expert_up[e] = static_cast<const uint16_t*>(s_up.host_ptr);
                lw.h_expert_down[e] = static_cast<const uint16_t*>(s_dn.host_ptr);
            }
        } else if (lw.type == LayerType::Mamba2) {
            lw.d_ssm_in = upload_bf16(pfx + "mixer.in_proj.weight", {cfg_.mamba_in_proj_dim, cfg_.hidden_size});
            lw.d_conv1d_w = upload_as_f32(pfx + "mixer.conv1d.weight", {cfg_.mamba_conv_dim, 1, cfg_.conv_kernel}, "BF16");
            lw.d_conv1d_b = upload_as_f32(pfx + "mixer.conv1d.bias", {cfg_.mamba_conv_dim}, "BF16");
            lw.d_dt_bias = upload_as_f32(pfx + "mixer.dt_bias", {cfg_.mamba_num_heads}, "BF16");
            lw.d_ssm_a = upload_as_f32(pfx + "mixer.A_log", {cfg_.mamba_num_heads}, "BF16", /*neg_exp_transform=*/true);
            lw.d_ssm_d = upload_as_f32(pfx + "mixer.D", {cfg_.mamba_num_heads}, "BF16");
            lw.d_ssm_norm = upload_as_f32(pfx + "mixer.norm.weight", {cfg_.mamba_d_inner}, "BF16");
            lw.d_ssm_out = upload_bf16(pfx + "mixer.out_proj.weight", {cfg_.hidden_size, cfg_.mamba_d_inner});
        }
    }
}

} // namespace cascade
