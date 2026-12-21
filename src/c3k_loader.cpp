#include "c3k_format.h"
#include "json_min.h"
#include "safetensors_loader.h"
#include "sha256.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cascade {

namespace {

// Detect translating IOMMU (e.g. AMD-Vi / Intel VT-d DMA or DMA-FQ) on active CUDA device 0
// (upstream PR #1058 pattern, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all). Behind a translating IOMMU, 2 MiB THP backing prevents IOTLB thrash.
bool gpu_behind_translating_iommu() {
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    std::string bdf(bus_id);
    for (char& c : bdf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::ifstream ifs("/sys/bus/pci/devices/" + bdf + "/iommu_group/type");
    if (!ifs.is_open()) return false;
    std::string mode;
    std::getline(ifs, mode);
    return (mode.rfind("DMA", 0) == 0);
}

// Allocate anonymous host slab with MADV_HUGEPAGE (when requested), caller populates pages (parallel touch),
// then register with CUDA via cudaHostRegister (falling back to cudaMallocHost if registration fails).
void* alloc_hugepage_mmap(size_t nbytes, bool want_hugepages, size_t& out_mmap_bytes) {
    constexpr size_t kHugePage = 2ULL * 1024ULL * 1024ULL;
    out_mmap_bytes = ((nbytes + kHugePage - 1ULL) / kHugePage) * kHugePage;
    void* addr = ::mmap(nullptr, out_mmap_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (addr == MAP_FAILED) {
        out_mmap_bytes = 0;
        return nullptr;
    }
#ifdef MADV_HUGEPAGE
    if (want_hugepages) {
        (void)::madvise(addr, out_mmap_bytes, MADV_HUGEPAGE);
    }
#endif
    return addr;
}

void check_shape_c3k(const std::string& name, const TensorSlice& sl, const std::vector<int64_t>& exp_shape) {
    if (sl.shape != exp_shape) {
        throw std::runtime_error("C3K shape mismatch for tensor " + name);
    }
}

void check_dtype_c3k(const std::string& name, const TensorSlice& sl, const std::string& exp_dtype) {
    if (sl.dtype != exp_dtype) {
        throw std::runtime_error("C3K dtype mismatch for tensor " + name + ": got " + sl.dtype + ", expected " + exp_dtype);
    }
}

} // namespace

void ModelWeights::load_c3k(const std::string& c3k_path, const LoadOptions& opts, bool verify_core_checksums) {
    release();

    int fd = ::open(c3k_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open .c3k container: " + c3k_path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("fstat failed for .c3k container: " + c3k_path);
    }
    const size_t fsize = static_cast<size_t>(st.st_size);
    void* addr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for .c3k container: " + c3k_path);
    }
    ::madvise(addr, fsize, MADV_RANDOM);
    shards_.push_back(MmapShard{fd, addr, fsize});

    if (fsize < sizeof(C3kHeader)) {
        throw std::runtime_error("Truncated .c3k header: " + c3k_path);
    }
    const auto* base = static_cast<const uint8_t*>(addr);
    C3kHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    if (std::memcmp(hdr.magic, kC3kMagic, 8) != 0 || hdr.version != kC3kVersion ||
        hdr.header_bytes != sizeof(C3kHeader)) {
        throw std::runtime_error("Invalid .c3k header magic/version: " + c3k_path);
    }
    if (hdr.manifest_offset + hdr.manifest_bytes > hdr.core_data_offset ||
        hdr.core_data_offset + hdr.core_data_bytes > hdr.experts_data_offset ||
        hdr.experts_data_offset + hdr.experts_data_bytes != fsize) {
        throw std::runtime_error("Corrupt .c3k section layout: " + c3k_path);
    }

    std::string manifest_str(reinterpret_cast<const char*>(base + hdr.manifest_offset),
                             static_cast<size_t>(hdr.manifest_bytes));
    const JsonValue mdoc = parse_json(manifest_str);

    // Enforce Phase 2 / AGENTS.md hard invariants recorded in manifest
    if (mdoc.at("q_k_permuted").bool_val) {
        throw std::runtime_error("Refusing .c3k container with permuted Q/K weights!");
    }
    if (mdoc.has("core_quant_profile")) {
        core_quant_profile_ = mdoc.at("core_quant_profile").str_val;
    } else {
        core_quant_profile_ = "bf16_core";
    }
    if (mdoc.at("mamba_quantized").bool_val && core_quant_profile_ != "iq4nl_q8lm_mambaq8_dtbf16") {
        throw std::runtime_error("Refusing .c3k container with unapproved Mamba quantization profile: " + core_quant_profile_);
    }

    cfg_ = parse_model_config_json(mdoc.at("config"));

    const auto& iq_spec = mdoc.at("iq4_nl_spec");
    if (iq_spec.at("block_size").int_val != kIq4NlBlockSize ||
        iq_spec.at("layout").str_val != "soa_qs_then_fp16_scales") {
        throw std::runtime_error("Unsupported IQ4_NL spec in .c3k container");
    }
    expert_stride_bytes_ = static_cast<size_t>(iq_spec.at("expert_stride_bytes").int_val);
    expert_up_bytes_ = static_cast<size_t>(iq_spec.at("up_proj_bytes").int_val);
    expert_up_qs_bytes_ = static_cast<size_t>(iq_spec.at("up_qs_bytes").int_val);
    expert_dn_qs_bytes_ = static_cast<size_t>(iq_spec.at("down_qs_bytes").int_val);

    const size_t exp_up_qs = iq4_nl_qs_bytes(cfg_.moe_intermediate_size, cfg_.hidden_size);
    const size_t exp_up = iq4_nl_matrix_bytes(cfg_.moe_intermediate_size, cfg_.hidden_size);
    const size_t exp_dn_qs = iq4_nl_qs_bytes(cfg_.hidden_size, cfg_.moe_intermediate_size);
    const size_t exp_dn = iq4_nl_matrix_bytes(cfg_.hidden_size, cfg_.moe_intermediate_size);
    if (expert_up_qs_bytes_ != exp_up_qs || expert_up_bytes_ != exp_up ||
        expert_dn_qs_bytes_ != exp_dn_qs || expert_stride_bytes_ != exp_up + exp_dn) {
        throw std::runtime_error("C3K expert stride/size mismatch with ModelConfig");
    }

    // Index all 6,243 tensors from manifest
    const auto& tarr = mdoc.at("tensors").arr_val;
    if (tarr.size() != 6243) {
        throw std::runtime_error("Expected 6243 tensors in .c3k manifest, found " + std::to_string(tarr.size()));
    }
    index_.reserve(tarr.size());
    std::unordered_map<std::string, std::string> expected_sha;
    expected_sha.reserve(tarr.size());

    for (const auto& t : tarr) {
        const std::string& name = t.at("name").str_val;
        const uint64_t off = static_cast<uint64_t>(t.at("offset").int_val);
        const uint64_t nb = static_cast<uint64_t>(t.at("nbytes").int_val);
        if (off + nb > fsize) {
            throw std::runtime_error("Out-of-bounds offset in .c3k for " + name);
        }
        TensorSlice sl;
        sl.host_ptr = base + off;
        sl.nbytes = static_cast<size_t>(nb);
        sl.dtype = t.at("dtype").str_val;
        for (const auto& d : t.at("shape").arr_val) {
            sl.shape.push_back(d.int_val);
        }
        index_.emplace(name, std::move(sl));
        if (verify_core_checksums) {
            expected_sha.emplace(name, t.at("sha256").str_val);
        }
    }

    auto get_slice = [&](const std::string& name, bool check_sha) -> const TensorSlice& {
        auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("Missing required tensor in .c3k: " + name);
        }
        if (check_sha && verify_core_checksums) {
            const std::string got = Sha256::hex(it->second.host_ptr, it->second.nbytes);
            if (got != expected_sha.at(name)) {
                throw std::runtime_error("SHA-256 mismatch loading .c3k tensor: " + name);
            }
        }
        return it->second;
    };

    auto upload_bf16 = [&](const std::string& name, const std::vector<int64_t>& exp_shape) -> bf16_t* {
        const TensorSlice& sl = get_slice(name, /*check_sha=*/true);
        check_dtype_c3k(name, sl, "BF16");
        check_shape_c3k(name, sl, exp_shape);
        void* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, sl.nbytes));
        CUDA_CHECK(cudaMemcpy(d_ptr, sl.host_ptr, sl.nbytes, cudaMemcpyHostToDevice));
        gpu_allocs_.push_back(d_ptr);
        vram_bytes_ += sl.nbytes;
        return static_cast<bf16_t*>(d_ptr);
    };

    auto upload_iq4_matrix = [&](const std::string& name, const std::vector<int64_t>& exp_shape) -> Iq4DeviceMatrix {
        const TensorSlice& sl = get_slice(name, /*check_sha=*/true);
        check_dtype_c3k(name, sl, "IQ4_NL_SOA32");
        check_shape_c3k(name, sl, exp_shape);
        const int N = static_cast<int>(exp_shape[0]);
        const int K = static_cast<int>(exp_shape[1]);
        const size_t qs_b = iq4_nl_qs_bytes(N, K);
        const size_t exp_nb = iq4_nl_matrix_bytes(N, K);
        if (sl.nbytes != exp_nb) {
            throw std::runtime_error("C3K IQ4_NL_SOA32 nbytes mismatch for " + name);
        }
        void* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, sl.nbytes));
        CUDA_CHECK(cudaMemcpy(d_ptr, sl.host_ptr, sl.nbytes, cudaMemcpyHostToDevice));
        gpu_allocs_.push_back(d_ptr);
        vram_bytes_ += sl.nbytes;
        has_quantized_core_ = true;
        const auto* base_u8 = static_cast<const uint8_t*>(d_ptr);
        return Iq4DeviceMatrix{base_u8, reinterpret_cast<const uint16_t*>(base_u8 + qs_b)};
    };

    auto upload_q8_matrix = [&](const std::string& name, const std::vector<int64_t>& exp_shape) -> Q8DeviceMatrix {
        const TensorSlice& sl = get_slice(name, /*check_sha=*/true);
        check_dtype_c3k(name, sl, "Q8_0_SOA32");
        check_shape_c3k(name, sl, exp_shape);
        const int N = static_cast<int>(exp_shape[0]);
        const int K = static_cast<int>(exp_shape[1]);
        const size_t qs_b = q8_0_qs_bytes(N, K);
        const size_t exp_nb = q8_0_matrix_bytes(N, K);
        if (sl.nbytes != exp_nb) {
            throw std::runtime_error("C3K Q8_0_SOA32 nbytes mismatch for " + name);
        }
        void* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, sl.nbytes));
        CUDA_CHECK(cudaMemcpy(d_ptr, sl.host_ptr, sl.nbytes, cudaMemcpyHostToDevice));
        gpu_allocs_.push_back(d_ptr);
        vram_bytes_ += sl.nbytes;
        has_quantized_core_ = true;
        const auto* base_u8 = static_cast<const uint8_t*>(d_ptr);
        return Q8DeviceMatrix{reinterpret_cast<const int8_t*>(base_u8),
                              reinterpret_cast<const uint16_t*>(base_u8 + qs_b)};
    };

    auto upload_as_f32 = [&](const std::string& name, const std::vector<int64_t>& exp_shape,
                             const std::string& exp_disk_dtype, bool neg_exp_transform = false) -> float* {
        const TensorSlice& sl = get_slice(name, /*check_sha=*/true);
        check_dtype_c3k(name, sl, exp_disk_dtype);
        check_shape_c3k(name, sl, exp_shape);
        size_t numel = 1;
        for (int64_t d : exp_shape) numel *= static_cast<size_t>(d);

        std::vector<float> tmp(numel);
        if (exp_disk_dtype == "F32") {
            std::memcpy(tmp.data(), sl.host_ptr, numel * sizeof(float));
        } else if (exp_disk_dtype == "BF16") {
            const auto* src = static_cast<const uint16_t*>(sl.host_ptr);
            for (size_t i = 0; i < numel; ++i) {
                tmp[i] = bf16_to_f32_host(src[i]);
            }
        } else {
            throw std::runtime_error("Unsupported disk dtype in .c3k: " + exp_disk_dtype);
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

    const bool want_hugepages = gpu_behind_translating_iommu();

    // Upload global BF16/FP32 core tensors (identical to Phase 2 safetensors loader)
    if (opts.load_embeddings) {
        if (opts.pin_embeddings_host) {
            const TensorSlice& sl = get_slice("backbone.embeddings.weight", /*check_sha=*/true);
            check_dtype_c3k("backbone.embeddings.weight", sl, "BF16");
            check_shape_c3k("backbone.embeddings.weight", sl, {cfg_.vocab_size, cfg_.hidden_size});
            size_t mm_b = 0;
            void* h_ptr = alloc_hugepage_mmap(sl.nbytes, want_hugepages, mm_b);
            if (h_ptr != nullptr) {
                std::memcpy(h_ptr, sl.host_ptr, sl.nbytes);
                if (cudaHostRegister(h_ptr, sl.nbytes, cudaHostRegisterDefault) == cudaSuccess) {
                    registered_host_slabs_.push_back(RegisteredHostSlab{h_ptr, mm_b, sl.nbytes, true, want_hugepages});
                    pinned_host_bytes_ += sl.nbytes;
                    h_embeddings_pinned = static_cast<const uint16_t*>(h_ptr);
                } else {
                    (void)cudaGetLastError();
                    ::munmap(h_ptr, mm_b);
                    h_ptr = nullptr;
                }
            }
            if (h_ptr == nullptr) {
                CUDA_CHECK(cudaMallocHost(&h_ptr, sl.nbytes));
                std::memcpy(h_ptr, sl.host_ptr, sl.nbytes);
                pinned_host_allocs_.push_back(h_ptr);
                pinned_host_bytes_ += sl.nbytes;
                h_embeddings_pinned = static_cast<const uint16_t*>(h_ptr);
            }
        } else {
            d_embeddings = upload_bf16("backbone.embeddings.weight", {cfg_.vocab_size, cfg_.hidden_size});
        }
    }
    if (opts.load_lm_head) {
        d_norm_f = upload_as_f32("backbone.norm_f.weight", {cfg_.hidden_size}, "BF16");
        const TensorSlice& lm_sl = get_slice("lm_head.weight", /*check_sha=*/false);
        if (lm_sl.dtype == "Q8_0_SOA32") {
            d_lm_head_q8 = upload_q8_matrix("lm_head.weight", {cfg_.vocab_size, cfg_.hidden_size});
        } else {
            d_lm_head = upload_bf16("lm_head.weight", {cfg_.vocab_size, cfg_.hidden_size});
        }
    }

    std::unordered_set<int> wanted;
    if (opts.load_all_layers) {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) wanted.insert(i);
    } else {
        for (int l : opts.only_layers) wanted.insert(l);
    }

    // Optional: load the entire 15.389 GiB routed-experts slab into CUDA pinned host RAM.
    // Behind a translating IOMMU (DMA-FQ on KING), allocate via anonymous mmap + MADV_HUGEPAGE +
    // parallel OpenMP pread() page touch + cudaHostRegister (upstream PR #1058 pattern, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all), guaranteeing
    // 2 MiB THP backing and eliminating single-threaded cudaMallocHost startup latency!
    uint8_t* pinned_experts_base = nullptr;
    if (opts.pin_experts_host && opts.load_all_layers) {
        const size_t exp_bytes = static_cast<size_t>(hdr.experts_data_bytes);
        auto parallel_pread_slab = [&](uint8_t* dst) {
            constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
            const int n_chunks = static_cast<int>((exp_bytes + kChunk - 1ULL) / kChunk);
            int read_err = 0;
            #pragma omp parallel for schedule(dynamic, 1) num_threads(8)
            for (int ci = 0; ci < n_chunks; ++ci) {
                const size_t off = static_cast<size_t>(ci) * kChunk;
                const size_t len = std::min(kChunk, exp_bytes - off);
                size_t got = 0;
                while (got < len) {
                    const ssize_t r = ::pread(fd, dst + off + got, len - got,
                                              static_cast<off_t>(hdr.experts_data_offset + off + got));
                    if (r <= 0) {
                        #pragma omp atomic write
                        read_err = 1;
                        break;
                    }
                    got += static_cast<size_t>(r);
                }
            }
            if (read_err != 0) {
                throw std::runtime_error("pread() failed reading routed experts into pinned RAM from " + c3k_path);
            }
        };

        size_t mm_b = 0;
        void* h_exp = alloc_hugepage_mmap(exp_bytes, want_hugepages, mm_b);
        if (h_exp != nullptr) {
            parallel_pread_slab(static_cast<uint8_t*>(h_exp));
            if (cudaHostRegister(h_exp, exp_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                registered_host_slabs_.push_back(RegisteredHostSlab{h_exp, mm_b, exp_bytes, true, want_hugepages});
                pinned_host_bytes_ += exp_bytes;
                pinned_experts_base = static_cast<uint8_t*>(h_exp);
            } else {
                (void)cudaGetLastError();
                ::munmap(h_exp, mm_b);
                h_exp = nullptr;
            }
        }
        if (pinned_experts_base == nullptr) {
            CUDA_CHECK(cudaMallocHost(&h_exp, exp_bytes));
            pinned_host_allocs_.push_back(h_exp);
            pinned_host_bytes_ += exp_bytes;
            pinned_experts_base = static_cast<uint8_t*>(h_exp);
            parallel_pread_slab(pinned_experts_base);
        }
        experts_are_pinned_ = true;
    }

    // Upload per-layer core weights + bind routing-order contiguous IQ4_NL_SOA32 expert pointers
    layers.resize(cfg_.num_hidden_layers);
    all_h_expert_iq4.assign(static_cast<size_t>(cfg_.num_moe_layers) * cfg_.n_routed_experts, nullptr);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lw = layers[i];
        lw.type = cfg_.layer_types[i];
        if (wanted.find(i) == wanted.end()) continue;

        const std::string pfx = "backbone.layers." + std::to_string(i) + ".";
        lw.d_norm = upload_as_f32(pfx + "norm.weight", {cfg_.hidden_size}, "BF16");

        if (lw.type == LayerType::Attention) {
            const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
            const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
            const TensorSlice& q_sl = get_slice(pfx + "mixer.q_proj.weight", /*check_sha=*/false);
            if (q_sl.dtype == "IQ4_NL_SOA32") {
                lw.attn_is_iq4 = true;
                lw.d_q_proj_iq4 = upload_iq4_matrix(pfx + "mixer.q_proj.weight", {q_dim, cfg_.hidden_size});
                lw.d_k_proj_iq4 = upload_iq4_matrix(pfx + "mixer.k_proj.weight", {kv_dim, cfg_.hidden_size});
                lw.d_v_proj_iq4 = upload_iq4_matrix(pfx + "mixer.v_proj.weight", {kv_dim, cfg_.hidden_size});
                lw.d_o_proj_iq4 = upload_iq4_matrix(pfx + "mixer.o_proj.weight", {cfg_.hidden_size, q_dim});
            } else {
                lw.d_q_proj = upload_bf16(pfx + "mixer.q_proj.weight", {q_dim, cfg_.hidden_size});
                lw.d_k_proj = upload_bf16(pfx + "mixer.k_proj.weight", {kv_dim, cfg_.hidden_size});
                lw.d_v_proj = upload_bf16(pfx + "mixer.v_proj.weight", {kv_dim, cfg_.hidden_size});
                lw.d_o_proj = upload_bf16(pfx + "mixer.o_proj.weight", {cfg_.hidden_size, q_dim});
            }
        } else if (lw.type == LayerType::MoE) {
            const int mslot = cfg_.layer_type_slot[i];
            lw.d_gate_weight = upload_as_f32(pfx + "mixer.gate.weight", {cfg_.n_routed_experts, cfg_.hidden_size}, "BF16");
            lw.d_e_score_correction_bias = upload_as_f32(pfx + "mixer.gate.e_score_correction_bias", {cfg_.n_routed_experts}, "F32");
            const TensorSlice& su_sl = get_slice(pfx + "mixer.shared_experts.up_proj.weight", /*check_sha=*/false);
            if (su_sl.dtype == "IQ4_NL_SOA32") {
                lw.shared_is_iq4 = true;
                lw.d_shared_up_iq4 = upload_iq4_matrix(pfx + "mixer.shared_experts.up_proj.weight", {cfg_.moe_shared_expert_intermediate_size, cfg_.hidden_size});
                lw.d_shared_down_iq4 = upload_iq4_matrix(pfx + "mixer.shared_experts.down_proj.weight", {cfg_.hidden_size, cfg_.moe_shared_expert_intermediate_size});
            } else {
                lw.d_shared_up = upload_bf16(pfx + "mixer.shared_experts.up_proj.weight", {cfg_.moe_shared_expert_intermediate_size, cfg_.hidden_size});
                lw.d_shared_down = upload_bf16(pfx + "mixer.shared_experts.down_proj.weight", {cfg_.hidden_size, cfg_.moe_shared_expert_intermediate_size});
            }

            lw.h_expert_iq4.resize(cfg_.n_routed_experts, nullptr);
            for (int e = 0; e < cfg_.n_routed_experts; ++e) {
                const std::string ep = pfx + "mixer.experts." + std::to_string(e) + ".";
                const TensorSlice& s_up = get_slice(ep + "up_proj.weight", /*check_sha=*/false);
                const TensorSlice& s_dn = get_slice(ep + "down_proj.weight", /*check_sha=*/false);
                check_dtype_c3k(ep + "up_proj.weight", s_up, "IQ4_NL_SOA32");
                check_shape_c3k(ep + "up_proj.weight", s_up, {cfg_.moe_intermediate_size, cfg_.hidden_size});
                check_dtype_c3k(ep + "down_proj.weight", s_dn, "IQ4_NL_SOA32");
                check_shape_c3k(ep + "down_proj.weight", s_dn, {cfg_.hidden_size, cfg_.moe_intermediate_size});
                const auto* p_up = static_cast<const uint8_t*>(s_up.host_ptr);
                const auto* p_dn = static_cast<const uint8_t*>(s_dn.host_ptr);
                if (p_up + expert_up_bytes_ != p_dn || s_up.nbytes != expert_up_bytes_ ||
                    s_dn.nbytes != (expert_stride_bytes_ - expert_up_bytes_)) {
                    throw std::runtime_error("Non-contiguous expert slab in .c3k at " + ep);
                }
                const uint8_t* ptr = p_up;
                if (pinned_experts_base != nullptr) {
                    const size_t rel_off = static_cast<size_t>(p_up - (base + hdr.experts_data_offset));
                    ptr = pinned_experts_base + rel_off;
                }
                lw.h_expert_iq4[e] = ptr;
                all_h_expert_iq4[static_cast<size_t>(mslot) * cfg_.n_routed_experts + e] = ptr;
            }
        } else if (lw.type == LayerType::Mamba2) {
            const TensorSlice& in_sl = get_slice(pfx + "mixer.in_proj.weight", /*check_sha=*/false);
            const TensorSlice& out_sl = get_slice(pfx + "mixer.out_proj.weight", /*check_sha=*/false);
            if (in_sl.dtype == "Q8_0_SOA32_DTBF16" || in_sl.dtype == "Q8_0_SOA32") {
                const TensorSlice& in_chk = get_slice(pfx + "mixer.in_proj.weight", /*check_sha=*/true);
                check_shape_c3k(pfx + "mixer.in_proj.weight", in_chk, {cfg_.mamba_in_proj_dim, cfg_.hidden_size});
                lw.mamba_is_q8 = true;
                has_quantized_core_ = true;
                if (in_chk.dtype == "Q8_0_SOA32_DTBF16") {
                    const int N_q8 = cfg_.mamba_d_inner + cfg_.mamba_conv_dim;
                    const int N_dt = cfg_.mamba_num_heads;
                    const int K = cfg_.hidden_size;
                    const size_t exp_nb = q8_0_dtbf16_matrix_bytes(N_q8, N_dt, K);
                    if (in_chk.nbytes != exp_nb) {
                        throw std::runtime_error("C3K Q8_0_SOA32_DTBF16 nbytes mismatch for " + pfx + "mixer.in_proj.weight");
                    }
                    void* d_ptr = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_ptr, in_chk.nbytes));
                    CUDA_CHECK(cudaMemcpy(d_ptr, in_chk.host_ptr, in_chk.nbytes, cudaMemcpyHostToDevice));
                    gpu_allocs_.push_back(d_ptr);
                    vram_bytes_ += in_chk.nbytes;
                    const auto* base_u8 = static_cast<const uint8_t*>(d_ptr);
                    lw.mamba_in_q8_rows = N_q8;
                    lw.d_ssm_in_q8 = Q8DeviceMatrix{
                        reinterpret_cast<const int8_t*>(base_u8),
                        reinterpret_cast<const uint16_t*>(base_u8 + q8_0_qs_bytes(N_q8, K))
                    };
                    lw.d_ssm_in_dt_bf16 = reinterpret_cast<bf16_t*>(
                        const_cast<uint8_t*>(base_u8 + q8_0_dtbf16_dt_offset(N_q8, K)));
                } else {
                    lw.mamba_in_q8_rows = cfg_.mamba_in_proj_dim;
                    lw.d_ssm_in_q8 = upload_q8_matrix(pfx + "mixer.in_proj.weight", {cfg_.mamba_in_proj_dim, cfg_.hidden_size});
                    lw.d_ssm_in_dt_bf16 = nullptr;
                }
                if (out_sl.dtype != "Q8_0_SOA32") {
                    throw std::runtime_error("Expected Q8_0_SOA32 for " + pfx + "mixer.out_proj.weight");
                }
                lw.d_ssm_out_q8 = upload_q8_matrix(pfx + "mixer.out_proj.weight", {cfg_.hidden_size, cfg_.mamba_d_inner});
            } else if (opts.tinker_mamba_q8) {
                lw.mamba_is_q8 = true;
                has_quantized_core_ = true;
                auto upload_bf16_as_q8 = [&](const std::string& name, int N_tot, int N_q8, int K) -> Q8DeviceMatrix {
                    const TensorSlice& sl = get_slice(name, /*check_sha=*/true);
                    check_dtype_c3k(name, sl, "BF16");
                    check_shape_c3k(name, sl, {N_tot, K});
                    const size_t qs_b = q8_0_qs_bytes(N_q8, K);
                    const size_t tot_b = q8_0_matrix_bytes(N_q8, K);
                    std::vector<uint8_t> buf(tot_b);
                    auto* qs_dst = reinterpret_cast<int8_t*>(buf.data());
                    auto* sc_dst = reinterpret_cast<uint16_t*>(buf.data() + qs_b);
                    const auto* src_bf16 = static_cast<const uint16_t*>(sl.host_ptr);
                    const int nb = K / kQ80BlockSize;
                    #pragma omp parallel for schedule(static)
                    for (int row = 0; row < N_q8; ++row) {
                        float xb[32];
                        const uint16_t* sr = src_bf16 + static_cast<size_t>(row) * K;
                        int8_t* qr = qs_dst + static_cast<size_t>(row) * K;
                        uint16_t* sc = sc_dst + static_cast<size_t>(row) * nb;
                        for (int b = 0; b < nb; ++b) {
                            for (int j = 0; j < 32; ++j) xb[j] = bf16_to_f32_host(sr[static_cast<size_t>(b) * 32 + j]);
                            quantize_block_q8_0(xb, qr + static_cast<size_t>(b) * 32, sc[b]);
                        }
                    }
                    void* d_ptr = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_ptr, tot_b));
                    CUDA_CHECK(cudaMemcpy(d_ptr, buf.data(), tot_b, cudaMemcpyHostToDevice));
                    gpu_allocs_.push_back(d_ptr);
                    vram_bytes_ += tot_b;
                    const auto* base_u8 = static_cast<const uint8_t*>(d_ptr);
                    return Q8DeviceMatrix{reinterpret_cast<const int8_t*>(base_u8),
                                          reinterpret_cast<const uint16_t*>(base_u8 + qs_b)};
                };
                const int N_q8 = opts.tinker_mamba_keep_dt_bf16
                    ? (cfg_.mamba_d_inner + cfg_.mamba_conv_dim) : cfg_.mamba_in_proj_dim;
                lw.mamba_in_q8_rows = N_q8;
                lw.d_ssm_in_q8 = upload_bf16_as_q8(pfx + "mixer.in_proj.weight", cfg_.mamba_in_proj_dim, N_q8, cfg_.hidden_size);
                if (opts.tinker_mamba_keep_dt_bf16) {
                    const TensorSlice& sl = get_slice(pfx + "mixer.in_proj.weight", /*check_sha=*/false);
                    const int dt_row0 = cfg_.mamba_d_inner + cfg_.mamba_conv_dim; // 10240
                    const size_t dt_bytes = static_cast<size_t>(cfg_.mamba_num_heads) * cfg_.hidden_size * sizeof(uint16_t);
                    const auto* src_dt = static_cast<const uint16_t*>(sl.host_ptr) + static_cast<size_t>(dt_row0) * cfg_.hidden_size;
                    void* d_dt = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_dt, dt_bytes));
                    CUDA_CHECK(cudaMemcpy(d_dt, src_dt, dt_bytes, cudaMemcpyHostToDevice));
                    gpu_allocs_.push_back(d_dt);
                    vram_bytes_ += dt_bytes;
                    lw.d_ssm_in_dt_bf16 = static_cast<bf16_t*>(d_dt);
                }
                lw.d_ssm_out_q8 = upload_bf16_as_q8(pfx + "mixer.out_proj.weight", cfg_.hidden_size, cfg_.hidden_size, cfg_.mamba_d_inner);
            } else {
                lw.d_ssm_in = upload_bf16(pfx + "mixer.in_proj.weight", {cfg_.mamba_in_proj_dim, cfg_.hidden_size});
                lw.d_ssm_out = upload_bf16(pfx + "mixer.out_proj.weight", {cfg_.hidden_size, cfg_.mamba_d_inner});
            }
            lw.d_conv1d_w = upload_as_f32(pfx + "mixer.conv1d.weight", {cfg_.mamba_conv_dim, 1, cfg_.conv_kernel}, "BF16");
            lw.d_conv1d_b = upload_as_f32(pfx + "mixer.conv1d.bias", {cfg_.mamba_conv_dim}, "BF16");
            lw.d_dt_bias = upload_as_f32(pfx + "mixer.dt_bias", {cfg_.mamba_num_heads}, "BF16");
            lw.d_ssm_a = upload_as_f32(pfx + "mixer.A_log", {cfg_.mamba_num_heads}, "BF16", /*neg_exp_transform=*/true);
            lw.d_ssm_d = upload_as_f32(pfx + "mixer.D", {cfg_.mamba_num_heads}, "BF16");
            lw.d_ssm_norm = upload_as_f32(pfx + "mixer.norm.weight", {cfg_.mamba_d_inner}, "BF16");
        }
    }

    experts_are_iq4_ = true;

    // Optional Tinker Lever 1c: Build Dual-Resolution Host Shadow (Q3_NL 3.50 bpw or Q2_NL 2.50 bpw)
    // strictly for CPU-served misses; GPU VRAM cache & h_expert_iq4 stay 100% untouched IQ4_NL!
    if ((opts.tinker_cpu_shadow_bits == 3 || opts.tinker_cpu_shadow_bits == 2) && opts.load_all_layers) {
        cpu_shadow_bits_ = opts.tinker_cpu_shadow_bits;
        const int H = cfg_.hidden_size;
        const int I_exp = cfg_.moe_intermediate_size;
        shadow_up_qs_bytes_ = (cpu_shadow_bits_ == 3) ? q3_nl_qs_bytes(I_exp, H) : q2_nl_qs_bytes(I_exp, H);
        shadow_up_bytes_ = (cpu_shadow_bits_ == 3) ? q3_nl_matrix_bytes(I_exp, H) : q2_nl_matrix_bytes(I_exp, H);
        shadow_dn_qs_bytes_ = (cpu_shadow_bits_ == 3) ? q3_nl_qs_bytes(H, I_exp) : q2_nl_qs_bytes(H, I_exp);
        const size_t dn_b = (cpu_shadow_bits_ == 3) ? q3_nl_matrix_bytes(H, I_exp) : q2_nl_matrix_bytes(H, I_exp);
        shadow_stride_bytes_ = align_up(shadow_up_bytes_ + dn_b, 64ULL);
        const size_t total_keys = static_cast<size_t>(cfg_.num_moe_layers) * cfg_.n_routed_experts;
        shadow_host_buf_.resize(total_keys * shadow_stride_bytes_);

        std::vector<int> moe_lidx;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            if (layers[i].type == LayerType::MoE) {
                layers[i].h_expert_shadow.resize(cfg_.n_routed_experts, nullptr);
                moe_lidx.push_back(i);
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < total_keys; ++k) {
            const int mslot = static_cast<int>(k / cfg_.n_routed_experts);
            const int e = static_cast<int>(k % cfg_.n_routed_experts);
            const uint8_t* src_slab = all_h_expert_iq4[k];
            uint8_t* dst_slab = shadow_host_buf_.data() + k * shadow_stride_bytes_;
            requantize_iq4_matrix_to_qnl(
                src_slab, reinterpret_cast<const uint16_t*>(src_slab + expert_up_qs_bytes_),
                I_exp, H, cpu_shadow_bits_,
                dst_slab, reinterpret_cast<uint16_t*>(dst_slab + shadow_up_qs_bytes_));
            const uint8_t* src_dn = src_slab + expert_up_bytes_;
            uint8_t* dst_dn = dst_slab + shadow_up_bytes_;
            requantize_iq4_matrix_to_qnl(
                src_dn, reinterpret_cast<const uint16_t*>(src_dn + expert_dn_qs_bytes_),
                H, I_exp, cpu_shadow_bits_,
                dst_dn, reinterpret_cast<uint16_t*>(dst_dn + shadow_dn_qs_bytes_));
            layers[moe_lidx[mslot]].h_expert_shadow[e] = dst_slab;
        }
    }

    // Release file mmap once all core tensors are in VRAM and routed experts are in pinned host RAM
    // so process RSS does not double-count file-backed pages alongside pinned host RAM.
    if (pinned_experts_base != nullptr) {
        for (auto& sh : shards_) {
            if (sh.addr != nullptr && sh.addr != MAP_FAILED) {
                ::munmap(sh.addr, sh.file_size);
            }
            if (sh.fd >= 0) {
                ::close(sh.fd);
            }
        }
        shards_.clear();
        index_.clear();
    }
}

} // namespace cascade
