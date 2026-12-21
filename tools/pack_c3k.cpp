#include "c3k_format.h"
#include "json_min.h"
#include "model_config.h"
#include "sha256.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct SrcShard {
    int fd = -1;
    void* addr = nullptr;
    size_t size = 0;
};

struct SrcTensor {
    const void* ptr = nullptr;
    size_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct PackedTensorMeta {
    std::string name;
    std::string section; // "core" or "routed_expert"
    std::string dtype;   // "BF16", "F32", "IQ4_NL_SOA32"
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::string sha256;
};

void write_all_fd(int fd, const void* buf, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
        const size_t chunk = std::min<size_t>(nbytes - written, 1ULL << 30);
        const ssize_t w = ::write(fd, p + written, chunk);
        if (w <= 0) {
            throw std::runtime_error("write() failed while writing .c3k container");
        }
        written += static_cast<size_t>(w);
    }
}

void write_zeros_fd(int fd, size_t nbytes) {
    static const std::vector<uint8_t> kZero(1 << 20, 0);
    while (nbytes > 0) {
        const size_t chunk = std::min(nbytes, kZero.size());
        write_all_fd(fd, kZero.data(), chunk);
        nbytes -= chunk;
    }
}

size_t check_source_finite(const void* ptr, size_t nbytes, const std::string& dtype) {
    size_t bad = 0;
    if (dtype == "BF16") {
        const auto* u = static_cast<const uint16_t*>(ptr);
        const size_t n = nbytes / 2;
        for (size_t i = 0; i < n; ++i) {
            if ((u[i] & 0x7F80u) == 0x7F80u) ++bad;
        }
    } else if (dtype == "F32") {
        const auto* f = static_cast<const float*>(ptr);
        const size_t n = nbytes / 4;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(f[i])) ++bad;
        }
    }
    return bad;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

int run_verify(const std::string& c3k_path) {
    cascade::Sha256::self_test();
    const auto t0 = std::chrono::steady_clock::now();

    int fd = ::open(c3k_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open .c3k for verify: " + c3k_path);
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("fstat failed: " + c3k_path);
    }
    const size_t fsize = static_cast<size_t>(st.st_size);
    void* addr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed: " + c3k_path);
    }
    ::madvise(addr, fsize, MADV_SEQUENTIAL);

    const auto* base = static_cast<const uint8_t*>(addr);
    if (fsize < sizeof(cascade::C3kHeader)) {
        throw std::runtime_error("Truncated .c3k header");
    }
    cascade::C3kHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    if (std::memcmp(hdr.magic, cascade::kC3kMagic, 8) != 0 || hdr.version != cascade::kC3kVersion ||
        hdr.header_bytes != sizeof(cascade::C3kHeader)) {
        throw std::runtime_error("Invalid .c3k magic/version/header_bytes");
    }
    if (hdr.manifest_offset + hdr.manifest_bytes > hdr.core_data_offset ||
        hdr.core_data_offset + hdr.core_data_bytes > hdr.experts_data_offset ||
        hdr.experts_data_offset + hdr.experts_data_bytes != fsize) {
        throw std::runtime_error("Section offset/size mismatch in .c3k header");
    }

    std::string manifest_str(reinterpret_cast<const char*>(base + hdr.manifest_offset),
                             static_cast<size_t>(hdr.manifest_bytes));
    const cascade::JsonValue mdoc = cascade::parse_json(manifest_str);
    const auto& tensors = mdoc.at("tensors").arr_val;
    const size_t n_tensors = tensors.size();

    std::printf("[verify] %s: %.3f GiB (%zu tensors), checking all SHA-256 checksums...\n",
                c3k_path.c_str(), static_cast<double>(fsize) / (1024.0 * 1024.0 * 1024.0), n_tensors);
    std::fflush(stdout);

    int failures = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : failures)
    for (size_t i = 0; i < n_tensors; ++i) {
        const auto& t = tensors[i];
        const uint64_t off = static_cast<uint64_t>(t.at("offset").int_val);
        const uint64_t nb = static_cast<uint64_t>(t.at("nbytes").int_val);
        const std::string& exp_sha = t.at("sha256").str_val;
        if (off + nb > fsize) {
            ++failures;
            continue;
        }
        const std::string got = cascade::Sha256::hex(base + off, static_cast<size_t>(nb));
        if (got != exp_sha) {
#pragma omp critical
            {
                std::fprintf(stderr, "[verify] SHA-256 MISMATCH on %s: expected %s got %s\n",
                             t.at("name").str_val.c_str(), exp_sha.c_str(), got.c_str());
            }
            ++failures;
        }
    }

    ::munmap(addr, fsize);
    ::close(fd);

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (failures != 0) {
        std::fprintf(stderr, "[verify] FAIL: %d/%zu checksum mismatches (%.2fs)\n", failures, n_tensors, dt);
        return 1;
    }
    std::printf("[verify] PASS: %zu/%zu SHA-256 checksums verified bit-exact in %.2fs\n", n_tensors, n_tensors, dt);
    return 0;
}

int run_pack(const std::string& model_dir, const std::string& out_path, bool quant_core, bool quant_mamba_q8) {
    cascade::Sha256::self_test();
    const auto t_start = std::chrono::steady_clock::now();

    const cascade::ModelConfig cfg = cascade::load_model_config(model_dir);

    // 1. mmap all 13 HF safetensors shards
    const cascade::JsonValue idx_doc = cascade::parse_json_file(model_dir + "/model.safetensors.index.json");
    const auto& wmap = idx_doc.at("weight_map").obj_val;
    std::set<std::string> shard_names;
    for (const auto& kv : wmap) shard_names.insert(kv.second.str_val);

    std::vector<SrcShard> shards;
    std::unordered_map<std::string, SrcTensor> index;
    shards.reserve(shard_names.size());
    index.reserve(wmap.size());

    for (const std::string& sname : shard_names) {
        const std::string spath = model_dir + "/" + sname;
        int fd = ::open(spath.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open shard: " + spath);
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("fstat failed: " + spath);
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("mmap failed: " + spath);
        }
        ::madvise(addr, fsize, MADV_SEQUENTIAL);
        shards.push_back(SrcShard{fd, addr, fsize});

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, addr, sizeof(uint64_t));
        const char* base = static_cast<const char*>(addr);
        std::string hdr_str(base + 8, static_cast<size_t>(hdr_len));
        const cascade::JsonValue hdr = cascade::parse_json(hdr_str);
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);

        for (const auto& kv : hdr.obj_val) {
            if (kv.first == "__metadata__") continue;
            const auto& meta = kv.second;
            SrcTensor st_t;
            st_t.dtype = meta.at("dtype").str_val;
            for (const auto& d : meta.at("shape").arr_val) st_t.shape.push_back(d.int_val);
            const auto& offs = meta.at("data_offsets").arr_val;
            const size_t start = static_cast<size_t>(offs[0].int_val);
            const size_t end = static_cast<size_t>(offs[1].int_val);
            st_t.ptr = base + data_base + start;
            st_t.nbytes = end - start;
            index.emplace(kv.first, std::move(st_t));
        }
    }

    if (index.size() != 6243) {
        throw std::runtime_error("Expected 6243 checkpoint tensors, found " + std::to_string(index.size()));
    }

    auto get_checked = [&](const std::string& name, const std::string& exp_dtype,
                           const std::vector<int64_t>& exp_shape) -> const SrcTensor& {
        auto it = index.find(name);
        if (it == index.end()) throw std::runtime_error("Missing tensor: " + name);
        if (it->second.dtype != exp_dtype) {
            throw std::runtime_error("Dtype mismatch for " + name + ": " + it->second.dtype + " != " + exp_dtype);
        }
        if (it->second.shape != exp_shape) {
            throw std::runtime_error("Shape mismatch for " + name);
        }
        return it->second;
    };

    // 2. Build ordered list of all 355 non-expert core tensors.
    //    - BF16-core mode (v1): all 355 tensors stay raw BF16/F32.
    //    - Quantized-core mode (Step 5, approved 2026-12-19 per Phase 1 GGUF map):
    //        shared_experts -> IQ4_NL_SOA32 (32-wide)
    //        attention Q/K/V/O -> IQ4_NL_SOA32 (32-wide, Q/K strictly UN-PERMUTED)
    //        lm_head -> Q8_0_SOA32 (32-wide symmetric)
    //        ALL Mamba-2 tensors (Rule 3), embeddings, routers, and norms stay strictly BF16/F32!
    //    - Mamba-Q8 mode (Slice A, Attila Rule 3 waiver 2026-12-20):
    //        same as Quantized-core PLUS weight-only Mamba-2 in_proj -> Q8_0_SOA32_DTBF16
    //        (rows 0..10239 Q8_0_SOA32 + rows 10240..10303 dt[64] preserved bit-exact BF16)
    //        and out_proj -> Q8_0_SOA32. conv1d, dt_bias, A_log, D, norm stay strictly BF16;
    //        runtime SSM & conv states stay strictly FP32.
    struct CoreSpec {
        std::string name;
        std::string src_dtype;
        std::string dst_dtype;
        std::vector<int64_t> shape;
    };
    std::vector<CoreSpec> core_specs;
    core_specs.reserve(355);

    const std::string q_attn = quant_core ? "IQ4_NL_SOA32" : "BF16";
    const std::string q_sh   = quant_core ? "IQ4_NL_SOA32" : "BF16";
    const std::string q_lm   = quant_core ? "Q8_0_SOA32"   : "BF16";
    const std::string q_m_in  = quant_mamba_q8 ? "Q8_0_SOA32_DTBF16" : "BF16";
    const std::string q_m_out = quant_mamba_q8 ? "Q8_0_SOA32"        : "BF16";
    const std::string profile_name = quant_mamba_q8 ? "iq4nl_q8lm_mambaq8_dtbf16"
                                                    : (quant_core ? "iq4nl_q8lm_ssmbf16" : "bf16_core");

    core_specs.push_back({"backbone.embeddings.weight", "BF16", "BF16", {cfg.vocab_size, cfg.hidden_size}});
    core_specs.push_back({"backbone.norm_f.weight", "BF16", "BF16", {cfg.hidden_size}});
    core_specs.push_back({"lm_head.weight", "BF16", q_lm, {cfg.vocab_size, cfg.hidden_size}});

    std::vector<int> moe_layer_indices;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string pfx = "backbone.layers." + std::to_string(l) + ".";
        core_specs.push_back({pfx + "norm.weight", "BF16", "BF16", {cfg.hidden_size}});
        const auto lt = cfg.layer_types[l];
        if (lt == cascade::LayerType::Attention) {
            const int q_dim = cfg.num_attention_heads * cfg.head_dim;
            const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            core_specs.push_back({pfx + "mixer.q_proj.weight", "BF16", q_attn, {q_dim, cfg.hidden_size}});
            core_specs.push_back({pfx + "mixer.k_proj.weight", "BF16", q_attn, {kv_dim, cfg.hidden_size}});
            core_specs.push_back({pfx + "mixer.v_proj.weight", "BF16", q_attn, {kv_dim, cfg.hidden_size}});
            core_specs.push_back({pfx + "mixer.o_proj.weight", "BF16", q_attn, {cfg.hidden_size, q_dim}});
        } else if (lt == cascade::LayerType::MoE) {
            moe_layer_indices.push_back(l);
            core_specs.push_back({pfx + "mixer.gate.weight", "BF16", "BF16", {cfg.n_routed_experts, cfg.hidden_size}});
            core_specs.push_back({pfx + "mixer.gate.e_score_correction_bias", "F32", "F32", {cfg.n_routed_experts}});
            core_specs.push_back({pfx + "mixer.shared_experts.up_proj.weight", "BF16", q_sh, {cfg.moe_shared_expert_intermediate_size, cfg.hidden_size}});
            core_specs.push_back({pfx + "mixer.shared_experts.down_proj.weight", "BF16", q_sh, {cfg.hidden_size, cfg.moe_shared_expert_intermediate_size}});
        } else {
            // Mamba-2: BF16 by default (Rule 3); weight-only Q8_0_SOA32 + BF16 dt[64] only under --pack-mambaq8 waiver.
            core_specs.push_back({pfx + "mixer.in_proj.weight", "BF16", q_m_in, {cfg.mamba_in_proj_dim, cfg.hidden_size}});
            core_specs.push_back({pfx + "mixer.conv1d.weight", "BF16", "BF16", {cfg.mamba_conv_dim, 1, cfg.conv_kernel}});
            core_specs.push_back({pfx + "mixer.conv1d.bias", "BF16", "BF16", {cfg.mamba_conv_dim}});
            core_specs.push_back({pfx + "mixer.dt_bias", "BF16", "BF16", {cfg.mamba_num_heads}});
            core_specs.push_back({pfx + "mixer.A_log", "BF16", "BF16", {cfg.mamba_num_heads}});
            core_specs.push_back({pfx + "mixer.D", "BF16", "BF16", {cfg.mamba_num_heads}});
            core_specs.push_back({pfx + "mixer.norm.weight", "BF16", "BF16", {cfg.mamba_d_inner}});
            core_specs.push_back({pfx + "mixer.out_proj.weight", "BF16", q_m_out, {cfg.hidden_size, cfg.mamba_d_inner}});
        }
    }

    if (core_specs.size() != 355 || moe_layer_indices.size() != 23) {
        throw std::runtime_error("Unexpected core tensor count or MoE layer count");
    }

    // 3. Open output file and reserve 4 MiB for header + embedded JSON manifest
    int out_fd = ::open(out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) throw std::runtime_error("Failed to create output container: " + out_path);

    const uint64_t core_data_offset = cascade::kC3kReservedManifestRegion;
    write_zeros_fd(out_fd, static_cast<size_t>(core_data_offset));

    // Precompute core tensor offsets, quantize non-Mamba dense core if enabled, validate finiteness & compute SHA-256
    std::vector<PackedTensorMeta> all_meta;
    all_meta.reserve(6243);

    std::vector<const SrcTensor*> core_srcs(core_specs.size(), nullptr);
    std::vector<std::vector<uint8_t>> core_qbufs(core_specs.size());
    std::vector<PackedTensorMeta> core_meta(core_specs.size());
    uint64_t cur_off = core_data_offset;
    for (size_t i = 0; i < core_specs.size(); ++i) {
        cur_off = cascade::align_up(cur_off, cascade::kC3kTensorAlign);
        const SrcTensor& st = get_checked(core_specs[i].name, core_specs[i].src_dtype, core_specs[i].shape);
        core_srcs[i] = &st;
        uint64_t out_nb = st.nbytes;
        if (core_specs[i].dst_dtype == "IQ4_NL_SOA32") {
            const int N = static_cast<int>(st.shape[0]);
            const int K = static_cast<int>(st.shape[1]);
            out_nb = cascade::iq4_nl_matrix_bytes(N, K);
            core_qbufs[i].resize(out_nb);
        } else if (core_specs[i].dst_dtype == "Q8_0_SOA32") {
            const int N = static_cast<int>(st.shape[0]);
            const int K = static_cast<int>(st.shape[1]);
            out_nb = cascade::q8_0_matrix_bytes(N, K);
            core_qbufs[i].resize(out_nb);
        } else if (core_specs[i].dst_dtype == "Q8_0_SOA32_DTBF16") {
            const int N_q8 = cfg.mamba_d_inner + cfg.mamba_conv_dim;
            const int N_dt = cfg.mamba_num_heads;
            const int K = static_cast<int>(st.shape[1]);
            if (static_cast<int>(st.shape[0]) != N_q8 + N_dt) {
                throw std::runtime_error("Unexpected shape for Q8_0_SOA32_DTBF16 tensor " + core_specs[i].name);
            }
            out_nb = cascade::q8_0_dtbf16_matrix_bytes(N_q8, N_dt, K);
            core_qbufs[i].resize(out_nb);
        }
        core_meta[i].name = core_specs[i].name;
        core_meta[i].section = "core";
        core_meta[i].dtype = core_specs[i].dst_dtype;
        core_meta[i].shape = st.shape;
        core_meta[i].offset = cur_off;
        core_meta[i].nbytes = out_nb;
        cur_off += out_nb;
    }
    const uint64_t core_data_bytes = cur_off - core_data_offset;
    const uint64_t experts_data_offset = cascade::align_up(cur_off, cascade::kC3kPageAlign);

    std::printf("[pack] Processing & hashing 355 non-expert core tensors (%.3f GiB, profile=%s)...\n",
                static_cast<double>(core_data_bytes) / (1024.0 * 1024.0 * 1024.0),
                profile_name.c_str());
    std::fflush(stdout);

    size_t core_non_finite = 0;
    // Handle Q8_0_SOA32 & Q8_0_SOA32_DTBF16 tensors with row-level OpenMP parallelism first
    for (size_t i = 0; i < core_specs.size(); ++i) {
        if (core_specs[i].dst_dtype != "Q8_0_SOA32" && core_specs[i].dst_dtype != "Q8_0_SOA32_DTBF16") continue;
        const bool has_dt = (core_specs[i].dst_dtype == "Q8_0_SOA32_DTBF16");
        const int N_tot = static_cast<int>(core_srcs[i]->shape[0]);
        const int N_q8 = has_dt ? (cfg.mamba_d_inner + cfg.mamba_conv_dim) : N_tot;
        const int N_dt = N_tot - N_q8;
        const int K = static_cast<int>(core_srcs[i]->shape[1]);
        const int nb = K / cascade::kQ80BlockSize;
        const auto* src_bf16 = static_cast<const uint16_t*>(core_srcs[i]->ptr);
        auto* qs_base = reinterpret_cast<int8_t*>(core_qbufs[i].data());
        auto* sc_base = reinterpret_cast<uint16_t*>(core_qbufs[i].data() + cascade::q8_0_qs_bytes(N_q8, K));
        size_t q8_nf = 0;
#pragma omp parallel for schedule(static) reduction(+ : q8_nf)
        for (int row = 0; row < N_q8; ++row) {
            const uint16_t* srow = src_bf16 + static_cast<size_t>(row) * K;
            int8_t* qrow = qs_base + static_cast<size_t>(row) * K;
            uint16_t* scrow = sc_base + static_cast<size_t>(row) * nb;
            float xb[32];
            for (int b = 0; b < nb; ++b) {
                const uint16_t* sblk = srow + static_cast<size_t>(b) * 32ULL;
                for (int j = 0; j < 32; ++j) {
                    const float v = cascade::bf16_to_f32_host(sblk[j]);
                    if (!std::isfinite(v)) ++q8_nf;
                    xb[j] = v;
                }
                cascade::quantize_block_q8_0(xb, qrow + static_cast<size_t>(b) * 32ULL, scrow[b]);
            }
        }
        if (has_dt) {
            const uint16_t* src_dt = src_bf16 + static_cast<size_t>(N_q8) * K;
            const size_t dt_bytes = static_cast<size_t>(N_dt) * K * sizeof(uint16_t);
            q8_nf += check_source_finite(src_dt, dt_bytes, "BF16");
            std::memcpy(core_qbufs[i].data() + cascade::q8_0_dtbf16_dt_offset(N_q8, K), src_dt, dt_bytes);
        }
        core_non_finite += q8_nf;
        core_meta[i].sha256 = cascade::Sha256::hex(core_qbufs[i].data(), core_qbufs[i].size());
    }

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : core_non_finite)
    for (size_t i = 0; i < core_specs.size(); ++i) {
        if (core_specs[i].dst_dtype == "Q8_0_SOA32" || core_specs[i].dst_dtype == "Q8_0_SOA32_DTBF16") continue;
        if (core_specs[i].dst_dtype == "IQ4_NL_SOA32") {
            const int N = static_cast<int>(core_srcs[i]->shape[0]);
            const int K = static_cast<int>(core_srcs[i]->shape[1]);
            uint8_t* qs = core_qbufs[i].data();
            auto* sc = reinterpret_cast<uint16_t*>(core_qbufs[i].data() + cascade::iq4_nl_qs_bytes(N, K));
            core_non_finite += cascade::quantize_bf16_matrix_iq4_nl_soa32(
                static_cast<const uint16_t*>(core_srcs[i]->ptr), N, K, qs, sc);
            core_meta[i].sha256 = cascade::Sha256::hex(core_qbufs[i].data(), core_qbufs[i].size());
        } else {
            core_non_finite += check_source_finite(core_srcs[i]->ptr, core_srcs[i]->nbytes, core_srcs[i]->dtype);
            core_meta[i].sha256 = cascade::Sha256::hex(core_srcs[i]->ptr, core_srcs[i]->nbytes);
        }
    }
    if (core_non_finite != 0) {
        throw std::runtime_error("Found non-finite values in non-expert core tensors: " + std::to_string(core_non_finite));
    }

    // Write core section sequentially with exact alignment padding
    uint64_t file_pos = core_data_offset;
    for (size_t i = 0; i < core_specs.size(); ++i) {
        if (core_meta[i].offset > file_pos) {
            write_zeros_fd(out_fd, static_cast<size_t>(core_meta[i].offset - file_pos));
            file_pos = core_meta[i].offset;
        }
        const void* wptr = core_qbufs[i].empty() ? core_srcs[i]->ptr : core_qbufs[i].data();
        const size_t wnb = core_qbufs[i].empty() ? core_srcs[i]->nbytes : core_qbufs[i].size();
        write_all_fd(out_fd, wptr, wnb);
        file_pos += wnb;
        core_qbufs[i].clear();
        core_qbufs[i].shrink_to_fit();
        all_meta.push_back(core_meta[i]);
    }
    if (experts_data_offset > file_pos) {
        write_zeros_fd(out_fd, static_cast<size_t>(experts_data_offset - file_pos));
        file_pos = experts_data_offset;
    }

    // 4. Quantize & pack all 23 MoE layers * 128 routed experts into IQ4_NL_SOA32 in routing order
    const int H = cfg.hidden_size;             // 2688
    const int I_exp = cfg.moe_intermediate_size; // 1856
    const int E = cfg.n_routed_experts;        // 128
    const size_t up_qs_bytes = cascade::iq4_nl_qs_bytes(I_exp, H);
    const size_t up_sc_bytes = cascade::iq4_nl_scales_bytes(I_exp, H);
    const size_t up_bytes = cascade::iq4_nl_matrix_bytes(I_exp, H);
    const size_t dn_qs_bytes = cascade::iq4_nl_qs_bytes(H, I_exp);
    const size_t dn_sc_bytes = cascade::iq4_nl_scales_bytes(H, I_exp);
    const size_t dn_bytes = cascade::iq4_nl_matrix_bytes(H, I_exp);
    const size_t expert_stride = up_bytes + dn_bytes;
    const size_t layer_slab_bytes = static_cast<size_t>(E) * expert_stride;

    std::vector<uint8_t> layer_buf(layer_slab_bytes);
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::printf("[pack] Quantizing 23 MoE layers x 128 experts (5,888 tensors -> IQ4_NL_SOA32, %d threads)...\n", n_threads);
    std::fflush(stdout);

    for (size_t mslot = 0; mslot < moe_layer_indices.size(); ++mslot) {
        const auto t_l0 = std::chrono::steady_clock::now();
        const int lidx = moe_layer_indices[mslot];
        const std::string pfx = "backbone.layers." + std::to_string(lidx) + ".mixer.experts.";

        std::vector<const uint16_t*> src_up(E, nullptr);
        std::vector<const uint16_t*> src_dn(E, nullptr);
        std::vector<std::string> name_up(E), name_dn(E);
        for (int e = 0; e < E; ++e) {
            name_up[e] = pfx + std::to_string(e) + ".up_proj.weight";
            name_dn[e] = pfx + std::to_string(e) + ".down_proj.weight";
            const SrcTensor& su = get_checked(name_up[e], "BF16", {I_exp, H});
            const SrcTensor& sd = get_checked(name_dn[e], "BF16", {H, I_exp});
            src_up[e] = static_cast<const uint16_t*>(su.ptr);
            src_dn[e] = static_cast<const uint16_t*>(sd.ptr);
        }

        std::vector<std::string> sha_up(E), sha_dn(E);
        size_t layer_non_finite = 0;

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : layer_non_finite)
        for (int task = 0; task < 2 * E; ++task) {
            const int e = task / 2;
            const bool is_dn = (task % 2) == 1;
            uint8_t* exp_dst = layer_buf.data() + static_cast<size_t>(e) * expert_stride;
            if (!is_dn) {
                uint8_t* qs = exp_dst;
                auto* sc = reinterpret_cast<uint16_t*>(exp_dst + up_qs_bytes);
                layer_non_finite += cascade::quantize_bf16_matrix_iq4_nl_soa32(src_up[e], I_exp, H, qs, sc);
                sha_up[e] = cascade::Sha256::hex(exp_dst, up_bytes);
            } else {
                uint8_t* dn_dst = exp_dst + up_bytes;
                uint8_t* qs = dn_dst;
                auto* sc = reinterpret_cast<uint16_t*>(dn_dst + dn_qs_bytes);
                layer_non_finite += cascade::quantize_bf16_matrix_iq4_nl_soa32(src_dn[e], H, I_exp, qs, sc);
                sha_dn[e] = cascade::Sha256::hex(dn_dst, dn_bytes);
            }
        }

        if (layer_non_finite != 0) {
            throw std::runtime_error("Non-finite weights encountered in MoE layer " + std::to_string(lidx));
        }

        const uint64_t layer_base_off = file_pos;
        write_all_fd(out_fd, layer_buf.data(), layer_slab_bytes);
        file_pos += layer_slab_bytes;

        for (int e = 0; e < E; ++e) {
            const uint64_t exp_off = layer_base_off + static_cast<uint64_t>(e) * expert_stride;
            all_meta.push_back(PackedTensorMeta{
                name_up[e], "routed_expert", "IQ4_NL_SOA32", {I_exp, H}, exp_off, up_bytes, sha_up[e]
            });
            all_meta.push_back(PackedTensorMeta{
                name_dn[e], "routed_expert", "IQ4_NL_SOA32", {H, I_exp}, exp_off + up_bytes, dn_bytes, sha_dn[e]
            });
        }

        const double dt_l = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l0).count();
        std::printf("  [MoE %02zu/23] layer %02d packed (128 experts, %.1f MiB) in %.2fs\n",
                    mslot + 1, lidx, static_cast<double>(layer_slab_bytes) / (1024.0 * 1024.0), dt_l);
        std::fflush(stdout);
    }

    const uint64_t experts_data_bytes = file_pos - experts_data_offset;
    if (all_meta.size() != 6243) {
        throw std::runtime_error("Internal error: packed tensor count != 6243");
    }

    // 5. Serialize JSON manifest
    std::ostringstream js;
    js << "{\n";
    js << "  \"format\": \"C3KPACK\",\n";
    js << "  \"version\": " << cascade::kC3kVersion << ",\n";
    js << "  \"model_id\": \"nvidia/Nemotron-Labs-Cascade-3-30B-A3B\",\n";
    js << "  \"source_dir\": \"" << json_escape(model_dir) << "\",\n";
    js << "  \"core_quant_profile\": \"" << profile_name << "\",\n";
    js << "  \"q_k_permuted\": false,\n";
    js << "  \"mamba_quantized\": " << (quant_mamba_q8 ? "true" : "false") << ",\n";
    if (quant_mamba_q8) {
        js << "  \"mamba_quant_spec\": {\n";
        js << "    \"in_proj_dtype\": \"Q8_0_SOA32_DTBF16\",\n";
        js << "    \"in_proj_q8_rows\": " << (cfg.mamba_d_inner + cfg.mamba_conv_dim) << ",\n";
        js << "    \"in_proj_dt_bf16_rows\": " << cfg.mamba_num_heads << ",\n";
        js << "    \"out_proj_dtype\": \"Q8_0_SOA32\",\n";
        js << "    \"ssm_state_dtype\": \"F32\",\n";
        js << "    \"conv_state_dtype\": \"F32\"\n";
        js << "  },\n";
    }
    js << "  \"total_tensors\": " << all_meta.size() << ",\n";
    js << "  \"core_tensors\": 355,\n";
    js << "  \"routed_expert_tensors\": 5888,\n";
    js << "  \"sections\": {\n";
    js << "    \"core_data_offset\": " << core_data_offset << ",\n";
    js << "    \"core_data_bytes\": " << core_data_bytes << ",\n";
    js << "    \"experts_data_offset\": " << experts_data_offset << ",\n";
    js << "    \"experts_data_bytes\": " << experts_data_bytes << ",\n";
    js << "    \"total_file_bytes\": " << file_pos << "\n";
    js << "  },\n";
    js << "  \"config\": {\n";
    js << "    \"num_hidden_layers\": " << cfg.num_hidden_layers << ",\n";
    js << "    \"hidden_size\": " << cfg.hidden_size << ",\n";
    js << "    \"vocab_size\": " << cfg.vocab_size << ",\n";
    js << "    \"layer_norm_epsilon\": " << std::setprecision(9) << cfg.rms_norm_eps << ",\n";
    js << "    \"num_attention_heads\": " << cfg.num_attention_heads << ",\n";
    js << "    \"num_key_value_heads\": " << cfg.num_key_value_heads << ",\n";
    js << "    \"head_dim\": " << cfg.head_dim << ",\n";
    js << "    \"n_routed_experts\": " << cfg.n_routed_experts << ",\n";
    js << "    \"num_experts_per_tok\": " << cfg.num_experts_per_tok << ",\n";
    js << "    \"n_shared_experts\": " << cfg.n_shared_experts << ",\n";
    js << "    \"moe_intermediate_size\": " << cfg.moe_intermediate_size << ",\n";
    js << "    \"moe_shared_expert_intermediate_size\": " << cfg.moe_shared_expert_intermediate_size << ",\n";
    js << "    \"routed_scaling_factor\": " << cfg.routed_scaling_factor << ",\n";
    js << "    \"norm_topk_prob\": " << (cfg.norm_topk_prob ? "true" : "false") << ",\n";
    js << "    \"n_group\": " << cfg.n_group << ",\n";
    js << "    \"topk_group\": " << cfg.topk_group << ",\n";
    js << "    \"mamba_num_heads\": " << cfg.mamba_num_heads << ",\n";
    js << "    \"mamba_head_dim\": " << cfg.mamba_head_dim << ",\n";
    js << "    \"ssm_state_size\": " << cfg.ssm_state_size << ",\n";
    js << "    \"n_groups\": " << cfg.n_groups << ",\n";
    js << "    \"conv_kernel\": " << cfg.conv_kernel << ",\n";
    js << "    \"chunk_size\": " << cfg.chunk_size << ",\n";
    js << "    \"bos_token_id\": " << cfg.bos_token_id << ",\n";
    js << "    \"eos_token_id\": " << cfg.eos_token_id << ",\n";
    js << "    \"pad_token_id\": " << cfg.pad_token_id << ",\n";
    js << "    \"hybrid_override_pattern\": \"" << cfg.hybrid_override_pattern << "\"\n";
    js << "  },\n";
    js << "  \"iq4_nl_spec\": {\n";
    js << "    \"block_size\": " << cascade::kIq4NlBlockSize << ",\n";
    js << "    \"layout\": \"soa_qs_then_fp16_scales\",\n";
    js << "    \"quantizer\": \"ggml_iq4_nl_ntry7\",\n";
    js << "    \"kvalues_iq4nl\": [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113],\n";
    js << "    \"expert_layout\": \"routing_order_layer_expert_up_then_down\",\n";
    js << "    \"num_moe_layers\": " << moe_layer_indices.size() << ",\n";
    js << "    \"num_experts_per_layer\": " << E << ",\n";
    js << "    \"expert_stride_bytes\": " << expert_stride << ",\n";
    js << "    \"up_proj_bytes\": " << up_bytes << ",\n";
    js << "    \"up_qs_bytes\": " << up_qs_bytes << ",\n";
    js << "    \"up_scales_bytes\": " << up_sc_bytes << ",\n";
    js << "    \"down_proj_bytes\": " << dn_bytes << ",\n";
    js << "    \"down_qs_bytes\": " << dn_qs_bytes << ",\n";
    js << "    \"down_scales_bytes\": " << dn_sc_bytes << ",\n";
    js << "    \"moe_layer_indices\": [";
    for (size_t i = 0; i < moe_layer_indices.size(); ++i) {
        if (i) js << ",";
        js << moe_layer_indices[i];
    }
    js << "]\n";
    js << "  },\n";
    if (quant_core) {
        js << "  \"q8_0_spec\": {\n";
        js << "    \"block_size\": " << cascade::kQ80BlockSize << ",\n";
        js << "    \"layout\": \"soa_i8_then_fp16_scales\",\n";
        js << "    \"quantizer\": \"ggml_q8_0_sym127\"\n";
        js << "  },\n";
    }
    js << "  \"tensors\": [\n";
    for (size_t i = 0; i < all_meta.size(); ++i) {
        const auto& m = all_meta[i];
        js << "    {\"name\":\"" << json_escape(m.name)
           << "\",\"section\":\"" << m.section
           << "\",\"dtype\":\"" << m.dtype
           << "\",\"shape\":[";
        for (size_t d = 0; d < m.shape.size(); ++d) {
            if (d) js << ",";
            js << m.shape[d];
        }
        js << "],\"offset\":" << m.offset
           << ",\"nbytes\":" << m.nbytes
           << ",\"sha256\":\"" << m.sha256 << "\"}";
        if (i + 1 < all_meta.size()) js << ",";
        js << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    const std::string manifest_str = js.str();
    if (sizeof(cascade::C3kHeader) + manifest_str.size() > core_data_offset) {
        throw std::runtime_error("Manifest exceeded reserved 4 MiB header region: " + std::to_string(manifest_str.size()));
    }

    cascade::C3kHeader hdr{};
    std::memcpy(hdr.magic, cascade::kC3kMagic, 8);
    hdr.version = cascade::kC3kVersion;
    hdr.header_bytes = sizeof(cascade::C3kHeader);
    hdr.manifest_offset = sizeof(cascade::C3kHeader);
    hdr.manifest_bytes = manifest_str.size();
    hdr.core_data_offset = core_data_offset;
    hdr.core_data_bytes = core_data_bytes;
    hdr.experts_data_offset = experts_data_offset;
    hdr.experts_data_bytes = experts_data_bytes;

    if (::lseek(out_fd, 0, SEEK_SET) != 0) {
        throw std::runtime_error("lseek(0) failed");
    }
    write_all_fd(out_fd, &hdr, sizeof(hdr));
    write_all_fd(out_fd, manifest_str.data(), manifest_str.size());
    ::fsync(out_fd);
    ::close(out_fd);

    // Also write standalone manifest JSON next to container
    const std::string manifest_path = out_path + ".manifest.json";
    {
        std::ofstream ofs(manifest_path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to write standalone manifest: " + manifest_path);
        ofs.write(manifest_str.data(), static_cast<std::streamsize>(manifest_str.size()));
    }

    for (auto& sh : shards) {
        if (sh.addr != nullptr && sh.addr != MAP_FAILED) ::munmap(sh.addr, sh.size);
        if (sh.fd >= 0) ::close(sh.fd);
    }

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[pack] DONE in %.2fs -> %s (%.3f GiB total: core=%.3f GiB, experts=%.3f GiB, manifest=%.1f KiB)\n",
                total_s, out_path.c_str(),
                static_cast<double>(file_pos) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(core_data_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(experts_data_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(manifest_str.size()) / 1024.0);
    std::printf("[pack] Standalone manifest: %s\n", manifest_path.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::strcmp(argv[1], "--pack") == 0) {
            return run_pack(argv[2], argv[3], /*quant_core=*/false, /*quant_mamba_q8=*/false);
        }
        if (argc == 4 && std::strcmp(argv[1], "--pack-qcore") == 0) {
            return run_pack(argv[2], argv[3], /*quant_core=*/true, /*quant_mamba_q8=*/false);
        }
        if (argc == 4 && std::strcmp(argv[1], "--pack-mambaq8") == 0) {
            return run_pack(argv[2], argv[3], /*quant_core=*/true, /*quant_mamba_q8=*/true);
        }
        if (argc == 3 && std::strcmp(argv[1], "--verify") == 0) {
            return run_verify(argv[2]);
        }
        std::printf("cascade_pack (Cascade-3 .c3k container packer & verifier)\n");
        std::printf("Usage:\n");
        std::printf("  %s --pack <hf_model_dir> <out.c3k>          (BF16 core + IQ4_NL experts)\n", argv[0]);
        std::printf("  %s --pack-qcore <hf_model_dir> <out.c3k>    (IQ4_NL attn/shared + Q8_0 lm_head + BF16 Mamba)\n", argv[0]);
        std::printf("  %s --pack-mambaq8 <hf_model_dir> <out.c3k>  (qcore + Mamba-2 Q8_0_SOA32 + BF16 dt[64], Rule 3 waiver)\n", argv[0]);
        std::printf("  %s --verify <in.c3k>\n", argv[0]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
