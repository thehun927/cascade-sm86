#include "c3k_format.h"
#include "common.h"
#include "engine.h"
#include "json_min.h"
#include "kernels.h"
#include "model_config.h"
#include "safetensors_loader.h"
#include "server_worker.h"
#include "sha256.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

bool is_c3k_path(const std::string& p) {
    return p.size() >= 4 && p.compare(p.size() - 4, 4, ".c3k") == 0;
}

cascade::ModelConfig load_model_auto(const std::string& model_path,
                                     cascade::ModelWeights& weights,
                                     const cascade::LoadOptions& opts,
                                     bool verify_c3k_core = true) {
    if (is_c3k_path(model_path)) {
        weights.load_c3k(model_path, opts, verify_c3k_core);
        return weights.config();
    }
    const auto cfg = cascade::load_model_config(model_path);
    weights.load_safetensors(model_path, cfg, opts);
    return cfg;
}

int run_empty_self_test() {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "[self-test] ERROR: no CUDA devices found\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[self-test] CUDA device 0: %s (sm_%d%d, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[self-test] VRAM free: %.1f MiB / %.1f MiB\n",
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    int cublas_ver = 0;
    CUBLAS_CHECK(cublasGetVersion(handle, &cublas_ver));
    CUBLAS_CHECK(cublasDestroy(handle));

    int rt_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rt_ver));
    std::printf("[self-test] CUDA runtime=%d, cuBLAS=%d\n", rt_ver, cublas_ver);

    const int k_ok = cascade::kernels::scaffold_ping();
    std::printf("[self-test] Kernel library ping=%d -> PASS\n", k_ok);
    return k_ok == 86 ? 0 : 1;
}

// Helper: upload host float32 -> device BF16
void upload_f32_as_bf16(const std::vector<float>& h_in, cascade::bf16_t* d_out) {
    float* d_tmp = nullptr;
    const size_t n = h_in.size();
    CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_tmp, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    cascade::kernels::cast_f32_to_bf16(d_tmp, d_out, static_cast<int64_t>(n));
    CUDA_CHECK(cudaFree(d_tmp));
}

// Helper: download device BF16 -> host float32
std::vector<float> download_bf16_as_f32(const cascade::bf16_t* d_in, size_t n) {
    float* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(float)));
    cascade::kernels::cast_bf16_to_f32(d_in, d_tmp, static_cast<int64_t>(n));
    std::vector<float> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), d_tmp, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_tmp));
    return out;
}

// Step 4a: verify loader (all 6,243 tensors + full 4.14 GiB VRAM core upload),
// embedding lookup, final RMSNorm, and LM head on prefill + decode1 binary files.
int run_test_foundation(const std::string& model_dir, const std::string& io_dir, bool load_all_core) {
    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = load_all_core;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    std::printf("[4a] Loaded %zu indexed tensors; core VRAM = %.2f MiB (load_all_core=%d, profile=%s)\n",
                weights.num_indexed_tensors(),
                static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0),
                load_all_core ? 1 : 0, weights.core_quant_profile().c_str());

    cascade::CascadeEngine engine;
    engine.init(weights, /*max_seq_len=*/256, /*max_chunk_tokens=*/64);

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[4a] After engine.init: state=%.2f MiB, workspace=%.2f MiB, VRAM free=%.1f / %.1f MiB\n",
                static_cast<double>(engine.state().vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.workspace_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));

    for (const std::string& tag : {std::string("prefill"), std::string("decode1")}) {
        const auto ids = cascade::read_raw_file<int32_t>(io_dir + "/" + tag + "_input_ids.bin");
        const int T = static_cast<int>(ids.size());
        const size_t h_elems = static_cast<size_t>(T) * cfg.hidden_size;

        cascade::bf16_t* d_emb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_emb, h_elems * sizeof(cascade::bf16_t)));
        engine.forward_embeddings(ids.data(), T, d_emb);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto h_emb = download_bf16_as_f32(d_emb, h_elems);
        cascade::write_raw_file(io_dir + "/" + tag + "_embeddings_out.bin", h_emb.data(), h_emb.size());
        CUDA_CHECK(cudaFree(d_emb));

        const auto h_x51 = cascade::read_raw_file<float>(io_dir + "/" + tag + "_layer51_in.bin");
        if (h_x51.size() != h_elems) {
            throw std::runtime_error("layer51_in size mismatch for " + tag);
        }
        cascade::bf16_t* d_x51 = nullptr;
        cascade::bf16_t* d_nf = nullptr;
        float* d_logits = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x51, h_elems * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_nf, h_elems * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
        upload_f32_as_bf16(h_x51, d_x51);
        engine.forward_lm_head(d_x51, T, /*last_only=*/true, d_nf, d_logits);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto h_nf = download_bf16_as_f32(d_nf, h_elems);
        std::vector<float> h_logits(cfg.vocab_size);
        CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cascade::write_raw_file(io_dir + "/" + tag + "_norm_f_out.bin", h_nf.data(), h_nf.size());
        cascade::write_raw_file(io_dir + "/" + tag + "_last_logits_out.bin", h_logits.data(), h_logits.size());

        CUDA_CHECK(cudaFree(d_x51));
        CUDA_CHECK(cudaFree(d_nf));
        CUDA_CHECK(cudaFree(d_logits));
    }

    std::printf("[4a] Foundation outputs written to %s\n", io_dir.c_str());
    return 0;
}

// Helper: extract contiguous [2, seq_len, 128] slice from [2, max_seq_len, 128] KV cache
std::vector<float> download_kv_slice(const cascade::bf16_t* d_cache, int n_kv_heads, int seq_len, int max_seq_len, int head_dim) {
    auto full = download_bf16_as_f32(d_cache, static_cast<size_t>(n_kv_heads) * max_seq_len * head_dim);
    std::vector<float> out(static_cast<size_t>(n_kv_heads) * seq_len * head_dim);
    for (int h = 0; h < n_kv_heads; ++h) {
        const float* src = full.data() + static_cast<size_t>(h) * max_seq_len * head_dim;
        float* dst = out.data() + static_cast<size_t>(h) * seq_len * head_dim;
        std::memcpy(dst, src, static_cast<size_t>(seq_len) * head_dim * sizeof(float));
    }
    return out;
}

// Step 4b: verify all 6 NoPE GQA Attention layers (prefill + cached decode1 + KV caches)
int run_test_attention(const std::string& model_dir, const std::string& io_dir) {
    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = {5, 12, 19, 26, 33, 42};

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    const std::vector<int> attn_layers = {5, 12, 19, 26, 33, 42};
    cascade::CascadeEngine engine;
    engine.init(weights, /*max_seq_len=*/64, /*max_chunk_tokens=*/64);

    for (int lidx : attn_layers) {
        engine.reset_state();
        const int slot = cfg.layer_type_slot[lidx];
        const std::string ltag = "layer" + std::to_string(lidx);

        // Prefill
        const auto h_pf_in = cascade::read_raw_file<float>(io_dir + "/prefill_" + ltag + "_in.bin");
        const int T_pf = static_cast<int>(h_pf_in.size()) / cfg.hidden_size;
        cascade::bf16_t* d_in = nullptr;
        cascade::bf16_t* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, h_pf_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_out, h_pf_in.size() * sizeof(cascade::bf16_t)));
        upload_f32_as_bf16(h_pf_in, d_in);
        engine.forward_attention_layer(lidx, d_in, T_pf, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto h_pf_out = download_bf16_as_f32(d_out, h_pf_in.size());
        cascade::write_raw_file(io_dir + "/prefill_" + ltag + "_out.bin", h_pf_out.data(), h_pf_out.size());

        auto k_pf = download_kv_slice(engine.state().d_k_cache[slot], cfg.num_key_value_heads, T_pf, engine.state().max_seq_len(), cfg.head_dim);
        auto v_pf = download_kv_slice(engine.state().d_v_cache[slot], cfg.num_key_value_heads, T_pf, engine.state().max_seq_len(), cfg.head_dim);
        cascade::write_raw_file(io_dir + "/prefill_" + ltag + "_k_cache.bin", k_pf.data(), k_pf.size());
        cascade::write_raw_file(io_dir + "/prefill_" + ltag + "_v_cache.bin", v_pf.data(), v_pf.size());
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));

        // Decode1 (cached)
        const auto h_d1_in = cascade::read_raw_file<float>(io_dir + "/decode1_" + ltag + "_in.bin");
        const int T_d1 = static_cast<int>(h_d1_in.size()) / cfg.hidden_size;
        CUDA_CHECK(cudaMalloc(&d_in, h_d1_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_out, h_d1_in.size() * sizeof(cascade::bf16_t)));
        upload_f32_as_bf16(h_d1_in, d_in);
        engine.forward_attention_layer(lidx, d_in, T_d1, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto h_d1_out = download_bf16_as_f32(d_out, h_d1_in.size());
        cascade::write_raw_file(io_dir + "/decode1_" + ltag + "_out.bin", h_d1_out.data(), h_d1_out.size());

        auto k_d1 = download_kv_slice(engine.state().d_k_cache[slot], cfg.num_key_value_heads, T_pf + T_d1, engine.state().max_seq_len(), cfg.head_dim);
        auto v_d1 = download_kv_slice(engine.state().d_v_cache[slot], cfg.num_key_value_heads, T_pf + T_d1, engine.state().max_seq_len(), cfg.head_dim);
        cascade::write_raw_file(io_dir + "/decode1_" + ltag + "_k_cache.bin", k_d1.data(), k_d1.size());
        cascade::write_raw_file(io_dir + "/decode1_" + ltag + "_v_cache.bin", v_d1.data(), v_d1.size());
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }

    std::printf("[4b] Attention outputs for all %zu layers written to %s\n", attn_layers.size(), io_dir.c_str());
    return 0;
}

// Step 4c: verify MoE layers {1, 6, 51} (router logits, top-6 indices/weights, post-residual output)
int run_test_moe(const std::string& model_dir, const std::string& io_dir) {
    const std::vector<int> moe_layers = {1, 6, 51};

    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = moe_layers;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, /*max_seq_len=*/64, /*max_chunk_tokens=*/64);

    for (int lidx : moe_layers) {
        const std::string ltag = "layer" + std::to_string(lidx);
        for (const std::string& tag : {std::string("prefill"), std::string("decode1")}) {
            const auto h_in = cascade::read_raw_file<float>(io_dir + "/" + tag + "_" + ltag + "_in.bin");
            const int T = static_cast<int>(h_in.size()) / cfg.hidden_size;
            cascade::bf16_t* d_in = nullptr;
            cascade::bf16_t* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(cascade::bf16_t)));
            CUDA_CHECK(cudaMalloc(&d_out, h_in.size() * sizeof(cascade::bf16_t)));
            upload_f32_as_bf16(h_in, d_in);

            cascade::MoeDebugOut dbg;
            engine.forward_moe_layer(lidx, d_in, T, d_out, &dbg);
            CUDA_CHECK(cudaDeviceSynchronize());

            auto h_out = download_bf16_as_f32(d_out, h_in.size());
            cascade::write_raw_file(io_dir + "/" + tag + "_" + ltag + "_out.bin", h_out.data(), h_out.size());
            cascade::write_raw_file(io_dir + "/" + tag + "_" + ltag + "_router_logits.bin", dbg.router_logits.data(), dbg.router_logits.size());
            cascade::write_raw_file(io_dir + "/" + tag + "_" + ltag + "_topk_indices.bin", dbg.topk_indices.data(), dbg.topk_indices.size());
            cascade::write_raw_file(io_dir + "/" + tag + "_" + ltag + "_topk_weights.bin", dbg.topk_weights.data(), dbg.topk_weights.size());

            CUDA_CHECK(cudaFree(d_in));
            CUDA_CHECK(cudaFree(d_out));
        }
    }

    std::printf("[4c] MoE outputs for layers {1, 6, 51} written to %s\n", io_dir.c_str());
    return 0;
}

// Step 4d: full non-Mamba stack (all 6 Attention + all 23 MoE + Embeddings + norm_f + lm_head)
// loaded together in VRAM; verifies direct GPU-chained L5(Attn)->L6(MoE), L51(MoE)->norm_f->lm_head,
// and executes all 29 non-Mamba layers cleanly with zero NaN/Inf.
int run_test_non_mamba(const std::string& model_dir, const std::string& io_dir) {
    const auto cfg = cascade::load_model_config(model_dir);
    std::vector<int> non_mamba_layers;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[i] != cascade::LayerType::Mamba2) {
            non_mamba_layers.push_back(i);
        }
    }

    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = false;
    opts.only_layers = non_mamba_layers;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, /*max_seq_len=*/256, /*max_chunk_tokens=*/64);

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[4d] Loaded all %zu non-Mamba layers + emb + lm_head: core=%.2f MiB, VRAM free=%.1f / %.1f MiB\n",
                non_mamba_layers.size(),
                static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));

    // 1. Direct GPU-chained L5 (Attention) -> L6 (MoE), prefill + cached decode1
    engine.reset_state();
    for (const std::string& tag : {std::string("prefill"), std::string("decode1")}) {
        const auto h_in = cascade::read_raw_file<float>(io_dir + "/" + tag + "_layer04_in.bin");
        const int T = static_cast<int>(h_in.size()) / cfg.hidden_size;
        cascade::bf16_t *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, h_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_b, h_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_c, h_in.size() * sizeof(cascade::bf16_t)));
        upload_f32_as_bf16(h_in, d_a);

        engine.forward_attention_layer(5, d_a, T, d_b);
        cascade::MoeDebugOut dbg6;
        engine.forward_moe_layer(6, d_b, T, d_c, &dbg6);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto h_l5 = download_bf16_as_f32(d_b, h_in.size());
        auto h_l6 = download_bf16_as_f32(d_c, h_in.size());
        cascade::write_raw_file(io_dir + "/" + tag + "_chain_l5_out.bin", h_l5.data(), h_l5.size());
        cascade::write_raw_file(io_dir + "/" + tag + "_chain_l6_out.bin", h_l6.data(), h_l6.size());
        cascade::write_raw_file(io_dir + "/" + tag + "_chain_l6_topk_indices.bin", dbg6.topk_indices.data(), dbg6.topk_indices.size());
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_c));
    }

    // 2. Direct GPU-chained L51 (MoE) -> norm_f -> lm_head, prefill + decode1
    for (const std::string& tag : {std::string("prefill"), std::string("decode1")}) {
        const auto h_in = cascade::read_raw_file<float>(io_dir + "/" + tag + "_layer50_in.bin");
        const int T = static_cast<int>(h_in.size()) / cfg.hidden_size;
        cascade::bf16_t *d_a = nullptr, *d_b = nullptr, *d_nf = nullptr;
        float* d_logits = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, h_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_b, h_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_nf, h_in.size() * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
        upload_f32_as_bf16(h_in, d_a);

        engine.forward_moe_layer(51, d_a, T, d_b);
        engine.forward_lm_head(d_b, T, /*last_only=*/true, d_nf, d_logits);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto h_l51 = download_bf16_as_f32(d_b, h_in.size());
        auto h_nf = download_bf16_as_f32(d_nf, h_in.size());
        std::vector<float> h_lg(cfg.vocab_size);
        CUDA_CHECK(cudaMemcpy(h_lg.data(), d_logits, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cascade::write_raw_file(io_dir + "/" + tag + "_chain_l51_out.bin", h_l51.data(), h_l51.size());
        cascade::write_raw_file(io_dir + "/" + tag + "_chain_norm_f_out.bin", h_nf.data(), h_nf.size());
        cascade::write_raw_file(io_dir + "/" + tag + "_chain_logits_out.bin", h_lg.data(), h_lg.size());
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_nf));
        CUDA_CHECK(cudaFree(d_logits));
    }

    // 3. Smoke pass through ALL 29 non-Mamba layers in order (Mamba skipped as identity)
    //    verifying every single Attention and MoE layer runs cleanly with finite outputs.
    engine.reset_state();
    const auto ids = cascade::read_raw_file<int32_t>(io_dir + "/prefill_input_ids.bin");
    const int T = static_cast<int>(ids.size());
    const size_t h_elems = static_cast<size_t>(T) * cfg.hidden_size;
    cascade::bf16_t *d_cur = nullptr, *d_nxt = nullptr;
    float* d_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur, h_elems * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_nxt, h_elems * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float)));

    engine.forward_embeddings(ids.data(), T, d_cur);
    for (int lidx : non_mamba_layers) {
        if (cfg.layer_types[lidx] == cascade::LayerType::Attention) {
            engine.forward_attention_layer(lidx, d_cur, T, d_nxt);
        } else {
            engine.forward_moe_layer(lidx, d_cur, T, d_nxt);
        }
        std::swap(d_cur, d_nxt);
    }
    engine.forward_lm_head(d_cur, T, /*last_only=*/true, nullptr, d_logits);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_smoke(cfg.vocab_size);
    CUDA_CHECK(cudaMemcpy(h_smoke.data(), d_logits, h_smoke.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cascade::write_raw_file(io_dir + "/smoke_all29_logits.bin", h_smoke.data(), h_smoke.size());
    CUDA_CHECK(cudaFree(d_cur));
    CUDA_CHECK(cudaFree(d_nxt));
    CUDA_CHECK(cudaFree(d_logits));

    std::printf("[4d] Full non-Mamba stack outputs written to %s\n", io_dir.c_str());
    return 0;
}

// Step 4e: verify Mamba-2 layers {0, 2} (prefill + cached decode1 + conv_state + FP32 ssm_state)
// plus multi-chunk (>128 tok) Layer 0 prefill + decode1 check.
int run_test_mamba(const std::string& model_dir, const std::string& io_dir) {
    const std::vector<int> mamba_layers = {0, 2};

    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = mamba_layers;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, /*max_seq_len=*/512, /*max_chunk_tokens=*/512);

    const size_t conv_elems = static_cast<size_t>(cfg.mamba_conv_dim) * cfg.conv_kernel;
    const size_t ssm_elems = static_cast<size_t>(cfg.mamba_num_heads) * cfg.mamba_head_dim * cfg.ssm_state_size;

    for (int lidx : mamba_layers) {
        engine.reset_state();
        const int mslot = cfg.layer_type_slot[lidx];
        const std::string ltag = "layer" + std::to_string(lidx);

        for (const std::string& tag : {std::string("prefill"), std::string("decode1")}) {
            const auto h_in = cascade::read_raw_file<float>(io_dir + "/" + tag + "_" + ltag + "_in.bin");
            const int T = static_cast<int>(h_in.size()) / cfg.hidden_size;
            cascade::bf16_t *d_in = nullptr, *d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(cascade::bf16_t)));
            CUDA_CHECK(cudaMalloc(&d_out, h_in.size() * sizeof(cascade::bf16_t)));
            upload_f32_as_bf16(h_in, d_in);

            engine.forward_mamba_layer(lidx, d_in, T, d_out);
            CUDA_CHECK(cudaDeviceSynchronize());

            auto h_out = download_bf16_as_f32(d_out, h_in.size());
            cascade::write_raw_file(io_dir + "/" + tag + "_" + ltag + "_out.bin", h_out.data(), h_out.size());

            if (lidx == 0) {
                std::vector<float> h_conv(conv_elems), h_ssm(ssm_elems);
                CUDA_CHECK(cudaMemcpy(h_conv.data(), engine.state().d_conv_state[mslot], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ssm.data(), engine.state().d_ssm_state[mslot], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
                cascade::write_raw_file(io_dir + "/" + tag + "_layer0_conv_state.bin", h_conv.data(), h_conv.size());
                cascade::write_raw_file(io_dir + "/" + tag + "_layer0_ssm_state.bin", h_ssm.data(), h_ssm.size());
            }

            CUDA_CHECK(cudaFree(d_in));
            CUDA_CHECK(cudaFree(d_out));
        }
    }

    // Multi-chunk (>128 tok) Layer 0 check on raw_03_mamba_multichunk (T=210 prefill + T=1 decode)
    engine.reset_state();
    {
        const auto mc_ids = cascade::read_raw_file<int32_t>(io_dir + "/multichunk_input_ids.bin");
        const int T = static_cast<int>(mc_ids.size());
        const size_t h_elems = static_cast<size_t>(T) * cfg.hidden_size;
        cascade::bf16_t *d_emb = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_emb, h_elems * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_out, h_elems * sizeof(cascade::bf16_t)));
        engine.forward_embeddings(mc_ids.data(), T, d_emb);
        engine.forward_mamba_layer(0, d_emb, T, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto h_out = download_bf16_as_f32(d_out, h_elems);
        std::vector<float> h_ssm(ssm_elems);
        CUDA_CHECK(cudaMemcpy(h_ssm.data(), engine.state().d_ssm_state[0], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
        cascade::write_raw_file(io_dir + "/multichunk_layer0_out.bin", h_out.data(), h_out.size());
        cascade::write_raw_file(io_dir + "/multichunk_layer0_ssm_state.bin", h_ssm.data(), h_ssm.size());
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_out));
    }

    std::printf("[4e] Mamba-2 outputs (L0, L2 + T=210 multichunk L0) written to %s\n", io_dir.c_str());
    return 0;
}

// Step 4f: Full 52-layer end-to-end forward pass on raw_01_micro (prefill + cached decode1)
// Captures all 41 non-aliased tensors of micro_oracle.npz + prompt NLL/PPL.
int run_test_full52(const std::string& model_dir, const std::string& io_dir) {
    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = true;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, /*max_seq_len=*/256, /*max_chunk_tokens=*/64);

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[4f] Full 52-layer model ready: core=%.2f MiB, state=%.2f MiB, workspace=%.2f MiB, VRAM free=%.1f / %.1f MiB\n",
                static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.state().vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.workspace_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));

    const std::vector<int> hooked_layers = {0, 1, 2, 5, 6, 51};
    const bool dump_all_layers = (std::getenv("CASCADE_DUMP_ALL52") != nullptr);
    auto is_hooked = [&](int l) {
        if (dump_all_layers) return true;
        for (int h : hooked_layers) if (h == l) return true;
        return false;
    };
    auto layer_name = [&](int l) -> std::string {
        char buf[32];
        const char* s = (cfg.layer_types[l] == cascade::LayerType::Mamba2) ? "mamba"
                      : (cfg.layer_types[l] == cascade::LayerType::Attention) ? "attention" : "moe";
        std::snprintf(buf, sizeof(buf), "layer_%02d_%s", l, s);
        return std::string(buf);
    };

    const size_t conv_elems = static_cast<size_t>(cfg.mamba_conv_dim) * cfg.conv_kernel;
    const size_t ssm_elems = static_cast<size_t>(cfg.mamba_num_heads) * cfg.mamba_head_dim * cfg.ssm_state_size;

    engine.reset_state();
    std::string cur_tag;
    cascade::ForwardHooks hooks;
    hooks.capture_moe_debug_for_layer[1] = true;
    hooks.capture_moe_debug_for_layer[6] = true;
    hooks.capture_moe_debug_for_layer[51] = true;
    hooks.on_embeddings = [&](const cascade::bf16_t* d_emb, int T) {
        auto v = download_bf16_as_f32(d_emb, static_cast<size_t>(T) * cfg.hidden_size);
        cascade::write_raw_file(io_dir + "/" + cur_tag + "__embeddings.bin", v.data(), v.size());
    };
    hooks.on_layer_out = [&](int lidx, const cascade::bf16_t* d_out, int T, const cascade::MoeDebugOut* dbg) {
        if (!is_hooked(lidx)) return;
        const std::string lname = layer_name(lidx);
        auto v = download_bf16_as_f32(d_out, static_cast<size_t>(T) * cfg.hidden_size);
        cascade::write_raw_file(io_dir + "/" + cur_tag + "__" + lname + ".bin", v.data(), v.size());
        if (dbg != nullptr) {
            cascade::write_raw_file(io_dir + "/" + cur_tag + "__" + lname + "_router_logits.bin", dbg->router_logits.data(), dbg->router_logits.size());
            cascade::write_raw_file(io_dir + "/" + cur_tag + "__" + lname + "_topk_indices.bin", dbg->topk_indices.data(), dbg->topk_indices.size());
            cascade::write_raw_file(io_dir + "/" + cur_tag + "__" + lname + "_topk_weights.bin", dbg->topk_weights.data(), dbg->topk_weights.size());
        }
    };
    hooks.on_norm_f = [&](const cascade::bf16_t* d_nf, int T) {
        auto v = download_bf16_as_f32(d_nf, static_cast<size_t>(T) * cfg.hidden_size);
        cascade::write_raw_file(io_dir + "/" + cur_tag + "__norm_f.bin", v.data(), v.size());
    };

    // Prefill
    cur_tag = "prefill";
    const auto pf_ids = cascade::read_raw_file<int32_t>(io_dir + "/prefill_input_ids.bin");
    std::vector<float> pf_logits;
    double pf_nll = 0.0;
    engine.forward_tokens(pf_ids.data(), static_cast<int>(pf_ids.size()), pf_logits, &pf_nll, &hooks);
    cascade::write_raw_file(io_dir + "/prefill__last_logits.bin", pf_logits.data(), pf_logits.size());
    {
        std::vector<float> h_conv(conv_elems), h_ssm(ssm_elems);
        CUDA_CHECK(cudaMemcpy(h_conv.data(), engine.state().d_conv_state[0], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ssm.data(), engine.state().d_ssm_state[0], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
        cascade::write_raw_file(io_dir + "/prefill__layer_00_mamba_conv_state.bin", h_conv.data(), h_conv.size());
        cascade::write_raw_file(io_dir + "/prefill__layer_00_mamba_ssm_state_true.bin", h_ssm.data(), h_ssm.size());

        const int l5_slot = cfg.layer_type_slot[5];
        auto k5 = download_kv_slice(engine.state().d_k_cache[l5_slot], cfg.num_key_value_heads, static_cast<int>(pf_ids.size()), engine.state().max_seq_len(), cfg.head_dim);
        auto v5 = download_kv_slice(engine.state().d_v_cache[l5_slot], cfg.num_key_value_heads, static_cast<int>(pf_ids.size()), engine.state().max_seq_len(), cfg.head_dim);
        cascade::write_raw_file(io_dir + "/prefill__layer_05_attn_k_cache.bin", k5.data(), k5.size());
        cascade::write_raw_file(io_dir + "/prefill__layer_05_attn_v_cache.bin", v5.data(), v5.size());
    }

    int32_t tok0 = 0;
    for (int i = 1; i < cfg.vocab_size; ++i) if (pf_logits[i] > pf_logits[tok0]) tok0 = i;
    std::printf("[4f] Prefill done: next_tok=%d, prompt_mean_nll=%.6f, prompt_ppl=%.6f\n",
                tok0, pf_nll, std::exp(pf_nll));

    // Cached Decode1 (feeding our own greedy argmax tok0!)
    cur_tag = "decode1";
    std::vector<float> d1_logits;
    engine.forward_tokens(&tok0, 1, d1_logits, nullptr, &hooks);
    cascade::write_raw_file(io_dir + "/decode1__last_logits.bin", d1_logits.data(), d1_logits.size());
    {
        std::vector<float> h_conv(conv_elems), h_ssm(ssm_elems);
        CUDA_CHECK(cudaMemcpy(h_conv.data(), engine.state().d_conv_state[0], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ssm.data(), engine.state().d_ssm_state[0], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
        cascade::write_raw_file(io_dir + "/decode1__layer_00_mamba_conv_state.bin", h_conv.data(), h_conv.size());
        cascade::write_raw_file(io_dir + "/decode1__layer_00_mamba_ssm_state.bin", h_ssm.data(), h_ssm.size());
    }
    int32_t tok1 = 0;
    for (int i = 1; i < cfg.vocab_size; ++i) if (d1_logits[i] > d1_logits[tok1]) tok1 = i;
    std::printf("[4f] Decode1 done: next_tok=%d\n", tok1);

    // Save scalar stats for Python check
    double stats[4] = {static_cast<double>(tok0), static_cast<double>(tok1), pf_nll, std::exp(pf_nll)};
    cascade::write_raw_file(io_dir + "/summary_stats.bin", stats, 4);
    return 0;
}

struct TopKRecord {
    std::vector<int32_t> ids;
    std::vector<float> vals;
};

TopKRecord extract_topk(const std::vector<float>& logits, int k) {
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    TopKRecord rec;
    rec.ids.resize(k);
    rec.vals.resize(k);
    for (int i = 0; i < k; ++i) {
        rec.ids[i] = order[i];
        rec.vals[i] = logits[order[i]];
    }
    return rec;
}

// Step 5: Run Gate 2 golden prompt suite in a single model load.
// Reads tasks JSON (from tests/run_gate2.py) and writes per-prompt JSON results to out_dir.
int run_eval_golden(const std::string& model_dir, const std::string& tasks_json_path, const std::string& out_dir) {
    const auto tasks_doc = cascade::parse_json_file(tasks_json_path);
    const int max_seq_len = static_cast<int>(tasks_doc.at("max_seq_len").int_val);
    const int max_chunk = static_cast<int>(tasks_doc.at("max_chunk_tokens").int_val);
    const auto& eos_arr = tasks_doc.at("eos_token_ids").arr_val;
    std::vector<int32_t> eos_ids;
    for (const auto& v : eos_arr) eos_ids.push_back(static_cast<int32_t>(v.int_val));
    auto is_eos = [&](int32_t tok) {
        for (int32_t e : eos_ids) if (tok == e) return true;
        return false;
    };

    const auto t_load0 = std::chrono::steady_clock::now();
    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = true;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[gate2] Model loaded in %.2fs | core=%.1f MiB state=%.1f MiB ws=%.1f MiB | VRAM free=%.1f / %.1f MiB\n",
                load_s,
                static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.state().vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.workspace_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::fflush(stdout);

    const auto& prompts = tasks_doc.at("prompts").arr_val;
    const size_t n_prompts = prompts.size();

    for (size_t pi = 0; pi < n_prompts; ++pi) {
        const auto& p = prompts[pi];
        const std::string pid = p.at("id").str_val;
        const int max_new = static_cast<int>(p.at("max_new_tokens").int_val);
        const bool compute_ppl = p.at("compute_ppl").bool_val;
        const auto& ids_json = p.at("input_ids").arr_val;
        std::vector<int32_t> input_ids;
        input_ids.reserve(ids_json.size());
        for (const auto& x : ids_json) input_ids.push_back(static_cast<int32_t>(x.int_val));

        // Optional reference top-5 token IDs per step (for exact logit-vector comparison at reference top-5 indices)
        std::vector<std::vector<int32_t>> ref_step_top5_ids;
        if (p.has("ref_first_steps_top5_ids")) {
            for (const auto& step_arr : p.at("ref_first_steps_top5_ids").arr_val) {
                std::vector<int32_t> sids;
                for (const auto& tid : step_arr.arr_val) sids.push_back(static_cast<int32_t>(tid.int_val));
                ref_step_top5_ids.push_back(std::move(sids));
            }
        }

        engine.reset_state();
        std::vector<float> logits;
        double mean_nll = 0.0;

        const auto t_pf0 = std::chrono::steady_clock::now();
        engine.forward_tokens(input_ids.data(), static_cast<int>(input_ids.size()),
                              logits, compute_ppl ? &mean_nll : nullptr, nullptr);
        const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

        TopKRecord prompt_top64 = extract_topk(logits, 64);
        std::vector<TopKRecord> step_top5;
        std::vector<std::vector<float>> got_at_ref_top5;

        auto record_step_logits = [&](size_t step_idx, const std::vector<float>& lg) {
            if (step_idx < 16) {
                step_top5.push_back(extract_topk(lg, 5));
            }
            if (step_idx < ref_step_top5_ids.size()) {
                std::vector<float> vals;
                vals.reserve(ref_step_top5_ids[step_idx].size());
                for (int32_t tid : ref_step_top5_ids[step_idx]) {
                    vals.push_back(lg[tid]);
                }
                got_at_ref_top5.push_back(std::move(vals));
            }
        };

        record_step_logits(0, logits);
        int32_t next_tok = prompt_top64.ids[0];
        std::vector<int32_t> gen_ids;
        gen_ids.reserve(max_new);
        gen_ids.push_back(next_tok);

        std::string stop_reason = "max_new_tokens";
        int32_t eos_hit = -1;
        if (is_eos(next_tok)) {
            stop_reason = "eos";
            eos_hit = next_tok;
        }

        const auto t_dec0 = std::chrono::steady_clock::now();
        int dec_steps = 0;
        while (static_cast<int>(gen_ids.size()) < max_new && stop_reason != "eos") {
            engine.forward_tokens(&next_tok, 1, logits, nullptr, nullptr);
            ++dec_steps;
            const size_t step_idx = gen_ids.size();
            record_step_logits(step_idx, logits);

            int32_t best = 0;
            float best_v = logits[0];
            for (int v = 1; v < cfg.vocab_size; ++v) {
                if (logits[v] > best_v) {
                    best_v = logits[v];
                    best = v;
                }
            }
            next_tok = best;
            gen_ids.push_back(next_tok);
            if (is_eos(next_tok)) {
                stop_reason = "eos";
                eos_hit = next_tok;
                break;
            }
        }
        const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        const double dec_tps = (dec_steps > 0 && dec_s > 0.0) ? (static_cast<double>(dec_steps) / dec_s) : 0.0;

        // Write per-prompt JSON result
        const std::string out_path = out_dir + "/" + pid + ".json";
        std::ofstream ofs(out_path);
        if (!ofs) throw std::runtime_error("Failed to open output file: " + out_path);

        auto write_i32_arr = [&](const std::vector<int32_t>& a) {
            ofs << "[";
            for (size_t i = 0; i < a.size(); ++i) {
                if (i) ofs << ",";
                ofs << a[i];
            }
            ofs << "]";
        };
        auto write_f32_arr = [&](const std::vector<float>& a) {
            ofs << "[";
            for (size_t i = 0; i < a.size(); ++i) {
                if (i) ofs << ",";
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(a[i]));
                ofs << buf;
            }
            ofs << "]";
        };

        ofs << "{\n";
        ofs << "  \"id\": \"" << pid << "\",\n";
        ofs << "  \"prompt_tokens\": " << input_ids.size() << ",\n";
        ofs << "  \"max_new_tokens\": " << max_new << ",\n";
        ofs << "  \"generated_tokens\": " << gen_ids.size() << ",\n";
        ofs << "  \"stop_reason\": \"" << stop_reason << "\",\n";
        if (eos_hit >= 0) ofs << "  \"eos_token_hit\": " << eos_hit << ",\n";
        else ofs << "  \"eos_token_hit\": null,\n";
        if (compute_ppl) {
            char b1[32], b2[32];
            std::snprintf(b1, sizeof(b1), "%.6f", mean_nll);
            std::snprintf(b2, sizeof(b2), "%.6f", std::exp(mean_nll));
            ofs << "  \"prompt_mean_nll\": " << b1 << ",\n";
            ofs << "  \"prompt_ppl\": " << b2 << ",\n";
        } else {
            ofs << "  \"prompt_mean_nll\": null,\n";
            ofs << "  \"prompt_ppl\": null,\n";
        }
        ofs << "  \"prefill_s\": " << pf_s << ",\n";
        ofs << "  \"decode_s\": " << dec_s << ",\n";
        ofs << "  \"decode_tok_per_s\": " << dec_tps << ",\n";
        ofs << "  \"generated_ids\": "; write_i32_arr(gen_ids); ofs << ",\n";
        ofs << "  \"prompt_last_top64\": {\"token_ids\": "; write_i32_arr(prompt_top64.ids);
        ofs << ", \"logits\": "; write_f32_arr(prompt_top64.vals); ofs << "},\n";
        ofs << "  \"first_steps_top5\": [\n";
        for (size_t i = 0; i < step_top5.size(); ++i) {
            ofs << "    {\"token_ids\": "; write_i32_arr(step_top5[i].ids);
            ofs << ", \"logits\": "; write_f32_arr(step_top5[i].vals); ofs << "}";
            if (i + 1 < step_top5.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ],\n";
        ofs << "  \"got_logits_at_ref_top5\": [\n";
        for (size_t i = 0; i < got_at_ref_top5.size(); ++i) {
            ofs << "    "; write_f32_arr(got_at_ref_top5[i]);
            if (i + 1 < got_at_ref_top5.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        ofs.close();

        std::printf("[%02zu/%02zu] %-26s prompt=%4zu gen=%3zu (%-14s) pf=%.2fs dec=%.2fs (%.2f t/s) ppl=%s\n",
                    pi + 1, n_prompts, pid.c_str(), input_ids.size(), gen_ids.size(), stop_reason.c_str(),
                    pf_s, dec_s, dec_tps,
                    compute_ppl ? std::to_string(std::exp(mean_nll)).c_str() : "null");
        std::fflush(stdout);
    }

    return 0;
}

// Teacher-forced evaluation + optional prompt NLL/PPL (used in Phase 2 diagnostics and Phase 3 Step 2/3/4 vs bf16_baseline).
// Feeds input_ids on s=0 and feed_ids[s-1] on s>=1, scoring argmax against target_ids[s] (defaults to feed_ids[s]).
int run_eval_teacher_forced(const std::string& model_dir, const std::string& tasks_json_path, const std::string& out_dir,
                            const cascade::EngineOptions& eopts = {}, bool pin_experts = false, bool pin_emb = false,
                            bool tinker_mamba_q8 = false, int tinker_cpu_shadow_bits = 0,
                            const std::string& tinker_dump_dir = "") {
    const auto tasks_doc = cascade::parse_json_file(tasks_json_path);
    const int max_seq_len = static_cast<int>(tasks_doc.at("max_seq_len").int_val);
    const int max_chunk = static_cast<int>(tasks_doc.at("max_chunk_tokens").int_val);

    const auto t_load0 = std::chrono::steady_clock::now();
    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = true;
    opts.pin_experts_host = pin_experts;
    opts.pin_embeddings_host = pin_emb;
    opts.tinker_mamba_q8 = tinker_mamba_q8;
    opts.tinker_cpu_shadow_bits = tinker_cpu_shadow_bits;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::EngineOptions eopts_use = eopts;
    if (!tinker_dump_dir.empty()) eopts_use.tinker_dump_routing = true;
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk, eopts_use);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[tf] Model ready in %.2fs (iq4=%d pin_exp=%d pin_emb=%d cache_slots=%d cpu_share=%.2f graphs=%d) | "
                "core=%.1f MiB state=%.1f MiB ws=%.1f MiB cache=%.1f MiB | VRAM free=%.1f / %.1f MiB\n",
                load_s, weights.experts_are_iq4() ? 1 : 0, weights.experts_are_pinned() ? 1 : 0,
                weights.embeddings_on_host() ? 1 : 0, engine.expert_cache().num_slots(),
                eopts.cpu_miss_share, eopts.use_cuda_graphs ? 1 : 0,
                static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.state().vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.workspace_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(engine.cache_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::fflush(stdout);

    const auto& prompts = tasks_doc.at("prompts").arr_val;
    const size_t n_prompts = prompts.size();

    for (size_t pi = 0; pi < n_prompts; ++pi) {
        const auto& p = prompts[pi];
        const std::string pid = p.at("id").str_val;
        const bool compute_ppl = p.has("compute_ppl") ? p.at("compute_ppl").bool_val : false;
        std::vector<int32_t> input_ids, feed_ids, target_ids;
        for (const auto& x : p.at("input_ids").arr_val) input_ids.push_back(static_cast<int32_t>(x.int_val));
        const auto& feed_arr = p.has("feed_ids") ? p.at("feed_ids").arr_val : p.at("ref_generated_ids").arr_val;
        for (const auto& x : feed_arr) feed_ids.push_back(static_cast<int32_t>(x.int_val));
        if (p.has("target_ids")) {
            for (const auto& x : p.at("target_ids").arr_val) target_ids.push_back(static_cast<int32_t>(x.int_val));
        } else {
            target_ids = feed_ids;
        }
        if (target_ids.size() != feed_ids.size()) {
            throw std::runtime_error("target_ids/feed_ids length mismatch for " + pid);
        }

        // Per-step probe top-5 token IDs for exact 4,165-step top-5 logit cosine.
        std::vector<std::vector<int32_t>> ref_top5_ids_all;
        if (p.has("ref_all_steps_top5_ids")) {
            const auto& arr = p.at("ref_all_steps_top5_ids").arr_val;
            ref_top5_ids_all.reserve(arr.size());
            for (const auto& s_arr : arr) {
                std::vector<int32_t> row;
                row.reserve(s_arr.arr_val.size());
                for (const auto& tid : s_arr.arr_val) row.push_back(static_cast<int32_t>(tid.int_val));
                ref_top5_ids_all.push_back(std::move(row));
            }
        }
        std::vector<int32_t> bf16_step0_top64_ids;
        if (p.has("bf16_step0_top64_ids")) {
            for (const auto& tid : p.at("bf16_step0_top64_ids").arr_val) {
                bf16_step0_top64_ids.push_back(static_cast<int32_t>(tid.int_val));
            }
        }
        std::vector<std::vector<float>> got_at_ref_top5_all;
        if (!ref_top5_ids_all.empty()) {
            got_at_ref_top5_all.reserve(target_ids.size());
        }
        std::vector<float> got_at_bf16_step0_top64;
        std::vector<int32_t> cand_argmax_ids;
        cand_argmax_ids.reserve(target_ids.size());

        engine.reset_state();
        if (!tinker_dump_dir.empty()) engine.reset_tinker_routing();
        std::vector<float> logits;
        double mean_nll = 0.0;
        double prefill_s = 0.0;
        const auto t0 = std::chrono::steady_clock::now();

        struct Mismatch {
            int step;
            int32_t ref_id;
            TopKRecord top5;
            float logit_at_ref;
            float gap_to_ref;
        };
        std::vector<Mismatch> mismatches;
        int matches = 0;
        int64_t non_finite_logits = 0;
        TopKRecord step46_top5;
        bool has_step46 = false;

        for (size_t s = 0; s < target_ids.size(); ++s) {
            if (s == 0) {
                const auto t_pf0 = std::chrono::steady_clock::now();
                engine.forward_tokens(input_ids.data(), static_cast<int>(input_ids.size()),
                                      logits, compute_ppl ? &mean_nll : nullptr, nullptr);
                prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                if (!bf16_step0_top64_ids.empty()) {
                    got_at_bf16_step0_top64.reserve(bf16_step0_top64_ids.size());
                    for (int32_t tid : bf16_step0_top64_ids) got_at_bf16_step0_top64.push_back(logits[tid]);
                }
            } else {
                const int32_t prev_feed = feed_ids[s - 1];
                engine.forward_tokens(&prev_feed, 1, logits, nullptr, nullptr);
            }
            for (float v : logits) {
                if (!std::isfinite(v)) ++non_finite_logits;
            }
            if (s < ref_top5_ids_all.size()) {
                std::vector<float> vals;
                vals.reserve(ref_top5_ids_all[s].size());
                for (int32_t tid : ref_top5_ids_all[s]) vals.push_back(logits[tid]);
                got_at_ref_top5_all.push_back(std::move(vals));
            }
            const TopKRecord t5 = extract_topk(logits, 5);
            cand_argmax_ids.push_back(t5.ids[0]);
            if (pid == "raw_01_micro" && s == 46) {
                step46_top5 = t5;
                has_step46 = true;
            }
            if (t5.ids[0] == target_ids[s]) {
                ++matches;
            } else {
                const float l_ref = logits[target_ids[s]];
                mismatches.push_back(Mismatch{
                    static_cast<int>(s), target_ids[s], t5, l_ref, t5.vals[0] - l_ref
                });
            }
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double decode_s = std::max(0.0, wall_s - prefill_s);
        const size_t n_dec_steps = (target_ids.size() > 0) ? (target_ids.size() - 1) : 0;
        const double decode_tps = (n_dec_steps > 0 && decode_s > 0.0) ? (static_cast<double>(n_dec_steps) / decode_s) : 0.0;

        const std::string out_path = out_dir + "/" + pid + "_tf.json";
        std::ofstream ofs(out_path);
        if (!ofs) throw std::runtime_error("Failed to open TF output file: " + out_path);

        auto write_i32_arr = [&](const std::vector<int32_t>& a) {
            ofs << "[";
            for (size_t i = 0; i < a.size(); ++i) { if (i) ofs << ","; ofs << a[i]; }
            ofs << "]";
        };
        auto write_f32_arr = [&](const std::vector<float>& a) {
            ofs << "[";
            for (size_t i = 0; i < a.size(); ++i) {
                if (i) ofs << ",";
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(a[i]));
                ofs << buf;
            }
            ofs << "]";
        };

        ofs << "{\n";
        ofs << "  \"id\": \"" << pid << "\",\n";
        ofs << "  \"total_steps\": " << target_ids.size() << ",\n";
        ofs << "  \"matches\": " << matches << ",\n";
        ofs << "  \"match_pct\": " << (100.0 * matches / std::max<size_t>(1, target_ids.size())) << ",\n";
        ofs << "  \"non_finite_logits\": " << non_finite_logits << ",\n";
        ofs << "  \"prefill_s\": " << prefill_s << ",\n";
        ofs << "  \"decode_s\": " << decode_s << ",\n";
        ofs << "  \"decode_tok_per_s\": " << decode_tps << ",\n";
        ofs << "  \"wall_s\": " << wall_s << ",\n";
        if (compute_ppl) {
            char b1[32], b2[32];
            std::snprintf(b1, sizeof(b1), "%.6f", mean_nll);
            std::snprintf(b2, sizeof(b2), "%.6f", std::exp(mean_nll));
            ofs << "  \"prompt_mean_nll\": " << b1 << ",\n";
            ofs << "  \"prompt_ppl\": " << b2 << ",\n";
        } else {
            ofs << "  \"prompt_mean_nll\": null,\n";
            ofs << "  \"prompt_ppl\": null,\n";
        }
        ofs << "  \"cand_argmax_ids\": "; write_i32_arr(cand_argmax_ids); ofs << ",\n";
        if (!got_at_bf16_step0_top64.empty()) {
            ofs << "  \"got_logits_at_bf16_step0_top64\": "; write_f32_arr(got_at_bf16_step0_top64); ofs << ",\n";
        }
        if (has_step46) {
            ofs << "  \"step46_top5\": {\"ids\": "; write_i32_arr(step46_top5.ids);
            ofs << ", \"logits\": "; write_f32_arr(step46_top5.vals);
            ofs << ", \"margin_1_2\": " << (step46_top5.vals[0] - step46_top5.vals[1]) << "},\n";
        }
        ofs << "  \"mismatches\": [\n";
        for (size_t i = 0; i < mismatches.size(); ++i) {
            const auto& m = mismatches[i];
            char b_lref[32], b_gap[32], b_m12[32];
            std::snprintf(b_lref, sizeof(b_lref), "%.6f", static_cast<double>(m.logit_at_ref));
            std::snprintf(b_gap, sizeof(b_gap), "%.6f", static_cast<double>(m.gap_to_ref));
            std::snprintf(b_m12, sizeof(b_m12), "%.6f", static_cast<double>(m.top5.vals[0] - m.top5.vals[1]));
            ofs << "    {\"step\": " << m.step
                << ", \"ref_id\": " << m.ref_id
                << ", \"cand_id\": " << m.top5.ids[0]
                << ", \"cand_top5_ids\": "; write_i32_arr(m.top5.ids);
            ofs << ", \"cand_top5_logits\": "; write_f32_arr(m.top5.vals);
            ofs << ", \"cand_margin_1_2\": " << b_m12
                << ", \"cand_logit_at_ref\": " << b_lref
                << ", \"cand_gap_to_ref\": " << b_gap << "}";
            if (i + 1 < mismatches.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]";
        if (!got_at_ref_top5_all.empty()) {
            ofs << ",\n  \"got_logits_at_ref_top5\": [\n";
            for (size_t i = 0; i < got_at_ref_top5_all.size(); ++i) {
                ofs << "    "; write_f32_arr(got_at_ref_top5_all[i]);
                if (i + 1 < got_at_ref_top5_all.size()) ofs << ",";
                ofs << "\n";
            }
            ofs << "  ]\n";
        } else {
            ofs << "\n";
        }
        ofs << "}\n";
        ofs.close();

        if (!tinker_dump_dir.empty()) {
            const auto& pfc = engine.tinker_pf_counts();
            const auto& dec = engine.tinker_dec_counts();
            const auto& tw = engine.tinker_top6_weights();
            {
                std::ofstream f(tinker_dump_dir + "/" + pid + "_pf_counts.bin", std::ios::binary);
                f.write(reinterpret_cast<const char*>(pfc.data()), static_cast<std::streamsize>(pfc.size() * sizeof(uint64_t)));
            }
            {
                std::ofstream f(tinker_dump_dir + "/" + pid + "_dec_counts.bin", std::ios::binary);
                f.write(reinterpret_cast<const char*>(dec.data()), static_cast<std::streamsize>(dec.size() * sizeof(uint64_t)));
            }
            {
                std::ofstream f(tinker_dump_dir + "/" + pid + "_top6_weights.bin", std::ios::binary);
                f.write(reinterpret_cast<const char*>(tw.data()), static_cast<std::streamsize>(tw.size() * sizeof(float)));
            }
        }

        std::printf("[%02zu/%02zu] %-26s TF=%3d/%3zu (%6.2f%%) mm=%2zu nan=%lld ppl=%s pf=%.2fs dec=%.2fs (%.2f t/s)\n",
                    pi + 1, n_prompts, pid.c_str(), matches, target_ids.size(),
                    100.0 * matches / std::max<size_t>(1, target_ids.size()),
                    mismatches.size(), static_cast<long long>(non_finite_logits),
                    compute_ppl ? std::to_string(std::exp(mean_nll)).c_str() : "null",
                    prefill_s, decode_s, decode_tps);
        std::fflush(stdout);
    }

    return 0;
}

// Carbon Condition Diagnostic: direct L=0..51 trace of layer outputs, Mamba-2 FP32 ssm_states,
// and all 23 MoE router logits/top-6 sets across prefill + teacher-forced decode steps.
int run_trace_steps(const std::string& model_dir, const std::string& spec_json_path, const std::string& out_dir) {
    const auto spec = cascade::parse_json_file(spec_json_path);
    const std::string pid = spec.at("id").str_val;
    const int max_seq_len = static_cast<int>(spec.at("max_seq_len").int_val);
    const bool dump_ssm_all = spec.has("dump_ssm_all_steps") ? spec.at("dump_ssm_all_steps").bool_val : true;

    std::vector<int32_t> input_ids, feed_tokens;
    for (const auto& x : spec.at("input_ids").arr_val) input_ids.push_back(static_cast<int32_t>(x.int_val));
    if (spec.has("feed_tokens")) {
        for (const auto& x : spec.at("feed_tokens").arr_val) feed_tokens.push_back(static_cast<int32_t>(x.int_val));
    }
    std::vector<int> ssm_steps;
    if (spec.has("ssm_steps")) {
        for (const auto& x : spec.at("ssm_steps").arr_val) ssm_steps.push_back(static_cast<int>(x.int_val));
    }
    auto want_ssm_at = [&](int step) {
        if (dump_ssm_all) return true;
        for (int s : ssm_steps) if (s == step) return true;
        return false;
    };

    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = true;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, /*max_chunk_tokens=*/512);
    engine.reset_state();

    const size_t ssm_elems = static_cast<size_t>(cfg.mamba_num_heads) * cfg.mamba_head_dim * cfg.ssm_state_size;
    std::vector<float> h_ssm_tmp(ssm_elems);

    int cur_step = 0;
    cascade::ForwardHooks hooks;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.layer_types[l] == cascade::LayerType::MoE) {
            hooks.capture_moe_debug_for_layer[l] = true;
        }
    }
    hooks.on_layer_out = [&](int lidx, const cascade::bf16_t* d_out, int T, const cascade::MoeDebugOut* dbg) {
        char pfx[64];
        std::snprintf(pfx, sizeof(pfx), "s%03d_L%02d", cur_step, lidx);
        const std::string base = out_dir + "/" + std::string(pfx);
        auto v = download_bf16_as_f32(d_out, static_cast<size_t>(T) * cfg.hidden_size);
        cascade::write_raw_file(base + "_out.bin", v.data(), v.size());

        if (dbg != nullptr) {
            cascade::write_raw_file(base + "_rlogits.bin", dbg->router_logits.data(), dbg->router_logits.size());
            cascade::write_raw_file(base + "_topk_idx.bin", dbg->topk_indices.data(), dbg->topk_indices.size());
        }
        if (cfg.layer_types[lidx] == cascade::LayerType::Mamba2 && want_ssm_at(cur_step)) {
            const int mslot = cfg.layer_type_slot[lidx];
            CUDA_CHECK(cudaMemcpy(h_ssm_tmp.data(), engine.state().d_ssm_state[mslot],
                                  ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            cascade::write_raw_file(base + "_ssm.bin", h_ssm_tmp.data(), h_ssm_tmp.size());
        }
    };
    hooks.on_norm_f = [&](const cascade::bf16_t* d_nf, int T) {
        char pfx[64];
        std::snprintf(pfx, sizeof(pfx), "s%03d_norm_f.bin", cur_step);
        auto v = download_bf16_as_f32(d_nf, static_cast<size_t>(T) * cfg.hidden_size);
        cascade::write_raw_file(out_dir + "/" + std::string(pfx), v.data(), v.size());
    };

    const int n_steps = 1 + static_cast<int>(feed_tokens.size());
    std::vector<float> logits;
    for (int s = 0; s < n_steps; ++s) {
        cur_step = s;
        if (s == 0) {
            engine.forward_tokens(input_ids.data(), static_cast<int>(input_ids.size()), logits, nullptr, &hooks);
        } else {
            const int32_t tok = feed_tokens[s - 1];
            engine.forward_tokens(&tok, 1, logits, nullptr, &hooks);
        }
        char lbuf[64];
        std::snprintf(lbuf, sizeof(lbuf), "s%03d_last_logits.bin", s);
        cascade::write_raw_file(out_dir + "/" + std::string(lbuf), logits.data(), logits.size());
    }

    std::printf("[trace] %s: traced %d step(s) x 52 layers -> %s\n", pid.c_str(), n_steps, out_dir.c_str());
    return 0;
}

// Phase 3 Step 2 Unit Test: verifies custom sm_86 gemv_iq4_nl_bf16 against:
//   (a) exact CPU FP64 dequantized matvec, and
//   (b) GPU dequant_iq4_nl_to_f32 + cublasSgemm + cast_f32_to_bf16,
// on real packed .c3k expert tensors across layers {1, 20, 51} x experts {0, 42, 127},
// plus reports raw M=1 sm_86 kernel latency and GDDR6 bandwidth.
int run_test_iq4_gemv(const std::string& c3k_path) {
    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = {1, 20, 51};

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(c3k_path, weights, opts, /*verify_c3k_core=*/true);
    if (!weights.experts_are_iq4()) {
        throw std::runtime_error("--test-iq4-gemv requires a .c3k container");
    }

    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(
        cublas,
        static_cast<cublasMath_t>(CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));

    const int H = cfg.hidden_size;             // 2688
    const int I_exp = cfg.moe_intermediate_size; // 1856
    uint8_t* d_slab = nullptr;
    float* d_w_f32 = nullptr;
    cascade::bf16_t *d_x = nullptr, *d_y_gemv = nullptr, *d_y_ref = nullptr;
    float *d_x_f32 = nullptr, *d_y_f32 = nullptr;
    const int max_m = 4;
    CUDA_CHECK(cudaMalloc(&d_slab, weights.expert_stride_bytes()));
    CUDA_CHECK(cudaMalloc(&d_w_f32, static_cast<size_t>(I_exp) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(max_m) * H * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_y_gemv, static_cast<size_t>(max_m) * H * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_y_ref, static_cast<size_t>(max_m) * H * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_x_f32, static_cast<size_t>(max_m) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_f32, static_cast<size_t>(max_m) * H * sizeof(float)));

    auto make_input = [](int M, int K, uint32_t seed) -> std::vector<float> {
        std::vector<float> v(static_cast<size_t>(M) * K);
        uint32_t s = seed;
        for (size_t i = 0; i < v.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = (static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
            // Round to BF16 exact value so CPU and GPU see identical BF16 input bits
            const uint32_t bits = [&]() {
                uint32_t b;
                std::memcpy(&b, &u, 4);
                const uint32_t lsb = (b >> 16) & 1u;
                b += 0x7FFFu + lsb;
                return b & 0xFFFF0000u;
            }();
            float bf = 0.0f;
            std::memcpy(&bf, &bits, 4);
            v[i] = bf;
        }
        return v;
    };

    bool all_pass = true;
    int tests_run = 0;

    for (int lidx : {1, 20, 51}) {
        for (int e : {0, 42, 127}) {
            const uint8_t* h_slab = weights.layers[lidx].h_expert_iq4[e];
            CUDA_CHECK(cudaMemcpy(d_slab, h_slab, weights.expert_stride_bytes(), cudaMemcpyHostToDevice));

            struct Case {
                const char* tag;
                const uint8_t* h_qs;
                const uint16_t* h_sc;
                const uint8_t* d_qs;
                const uint16_t* d_sc;
                int N;
                int K;
                int M;
            };
            const uint8_t* h_up_qs = h_slab;
            const uint16_t* h_up_sc = reinterpret_cast<const uint16_t*>(h_slab + weights.expert_up_qs_bytes());
            const uint8_t* h_dn_qs = h_slab + weights.expert_up_bytes();
            const uint16_t* h_dn_sc = reinterpret_cast<const uint16_t*>(h_dn_qs + weights.expert_dn_qs_bytes());
            const uint8_t* d_up_qs = d_slab;
            const uint16_t* d_up_sc = reinterpret_cast<const uint16_t*>(d_slab + weights.expert_up_qs_bytes());
            const uint8_t* d_dn_qs = d_slab + weights.expert_up_bytes();
            const uint16_t* d_dn_sc = reinterpret_cast<const uint16_t*>(d_dn_qs + weights.expert_dn_qs_bytes());

            std::vector<Case> cases = {
                {"up_M1",   h_up_qs, h_up_sc, d_up_qs, d_up_sc, I_exp, H, 1},
                {"down_M1", h_dn_qs, h_dn_sc, d_dn_qs, d_dn_sc, H, I_exp, 1},
            };
            if (lidx == 20 && e == 42) {
                cases.push_back({"up_M4",   h_up_qs, h_up_sc, d_up_qs, d_up_sc, I_exp, H, 4});
                cases.push_back({"down_M4", h_dn_qs, h_dn_sc, d_dn_qs, d_dn_sc, H, I_exp, 4});
            }

            for (const auto& tc : cases) {
                const auto h_x = make_input(tc.M, tc.K, static_cast<uint32_t>(lidx * 1009 + e * 37 + tc.N + tc.M));
                upload_f32_as_bf16(h_x, d_x);

                // Path 1: custom sm_86 gemv_iq4_nl_bf16
                cascade::kernels::gemv_iq4_nl_bf16(d_x, tc.d_qs, tc.d_sc, d_y_gemv, tc.M, tc.N, tc.K);
                // Path 2: dequant_iq4_nl_to_f32 + cublasSgemm + cast_f32_to_bf16
                cascade::kernels::dequant_iq4_nl_to_f32(tc.d_qs, tc.d_sc, d_w_f32, tc.N, tc.K);
                cascade::kernels::cast_bf16_to_f32(d_x, d_x_f32, static_cast<int64_t>(tc.M) * tc.K);
                cascade::kernels::linear_f32(cublas, d_x_f32, d_w_f32, d_y_f32, tc.M, tc.N, tc.K);
                cascade::kernels::cast_f32_to_bf16(d_y_f32, d_y_ref, static_cast<int64_t>(tc.M) * tc.N);
                CUDA_CHECK(cudaDeviceSynchronize());

                const auto y_gemv = download_bf16_as_f32(d_y_gemv, static_cast<size_t>(tc.M) * tc.N);
                const auto y_gpu_ref = download_bf16_as_f32(d_y_ref, static_cast<size_t>(tc.M) * tc.N);

                // Path 3: exact CPU FP64 dequantized matvec
                std::vector<float> w_cpu(static_cast<size_t>(tc.N) * tc.K);
                cascade::dequantize_matrix_iq4_nl_soa32(tc.h_qs, tc.h_sc, tc.N, tc.K, w_cpu.data());
                std::vector<float> y_cpu_bf16(static_cast<size_t>(tc.M) * tc.N);
                for (int m = 0; m < tc.M; ++m) {
                    for (int r = 0; r < tc.N; ++r) {
                        double acc = 0.0;
                        const float* xr = h_x.data() + static_cast<size_t>(m) * tc.K;
                        const float* wr = w_cpu.data() + static_cast<size_t>(r) * tc.K;
                        for (int k = 0; k < tc.K; ++k) {
                            acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
                        }
                        const float f32 = static_cast<float>(acc);
                        uint32_t b = 0;
                        std::memcpy(&b, &f32, 4);
                        const uint32_t lsb = (b >> 16) & 1u;
                        b = (b + 0x7FFFu + lsb) & 0xFFFF0000u;
                        float bf = 0.0f;
                        std::memcpy(&bf, &b, 4);
                        y_cpu_bf16[static_cast<size_t>(m) * tc.N + r] = bf;
                    }
                }

                auto compare = [&](const std::vector<float>& a, const std::vector<float>& b,
                                   double& max_abs, double& rel_l2, double& cos, int& exact_cnt, int& non_fin) {
                    max_abs = 0.0;
                    double num = 0.0, den_a = 0.0, den_b = 0.0, dot = 0.0;
                    exact_cnt = 0;
                    non_fin = 0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++non_fin;
                        const double da = a[i], db = b[i];
                        const double d = std::fabs(da - db);
                        if (d > max_abs) max_abs = d;
                        if (a[i] == b[i]) ++exact_cnt;
                        num += d * d;
                        den_a += da * da;
                        den_b += db * db;
                        dot += da * db;
                    }
                    rel_l2 = (den_b > 0.0) ? std::sqrt(num / den_b) : 0.0;
                    cos = (den_a > 0.0 && den_b > 0.0) ? (dot / std::sqrt(den_a * den_b)) : 1.0;
                };

                double ma_cpu, rl_cpu, cos_cpu, ma_gpu, rl_gpu, cos_gpu;
                int ex_cpu, nf_cpu, ex_gpu, nf_gpu;
                compare(y_gemv, y_cpu_bf16, ma_cpu, rl_cpu, cos_cpu, ex_cpu, nf_cpu);
                compare(y_gemv, y_gpu_ref, ma_gpu, rl_gpu, cos_gpu, ex_gpu, nf_gpu);

                const bool ok = (nf_cpu == 0 && nf_gpu == 0 && cos_cpu >= 0.9999999 && cos_gpu >= 0.9999999 && rl_cpu < 1e-3 && rl_gpu < 1e-3);
                if (!ok) all_pass = false;
                ++tests_run;

                std::printf("  [L%02d E%03d %-7s] vs_CPU64: cos=%.8f rel_l2=%.2e exact=%d/%zu | vs_deqSGEMM: cos=%.8f rel_l2=%.2e exact=%d/%zu | %s\n",
                            lidx, e, tc.tag,
                            cos_cpu, rl_cpu, ex_cpu, y_gemv.size(),
                            cos_gpu, rl_gpu, ex_gpu, y_gemv.size(),
                            ok ? "PASS" : "FAIL");
            }
        }
    }

    // Raw M=1 sm_86 bandwidth microbenchmark (20 warmup + 200 timed iters, weights resident in VRAM)
    const uint8_t* h_slab = weights.layers[20].h_expert_iq4[42];
    CUDA_CHECK(cudaMemcpy(d_slab, h_slab, weights.expert_stride_bytes(), cudaMemcpyHostToDevice));
    const uint8_t* d_up_qs = d_slab;
    const uint16_t* d_up_sc = reinterpret_cast<const uint16_t*>(d_slab + weights.expert_up_qs_bytes());
    const uint8_t* d_dn_qs = d_slab + weights.expert_up_bytes();
    const uint16_t* d_dn_sc = reinterpret_cast<const uint16_t*>(d_dn_qs + weights.expert_dn_qs_bytes());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto bench_one = [&](const char* label, const uint8_t* qs, const uint16_t* sc, int N, int K, size_t w_bytes) {
        for (int i = 0; i < 20; ++i) {
            cascade::kernels::gemv_iq4_nl_bf16(d_x, qs, sc, d_y_gemv, 1, N, K);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        constexpr int kIters = 200;
        for (int i = 0; i < kIters; ++i) {
            cascade::kernels::gemv_iq4_nl_bf16(d_x, qs, sc, d_y_gemv, 1, N, K);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double us = (static_cast<double>(ms) * 1000.0) / kIters;
        const double gb_s = (static_cast<double>(w_bytes + static_cast<size_t>(K + N) * 2ULL) / (us * 1e-6)) / 1e9;
        std::printf("[iq4-bench] %-10s [1, %d] x [%d, %d]: %.2f us/call (%.1f GB/s effective VRAM/L2)\n",
                    label, K, N, K, us, gb_s);
    };
    bench_one("up_proj", d_up_qs, d_up_sc, I_exp, H, weights.expert_up_bytes());
    bench_one("down_proj", d_dn_qs, d_dn_sc, H, I_exp, weights.expert_stride_bytes() - weights.expert_up_bytes());

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_slab));
    CUDA_CHECK(cudaFree(d_w_f32));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y_gemv));
    CUDA_CHECK(cudaFree(d_y_ref));
    CUDA_CHECK(cudaFree(d_x_f32));
    CUDA_CHECK(cudaFree(d_y_f32));
    CUBLAS_CHECK(cublasDestroy(cublas));

    std::printf("[iq4-gemv] Summary: %d/%d unit checks %s\n", tests_run, tests_run, all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}

// Phase 3 Step 3 Unit Test: verifies persistent 8-core AVX-512 CpuIq4WorkerPool matches GPU gemv_iq4_nl_bf16
// end-to-end (up_proj + BF16 relu2 + down_proj -> BF16) on real packed .c3k experts, plus measures CPU latency & DDR5 BW.
int run_test_cpu_iq4(const std::string& c3k_path, int cpu_threads) {
    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = {1, 20, 51};

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(c3k_path, weights, opts, /*verify_c3k_core=*/true);
    const int H = cfg.hidden_size;
    const int I_exp = cfg.moe_intermediate_size;

    cascade::CpuIq4WorkerPool pool;
    pool.init(cpu_threads, H, I_exp,
              weights.expert_up_qs_bytes(), weights.expert_up_bytes(), weights.expert_dn_qs_bytes());

    uint8_t* d_slab = nullptr;
    cascade::bf16_t *d_x = nullptr, *d_mid = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slab, weights.expert_stride_bytes()));
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(H) * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_mid, static_cast<size_t>(I_exp) * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(H) * sizeof(cascade::bf16_t)));

    std::vector<uint16_t> h_x_bf16(H);
    std::vector<float> h_x_f32(H);
    uint32_t s = 123456789u;
    for (int i = 0; i < H; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
        uint32_t b = 0;
        std::memcpy(&b, &u, 4);
        b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
        h_x_bf16[i] = static_cast<uint16_t>(b >> 16);
        std::memcpy(&h_x_f32[i], &b, 4);
    }
    upload_f32_as_bf16(h_x_f32, d_x);

    bool all_pass = true;
    int checks = 0;
    std::vector<uint16_t> h_cpu_out(static_cast<size_t>(3) * H);

    for (int lidx : {1, 20, 51}) {
        const int exps[3] = {0, 42, 127};
        cascade::CpuExpertTask tasks[3];
        for (int k = 0; k < 3; ++k) {
            tasks[k] = cascade::CpuExpertTask{
                weights.layers[lidx].h_expert_iq4[exps[k]],
                h_cpu_out.data() + static_cast<size_t>(k) * H
            };
        }
        pool.run_sync(h_x_bf16.data(), tasks, 3);

        for (int k = 0; k < 3; ++k) {
            const uint8_t* h_slab = weights.layers[lidx].h_expert_iq4[exps[k]];
            CUDA_CHECK(cudaMemcpy(d_slab, h_slab, weights.expert_stride_bytes(), cudaMemcpyHostToDevice));
            const uint8_t* d_up_qs = d_slab;
            const uint16_t* d_up_sc = reinterpret_cast<const uint16_t*>(d_slab + weights.expert_up_qs_bytes());
            const uint8_t* d_dn_qs = d_slab + weights.expert_up_bytes();
            const uint16_t* d_dn_sc = reinterpret_cast<const uint16_t*>(d_dn_qs + weights.expert_dn_qs_bytes());
            cascade::kernels::gemv_iq4_nl_bf16(d_x, d_up_qs, d_up_sc, d_mid, 1, I_exp, H, /*fuse_relu2=*/true);
            cascade::kernels::gemv_iq4_nl_bf16(d_mid, d_dn_qs, d_dn_sc, d_out, 1, H, I_exp, /*fuse_relu2=*/false);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_gpu = download_bf16_as_f32(d_out, H);

            int exact = 0, non_fin = 0;
            double max_abs = 0.0, num = 0.0, den_a = 0.0, den_b = 0.0, dot = 0.0;
            for (int i = 0; i < H; ++i) {
                const float c = cascade::bf16_to_f32_host(h_cpu_out[static_cast<size_t>(k) * H + i]);
                const float g = y_gpu[i];
                if (!std::isfinite(c) || !std::isfinite(g)) ++non_fin;
                if (c == g) ++exact;
                const double d = std::fabs(static_cast<double>(c) - static_cast<double>(g));
                if (d > max_abs) max_abs = d;
                num += d * d;
                den_a += static_cast<double>(c) * c;
                den_b += static_cast<double>(g) * g;
                dot += static_cast<double>(c) * g;
            }
            const double rel_l2 = den_b > 0.0 ? std::sqrt(num / den_b) : 0.0;
            const double cos = (den_a > 0.0 && den_b > 0.0) ? (dot / std::sqrt(den_a * den_b)) : 1.0;
            const bool ok = (non_fin == 0 && cos >= 0.9999999 && rel_l2 < 1e-3);
            if (!ok) all_pass = false;
            ++checks;
            std::printf("  [cpu-iq4 L%02d E%03d] vs GPU gemv: cos=%.8f rel_l2=%.2e exact=%d/%d | %s\n",
                        lidx, exps[k], cos, rel_l2, exact, H, ok ? "PASS" : "FAIL");
        }
    }

    // Benchmark 3-expert batch across 60 iterations (reading 3 * 5.61 MB = 16.84 MB per call from RAM/L3;
    // cycle across 30 distinct experts = 168 MB > 96 MiB L3 to measure TRUE DDR5 bandwidth!)
    std::vector<const uint8_t*> slabs30;
    for (int e = 0; e < 30; ++e) slabs30.push_back(weights.layers[20].h_expert_iq4[e]);
    // Pre-warm CPU boost clocks and TLB across slabs30 before timing batch=1..4
    for (int p = 0; p < 3; ++p) {
        for (int e = 0; e < 30; ++e) {
            cascade::CpuExpertTask ts[1] = {{slabs30[e], h_cpu_out.data()}};
            pool.run_sync(h_x_bf16.data(), ts, 1);
        }
    }
    for (int n_batch : {1, 2, 3, 4}) {
        // Warmup
        for (int it = 0; it < 5; ++it) {
            cascade::CpuExpertTask ts[4];
            for (int b = 0; b < n_batch; ++b) {
                ts[b] = cascade::CpuExpertTask{slabs30[(it * n_batch + b) % 30], h_cpu_out.data() + static_cast<size_t>(b % 3) * H};
            }
            pool.run_sync(h_x_bf16.data(), ts, n_batch);
        }
        constexpr int kIters = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            cascade::CpuExpertTask ts[4];
            for (int b = 0; b < n_batch; ++b) {
                ts[b] = cascade::CpuExpertTask{slabs30[(it * n_batch + b) % 30], h_cpu_out.data() + static_cast<size_t>(b % 3) * H};
            }
            pool.run_sync(h_x_bf16.data(), ts, n_batch);
        }
        const double us_total = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        const double us_per_exp = us_total / n_batch;
        const double gb_s = (static_cast<double>(weights.expert_stride_bytes()) * n_batch / (us_total * 1e-6)) / 1e9;
        std::printf("[cpu-bench t=%d] batch=%d experts: %.1f us/call (%.1f us/expert, %.1f GB/s effective RAM)\n",
                    cpu_threads, n_batch, us_total, us_per_exp, gb_s);
    }

    CUDA_CHECK(cudaFree(d_slab));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_mid));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("[cpu-iq4] Summary: %d/%d checks %s\n", checks, checks, all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}

// Tinker Lever 1c: Pure CPU-only accuracy & cold-DDR5 bandwidth verification for Q3_NL (3.50 bpw) & Q2_NL (2.50 bpw)
int run_test_cpu_shadow(const std::string& c3k_path, int bits, int cpu_threads) {
    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = true;
    opts.pin_experts_host = false;
    opts.tinker_cpu_shadow_bits = bits;

    const auto t_l0 = std::chrono::steady_clock::now();
    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(c3k_path, weights, opts, /*verify_c3k_core=*/false);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l0).count();
    const int H = cfg.hidden_size;
    const int I_exp = cfg.moe_intermediate_size;
    std::printf("[cpu-shadow bits=%d] Built 2944 host shadow experts in %.2fs | stride=%zu B (%.3f MB/exp, %.2f GiB total)\n",
                bits, load_s, weights.shadow_stride_bytes(),
                static_cast<double>(weights.shadow_stride_bytes()) / 1e6,
                static_cast<double>(weights.shadow_stride_bytes()) * 2944.0 / (1024.0 * 1024.0 * 1024.0));

    cascade::CpuIq4WorkerPool pool_iq4, pool_sh;
    pool_iq4.init(cpu_threads, H, I_exp, weights.expert_up_qs_bytes(), weights.expert_up_bytes(), weights.expert_dn_qs_bytes(), 4);
    pool_sh.init(cpu_threads, H, I_exp, weights.shadow_up_qs_bytes(), weights.shadow_up_bytes(), weights.shadow_dn_qs_bytes(), bits);

    std::vector<uint16_t> h_x_bf16(H);
    uint32_t s = 123456789u;
    for (int i = 0; i < H; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
        uint32_t b = 0;
        std::memcpy(&b, &u, 4);
        b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
        h_x_bf16[i] = static_cast<uint16_t>(b >> 16);
    }

    // 1. Accuracy vs IQ4_NL output on L01/L20/L51 E0/E42/E127
    std::vector<uint16_t> out_iq4(H), out_sh(H);
    for (int lidx : {1, 20, 51}) {
        cascade::CpuExpertTask ti = {weights.layers[lidx].h_expert_iq4[42], out_iq4.data()};
        cascade::CpuExpertTask ts = {weights.layers[lidx].h_expert_shadow[42], out_sh.data()};
        pool_iq4.run_sync(h_x_bf16.data(), &ti, 1);
        pool_sh.run_sync(h_x_bf16.data(), &ts, 1);
        double dot = 0, na = 0, nb = 0, diff2 = 0;
        for (int i = 0; i < H; ++i) {
            const double a = cascade::bf16_to_f32_host(out_iq4[i]);
            const double b = cascade::bf16_to_f32_host(out_sh[i]);
            dot += a * b; na += a * a; nb += b * b; diff2 += (a - b) * (a - b);
        }
        const double cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 1.0;
        const double rl2 = (na > 0) ? std::sqrt(diff2 / na) : 0.0;
        std::printf("  [L%02d E042 Q%d_NL vs IQ4_NL] cos=%.6f rel_l2=%.4f\n", lidx, bits, cos, rl2);
    }

    // 2. Cold DDR5 bandwidth test cycling across 64 distinct experts (~200-280 MB >> 96 MiB L3!)
    std::vector<const uint8_t*> slabs64;
    for (int e = 0; e < 64; ++e) slabs64.push_back(weights.layers[20].h_expert_shadow[e]);
    std::vector<uint16_t> out_batch(4ULL * H);
    for (int n_batch : {1, 2, 3, 4}) {
        for (int it = 0; it < 4; ++it) {
            cascade::CpuExpertTask ts[4];
            for (int b = 0; b < n_batch; ++b) ts[b] = {slabs64[(it * n_batch + b) % 64], out_batch.data() + static_cast<size_t>(b) * H};
            pool_sh.run_sync(h_x_bf16.data(), ts, n_batch);
        }
        constexpr int kIters = 64;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            cascade::CpuExpertTask ts[4];
            for (int b = 0; b < n_batch; ++b) ts[b] = {slabs64[(it * n_batch + b) % 64], out_batch.data() + static_cast<size_t>(b) * H};
            pool_sh.run_sync(h_x_bf16.data(), ts, n_batch);
        }
        const double us_total = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        const double us_exp = us_total / n_batch;
        const double gb_s = (static_cast<double>(weights.shadow_stride_bytes()) * n_batch / (us_total * 1e-6)) / 1e9;
        std::printf("[cpu-shadow-bench bits=%d t=%d] batch=%d: %.1f us/call (%.1f us/expert, %.1f GB/s cold DDR5)\n",
                    bits, cpu_threads, n_batch, us_total, us_exp, gb_s);
    }
    return 0;
}

// Phase 3 Step 3-4 Benchmark CLI: matches Phase 1 measurement shape (prefill prompt_ids + N greedy decode steps
// ignoring EOS), with full built-in counters (hit rate, PCIe MB/tok, optional per-layer-family ms breakdown).
int run_bench(int argc, char** argv) {
    if (argc < 4) {
        throw std::runtime_error("Usage: --bench <model.c3k> <prompt_ids.bin> [--ctx N] [--gen N] [--moe-cache-mib M] [--cpu-share F] [--cpu-threads T] [--no-graphs] [--no-pin-emb] [--seed-cache|--no-seed-cache] [--no-dynamic-split] [--max-bg-promos N] [--profile] [--out path.json]");
    }
    const std::string model_path = argv[2];
    const std::string prompt_bin = argv[3];
    int max_seq_len = 4096;
    int gen_tokens = 256;
    int max_chunk = 512;
    bool pin_emb = true;
    bool tinker_mamba_q8 = false;
    int tinker_cpu_shadow_bits = 0;
    std::string out_json_path;
    cascade::EngineOptions eopts;
    // Step 6c defaults: deadline-aware dynamic partition (CPU+GPU) + recency-weighted auto-seeding
    eopts.cpu_miss_share = 1.0f;
    eopts.dynamic_miss_partition = true;
    eopts.track_prefill_counts = true;
    eopts.auto_seed_cache = true;

    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_seq_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) max_chunk = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--moe-cache-mib") == 0 && i + 1 < argc) eopts.moe_cache_mib = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--cpu-share") == 0 && i + 1 < argc) eopts.cpu_miss_share = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--cpu-threads") == 0 && i + 1 < argc) eopts.cpu_threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-graphs") == 0) eopts.use_cuda_graphs = false;
        else if (std::strcmp(argv[i], "--no-pin-emb") == 0) pin_emb = false;
        else if (std::strcmp(argv[i], "--seed-cache") == 0) { eopts.auto_seed_cache = true; eopts.track_prefill_counts = true; }
        else if (std::strcmp(argv[i], "--no-seed-cache") == 0) { eopts.auto_seed_cache = false; eopts.track_prefill_counts = false; }
        else if (std::strcmp(argv[i], "--no-dynamic-split") == 0) eopts.dynamic_miss_partition = false;
        else if (std::strcmp(argv[i], "--max-bg-promos") == 0 && i + 1 < argc) eopts.max_bg_promos_per_tok = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--profile") == 0) eopts.enable_profile_timing = true;
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json_path = argv[++i];
        else if (std::strcmp(argv[i], "--tinker-mamba-q8") == 0) tinker_mamba_q8 = true;
        else if (std::strcmp(argv[i], "--tinker-cpu-shadow-bits") == 0 && i + 1 < argc) tinker_cpu_shadow_bits = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--tinker-k4-mask") == 0 && i + 1 < argc) eopts.tinker_k4_mask = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (std::strcmp(argv[i], "--tinker-k4-renorm") == 0) eopts.tinker_k4_renorm = true;
        else if (std::strcmp(argv[i], "--tinker-dynamic-tau") == 0 && i + 1 < argc) eopts.tinker_dynamic_tau = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--spec-ngram") == 0) eopts.spec_ngram = true;
        else if (std::strcmp(argv[i], "--spec-ngram-n") == 0 && i + 1 < argc) eopts.spec_ngram_min = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--kv-int8") == 0) eopts.kv_int8 = true;
    }
    const bool seed_cache = eopts.auto_seed_cache;

    const auto prompt_ids = cascade::read_raw_file<int32_t>(prompt_bin);
    if (static_cast<int>(prompt_ids.size()) + gen_tokens > max_seq_len) {
        throw std::runtime_error("prompt_ids + gen_tokens exceeds --ctx max_seq_len");
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = pin_emb;
    lopts.tinker_mamba_q8 = tinker_mamba_q8;
    lopts.tinker_cpu_shadow_bits = tinker_cpu_shadow_bits;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_path, weights, lopts, /*verify_c3k_core=*/false);
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk, eopts);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const double core_mib = static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0);
    const double state_mib = static_cast<double>(engine.state().vram_bytes()) / (1024.0 * 1024.0);
    const double ws_mib = static_cast<double>(engine.workspace_vram_bytes()) / (1024.0 * 1024.0);
    const double cache_mib = static_cast<double>(engine.cache_vram_bytes()) / (1024.0 * 1024.0);
    const double free_mib = static_cast<double>(free_b) / (1024.0 * 1024.0);
    const double total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
    const double pinned_gib = static_cast<double>(weights.pinned_host_bytes()) / (1024.0 * 1024.0 * 1024.0);

    std::printf("[bench] Loaded in %.2fs | ctx=%d prompt=%zu gen=%d | cache=%d slots (%.1f MiB) cpu_share=%.2f(t=%d,dyn=%d) graphs=%d pin_emb=%d seed=%d\n",
                load_s, max_seq_len, prompt_ids.size(), gen_tokens,
                engine.expert_cache().num_slots(), cache_mib, eopts.cpu_miss_share, eopts.cpu_threads,
                eopts.dynamic_miss_partition ? 1 : 0,
                eopts.use_cuda_graphs ? 1 : 0, pin_emb ? 1 : 0, seed_cache ? 1 : 0);
    std::printf("[bench] VRAM: core=%.1f state=%.1f ws=%.1f cache=%.1f | free=%.1f / %.1f MiB | pinned_RAM=%.2f GiB\n",
                core_mib, state_mib, ws_mib, cache_mib, free_mib, total_mib, pinned_gib);
    std::fflush(stdout);

    engine.reset_state(/*clear_expert_cache=*/true);
    std::vector<float> pf_logits;
    const auto t_pf0 = std::chrono::steady_clock::now();
    engine.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), pf_logits, nullptr, nullptr);
    const double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const int seeded_slots = engine.last_seeded_slots();
    const double seed_s = engine.last_seed_s();
    const double prefill_s = std::max(1e-9, pf_wall_s - seed_s);
    const double prefill_tps = static_cast<double>(prompt_ids.size()) / prefill_s;

    int32_t next_tok = 0;
    for (int v = 1; v < cfg.vocab_size; ++v) {
        if (pf_logits[v] > pf_logits[next_tok]) next_tok = v;
    }

    engine.reset_decode_stats();
    std::vector<int32_t> gen_ids;
    gen_ids.reserve(static_cast<size_t>(gen_tokens));
    gen_ids.push_back(next_tok);

    const auto t_dec0 = std::chrono::steady_clock::now();
    const int n_dec_calls = std::max(0, gen_tokens - 1);
    uint64_t spec_rounds = 0, spec_trig = 0, spec_prop = 0, spec_acc = 0;
    if (eopts.spec_ngram) {
        cascade::NgramDrafter drafter;
        drafter.init(prompt_ids);
        drafter.push_token(next_tok);
        while (static_cast<int>(gen_ids.size()) < gen_tokens) {
            const int remain = gen_tokens - static_cast<int>(gen_ids.size());
            int32_t draft[cascade::NgramDrafter::kDraftK];
            const bool can_spec = (remain >= 2) && (engine.state().attn_seq_len(0) + 5 <= engine.state().max_seq_len());
            const int kd = can_spec ? drafter.propose(draft, eopts.spec_ngram_min) : 0;
            ++spec_rounds;
            if (kd == cascade::NgramDrafter::kDraftK) {
                ++spec_trig;
                spec_prop += 4;
                int32_t bin[5] = {next_tok, draft[0], draft[1], draft[2], draft[3]};
                int32_t pout[5] = {};
                engine.decode_verify_batch_greedy(bin, 5, pout);
                int na = 0;
                while (na < 4 && pout[na] == draft[na]) ++na;
                const int em = std::min(na + 1, remain);
                for (int j = 0; j < em; ++j) {
                    gen_ids.push_back(pout[j]);
                    drafter.push_token(pout[j]);
                }
                spec_acc += static_cast<uint64_t>(std::max(0, em - 1));
                engine.commit_verify_batch(em);
                next_tok = pout[em - 1];
            } else {
                next_tok = engine.decode_step_greedy(next_tok, nullptr);
                gen_ids.push_back(next_tok);
                drafter.push_token(next_tok);
            }
        }
    } else {
        for (int s = 0; s < n_dec_calls; ++s) {
            next_tok = engine.decode_step_greedy(next_tok, nullptr);
            gen_ids.push_back(next_tok);
        }
    }
    const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const double decode_tps = (n_dec_calls > 0 && decode_s > 0.0) ? (static_cast<double>(n_dec_calls) / decode_s) : 0.0;

    const auto& st = engine.decode_stats();
    const double denom = std::max<double>(1.0, static_cast<double>(st.decode_tokens));
    const double pcie_mb_per_tok = static_cast<double>(st.cache.pcie_expert_bytes + st.cache.pcie_misc_bytes) / (1e6 * denom);

    std::printf("[bench] Prefill: %.1f tok/s (%.2fs / %zu tok) | seed=%d slots (%.2fs)\n",
                prefill_tps, prefill_s, prompt_ids.size(), seeded_slots, seed_s);
    std::printf("[bench] Decode:  %.2f tok/s (%.3fs / %d steps = %.2f ms/tok)\n",
                decode_tps, decode_s, n_dec_calls, 1000.0 / std::max(1e-9, decode_tps));
    if (eopts.spec_ngram) {
        const double trig_pct = (spec_rounds > 0) ? (100.0 * static_cast<double>(spec_trig) / static_cast<double>(spec_rounds)) : 0.0;
        const double acc_pct = (spec_prop > 0) ? (100.0 * static_cast<double>(spec_acc) / static_cast<double>(spec_prop)) : 0.0;
        const double tok_per_round = (spec_rounds > 0) ? (static_cast<double>(n_dec_calls) / static_cast<double>(spec_rounds)) : 1.0;
        std::printf("[bench] Spec:    rounds=%llu triggered=%llu (%.1f%%) accepted=%llu/%llu (%.1f%%) tok/round=%.3f\n",
                    static_cast<unsigned long long>(spec_rounds),
                    static_cast<unsigned long long>(spec_trig), trig_pct,
                    static_cast<unsigned long long>(spec_acc),
                    static_cast<unsigned long long>(spec_prop), acc_pct, tok_per_round);
    }
    std::printf("[bench] Cache:   hit_rate=%.2f%% (hits=%llu / %llu, gpu_miss=%llu, cpu_miss=%llu, evict=%llu, bg_promo=%llu) | PCIe=%.2f MB/tok\n",
                st.cache.hit_rate_pct(),
                static_cast<unsigned long long>(st.cache.hits),
                static_cast<unsigned long long>(st.cache.lookups),
                static_cast<unsigned long long>(st.cache.gpu_misses),
                static_cast<unsigned long long>(st.cache.cpu_misses),
                static_cast<unsigned long long>(st.cache.evictions),
                static_cast<unsigned long long>(st.cache.bg_promotions),
                pcie_mb_per_tok);
    if (eopts.enable_profile_timing) {
        std::printf("[prof ms/tok] embed=%.3f mamba=%.3f attn=%.3f moe_router=%.3f moe_shared=%.3f moe_routed_gpu=%.3f moe_cpu_wait=%.3f moe_combine=%.3f lm_head=%.3f | wall=%.3f\n",
                    st.embed_ms / denom, st.mamba_ms / denom, st.attn_ms / denom,
                    st.moe_router_ms / denom, st.moe_shared_ms / denom, st.moe_routed_gpu_ms / denom,
                    st.moe_cpu_wait_ms / denom, st.moe_combine_ms / denom, st.lm_head_ms / denom,
                    st.total_decode_ms / denom);
    }

    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        ofs << "{\n";
        ofs << "  \"ctx\": " << max_seq_len << ",\n";
        ofs << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n";
        ofs << "  \"gen_tokens\": " << gen_tokens << ",\n";
        ofs << "  \"decode_steps\": " << n_dec_calls << ",\n";
        ofs << "  \"cache_slots\": " << engine.expert_cache().num_slots() << ",\n";
        ofs << "  \"cache_mib\": " << cache_mib << ",\n";
        ofs << "  \"cpu_share\": " << eopts.cpu_miss_share << ",\n";
        ofs << "  \"dynamic_miss_partition\": " << (eopts.dynamic_miss_partition ? "true" : "false") << ",\n";
        ofs << "  \"cpu_threads\": " << eopts.cpu_threads << ",\n";
        ofs << "  \"use_cuda_graphs\": " << (eopts.use_cuda_graphs ? "true" : "false") << ",\n";
        ofs << "  \"pin_emb\": " << (pin_emb ? "true" : "false") << ",\n";
        ofs << "  \"seed_cache\": " << (seed_cache ? "true" : "false") << ",\n";
        ofs << "  \"seeded_slots\": " << seeded_slots << ",\n";
        ofs << "  \"seed_s\": " << seed_s << ",\n";
        ofs << "  \"load_s\": " << load_s << ",\n";
        ofs << "  \"prefill_s\": " << prefill_s << ",\n";
        ofs << "  \"prefill_tps\": " << prefill_tps << ",\n";
        ofs << "  \"decode_s\": " << decode_s << ",\n";
        ofs << "  \"decode_tps\": " << decode_tps << ",\n";
        ofs << "  \"ms_per_tok\": " << (1000.0 / std::max(1e-9, decode_tps)) << ",\n";
        ofs << "  \"core_mib\": " << core_mib << ",\n";
        ofs << "  \"state_mib\": " << state_mib << ",\n";
        ofs << "  \"ws_mib\": " << ws_mib << ",\n";
        ofs << "  \"free_vram_mib\": " << free_mib << ",\n";
        ofs << "  \"pinned_ram_gib\": " << pinned_gib << ",\n";
        ofs << "  \"hit_rate_pct\": " << st.cache.hit_rate_pct() << ",\n";
        ofs << "  \"lookups\": " << st.cache.lookups << ",\n";
        ofs << "  \"hits\": " << st.cache.hits << ",\n";
        ofs << "  \"gpu_misses\": " << st.cache.gpu_misses << ",\n";
        ofs << "  \"cpu_misses\": " << st.cache.cpu_misses << ",\n";
        ofs << "  \"evictions\": " << st.cache.evictions << ",\n";
        ofs << "  \"bg_promotions\": " << st.cache.bg_promotions << ",\n";
        ofs << "  \"pcie_mb_per_tok\": " << pcie_mb_per_tok << ",\n";
        ofs << "  \"spec_ngram\": " << (eopts.spec_ngram ? "true" : "false") << ",\n";
        ofs << "  \"spec_rounds\": " << spec_rounds << ",\n";
        ofs << "  \"spec_triggered_rounds\": " << spec_trig << ",\n";
        ofs << "  \"spec_draft_proposed\": " << spec_prop << ",\n";
        ofs << "  \"spec_draft_accepted\": " << spec_acc << ",\n";
        ofs << "  \"gen_ids\": [";
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i) ofs << ",";
            ofs << gen_ids[i];
        }
        ofs << "],\n";
        ofs << "  \"profile_ms_per_tok\": {\n";
        ofs << "    \"embed\": " << (st.embed_ms / denom) << ",\n";
        ofs << "    \"mamba\": " << (st.mamba_ms / denom) << ",\n";
        ofs << "    \"attn\": " << (st.attn_ms / denom) << ",\n";
        ofs << "    \"moe_router\": " << (st.moe_router_ms / denom) << ",\n";
        ofs << "    \"moe_shared\": " << (st.moe_shared_ms / denom) << ",\n";
        ofs << "    \"moe_routed_gpu\": " << (st.moe_routed_gpu_ms / denom) << ",\n";
        ofs << "    \"moe_cpu_wait\": " << (st.moe_cpu_wait_ms / denom) << ",\n";
        ofs << "    \"moe_combine\": " << (st.moe_combine_ms / denom) << ",\n";
        ofs << "    \"lm_head\": " << (st.lm_head_ms / denom) << ",\n";
        ofs << "    \"total_wall\": " << (st.total_decode_ms / denom) << "\n";
        ofs << "  }\n";
        ofs << "}\n";
    }
    return 0;
}

// Quick T=1 dense GEMV parity & bandwidth test: custom sm_86 gemv_bf16_sm86 vs cuBLAS PEDANTIC
int run_test_bf16_gemv() {
    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(
        cublas,
        static_cast<cublasMath_t>(CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));

    struct Shape { const char* name; int N; int K; bool f32_out; bool router; };
    const Shape shapes[] = {
        {"mamba_in_proj",  10304, 2688, false, false},
        {"mamba_out_proj",  2688, 4096, false, false},
        {"shared_up",       3712, 2688, false, false},
        {"shared_down",     2688, 3712, false, false},
        {"attn_q_proj",     4096, 2688, false, false},
        {"attn_k_proj",      256, 2688, false, false},
        {"attn_o_proj",     2688, 4096, false, false},
        {"lm_head",       131072, 2688, true,  false},
        {"moe_router",       128, 2688, true,  true},
    };

    const size_t max_w = 131072ULL * 2688ULL;
    cascade::bf16_t *d_x = nullptr, *d_w = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    float *d_xf = nullptr, *d_wf = nullptr, *d_yf0 = nullptr, *d_yf1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, 4096 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_w, max_w * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_y0, 131072 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_y1, 131072 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_xf, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wf, 128ULL * 2688ULL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yf0, 131072 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yf1, 131072 * sizeof(float)));

    std::vector<float> h_x(4096);
    for (int i = 0; i < 4096; ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
    upload_f32_as_bf16(h_x, d_x);
    std::vector<float> h_w(10304ULL * 2688ULL);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = std::cos(static_cast<float>(i % 9973) * 0.07f) * 0.03f;
    upload_f32_as_bf16(h_w, d_w);
    CUDA_CHECK(cudaMemcpy(d_wf, h_w.data(), 128ULL * 2688ULL * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (const auto& s : shapes) {
        auto time_us = [&](auto&& fn, int iters) {
            for (int i = 0; i < 10; ++i) fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return (static_cast<double>(ms) * 1000.0) / iters;
        };

        const int iters = (s.N > 20000) ? 50 : 200;
        double us_cublas = 0.0, us_custom = 0.0;
        double cos = 1.0, rel_l2 = 0.0;
        if (s.router) {
            us_cublas = time_us([&]() {
                cascade::kernels::cast_bf16_to_f32(d_x, d_xf, s.K);
                cascade::kernels::linear_f32(cublas, d_xf, d_wf, d_yf0, 1, s.N, s.K);
            }, iters);
            us_custom = time_us([&]() {
                cascade::kernels::gemv_bf16_f32w_to_f32_sm86(d_x, d_wf, d_yf1, s.N, s.K);
            }, iters);
            std::vector<float> a(s.N), b(s.N);
            CUDA_CHECK(cudaMemcpy(a.data(), d_yf0, s.N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_yf1, s.N * sizeof(float), cudaMemcpyDeviceToHost));
            double num = 0, den = 0, da = 0, db = 0, dot = 0;
            for (int i = 0; i < s.N; ++i) {
                num += (a[i] - b[i]) * (a[i] - b[i]);
                den += a[i] * a[i]; da += a[i] * a[i]; db += b[i] * b[i]; dot += a[i] * b[i];
            }
            rel_l2 = std::sqrt(num / den); cos = dot / std::sqrt(da * db);
        } else if (s.f32_out) {
            us_cublas = time_us([&]() { cascade::kernels::linear_bf16_to_f32(cublas, d_x, d_w, d_yf0, 1, s.N, s.K); }, iters);
            us_custom = time_us([&]() { cascade::kernels::gemv_bf16_to_f32_sm86(d_x, d_w, d_yf1, s.N, s.K); }, iters);
            std::vector<float> a(s.N), b(s.N);
            CUDA_CHECK(cudaMemcpy(a.data(), d_yf0, s.N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_yf1, s.N * sizeof(float), cudaMemcpyDeviceToHost));
            double num = 0, den = 0, da = 0, db = 0, dot = 0;
            for (int i = 0; i < s.N; ++i) {
                num += (a[i] - b[i]) * (a[i] - b[i]);
                den += a[i] * a[i]; da += a[i] * a[i]; db += b[i] * b[i]; dot += a[i] * b[i];
            }
            rel_l2 = std::sqrt(num / den); cos = dot / std::sqrt(da * db);
        } else {
            us_cublas = time_us([&]() { cascade::kernels::linear_bf16(cublas, d_x, d_w, d_y0, 1, s.N, s.K); }, iters);
            us_custom = time_us([&]() { cascade::kernels::gemv_bf16_sm86(d_x, d_w, d_y1, s.N, s.K); }, iters);
            auto a = download_bf16_as_f32(d_y0, s.N);
            auto b = download_bf16_as_f32(d_y1, s.N);
            double num = 0, den = 0, da = 0, db = 0, dot = 0;
            for (int i = 0; i < s.N; ++i) {
                num += (a[i] - b[i]) * (a[i] - b[i]);
                den += a[i] * a[i]; da += a[i] * a[i]; db += b[i] * b[i]; dot += a[i] * b[i];
            }
            rel_l2 = std::sqrt(num / den); cos = dot / std::sqrt(da * db);
        }
        const double bytes = static_cast<double>(s.N) * s.K * (s.router ? 4.0 : 2.0);
        std::printf("  %-15s [%6d, %4d]: cuBLAS=%7.2f us (%5.1f GB/s) | custom=%7.2f us (%5.1f GB/s) | speedup=%.2fx | cos=%.8f rel=%.2e\n",
                    s.name, s.N, s.K, us_cublas, bytes / (us_cublas * 1e3), us_custom, bytes / (us_custom * 1e3),
                    us_cublas / us_custom, cos, rel_l2);
    }

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_y0)); CUDA_CHECK(cudaFree(d_y1));
    CUDA_CHECK(cudaFree(d_xf)); CUDA_CHECK(cudaFree(d_wf)); CUDA_CHECK(cudaFree(d_yf0)); CUDA_CHECK(cudaFree(d_yf1));
    CUBLAS_CHECK(cublasDestroy(cublas));
    return 0;
}

// Phase 3 Step 5 Unit Test: verifies Q8_0_SOA32 lm_head GEMV & tiled dequant+SGEMM, plus IQ4_NL_SOA32
// quantized-core GEMVs (shared_up/down, attn Q/K/V/O + residual fusion) vs GPU dequant+SGEMM & measures GB/s.
int run_test_qcore_gemv(const std::string& c3k_path) {
    cascade::kernels::init_iq4_q8_kernels();
    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = true;
    opts.load_all_layers = false;
    opts.only_layers = {0, 1, 5, 20, 42};

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(c3k_path, weights, opts, /*verify_c3k_core=*/true);
    if (!weights.lm_head_is_q8() || !weights.layers[1].shared_is_iq4 || !weights.layers[5].attn_is_iq4) {
        throw std::runtime_error("Container does not have Step 5 quantized core: " + c3k_path);
    }

    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(
        cublas,
        static_cast<cublasMath_t>(CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));

    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;

    cascade::bf16_t *d_x = nullptr, *d_res = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    float *d_w_f32 = nullptr, *d_x_f32 = nullptr, *d_y_f32 = nullptr, *d_lg0 = nullptr, *d_lg1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, 4096 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_res, 4096 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_y0, 4096 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_y1, 4096 * sizeof(cascade::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_w_f32, 4096ULL * 4096ULL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_f32, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_f32, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lg0, static_cast<size_t>(V) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lg1, static_cast<size_t>(V) * sizeof(float)));

    auto make_vec = [](int n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (int i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = (static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
            uint32_t b = 0;
            std::memcpy(&b, &u, 4);
            b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&v[i], &b, 4);
        }
        return v;
    };

    auto compare_vec = [](const std::vector<float>& a, const std::vector<float>& b,
                          double& max_abs, double& rel_l2, double& cos, int& exact, int& non_fin) {
        max_abs = 0.0; exact = 0; non_fin = 0;
        double num = 0.0, da = 0.0, db = 0.0, dot = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++non_fin;
            if (a[i] == b[i]) ++exact;
            const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (d > max_abs) max_abs = d;
            num += d * d;
            da += static_cast<double>(a[i]) * a[i];
            db += static_cast<double>(b[i]) * b[i];
            dot += static_cast<double>(a[i]) * b[i];
        }
        rel_l2 = (db > 0.0) ? std::sqrt(num / db) : 0.0;
        cos = (da > 0.0 && db > 0.0) ? (dot / std::sqrt(da * db)) : 1.0;
    };

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_us = [&](auto&& fn, int iters) {
        for (int i = 0; i < 10; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (static_cast<double>(ms) * 1000.0) / iters;
    };

    bool all_pass = true;
    int checks = 0;

    // 1. Q8_0_SOA32 lm_head [131072, 2688]
    {
        const auto hx = make_vec(H, 9001u);
        upload_f32_as_bf16(hx, d_x);
        cascade::kernels::gemv_q8_0_to_f32_sm86(d_x, weights.d_lm_head_q8.qs, weights.d_lm_head_q8.scales, d_lg0, V, H);
        cascade::kernels::cast_bf16_to_f32(d_x, d_x_f32, H);
        constexpr int kTile = 4096;
        const int nb = H / 32;
        for (int r0 = 0; r0 < V; r0 += kTile) {
            const int nt = std::min(kTile, V - r0);
            cascade::kernels::dequant_q8_0_to_f32(weights.d_lm_head_q8.qs + static_cast<size_t>(r0) * H,
                                                  weights.d_lm_head_q8.scales + static_cast<size_t>(r0) * nb,
                                                  d_w_f32, nt, H);
            cascade::kernels::linear_f32_ldc(cublas, d_x_f32, d_w_f32, d_lg1 + r0, 1, nt, H, V);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> a(V), b(V);
        CUDA_CHECK(cudaMemcpy(a.data(), d_lg0, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), d_lg1, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
        double ma, rl, cos;
        int ex, nf;
        compare_vec(a, b, ma, rl, cos, ex, nf);
        const double us = time_us([&]() {
            cascade::kernels::gemv_q8_0_to_f32_sm86(d_x, weights.d_lm_head_q8.qs, weights.d_lm_head_q8.scales, d_lg0, V, H);
        }, 50);
        const double gb_s = static_cast<double>(cascade::q8_0_matrix_bytes(V, H)) / (us * 1e3);
        const bool ok = (nf == 0 && cos >= 0.9999999 && rl < 1e-4);
        if (!ok) all_pass = false;
        ++checks;
        std::printf("  [qcore %-14s] [%6d,%4d] Q8_0   cos=%.8f rel=%.2e max=%.2e | %.2f us (%.1f GB/s) | %s\n",
                    "lm_head", V, H, cos, rl, ma, us, gb_s, ok ? "PASS" : "FAIL");
    }

    // 2. IQ4_NL_SOA32 core matrices: shared_up (relu2), shared_down, attn_q, attn_k, attn_v, attn_o (residual)
    struct IqCase { const char* name; cascade::Iq4DeviceMatrix w; int N; int K; bool relu2; bool resid; };
    const std::vector<IqCase> iq_cases = {
        {"L01_shared_up",   weights.layers[1].d_shared_up_iq4,   I_sh,   H,     true,  false},
        {"L01_shared_down", weights.layers[1].d_shared_down_iq4, H,      I_sh,  false, false},
        {"L20_shared_up",   weights.layers[20].d_shared_up_iq4,  I_sh,   H,     true,  false},
        {"L20_shared_down", weights.layers[20].d_shared_down_iq4,H,      I_sh,  false, false},
        {"L05_attn_q",      weights.layers[5].d_q_proj_iq4,      q_dim,  H,     false, false},
        {"L05_attn_k",      weights.layers[5].d_k_proj_iq4,      kv_dim, H,     false, false},
        {"L05_attn_v",      weights.layers[5].d_v_proj_iq4,      kv_dim, H,     false, false},
        {"L05_attn_o_res",  weights.layers[5].d_o_proj_iq4,      H,      q_dim, false, true},
        {"L42_attn_o_res",  weights.layers[42].d_o_proj_iq4,     H,      q_dim, false, true},
    };
    for (size_t ci = 0; ci < iq_cases.size(); ++ci) {
        const auto& c = iq_cases[ci];
        upload_f32_as_bf16(make_vec(c.K, 100u + static_cast<uint32_t>(ci) * 17u), d_x);
        upload_f32_as_bf16(make_vec(c.N, 500u + static_cast<uint32_t>(ci) * 31u), d_res);

        cascade::kernels::gemv_iq4_nl_bf16(d_x, c.w.qs, c.w.scales, d_y0, 1, c.N, c.K, c.relu2, nullptr, c.resid ? d_res : nullptr);
        cascade::kernels::dequant_iq4_nl_to_f32(c.w.qs, c.w.scales, d_w_f32, c.N, c.K);
        cascade::kernels::cast_bf16_to_f32(d_x, d_x_f32, c.K);
        cascade::kernels::linear_f32(cublas, d_x_f32, d_w_f32, d_y_f32, 1, c.N, c.K);
        cascade::kernels::cast_f32_to_bf16(d_y_f32, d_y1, c.N);
        if (c.relu2) cascade::kernels::relu2_bf16_inplace(d_y1, c.N);
        if (c.resid) cascade::kernels::add_residual_bf16(d_res, d_y1, d_y1, c.N);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto a = download_bf16_as_f32(d_y0, c.N);
        auto b = download_bf16_as_f32(d_y1, c.N);
        double ma, rl, cos;
        int ex, nf;
        compare_vec(a, b, ma, rl, cos, ex, nf);
        const double us = time_us([&]() {
            cascade::kernels::gemv_iq4_nl_bf16(d_x, c.w.qs, c.w.scales, d_y0, 1, c.N, c.K, c.relu2, nullptr, c.resid ? d_res : nullptr);
        }, 200);
        const double gb_s = static_cast<double>(cascade::iq4_nl_matrix_bytes(c.N, c.K)) / (us * 1e3);
        const bool ok = (nf == 0 && cos >= 0.9999999 && rl < 1e-3);
        if (!ok) all_pass = false;
        ++checks;
        std::printf("  [qcore %-14s] [%6d,%4d] IQ4_NL cos=%.8f rel=%.2e exact=%4d/%4d | %6.2f us (%5.1f GB/s) | %s\n",
                    c.name, c.N, c.K, cos, rl, ex, c.N, us, gb_s, ok ? "PASS" : "FAIL");
    }

    // 3. Fused Attention QKV IQ4_NL unit & bandwidth check (L05)
    {
        const auto& lw = weights.layers[5];
        upload_f32_as_bf16(make_vec(H, 7777u), d_x);
        cascade::bf16_t *d_fq = nullptr, *d_fk = nullptr, *d_fv = nullptr;
        CUDA_CHECK(cudaMalloc(&d_fq, q_dim * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_fk, kv_dim * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_fv, kv_dim * sizeof(cascade::bf16_t)));
        cascade::kernels::gemv_iq4_nl_qkv_bf16(
            d_x,
            lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_fq, q_dim,
            lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_fk, kv_dim,
            lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_fv, kv_dim, H);
        cascade::kernels::gemv_iq4_nl_bf16(d_x, lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_y0, 1, q_dim, H);
        cascade::kernels::gemv_iq4_nl_bf16(d_x, lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_y1, 1, kv_dim, H);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto aq = download_bf16_as_f32(d_fq, q_dim);
        auto bq = download_bf16_as_f32(d_y0, q_dim);
        auto ak = download_bf16_as_f32(d_fk, kv_dim);
        auto bk = download_bf16_as_f32(d_y1, kv_dim);
        cascade::kernels::gemv_iq4_nl_bf16(d_x, lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_y1, 1, kv_dim, H);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto av = download_bf16_as_f32(d_fv, kv_dim);
        auto bv = download_bf16_as_f32(d_y1, kv_dim);
        double ma1, rl1, cos1, ma2, rl2, cos2, ma3, rl3, cos3;
        int ex1, nf1, ex2, nf2, ex3, nf3;
        compare_vec(aq, bq, ma1, rl1, cos1, ex1, nf1);
        compare_vec(ak, bk, ma2, rl2, cos2, ex2, nf2);
        compare_vec(av, bv, ma3, rl3, cos3, ex3, nf3);
        const double us = time_us([&]() {
            cascade::kernels::gemv_iq4_nl_qkv_bf16(
                d_x,
                lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_fq, q_dim,
                lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_fk, kv_dim,
                lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_fv, kv_dim, H);
        }, 200);
        const size_t qkv_bytes = cascade::iq4_nl_matrix_bytes(q_dim, H) + 2ULL * cascade::iq4_nl_matrix_bytes(kv_dim, H);
        const double gb_s = static_cast<double>(qkv_bytes) / (us * 1e3);
        const bool ok = (nf1 == 0 && nf2 == 0 && nf3 == 0 && ex1 == q_dim && ex2 == kv_dim && ex3 == kv_dim);
        if (!ok) all_pass = false;
        ++checks;
        std::printf("  [qcore %-14s] [%6d,%4d] IQ4_NL exact=%d/%d | %6.2f us (%5.1f GB/s) | %s\n",
                    "L05_attn_qkv", q_dim + 2 * kv_dim, H, ex1 + ex2 + ex3, q_dim + 2 * kv_dim, us, gb_s, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(d_fq));
        CUDA_CHECK(cudaFree(d_fk));
        CUDA_CHECK(cudaFree(d_fv));
    }

    // 4. Optional Slice A Mamba-2 Q8_0_SOA32 (+ fused BF16 dt[64]) unit & bandwidth check (L00)
    if (weights.layers[0].mamba_is_q8) {
        const auto& lw = weights.layers[0];
        const int d_in = cfg.mamba_in_proj_dim;
        const int d_inner = cfg.mamba_d_inner;
        const int n_q8 = lw.mamba_in_q8_rows;
        const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (d_in - n_q8) : 0;
        cascade::bf16_t *d_min0 = nullptr, *d_min1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_min0, static_cast<size_t>(d_in) * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_min1, static_cast<size_t>(d_in) * sizeof(cascade::bf16_t)));

        upload_f32_as_bf16(make_vec(H, 8888u), d_x);
        cascade::kernels::gemv_q8_0_with_bf16_tail_to_bf16_sm86(
            d_x, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8,
            lw.d_ssm_in_dt_bf16, n_dt, d_min0, H);
        // Reference: tiled Q8 dequant + cuBLAS SGEMM for rows 0..n_q8-1, exact gemv_bf16_sm86 for dt[64]
        cascade::kernels::cast_bf16_to_f32(d_x, d_x_f32, H);
        const int nb_h = H / 32;
        for (int r0 = 0; r0 < n_q8; r0 += 4096) {
            const int nt = std::min(4096, n_q8 - r0);
            cascade::kernels::dequant_q8_0_to_f32(lw.d_ssm_in_q8.qs + static_cast<size_t>(r0) * H,
                                                  lw.d_ssm_in_q8.scales + static_cast<size_t>(r0) * nb_h,
                                                  d_w_f32, nt, H);
            cascade::kernels::linear_f32(cublas, d_x_f32, d_w_f32, d_y_f32, 1, nt, H);
            cascade::kernels::cast_f32_to_bf16(d_y_f32, d_min1 + r0, nt);
        }
        if (n_dt > 0) {
            cascade::kernels::gemv_bf16_sm86(d_x, lw.d_ssm_in_dt_bf16, d_min1 + n_q8, n_dt, H);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto a = download_bf16_as_f32(d_min0, d_in);
        auto b = download_bf16_as_f32(d_min1, d_in);
        double ma, rl, cos;
        int ex, nf;
        compare_vec(a, b, ma, rl, cos, ex, nf);
        int dt_exact = 0;
        for (int r = n_q8; r < d_in; ++r) if (a[r] == b[r]) ++dt_exact;
        const double us = time_us([&]() {
            cascade::kernels::gemv_q8_0_with_bf16_tail_to_bf16_sm86(
                d_x, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8,
                lw.d_ssm_in_dt_bf16, n_dt, d_min0, H);
        }, 100);
        const size_t bytes_in = cascade::q8_0_dtbf16_matrix_bytes(n_q8, n_dt, H);
        const double gb_s = static_cast<double>(bytes_in) / (us * 1e3);
        const bool ok = (nf == 0 && cos >= 0.9999999 && rl < 1e-3 && dt_exact == n_dt);
        if (!ok) all_pass = false;
        ++checks;
        std::printf("  [qcore %-14s] [%6d,%4d] Q8+DT  cos=%.8f rel=%.2e dt_ex=%d/%d | %6.2f us (%5.1f GB/s) | %s\n",
                    "L00_mamba_in", d_in, H, cos, rl, dt_exact, n_dt, us, gb_s, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(d_min0));
        CUDA_CHECK(cudaFree(d_min1));

        // out_proj [2688, 4096] with residual fusion
        upload_f32_as_bf16(make_vec(d_inner, 9999u), d_x);
        upload_f32_as_bf16(make_vec(H, 1234u), d_res);
        cascade::kernels::gemv_q8_0_to_bf16_sm86(d_x, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales, d_y0, H, d_inner, d_res);
        cascade::kernels::dequant_q8_0_to_f32(lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales, d_w_f32, H, d_inner);
        cascade::kernels::cast_bf16_to_f32(d_x, d_x_f32, d_inner);
        cascade::kernels::linear_f32(cublas, d_x_f32, d_w_f32, d_y_f32, 1, H, d_inner);
        cascade::kernels::cast_f32_to_bf16(d_y_f32, d_y1, H);
        cascade::kernels::add_residual_bf16(d_res, d_y1, d_y1, H);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ao = download_bf16_as_f32(d_y0, H);
        auto bo = download_bf16_as_f32(d_y1, H);
        compare_vec(ao, bo, ma, rl, cos, ex, nf);
        const double us_o = time_us([&]() {
            cascade::kernels::gemv_q8_0_to_bf16_sm86(d_x, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales, d_y0, H, d_inner, d_res);
        }, 200);
        const double gb_so = static_cast<double>(cascade::q8_0_matrix_bytes(H, d_inner)) / (us_o * 1e3);
        const bool ok_o = (nf == 0 && cos >= 0.9999999 && rl < 1e-3);
        if (!ok_o) all_pass = false;
        ++checks;
        std::printf("  [qcore %-14s] [%6d,%4d] Q8_res cos=%.8f rel=%.2e exact=%4d/%4d | %6.2f us (%5.1f GB/s) | %s\n",
                    "L00_mamba_out", H, d_inner, cos, rl, ex, H, us_o, gb_so, ok_o ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_y0)); CUDA_CHECK(cudaFree(d_y1));
    CUDA_CHECK(cudaFree(d_w_f32)); CUDA_CHECK(cudaFree(d_x_f32)); CUDA_CHECK(cudaFree(d_y_f32));
    CUDA_CHECK(cudaFree(d_lg0)); CUDA_CHECK(cudaFree(d_lg1));
    CUBLAS_CHECK(cublasDestroy(cublas));
    std::printf("[qcore-gemv] Summary: %d/%d unit checks %s\n", checks, checks, all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}

// ============================================================================
// Gate 3 Protocol CLI Modes (§4.4 Soak, §4.5 Mamba-2 SSM Drift, §4.5 KV Integrity)
// ============================================================================

struct ProcMemSample {
    double vm_rss_mib = 0.0;
    double vm_hwm_mib = 0.0;
    double vm_data_mib = 0.0;
};

ProcMemSample sample_self_proc_mem() {
    ProcMemSample s;
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        auto parse_kb = [&](const char* key, double& dst) {
            const size_t klen = std::strlen(key);
            if (line.compare(0, klen, key) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str() + klen, "%llu", &kb) == 1) {
                    dst = static_cast<double>(kb) / 1024.0;
                }
            }
        };
        parse_kb("VmRSS:", s.vm_rss_mib);
        parse_kb("VmHWM:", s.vm_hwm_mib);
        parse_kb("VmData:", s.vm_data_mib);
    }
    return s;
}

struct GpuTelemetrySample {
    int total_vram_mib = 0;
    int proc_vram_mib = 0;
    double temp_c = 0.0;
    int sm_clock_mhz = 0;
    int mem_clock_mhz = 0;
    double power_w = 0.0;
};

GpuTelemetrySample sample_gpu_telemetry(pid_t self_pid) {
    GpuTelemetrySample g;
    if (FILE* fp = popen(
            "nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw "
            "--format=csv,noheader,nounits 2>/dev/null",
            "r")) {
        char buf[256];
        if (std::fgets(buf, sizeof(buf), fp)) {
            int mem = 0, sm = 0, mclk = 0;
            double temp = 0.0, pwr = 0.0;
            if (std::sscanf(buf, "%d, %lf, %d, %d, %lf", &mem, &temp, &sm, &mclk, &pwr) >= 4) {
                g.total_vram_mib = mem;
                g.temp_c = temp;
                g.sm_clock_mhz = sm;
                g.mem_clock_mhz = mclk;
                g.power_w = pwr;
            }
        }
        pclose(fp);
    }
    if (FILE* fp = popen(
            "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null",
            "r")) {
        char buf[256];
        while (std::fgets(buf, sizeof(buf), fp)) {
            int pid = 0, mem = 0;
            if (std::sscanf(buf, "%d, %d", &pid, &mem) == 2 && pid == static_cast<int>(self_pid)) {
                g.proc_vram_mib = mem;
            }
        }
        pclose(fp);
    }
    return g;
}

// Gate 3 §4.4: Single-process continuous soak at --ctx 131072 for >= 1800s.
// Cycles deterministically through mixed 8k/16k/32k/124k episodes, preserving live LRFU cache
// across reset_state(false), scanning 100% of logits for non-finite values on every step, and
// recording 5s time-series telemetry (VRAM, VmRSS/VmHWM/VmData, clocks/temp/power, rolling 30s tok/s).
int run_soak(int argc, char** argv) {
    if (argc < 4) {
        throw std::runtime_error("Usage: --soak <model.c3k> <manifest.json> [--ctx 131072] [--chunk 1024] [--duration-sec 1800] [--out soak.json]");
    }
    const std::string model_path = argv[2];
    const std::string manifest_path = argv[3];
    int max_seq_len = 131072;
    int max_chunk = 1024;
    double duration_sec = 1800.0;
    std::string out_json_path;

    cascade::EngineOptions eopts;
    eopts.cpu_miss_share = 1.0f;
    eopts.dynamic_miss_partition = true;
    eopts.track_prefill_counts = true;
    eopts.auto_seed_cache = true;
    // max_bg_promos_per_tok defaults to 0 (finalized Step 6c bg=0 config)

    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_seq_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) max_chunk = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--duration-sec") == 0 && i + 1 < argc) duration_sec = std::strtod(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--max-bg-promos") == 0 && i + 1 < argc) eopts.max_bg_promos_per_tok = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json_path = argv[++i];
    }

    const auto manifest = cascade::parse_json_file(manifest_path);
    struct EpisodeSpec {
        std::string id;
        std::vector<int32_t> prompt_ids;
        int gen_tokens = 2048;
    };
    std::vector<EpisodeSpec> specs;
    for (const auto& ep : manifest.at("episodes").arr_val) {
        EpisodeSpec s;
        s.id = ep.at("id").str_val;
        const std::string bin_path = ep.at("prompt_bin").str_val;
        auto ids = cascade::read_raw_file<int32_t>(bin_path);
        const int max_pt = ep.has("max_prompt_tokens") ? static_cast<int>(ep.at("max_prompt_tokens").int_val) : static_cast<int>(ids.size());
        if (max_pt > 0 && static_cast<int>(ids.size()) > max_pt) {
            ids.resize(static_cast<size_t>(max_pt));
        }
        s.prompt_ids = std::move(ids);
        s.gen_tokens = static_cast<int>(ep.at("gen_tokens").int_val);
        if (static_cast<int>(s.prompt_ids.size()) + s.gen_tokens > max_seq_len) {
            throw std::runtime_error("Soak episode exceeds --ctx: " + s.id);
        }
        specs.push_back(std::move(s));
    }
    if (specs.empty()) throw std::runtime_error("Soak manifest has no episodes");

    const auto t_load0 = std::chrono::steady_clock::now();
    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_path, weights, lopts, /*verify_c3k_core=*/false);
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk, eopts);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[soak] Loaded in %.2fs | ctx=%d chunk=%d target=%.0fs | cache=%d slots (%.1f MiB) free=%.1f/%.1f MiB | bg=%d\n",
                load_s, max_seq_len, max_chunk, duration_sec,
                engine.expert_cache().num_slots(),
                static_cast<double>(engine.cache_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0),
                eopts.max_bg_promos_per_tok);
    std::fflush(stdout);

    engine.reset_state(/*clear_expert_cache=*/true);
    engine.reset_decode_stats();
    engine.reset_nonfinite_logit_count();

    // Pre-allocate telemetry buffers before soak starts so monitor adds ZERO VmRSS growth during [2m, 30m]
    struct TimeSample {
        double elapsed_s;
        int ep_idx;
        int phase; // 0=prefill, 1=decode
        int past_len;
        double rolling_30s_tps;
        int gpu_total_vram_mib;
        int gpu_proc_vram_mib;
        double gpu_temp_c;
        int sm_clock_mhz;
        int mem_clock_mhz;
        double power_w;
        double vm_rss_mib;
        double vm_hwm_mib;
        double vm_data_mib;
        uint64_t cum_decode_tokens;
        double cum_hit_rate_pct;
        uint64_t cum_evictions;
        uint64_t cum_bg_promos;
        uint64_t cum_nonfinite;
    };
    struct EpisodeRecord {
        int ep_idx;
        std::string id;
        int prompt_tokens;
        int gen_tokens;
        int end_past_len;
        double start_s;
        double end_s;
        double prefill_s;
        double prefill_tps;
        double decode_s;
        double decode_tps;
        double hit_rate_pct;
        uint64_t nonfinite_logits;
    };

    std::vector<TimeSample> samples;
    samples.reserve(2048);
    std::vector<EpisodeRecord> ep_records;
    ep_records.reserve(256);

    // Fixed ring buffer of recent decode step timestamps/durations for rolling 30s tok/s (zero reallocs)
    constexpr size_t kStepRing = 16384;
    std::vector<std::pair<double, double>> step_ring(kStepRing, {-1.0, 0.0});
    size_t step_ring_head = 0;
    std::mutex ring_mtx;

    std::atomic<bool> stop_mon{false};
    std::atomic<int> cur_ep_idx{0};
    std::atomic<int> cur_phase{0};
    std::atomic<int> cur_past_len{0};
    std::atomic<uint64_t> snap_dec_toks{0};
    std::atomic<uint64_t> snap_hits{0};
    std::atomic<uint64_t> snap_lookups{0};
    std::atomic<uint64_t> snap_evict{0};
    std::atomic<uint64_t> snap_bg{0};
    std::atomic<uint64_t> snap_nonfin{0};

    const pid_t self_pid = getpid();
    const auto t_soak0 = std::chrono::steady_clock::now();
    auto now_s = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_soak0).count();
    };

    std::thread mon_thread([&]() {
        while (!stop_mon.load(std::memory_order_relaxed)) {
            const double t = now_s();
            const GpuTelemetrySample g = sample_gpu_telemetry(self_pid);
            const ProcMemSample m = sample_self_proc_mem();

            double roll_tps = 0.0;
            {
                std::lock_guard<std::mutex> lk(ring_mtx);
                int cnt = 0;
                double dt_sum = 0.0;
                for (size_t i = 0; i < kStepRing; ++i) {
                    const double ts = step_ring[i].first;
                    if (ts >= 0.0 && (t - ts) <= 30.0 && ts <= t) {
                        ++cnt;
                        dt_sum += step_ring[i].second;
                    }
                }
                if (cnt > 0 && dt_sum > 0.0) {
                    roll_tps = static_cast<double>(cnt) / dt_sum;
                }
            }

            const uint64_t lu = snap_lookups.load(std::memory_order_relaxed);
            const uint64_t hi = snap_hits.load(std::memory_order_relaxed);
            TimeSample s{};
            s.elapsed_s = t;
            s.ep_idx = cur_ep_idx.load(std::memory_order_relaxed);
            s.phase = cur_phase.load(std::memory_order_relaxed);
            s.past_len = cur_past_len.load(std::memory_order_relaxed);
            s.rolling_30s_tps = roll_tps;
            s.gpu_total_vram_mib = g.total_vram_mib;
            s.gpu_proc_vram_mib = g.proc_vram_mib;
            s.gpu_temp_c = g.temp_c;
            s.sm_clock_mhz = g.sm_clock_mhz;
            s.mem_clock_mhz = g.mem_clock_mhz;
            s.power_w = g.power_w;
            s.vm_rss_mib = m.vm_rss_mib;
            s.vm_hwm_mib = m.vm_hwm_mib;
            s.vm_data_mib = m.vm_data_mib;
            s.cum_decode_tokens = snap_dec_toks.load(std::memory_order_relaxed);
            s.cum_hit_rate_pct = (lu > 0ULL) ? (100.0 * static_cast<double>(hi) / static_cast<double>(lu)) : 0.0;
            s.cum_evictions = snap_evict.load(std::memory_order_relaxed);
            s.cum_bg_promos = snap_bg.load(std::memory_order_relaxed);
            s.cum_nonfinite = snap_nonfin.load(std::memory_order_relaxed);
            if (samples.size() < samples.capacity()) {
                samples.push_back(s);
            }

            // Sleep 5.0s in 250ms slices so shutdown is responsive
            for (int k = 0; k < 20 && !stop_mon.load(std::memory_order_relaxed); ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
        }
    });

    std::vector<float> pf_logits;
    pf_logits.reserve(static_cast<size_t>(cfg.vocab_size));
    uint64_t total_pf_tokens = 0;
    uint64_t total_dec_tokens = 0;
    uint64_t pf_nonfinite = 0;
    int ep_idx = 0;

    while (now_s() < duration_sec) {
        const auto& sp = specs[static_cast<size_t>(ep_idx) % specs.size()];
        // If we are within 120s of duration_sec and the next episode is a huge 124k prefill (~445s),
        // let it run ONLY if we haven't had at least 2 124k episodes yet; otherwise pick a shorter episode
        // so we finish cleanly shortly after duration_sec while staying deterministic!
        const int p_len = static_cast<int>(sp.prompt_ids.size());
        cur_ep_idx.store(ep_idx, std::memory_order_relaxed);
        cur_phase.store(0, std::memory_order_relaxed);
        cur_past_len.store(0, std::memory_order_relaxed);

        const double ep_start = now_s();
        if (ep_idx > 0) {
            engine.reset_state(/*clear_expert_cache=*/false); // Keep live LRFU cache across domain shifts!
        }

        const auto ep_hits0 = engine.expert_cache().stats().hits;
        const auto ep_lu0 = engine.expert_cache().stats().lookups;
        const uint64_t nf_gpu0 = engine.nonfinite_logit_count();
        const uint64_t nf_pf0 = pf_nonfinite;

        const auto t_pf0 = std::chrono::steady_clock::now();
        engine.forward_tokens(sp.prompt_ids.data(), p_len, pf_logits, nullptr, nullptr);
        const double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        const double pf_s = std::max(1e-9, pf_wall_s - engine.last_seed_s());
        total_pf_tokens += static_cast<uint64_t>(p_len);

        int32_t next_tok = 0;
        float best_v = -3.402823466e+38f;
        for (int v = 0; v < cfg.vocab_size; ++v) {
            const float val = pf_logits[v];
            if (!std::isfinite(val)) ++pf_nonfinite;
            if (val > best_v) {
                best_v = val;
                next_tok = v;
            }
        }

        cur_phase.store(1, std::memory_order_relaxed);
        cur_past_len.store(p_len, std::memory_order_relaxed);
        const int n_dec = std::max(0, sp.gen_tokens - 1);
        const auto t_dec0 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_dec; ++s) {
            const auto ts0 = std::chrono::steady_clock::now();
            next_tok = engine.decode_step_greedy(next_tok, nullptr);
            const auto ts1 = std::chrono::steady_clock::now();
            const double step_dt = std::chrono::duration<double>(ts1 - ts0).count();
            const double ts_now = std::chrono::duration<double>(ts1 - t_soak0).count();
            {
                std::lock_guard<std::mutex> lk(ring_mtx);
                step_ring[step_ring_head] = {ts_now, step_dt};
                step_ring_head = (step_ring_head + 1) % kStepRing;
            }
            ++total_dec_tokens;
            if ((s & 31) == 31) {
                cur_past_len.store(p_len + s + 1, std::memory_order_relaxed);
                const auto& cs = engine.expert_cache().stats();
                snap_dec_toks.store(total_dec_tokens, std::memory_order_relaxed);
                snap_hits.store(cs.hits, std::memory_order_relaxed);
                snap_lookups.store(cs.lookups, std::memory_order_relaxed);
                snap_evict.store(cs.evictions, std::memory_order_relaxed);
                snap_bg.store(cs.bg_promotions, std::memory_order_relaxed);
            }
            if ((s & 255) == 255) {
                snap_nonfin.store(pf_nonfinite + engine.nonfinite_logit_count(), std::memory_order_relaxed);
            }
        }
        const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        const double ep_end = now_s();

        const auto& cs = engine.expert_cache().stats();
        const uint64_t nf_gpu1 = engine.nonfinite_logit_count();
        const uint64_t ep_nf = (pf_nonfinite - nf_pf0) + (nf_gpu1 - nf_gpu0);
        snap_dec_toks.store(total_dec_tokens, std::memory_order_relaxed);
        snap_hits.store(cs.hits, std::memory_order_relaxed);
        snap_lookups.store(cs.lookups, std::memory_order_relaxed);
        snap_evict.store(cs.evictions, std::memory_order_relaxed);
        snap_bg.store(cs.bg_promotions, std::memory_order_relaxed);
        snap_nonfin.store(pf_nonfinite + nf_gpu1, std::memory_order_relaxed);

        const uint64_t ep_lu = cs.lookups - ep_lu0;
        const uint64_t ep_hi = cs.hits - ep_hits0;
        const double ep_hit_pct = (ep_lu > 0ULL) ? (100.0 * static_cast<double>(ep_hi) / static_cast<double>(ep_lu)) : 0.0;
        const double pf_tps = static_cast<double>(p_len) / pf_s;
        const double dec_tps = (n_dec > 0 && dec_s > 0.0) ? (static_cast<double>(n_dec) / dec_s) : 0.0;

        ep_records.push_back(EpisodeRecord{
            ep_idx, sp.id, p_len, sp.gen_tokens, p_len + n_dec,
            ep_start, ep_end, pf_s, pf_tps, dec_s, dec_tps, ep_hit_pct, ep_nf
        });
        std::printf("[soak ep=%02d %-14s] t=%6.1f->%6.1fs | pf=%6d(%.1f t/s) dec=%4d(%.2f t/s) end_ctx=%6d | hit=%5.2f%% nf=%llu\n",
                    ep_idx, sp.id.c_str(), ep_start, ep_end, p_len, pf_tps, n_dec, dec_tps,
                    p_len + n_dec, ep_hit_pct, static_cast<unsigned long long>(ep_nf));
        std::fflush(stdout);
        ++ep_idx;
    }

    // Take one final telemetry sample before stopping monitor
    stop_mon.store(true, std::memory_order_relaxed);
    mon_thread.join();

    const double total_elapsed_s = now_s();
    const uint64_t total_nonfinite = pf_nonfinite + engine.nonfinite_logit_count();
    const uint64_t total_logits_checked = (static_cast<uint64_t>(ep_records.size()) + total_dec_tokens) * static_cast<uint64_t>(cfg.vocab_size);

    int peak_total_vram = 0, peak_proc_vram = 0;
    int vram_t2m = -1, vram_end = 0;
    double rss_t2m = -1.0, rss_end = 0.0, peak_rss = 0.0, peak_hwm = 0.0;
    double sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_xy = 0.0;
    int n_slope = 0;
    for (const auto& s : samples) {
        if (s.gpu_total_vram_mib > peak_total_vram) peak_total_vram = s.gpu_total_vram_mib;
        if (s.gpu_proc_vram_mib > peak_proc_vram) peak_proc_vram = s.gpu_proc_vram_mib;
        if (s.vm_rss_mib > peak_rss) peak_rss = s.vm_rss_mib;
        if (s.vm_hwm_mib > peak_hwm) peak_hwm = s.vm_hwm_mib;
        vram_end = s.gpu_total_vram_mib;
        rss_end = s.vm_rss_mib;
        if (s.elapsed_s >= 120.0) {
            if (vram_t2m < 0) vram_t2m = s.gpu_total_vram_mib;
            if (rss_t2m < 0.0) rss_t2m = s.vm_rss_mib;
            const double x_min = s.elapsed_s / 60.0;
            sum_x += x_min;
            sum_y += s.vm_rss_mib;
            sum_xx += x_min * x_min;
            sum_xy += x_min * s.vm_rss_mib;
            ++n_slope;
        }
    }
    const double rss_slope = (n_slope >= 2 && (n_slope * sum_xx - sum_x * sum_x) > 1e-12)
        ? ((n_slope * sum_xy - sum_x * sum_y) / (n_slope * sum_xx - sum_x * sum_x))
        : 0.0;
    const int vram_growth = (vram_t2m >= 0) ? (vram_end - vram_t2m) : 0;
    const double rss_delta = (rss_t2m >= 0.0) ? (rss_end - rss_t2m) : 0.0;

    std::printf("[soak] DONE in %.1fs | episodes=%zu | dec_toks=%llu | nonfinite=%llu / %llu | "
                "peak_VRAM=%d MiB (growth_2m_end=%+d MiB) | RSS_2m=%.1f -> end=%.1f (delta=%+.2f MiB, slope=%+.4f MiB/min)\n",
                total_elapsed_s, ep_records.size(),
                static_cast<unsigned long long>(total_dec_tokens),
                static_cast<unsigned long long>(total_nonfinite),
                static_cast<unsigned long long>(total_logits_checked),
                peak_total_vram, vram_growth, rss_t2m, rss_end, rss_delta, rss_slope);

    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        ofs << "{\n";
        ofs << "  \"ctx\": " << max_seq_len << ",\n";
        ofs << "  \"chunk\": " << max_chunk << ",\n";
        ofs << "  \"target_duration_sec\": " << duration_sec << ",\n";
        ofs << "  \"total_elapsed_s\": " << total_elapsed_s << ",\n";
        ofs << "  \"load_s\": " << load_s << ",\n";
        ofs << "  \"cache_slots\": " << engine.expert_cache().num_slots() << ",\n";
        ofs << "  \"max_bg_promos_per_tok\": " << eopts.max_bg_promos_per_tok << ",\n";
        ofs << "  \"total_episodes\": " << ep_records.size() << ",\n";
        ofs << "  \"total_prefill_tokens\": " << total_pf_tokens << ",\n";
        ofs << "  \"total_decode_tokens\": " << total_dec_tokens << ",\n";
        ofs << "  \"total_logits_checked\": " << total_logits_checked << ",\n";
        ofs << "  \"total_nonfinite_logits\": " << total_nonfinite << ",\n";
        ofs << "  \"peak_gpu_total_vram_mib\": " << peak_total_vram << ",\n";
        ofs << "  \"peak_gpu_proc_vram_mib\": " << peak_proc_vram << ",\n";
        ofs << "  \"vram_t2m_mib\": " << vram_t2m << ",\n";
        ofs << "  \"vram_end_mib\": " << vram_end << ",\n";
        ofs << "  \"vram_growth_t2m_to_end_mib\": " << vram_growth << ",\n";
        ofs << "  \"rss_t2m_mib\": " << rss_t2m << ",\n";
        ofs << "  \"rss_end_mib\": " << rss_end << ",\n";
        ofs << "  \"rss_peak_mib\": " << peak_rss << ",\n";
        ofs << "  \"hwm_peak_mib\": " << peak_hwm << ",\n";
        ofs << "  \"rss_delta_t2m_to_end_mib\": " << rss_delta << ",\n";
        ofs << "  \"rss_ols_slope_mib_per_min\": " << rss_slope << ",\n";
        ofs << "  \"episodes\": [\n";
        for (size_t i = 0; i < ep_records.size(); ++i) {
            const auto& e = ep_records[i];
            ofs << "    {\"ep_idx\": " << e.ep_idx
                << ", \"id\": \"" << e.id << "\""
                << ", \"prompt_tokens\": " << e.prompt_tokens
                << ", \"gen_tokens\": " << e.gen_tokens
                << ", \"end_past_len\": " << e.end_past_len
                << ", \"start_s\": " << e.start_s
                << ", \"end_s\": " << e.end_s
                << ", \"prefill_s\": " << e.prefill_s
                << ", \"prefill_tps\": " << e.prefill_tps
                << ", \"decode_s\": " << e.decode_s
                << ", \"decode_tps\": " << e.decode_tps
                << ", \"hit_rate_pct\": " << e.hit_rate_pct
                << ", \"nonfinite_logits\": " << e.nonfinite_logits << "}";
            if (i + 1 < ep_records.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ],\n";
        ofs << "  \"samples\": [\n";
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto& s = samples[i];
            ofs << "    {\"t\": " << s.elapsed_s
                << ", \"ep\": " << s.ep_idx
                << ", \"phase\": " << s.phase
                << ", \"past_len\": " << s.past_len
                << ", \"roll30_tps\": " << s.rolling_30s_tps
                << ", \"vram_tot\": " << s.gpu_total_vram_mib
                << ", \"vram_proc\": " << s.gpu_proc_vram_mib
                << ", \"temp_c\": " << s.gpu_temp_c
                << ", \"sm_mhz\": " << s.sm_clock_mhz
                << ", \"mem_mhz\": " << s.mem_clock_mhz
                << ", \"pwr_w\": " << s.power_w
                << ", \"rss_mib\": " << s.vm_rss_mib
                << ", \"hwm_mib\": " << s.vm_hwm_mib
                << ", \"data_mib\": " << s.vm_data_mib
                << ", \"dec_toks\": " << s.cum_decode_tokens
                << ", \"hit_pct\": " << s.cum_hit_rate_pct
                << ", \"evict\": " << s.cum_evictions
                << ", \"bg\": " << s.cum_bg_promos
                << ", \"nf\": " << s.cum_nonfinite << "}";
            if (i + 1 < samples.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
    }
    return (total_nonfinite == 0ULL && peak_total_vram <= 7680) ? 0 : 1;
}

// Gate 3 §4.5 #1: Long-Horizon Mamba-2 FP32 SSM Drift Suite
//   Check M1: 4,096-token equivalence — 4x1024 chunked prefill vs 3072 prefill + 1024 TF graphed decode
//             (reports BOTH full 52-layer end-to-end M1 AND isolated per-layer Mamba-2 recurrence M1 across all 23 layers).
//   Check M2: Long-horizon norm & spectral boundedness at 16k, 32k, 64k, 128k + 4,096 decode (every 512 steps)
//             and 256k + 1,024 decode (every 512 steps) across all 23 Mamba-2 FP32 ssm_states.
int run_test_ssm_drift(int argc, char** argv) {
    if (argc < 5) {
        throw std::runtime_error("Usage: --test-ssm-drift <model.c3k> <prompt_128k.bin> <prompt_256k.bin> [--out ssm_drift.json]");
    }
    const std::string model_path = argv[2];
    const std::string p128_path = argv[3];
    const std::string p256_path = argv[4];
    std::string out_json_path;
    bool m1_only = false;
    bool skip_m1 = false;
    bool skip_256k = false;
    bool tinker_mamba_q8 = false;
    bool kv_int8 = false;
    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json_path = argv[++i];
        else if (std::strcmp(argv[i], "--m1-only") == 0) m1_only = true;
        else if (std::strcmp(argv[i], "--skip-m1") == 0) skip_m1 = true;
        else if (std::strcmp(argv[i], "--skip-256k") == 0) skip_256k = true;
        else if (std::strcmp(argv[i], "--tinker-mamba-q8") == 0) tinker_mamba_q8 = true;
        else if (std::strcmp(argv[i], "--kv-int8") == 0) kv_int8 = true;
    }

    const auto p128 = cascade::read_raw_file<int32_t>(p128_path);
    const auto p256 = cascade::read_raw_file<int32_t>(p256_path);

    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;
    lopts.tinker_mamba_q8 = tinker_mamba_q8;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_path, weights, lopts, /*verify_c3k_core=*/false);
    const int n_mamba = cfg.num_mamba_layers; // 23
    const size_t ssm_elems = static_cast<size_t>(cfg.mamba_num_heads) * cfg.mamba_head_dim * cfg.ssm_state_size;
    const size_t conv_elems = static_cast<size_t>(cfg.mamba_conv_dim) * cfg.conv_kernel;
    std::vector<int> mamba_lidx;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.layer_types[l] == cascade::LayerType::Mamba2) mamba_lidx.push_back(l);
    }

    cascade::EngineOptions eopts;
    eopts.cpu_miss_share = 1.0f;
    eopts.dynamic_miss_partition = true;
    eopts.track_prefill_counts = true;
    eopts.auto_seed_cache = true;
    eopts.kv_int8 = kv_int8;

    auto compare_f32 = [](const std::vector<float>& a, const std::vector<float>& b,
                          double& cos_out, double& rel_l2_out, double& max_abs_out, int64_t& nf_out) {
        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
        max_abs_out = 0.0;
        nf_out = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++nf_out;
            const double da = a[i], db = b[i], d = std::fabs(da - db);
            if (d > max_abs_out) max_abs_out = d;
            dot += da * db;
            na += da * da;
            nb += db * db;
            diff2 += (da - db) * (da - db);
        }
        cos_out = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        rel_l2_out = (na > 0.0) ? std::sqrt(diff2 / na) : 0.0;
    };

    struct M1LayerMetric {
        int mslot;
        int lidx;
        double ssm_cos, ssm_rel_l2, ssm_max_abs;
        double conv_cos, conv_rel_l2, conv_max_abs;
        int64_t non_finite;
    };
    std::vector<M1LayerMetric> m1_e2e(n_mamba), m1_iso(n_mamba);

    // ---- CHECK M1 (4,096 tokens) ----
    if (!skip_m1) {
        std::printf("[ssm-drift] Running Check M1 (4,096 tok: 4x1024 prefill vs 3072+1024 graphed decode)...\n");
        std::fflush(stdout);
        cascade::CascadeEngine eng;
        eng.init(weights, /*max_seq_len=*/4096, /*max_chunk_tokens=*/1024, eopts);

        std::vector<std::vector<float>> ref_ssm(n_mamba, std::vector<float>(ssm_elems));
        std::vector<std::vector<float>> ref_conv(n_mamba, std::vector<float>(conv_elems));
        std::vector<std::vector<float>> dec_ssm(n_mamba, std::vector<float>(ssm_elems));
        std::vector<std::vector<float>> dec_conv(n_mamba, std::vector<float>(conv_elems));

        // Capture exact BF16 input activations to all 23 Mamba-2 layers during Run A (4x1024) for isolated M1b
        const size_t H = static_cast<size_t>(cfg.hidden_size);
        std::vector<std::vector<uint16_t>> mamba_inputs(n_mamba);
        for (int m = 0; m < n_mamba; ++m) mamba_inputs[m].reserve(4096ULL * H);

        // Map: which layer feeds Mamba layer lidx? (lidx == 0 -> embeddings; lidx > 0 -> layer lidx - 1)
        std::vector<int> prev_to_mslot(cfg.num_hidden_layers, -1);
        for (int m = 0; m < n_mamba; ++m) {
            if (mamba_lidx[m] > 0) prev_to_mslot[mamba_lidx[m] - 1] = m;
        }
        cascade::ForwardHooks hooks;
        hooks.on_embeddings = [&](const cascade::bf16_t* d_emb, int T) {
            const size_t n = static_cast<size_t>(T) * H;
            const size_t off = mamba_inputs[0].size();
            mamba_inputs[0].resize(off + n);
            CUDA_CHECK(cudaMemcpy(mamba_inputs[0].data() + off, d_emb, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        };
        hooks.on_layer_out = [&](int lidx, const cascade::bf16_t* d_out, int T, const cascade::MoeDebugOut*) {
            const int m = prev_to_mslot[lidx];
            if (m >= 0) {
                const size_t n = static_cast<size_t>(T) * H;
                const size_t off = mamba_inputs[m].size();
                mamba_inputs[m].resize(off + n);
                CUDA_CHECK(cudaMemcpy(mamba_inputs[m].data() + off, d_out, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        };

        // Run A: 4 x 1,024 chunked prefill
        eng.reset_state(/*clear_expert_cache=*/true);
        std::vector<float> logits;
        eng.forward_tokens(p128.data(), 4096, logits, nullptr, &hooks);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int m = 0; m < n_mamba; ++m) {
            CUDA_CHECK(cudaMemcpy(ref_ssm[m].data(), eng.state().d_ssm_state[m], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_conv[m].data(), eng.state().d_conv_state[m], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // Run B: 3 x 1,024 prefill + 1,024 teacher-forced graphed T=1 decode steps
        eng.reset_state(/*clear_expert_cache=*/true);
        eng.forward_tokens(p128.data(), 3072, logits, nullptr, nullptr);
        for (int s = 0; s < 1024; ++s) {
            eng.decode_step_greedy(p128[3072 + s], nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int m = 0; m < n_mamba; ++m) {
            CUDA_CHECK(cudaMemcpy(dec_ssm[m].data(), eng.state().d_ssm_state[m], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dec_conv[m].data(), eng.state().d_conv_state[m], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
            M1LayerMetric mt{};
            mt.mslot = m;
            mt.lidx = mamba_lidx[m];
            int64_t nf1 = 0, nf2 = 0;
            compare_f32(ref_ssm[m], dec_ssm[m], mt.ssm_cos, mt.ssm_rel_l2, mt.ssm_max_abs, nf1);
            compare_f32(ref_conv[m], dec_conv[m], mt.conv_cos, mt.conv_rel_l2, mt.conv_max_abs, nf2);
            mt.non_finite = nf1 + nf2;
            m1_e2e[m] = mt;
        }

        // M1b: Isolated per-layer Mamba-2 recurrence equivalence on exact identical 4,096-token inputs
        cascade::bf16_t *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, 1024ULL * H * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_out, 1024ULL * H * sizeof(cascade::bf16_t)));
        std::vector<float> iso_ref_ssm(ssm_elems), iso_ref_conv(conv_elems);
        std::vector<float> iso_dec_ssm(ssm_elems), iso_dec_conv(conv_elems);
        for (int m = 0; m < n_mamba; ++m) {
            const int lidx = mamba_lidx[m];
            // 4 x 1,024 chunked prefill (sync BOTH before and after legacy-stream H2D since compute_stream_ is non-blocking!)
            eng.reset_state(/*clear_expert_cache=*/false);
            for (int c = 0; c < 4; ++c) {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(d_in, mamba_inputs[m].data() + static_cast<size_t>(c) * 1024ULL * H,
                                      1024ULL * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                eng.forward_mamba_layer(lidx, d_in, 1024, d_out);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(iso_ref_ssm.data(), eng.state().d_ssm_state[m], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(iso_ref_conv.data(), eng.state().d_conv_state[m], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));

            // 3 x 1,024 prefill + 1,024 T=1 single-token decode steps
            eng.reset_state(/*clear_expert_cache=*/false);
            for (int c = 0; c < 3; ++c) {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(d_in, mamba_inputs[m].data() + static_cast<size_t>(c) * 1024ULL * H,
                                      1024ULL * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                eng.forward_mamba_layer(lidx, d_in, 1024, d_out);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(d_in, mamba_inputs[m].data() + 3072ULL * H,
                                  1024ULL * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int s = 0; s < 1024; ++s) {
                eng.forward_mamba_layer(lidx, d_in + static_cast<size_t>(s) * H, 1, d_out);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(iso_dec_ssm.data(), eng.state().d_ssm_state[m], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(iso_dec_conv.data(), eng.state().d_conv_state[m], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));

            M1LayerMetric mt{};
            mt.mslot = m;
            mt.lidx = lidx;
            int64_t nf1 = 0, nf2 = 0;
            compare_f32(iso_ref_ssm, iso_dec_ssm, mt.ssm_cos, mt.ssm_rel_l2, mt.ssm_max_abs, nf1);
            compare_f32(iso_ref_conv, iso_dec_conv, mt.conv_cos, mt.conv_rel_l2, mt.conv_max_abs, nf2);
            mt.non_finite = nf1 + nf2;
            m1_iso[m] = mt;
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        eng.release();

        double iso_min_cos = 1.0, iso_max_rl2 = 0.0;
        double e2e_min_cos = 1.0, e2e_max_rl2 = 0.0;
        int64_t m1_nf = 0;
        for (int m = 0; m < n_mamba; ++m) {
            iso_min_cos = std::min(iso_min_cos, m1_iso[m].ssm_cos);
            iso_max_rl2 = std::max(iso_max_rl2, m1_iso[m].ssm_rel_l2);
            e2e_min_cos = std::min(e2e_min_cos, m1_e2e[m].ssm_cos);
            e2e_max_rl2 = std::max(e2e_max_rl2, m1_e2e[m].ssm_rel_l2);
            m1_nf += m1_iso[m].non_finite + m1_e2e[m].non_finite;
        }
        std::printf("[ssm-drift M1] Isolated 23L: min_cos=%.10f max_rel_l2=%.3e | "
                    "Full-52L E2E: L00 cos=%.10f rel_l2=%.3e, 23L min_cos=%.8f max_rel_l2=%.3e | nf=%lld\n",
                    iso_min_cos, iso_max_rl2,
                    m1_e2e[0].ssm_cos, m1_e2e[0].ssm_rel_l2,
                    e2e_min_cos, e2e_max_rl2, static_cast<long long>(m1_nf));
        std::fflush(stdout);
    }

    // ---- CHECK M2 (Long-horizon 16k..128k+4096 and 256k+1024) ----
    struct SsmSnap {
        std::string tier;
        std::string tag;
        int pos;
        std::vector<double> l2;
        std::vector<double> max_abs;
        std::vector<double> mean_abs;
        int64_t non_finite;
    };
    std::vector<SsmSnap> snaps;
    std::vector<float> h_ssm(ssm_elems);

    auto take_snap = [&](cascade::CascadeEngine& eng, const std::string& tier, const std::string& tag, int pos) {
        CUDA_CHECK(cudaDeviceSynchronize());
        SsmSnap sn;
        sn.tier = tier;
        sn.tag = tag;
        sn.pos = pos;
        sn.l2.resize(n_mamba);
        sn.max_abs.resize(n_mamba);
        sn.mean_abs.resize(n_mamba);
        sn.non_finite = 0;
        double g_max = 0.0, g_l2_max = 0.0;
        for (int m = 0; m < n_mamba; ++m) {
            CUDA_CHECK(cudaMemcpy(h_ssm.data(), eng.state().d_ssm_state[m], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            double s2 = 0.0, sa = 0.0, mx = 0.0;
            for (size_t i = 0; i < ssm_elems; ++i) {
                const float v = h_ssm[i];
                if (!std::isfinite(v)) { ++sn.non_finite; continue; }
                const double av = std::fabs(static_cast<double>(v));
                s2 += static_cast<double>(v) * static_cast<double>(v);
                sa += av;
                if (av > mx) mx = av;
            }
            sn.l2[m] = std::sqrt(s2);
            sn.max_abs[m] = mx;
            sn.mean_abs[m] = sa / static_cast<double>(ssm_elems);
            g_max = std::max(g_max, mx);
            g_l2_max = std::max(g_l2_max, sn.l2[m]);
        }
        std::printf("[ssm-drift M2 %-4s %-16s pos=%6d] max_l2=%.2f max_abs=%.4f nf=%lld\n",
                    tier.c_str(), tag.c_str(), pos, g_l2_max, g_max, static_cast<long long>(sn.non_finite));
        std::fflush(stdout);
        snaps.push_back(std::move(sn));
    };

    // M2a: 128k (16k, 32k, 64k, 130554) + 4,096 greedy decode steps
    if (!m1_only) {
        std::printf("[ssm-drift] Running Check M2a (16k -> 32k -> 64k -> 128k + 4,096 decode)...\n");
        std::fflush(stdout);
        auto eo = eopts;
        eo.auto_seed_cache = false; // seed manually once after all 4 prefill checkpoints
        cascade::CascadeEngine eng;
        const int pf_len = static_cast<int>(p128.size()); // 130,554
        eng.init(weights, /*max_seq_len=*/pf_len + 4096 + 16, /*max_chunk_tokens=*/1024, eo);
        eng.reset_state(/*clear_expert_cache=*/true);

        std::vector<float> logits;
        const int cuts[4] = {16384, 32768, 65536, pf_len};
        const char* tags[4] = {"pf_16k", "pf_32k", "pf_64k", "pf_128k"};
        int prev = 0;
        for (int ci = 0; ci < 4; ++ci) {
            eng.forward_tokens(p128.data() + prev, cuts[ci] - prev, logits, nullptr, nullptr);
            take_snap(eng, "128k", tags[ci], cuts[ci]);
            prev = cuts[ci];
        }
        eng.seed_cache_from_prefill();
        int32_t next_tok = 0;
        for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[next_tok]) next_tok = v;

        for (int s = 1; s <= 4096; ++s) {
            next_tok = eng.decode_step_greedy(next_tok, nullptr);
            if ((s % 512) == 0) {
                take_snap(eng, "128k", "dec_+" + std::to_string(s), pf_len + s);
            }
        }
        eng.release();
    }

    // M2b: 256k (261,627) + 1,024 greedy decode steps
    if (!m1_only && !skip_256k) {
        std::printf("[ssm-drift] Running Check M2b (256k + 1,024 decode)...\n");
        std::fflush(stdout);
        cascade::CascadeEngine eng;
        const int pf_len = static_cast<int>(p256.size()); // 261,627
        eng.init(weights, /*max_seq_len=*/pf_len + 1024 + 16, /*max_chunk_tokens=*/512, eopts);
        eng.reset_state(/*clear_expert_cache=*/true);
        std::vector<float> logits;
        eng.forward_tokens(p256.data(), pf_len, logits, nullptr, nullptr);
        take_snap(eng, "256k", "pf_256k", pf_len);
        int32_t next_tok = 0;
        for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[next_tok]) next_tok = v;
        for (int s = 1; s <= 1024; ++s) {
            next_tok = eng.decode_step_greedy(next_tok, nullptr);
            if ((s % 512) == 0) {
                take_snap(eng, "256k", "dec_+" + std::to_string(s), pf_len + s);
            }
        }
        eng.release();
    }

    // Compute steady-state ratio ||S_{128k+4096}||_2 / ||S_{128k}||_2 per layer
    const SsmSnap* sn_128k = nullptr;
    const SsmSnap* sn_128k_end = nullptr;
    const SsmSnap* sn_256k = nullptr;
    const SsmSnap* sn_256k_end = nullptr;
    int64_t total_m2_nf = 0;
    double global_m2_max_abs = 0.0;
    for (const auto& sn : snaps) {
        total_m2_nf += sn.non_finite;
        for (double mx : sn.max_abs) global_m2_max_abs = std::max(global_m2_max_abs, mx);
        if (sn.tier == "128k" && sn.tag == "pf_128k") sn_128k = &sn;
        if (sn.tier == "128k" && sn.tag == "dec_+4096") sn_128k_end = &sn;
        if (sn.tier == "256k" && sn.tag == "pf_256k") sn_256k = &sn;
        if (sn.tier == "256k" && sn.tag == "dec_+1024") sn_256k_end = &sn;
    }
    double min_ratio_128 = 1e9, max_ratio_128 = 0.0;
    double min_ratio_256 = 1e9, max_ratio_256 = 0.0;
    std::vector<double> ratios_128(n_mamba, 1.0), ratios_256(n_mamba, 1.0);
    for (int m = 0; m < n_mamba; ++m) {
        if (sn_128k && sn_128k_end && sn_128k->l2[m] > 0.0) {
            ratios_128[m] = sn_128k_end->l2[m] / sn_128k->l2[m];
            min_ratio_128 = std::min(min_ratio_128, ratios_128[m]);
            max_ratio_128 = std::max(max_ratio_128, ratios_128[m]);
        }
        if (sn_256k && sn_256k_end && sn_256k->l2[m] > 0.0) {
            ratios_256[m] = sn_256k_end->l2[m] / sn_256k->l2[m];
            min_ratio_256 = std::min(min_ratio_256, ratios_256[m]);
            max_ratio_256 = std::max(max_ratio_256, ratios_256[m]);
        }
    }
    std::printf("[ssm-drift M2 Summary] nf=%lld max_abs=%.4f | 128k+4096/128k ratio=[%.4f, %.4f] | 256k+1024/256k ratio=[%.4f, %.4f]\n",
                static_cast<long long>(total_m2_nf), global_m2_max_abs,
                min_ratio_128, max_ratio_128, min_ratio_256, max_ratio_256);

    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        auto write_m1 = [&](const std::vector<M1LayerMetric>& vec) {
            ofs << "[\n";
            for (size_t i = 0; i < vec.size(); ++i) {
                const auto& x = vec[i];
                ofs << "      {\"mslot\": " << x.mslot << ", \"lidx\": " << x.lidx
                    << ", \"ssm_cos\": " << x.ssm_cos << ", \"ssm_rel_l2\": " << x.ssm_rel_l2
                    << ", \"ssm_max_abs\": " << x.ssm_max_abs
                    << ", \"conv_cos\": " << x.conv_cos << ", \"conv_rel_l2\": " << x.conv_rel_l2
                    << ", \"conv_max_abs\": " << x.conv_max_abs
                    << ", \"non_finite\": " << x.non_finite << "}";
                if (i + 1 < vec.size()) ofs << ",";
                ofs << "\n";
            }
            ofs << "    ]";
        };
        ofs << "{\n";
        ofs << "  \"m1_isolated_23l\": "; write_m1(m1_iso); ofs << ",\n";
        ofs << "  \"m1_full52_e2e_23l\": "; write_m1(m1_e2e); ofs << ",\n";
        ofs << "  \"m2_summary\": {\n";
        ofs << "    \"total_non_finite\": " << total_m2_nf << ",\n";
        ofs << "    \"global_max_abs\": " << global_m2_max_abs << ",\n";
        ofs << "    \"ratio_128k_min\": " << min_ratio_128 << ",\n";
        ofs << "    \"ratio_128k_max\": " << max_ratio_128 << ",\n";
        ofs << "    \"ratio_256k_min\": " << min_ratio_256 << ",\n";
        ofs << "    \"ratio_256k_max\": " << max_ratio_256 << ",\n";
        ofs << "    \"ratios_128k_per_layer\": [";
        for (int m = 0; m < n_mamba; ++m) { if (m) ofs << ","; ofs << ratios_128[m]; }
        ofs << "],\n";
        ofs << "    \"ratios_256k_per_layer\": [";
        for (int m = 0; m < n_mamba; ++m) { if (m) ofs << ","; ofs << ratios_256[m]; }
        ofs << "]\n  },\n";
        ofs << "  \"m2_snapshots\": [\n";
        for (size_t i = 0; i < snaps.size(); ++i) {
            const auto& sn = snaps[i];
            ofs << "    {\"tier\": \"" << sn.tier << "\", \"tag\": \"" << sn.tag << "\", \"pos\": " << sn.pos
                << ", \"non_finite\": " << sn.non_finite << ", \"l2\": [";
            for (int m = 0; m < n_mamba; ++m) { if (m) ofs << ","; ofs << sn.l2[m]; }
            ofs << "], \"max_abs\": [";
            for (int m = 0; m < n_mamba; ++m) { if (m) ofs << ","; ofs << sn.max_abs[m]; }
            ofs << "], \"mean_abs\": [";
            for (int m = 0; m < n_mamba; ++m) { if (m) ofs << ","; ofs << sn.mean_abs[m]; }
            ofs << "]}";
            if (i + 1 < snaps.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]\n}\n";
    }
    return (total_m2_nf == 0 && global_m2_max_abs < 1.0e4) ? 0 : 1;
}

// Gate 3 §4.5 #2: f16/BF16 KV Cache Integrity & Multi-Split Passkey Retrieval Suite
//   Check K1: 0x7BFF canary + zero NaN/Inf + bit-exact boundary readback & T=1 recomputation at 128k and 256k.
//   Check K2: 10/10 greedy 6-char alphanumeric passkey retrieval across 32k/128k/256k depths.
int run_test_kv_integrity(int argc, char** argv) {
    if (argc < 6) {
        throw std::runtime_error("Usage: --test-kv-integrity <model.c3k> <prompt_128k.bin> <prompt_256k.bin> <needle_spec.json> [--out kv_integrity.json]");
    }
    const std::string model_path = argv[2];
    const std::string p128_path = argv[3];
    const std::string p256_path = argv[4];
    const std::string needle_path = argv[5];
    std::string out_json_path;
    bool kv_int8 = false;
    bool k2_only = false;
    for (int i = 6; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json_path = argv[++i];
        else if (std::strcmp(argv[i], "--kv-int8") == 0) kv_int8 = true;
        else if (std::strcmp(argv[i], "--k2-only") == 0) k2_only = true;
    }

    const auto p128 = cascade::read_raw_file<int32_t>(p128_path);
    const auto p256 = cascade::read_raw_file<int32_t>(p256_path);
    const auto needle_doc = cascade::parse_json_file(needle_path);

    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_path, weights, lopts, /*verify_c3k_core=*/false);
    const int n_attn = cfg.num_attn_layers; // 6
    const int n_kvh = cfg.num_key_value_heads; // 2
    const int hd = cfg.head_dim; // 128
    const int kv_dim = n_kvh * hd; // 256
    std::vector<int> attn_lidx;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.layer_types[l] == cascade::LayerType::Attention) attn_lidx.push_back(l);
    }

    cascade::EngineOptions eopts;
    eopts.cpu_miss_share = 1.0f;
    eopts.dynamic_miss_partition = true;
    eopts.track_prefill_counts = true;
    eopts.auto_seed_cache = true;
    eopts.kv_int8 = kv_int8;

    auto read_kv_pos = [&](const cascade::CascadeEngine& eng, int aslot, int pos, int max_seq,
                           std::vector<uint16_t>& k_vec, std::vector<uint16_t>& v_vec) {
        if (!kv_int8) {
            k_vec.resize(static_cast<size_t>(kv_dim));
            v_vec.resize(static_cast<size_t>(kv_dim));
            for (int h = 0; h < n_kvh; ++h) {
                const size_t off = static_cast<size_t>(h) * max_seq * hd + static_cast<size_t>(pos) * hd;
                CUDA_CHECK(cudaMemcpy(k_vec.data() + static_cast<size_t>(h) * hd,
                                      eng.state().d_k_cache[aslot] + off,
                                      static_cast<size_t>(hd) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(v_vec.data() + static_cast<size_t>(h) * hd,
                                      eng.state().d_v_cache[aslot] + off,
                                      static_cast<size_t>(hd) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        } else {
            // Pack int8_t[kv_dim] (low 8 bits) followed by uint16_t[n_kvh] scales into uint16_t vector
            k_vec.resize(static_cast<size_t>(kv_dim + n_kvh));
            v_vec.resize(static_cast<size_t>(kv_dim + n_kvh));
            std::vector<int8_t> tmp_q(static_cast<size_t>(hd));
            for (int h = 0; h < n_kvh; ++h) {
                const size_t off = static_cast<size_t>(h) * max_seq * hd + static_cast<size_t>(pos) * hd;
                const size_t sc_off = static_cast<size_t>(h) * max_seq + static_cast<size_t>(pos);
                CUDA_CHECK(cudaMemcpy(tmp_q.data(), eng.state().d_k_cache_q8[aslot] + off,
                                      static_cast<size_t>(hd) * sizeof(int8_t), cudaMemcpyDeviceToHost));
                for (int d = 0; d < hd; ++d) k_vec[static_cast<size_t>(h) * hd + d] = static_cast<uint8_t>(tmp_q[d]);
                CUDA_CHECK(cudaMemcpy(&k_vec[static_cast<size_t>(kv_dim + h)], eng.state().d_k_scale_q8[aslot] + sc_off,
                                      sizeof(uint16_t), cudaMemcpyDeviceToHost));

                CUDA_CHECK(cudaMemcpy(tmp_q.data(), eng.state().d_v_cache_q8[aslot] + off,
                                      static_cast<size_t>(hd) * sizeof(int8_t), cudaMemcpyDeviceToHost));
                for (int d = 0; d < hd; ++d) v_vec[static_cast<size_t>(h) * hd + d] = static_cast<uint8_t>(tmp_q[d]);
                CUDA_CHECK(cudaMemcpy(&v_vec[static_cast<size_t>(kv_dim + h)], eng.state().d_v_scale_q8[aslot] + sc_off,
                                      sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        }
    };

    struct K1Result {
        std::string tier;
        int max_seq_len;
        int past_len_pf;
        int decode_steps;
        int canary_slots;
        int64_t valid_non_finite;
        int64_t canary_corrupted;
        int64_t boundary_mismatches;
        int64_t recompute_mismatches;
        std::vector<int> checked_positions;
        bool pass;
    };

    auto run_k1_tier = [&](const std::string& tier, const std::vector<int32_t>& prompt_ids,
                           int max_seq_len, int max_chunk, int dec_steps,
                           const std::vector<int>& pf_positions) -> K1Result {
        std::printf("[kv-int K1 %s] ctx=%d prompt=%zu dec=%d...\n",
                    tier.c_str(), max_seq_len, prompt_ids.size(), dec_steps);
        std::fflush(stdout);
        cascade::CascadeEngine eng;
        eng.init(weights, max_seq_len, max_chunk, eopts);
        eng.reset_state(/*clear_expert_cache=*/true);

        const int pf_len = static_cast<int>(prompt_ids.size());
        std::vector<float> logits;
        eng.forward_tokens(prompt_ids.data(), pf_len, logits, nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        // 1. Snapshot prefill boundary positions before decode
        std::vector<std::vector<std::vector<uint16_t>>> pf_k_snap(n_attn), pf_v_snap(n_attn);
        for (int a = 0; a < n_attn; ++a) {
            pf_k_snap[a].resize(pf_positions.size());
            pf_v_snap[a].resize(pf_positions.size());
            for (size_t pi = 0; pi < pf_positions.size(); ++pi) {
                read_kv_pos(eng, a, pf_positions[pi], max_seq_len, pf_k_snap[a][pi], pf_v_snap[a][pi]);
            }
        }

        // 2. Fill unused KV tail [pf_len .. max_seq_len - 1] with canary across all 6L x 2H
        const int tail_len = max_seq_len - pf_len;
        if (!kv_int8) {
            std::vector<uint16_t> canary_buf(static_cast<size_t>(tail_len) * hd, 0x7BFFu);
            for (int a = 0; a < n_attn; ++a) {
                for (int h = 0; h < n_kvh; ++h) {
                    const size_t off = static_cast<size_t>(h) * max_seq_len * hd + static_cast<size_t>(pf_len) * hd;
                    CUDA_CHECK(cudaMemcpy(eng.state().d_k_cache[a] + off, canary_buf.data(),
                                          canary_buf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(eng.state().d_v_cache[a] + off, canary_buf.data(),
                                          canary_buf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                }
            }
        } else {
            std::vector<int8_t> canary_q(static_cast<size_t>(tail_len) * hd, static_cast<int8_t>(-128));
            std::vector<uint16_t> canary_sc(static_cast<size_t>(tail_len), 0x7BFFu);
            for (int a = 0; a < n_attn; ++a) {
                for (int h = 0; h < n_kvh; ++h) {
                    const size_t off = static_cast<size_t>(h) * max_seq_len * hd + static_cast<size_t>(pf_len) * hd;
                    const size_t sc_off = static_cast<size_t>(h) * max_seq_len + static_cast<size_t>(pf_len);
                    CUDA_CHECK(cudaMemcpy(eng.state().d_k_cache_q8[a] + off, canary_q.data(),
                                          canary_q.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(eng.state().d_v_cache_q8[a] + off, canary_q.data(),
                                          canary_q.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(eng.state().d_k_scale_q8[a] + sc_off, canary_sc.data(),
                                          canary_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(eng.state().d_v_scale_q8[a] + sc_off, canary_sc.data(),
                                          canary_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // 3. Run 512 graphed decode steps; snapshot step 0 (pos=pf_len) immediately and save Mamba state before step 511
        int32_t next_tok = 0;
        for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[next_tok]) next_tok = v;

        std::vector<std::vector<uint16_t>> d0_k_snap(n_attn), d0_v_snap(n_attn);
        const size_t ssm_elems = static_cast<size_t>(cfg.mamba_num_heads) * cfg.mamba_head_dim * cfg.ssm_state_size;
        const size_t conv_elems = static_cast<size_t>(cfg.mamba_conv_dim) * cfg.conv_kernel;
        std::vector<std::vector<float>> saved_ssm(cfg.num_mamba_layers);
        std::vector<std::vector<float>> saved_conv(cfg.num_mamba_layers);
        int32_t last_dec_tok = next_tok;

        for (int s = 0; s < dec_steps; ++s) {
            if (s == dec_steps - 1) {
                CUDA_CHECK(cudaDeviceSynchronize());
                last_dec_tok = next_tok;
                for (int m = 0; m < cfg.num_mamba_layers; ++m) {
                    saved_ssm[m].resize(ssm_elems);
                    saved_conv[m].resize(conv_elems);
                    CUDA_CHECK(cudaMemcpy(saved_ssm[m].data(), eng.state().d_ssm_state[m], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(saved_conv[m].data(), eng.state().d_conv_state[m], conv_elems * sizeof(float), cudaMemcpyDeviceToHost));
                }
                // Match GPU-only ungraphed hook path on final step 511 so graphed kv_cache_append_bf16_devlen
                // is verified 0.00e+00 bit-exact against project_attn_kv_t1 without CPU/GPU MoE 1-ULP confounding.
                eng.set_cpu_miss_share(0.0f);
            }
            next_tok = eng.decode_step_greedy(next_tok, nullptr);
            if (s == dec_steps - 1) {
                eng.set_cpu_miss_share(eopts.cpu_miss_share);
            }
            if (s == 0) {
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int a = 0; a < n_attn; ++a) {
                    read_kv_pos(eng, a, pf_len, max_seq_len, d0_k_snap[a], d0_v_snap[a]);
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // 4. Scan ALL [0 .. pf_len + dec_steps - 1] for non-finite values and ALL [pf_len + dec_steps .. max_seq_len - 1] for intact canary!
        const int valid_end = pf_len + dec_steps;
        int64_t valid_nf = 0;
        int64_t canary_bad = 0;
        const size_t head_elems = static_cast<size_t>(max_seq_len) * hd;
        if (!kv_int8) {
            std::vector<uint16_t> h_kv(head_elems);
            for (int a = 0; a < n_attn; ++a) {
                for (int is_v = 0; is_v < 2; ++is_v) {
                    const cascade::bf16_t* d_buf = is_v ? eng.state().d_v_cache[a] : eng.state().d_k_cache[a];
                    for (int h = 0; h < n_kvh; ++h) {
                        CUDA_CHECK(cudaMemcpy(h_kv.data(), d_buf + static_cast<size_t>(h) * head_elems,
                                              head_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        const size_t valid_cnt = static_cast<size_t>(valid_end) * hd;
                        for (size_t i = 0; i < valid_cnt; ++i) {
                            if ((h_kv[i] & 0x7F80u) == 0x7F80u) ++valid_nf;
                        }
                        for (size_t i = valid_cnt; i < head_elems; ++i) {
                            if (h_kv[i] != 0x7BFFu) ++canary_bad;
                        }
                    }
                }
            }
        } else {
            std::vector<int8_t> h_q(head_elems);
            std::vector<uint16_t> h_sc(static_cast<size_t>(max_seq_len));
            for (int a = 0; a < n_attn; ++a) {
                for (int is_v = 0; is_v < 2; ++is_v) {
                    const int8_t* d_q = is_v ? eng.state().d_v_cache_q8[a] : eng.state().d_k_cache_q8[a];
                    const uint16_t* d_sc = is_v ? eng.state().d_v_scale_q8[a] : eng.state().d_k_scale_q8[a];
                    for (int h = 0; h < n_kvh; ++h) {
                        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q + static_cast<size_t>(h) * head_elems,
                                              head_elems * sizeof(int8_t), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(h_sc.data(), d_sc + static_cast<size_t>(h) * max_seq_len,
                                              static_cast<size_t>(max_seq_len) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        const size_t valid_cnt = static_cast<size_t>(valid_end) * hd;
                        for (size_t i = 0; i < valid_cnt; ++i) {
                            if (h_q[i] == static_cast<int8_t>(-128)) ++valid_nf; // canary leaked into valid region
                        }
                        for (size_t i = valid_cnt; i < head_elems; ++i) {
                            if (h_q[i] != static_cast<int8_t>(-128)) ++canary_bad;
                        }
                        for (int p = 0; p < valid_end; ++p) {
                            if ((h_sc[p] & 0x7C00u) == 0x7C00u) ++valid_nf; // NaN/Inf FP16 scale
                        }
                        for (int p = valid_end; p < max_seq_len; ++p) {
                            if (h_sc[p] != 0x7BFFu) ++canary_bad;
                        }
                    }
                }
            }
        }

        // 5. Verify bit-exact boundary preservation for prefill positions + decode step 0, and capture decode step 511
        int64_t bnd_mm = 0;
        std::vector<std::vector<uint16_t>> dlast_k_read(n_attn), dlast_v_read(n_attn);
        std::vector<uint16_t> rk, rv;
        const size_t snap_len = kv_int8 ? static_cast<size_t>(kv_dim + n_kvh) : static_cast<size_t>(kv_dim);
        for (int a = 0; a < n_attn; ++a) {
            for (size_t pi = 0; pi < pf_positions.size(); ++pi) {
                read_kv_pos(eng, a, pf_positions[pi], max_seq_len, rk, rv);
                for (size_t i = 0; i < snap_len; ++i) {
                    if (rk[i] != pf_k_snap[a][pi][i]) ++bnd_mm;
                    if (rv[i] != pf_v_snap[a][pi][i]) ++bnd_mm;
                }
            }
            read_kv_pos(eng, a, pf_len, max_seq_len, rk, rv);
            for (size_t i = 0; i < snap_len; ++i) {
                if (rk[i] != d0_k_snap[a][i]) ++bnd_mm;
                if (rv[i] != d0_v_snap[a][i]) ++bnd_mm;
            }
            read_kv_pos(eng, a, valid_end - 1, max_seq_len, dlast_k_read[a], dlast_v_read[a]);
        }

        // 6. Independently recompute K_t, V_t for pos = valid_end - 1 using saved pre-step-511 state + project_attn_kv_t1
        //    and compare BIT-EXACTLY (0.00e+00) against graphed kv_cache_append readback!
        int64_t recomp_mm = 0;
        for (int m = 0; m < cfg.num_mamba_layers; ++m) {
            CUDA_CHECK(cudaMemcpy(eng.state().d_ssm_state[m], saved_ssm[m].data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(eng.state().d_conv_state[m], saved_conv[m].data(), conv_elems * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int a = 0; a < n_attn; ++a) eng.state().set_attn_seq_len(a, valid_end - 1);

        std::vector<int> prev_to_aslot(cfg.num_hidden_layers, -1);
        for (int a = 0; a < n_attn; ++a) prev_to_aslot[attn_lidx[a] - 1] = a;
        std::vector<std::vector<uint16_t>> attn_x_in(n_attn);
        cascade::ForwardHooks hooks;
        hooks.on_layer_out = [&](int lidx, const cascade::bf16_t* d_out, int T, const cascade::MoeDebugOut*) {
            const int a = prev_to_aslot[lidx];
            if (a >= 0 && T == 1) {
                attn_x_in[a].resize(static_cast<size_t>(cfg.hidden_size));
                CUDA_CHECK(cudaMemcpy(attn_x_in[a].data(), d_out, static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        };
        eng.forward_tokens(&last_dec_tok, 1, logits, nullptr, &hooks);
        cascade::bf16_t* d_x_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x_tmp, static_cast<size_t>(cfg.hidden_size) * sizeof(cascade::bf16_t)));
        cascade::bf16_t *d_k_tmp = nullptr, *d_v_tmp = nullptr;
        int8_t *d_kq_tmp = nullptr, *d_vq_tmp = nullptr;
        uint16_t *d_ks_tmp = nullptr, *d_vs_tmp = nullptr;
        if (kv_int8) {
            CUDA_CHECK(cudaMalloc(&d_k_tmp, static_cast<size_t>(kv_dim) * sizeof(cascade::bf16_t)));
            CUDA_CHECK(cudaMalloc(&d_v_tmp, static_cast<size_t>(kv_dim) * sizeof(cascade::bf16_t)));
            CUDA_CHECK(cudaMalloc(&d_kq_tmp, static_cast<size_t>(kv_dim) * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_vq_tmp, static_cast<size_t>(kv_dim) * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_ks_tmp, static_cast<size_t>(n_kvh) * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_vs_tmp, static_cast<size_t>(n_kvh) * sizeof(uint16_t)));
        }
        for (int a = 0; a < n_attn; ++a) {
            CUDA_CHECK(cudaMemcpy(d_x_tmp, attn_x_in[a].data(), static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            eng.project_attn_kv_t1(attn_lidx[a], d_x_tmp, rk, rv);
            if (!kv_int8) {
                for (int i = 0; i < kv_dim; ++i) {
                    if (rk[i] != dlast_k_read[a][i]) ++recomp_mm;
                    if (rv[i] != dlast_v_read[a][i]) ++recomp_mm;
                }
            } else {
                CUDA_CHECK(cudaMemcpy(d_k_tmp, rk.data(), static_cast<size_t>(kv_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_v_tmp, rv.data(), static_cast<size_t>(kv_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                cascade::kernels::kv_cache_append_q8_bf16(d_k_tmp, d_v_tmp, d_kq_tmp, d_vq_tmp, d_ks_tmp, d_vs_tmp,
                                                          1, 0, 1, n_kvh, hd, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int8_t> hkq(static_cast<size_t>(kv_dim)), hvq(static_cast<size_t>(kv_dim));
                std::vector<uint16_t> hks(static_cast<size_t>(n_kvh)), hvs(static_cast<size_t>(n_kvh));
                CUDA_CHECK(cudaMemcpy(hkq.data(), d_kq_tmp, static_cast<size_t>(kv_dim) * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hvq.data(), d_vq_tmp, static_cast<size_t>(kv_dim) * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hks.data(), d_ks_tmp, static_cast<size_t>(n_kvh) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hvs.data(), d_vs_tmp, static_cast<size_t>(n_kvh) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int i = 0; i < kv_dim; ++i) {
                    if (static_cast<uint8_t>(hkq[i]) != dlast_k_read[a][i]) ++recomp_mm;
                    if (static_cast<uint8_t>(hvq[i]) != dlast_v_read[a][i]) ++recomp_mm;
                }
                for (int h = 0; h < n_kvh; ++h) {
                    if (hks[h] != dlast_k_read[a][static_cast<size_t>(kv_dim + h)]) ++recomp_mm;
                    if (hvs[h] != dlast_v_read[a][static_cast<size_t>(kv_dim + h)]) ++recomp_mm;
                }
            }
        }
        CUDA_CHECK(cudaFree(d_x_tmp));
        if (kv_int8) {
            CUDA_CHECK(cudaFree(d_k_tmp));
            CUDA_CHECK(cudaFree(d_v_tmp));
            CUDA_CHECK(cudaFree(d_kq_tmp));
            CUDA_CHECK(cudaFree(d_vq_tmp));
            CUDA_CHECK(cudaFree(d_ks_tmp));
            CUDA_CHECK(cudaFree(d_vs_tmp));
        }
        eng.release();

        std::vector<int> all_pos = pf_positions;
        all_pos.push_back(pf_len);
        all_pos.push_back(valid_end - 1);
        const bool pass = (valid_nf == 0 && canary_bad == 0 && bnd_mm == 0 && recomp_mm == 0);
        std::printf("[kv-int K1 %s] valid_nf=%lld canary_bad=%lld (slots=%d) bnd_mm=%lld recomp_mm=%lld -> %s\n",
                    tier.c_str(), static_cast<long long>(valid_nf), static_cast<long long>(canary_bad),
                    max_seq_len - valid_end, static_cast<long long>(bnd_mm), static_cast<long long>(recomp_mm),
                    pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        return K1Result{tier, max_seq_len, pf_len, dec_steps, max_seq_len - valid_end,
                        valid_nf, canary_bad, bnd_mm, recomp_mm, all_pos, pass};
    };

    std::vector<K1Result> k1_results;
    if (!k2_only) {
        k1_results.push_back(run_k1_tier("128k", p128, 131072, 1024, 512, {0, 1023, 32767, static_cast<int>(p128.size()) - 1}));
        k1_results.push_back(run_k1_tier("256k", p256, 262144, 512, 512, {0, 1023, 32767, 131071, static_cast<int>(p256.size()) - 1}));
    }

    // ---- CHECK K2: 10/10 Multi-Split Passkey Needle Retrieval ----
    struct K2CaseResult {
        std::string id;
        std::string tier;
        double depth_pct;
        int prompt_tokens;
        int needle_token_pos;
        std::string passkey;
        std::vector<int32_t> gen_ids;
        bool exact_token_seq_match;
        double prefill_s;
        double decode_s;
    };
    std::vector<K2CaseResult> k2_results;

    // Group cases by ctx tier to reuse engine init per tier
    struct NeedleCase {
        std::string id;
        std::string tier;
        int ctx;
        int chunk;
        double depth_pct;
        int needle_token_pos;
        std::string passkey;
        std::vector<int32_t> input_ids;
        std::vector<int32_t> passkey_token_ids;
        int max_new_tokens;
    };
    std::vector<NeedleCase> cases;
    for (const auto& c : needle_doc.at("cases").arr_val) {
        NeedleCase nc;
        nc.id = c.at("id").str_val;
        nc.tier = c.at("tier").str_val;
        nc.ctx = static_cast<int>(c.at("ctx").int_val);
        nc.chunk = c.has("chunk") ? static_cast<int>(c.at("chunk").int_val) : ((nc.ctx > 131072) ? 512 : 1024);
        nc.depth_pct = c.at("depth_pct").num_val;
        nc.needle_token_pos = static_cast<int>(c.at("needle_token_pos").int_val);
        nc.passkey = c.at("passkey").str_val;
        nc.max_new_tokens = c.has("max_new_tokens") ? static_cast<int>(c.at("max_new_tokens").int_val) : 32;
        for (const auto& x : c.at("input_ids").arr_val) nc.input_ids.push_back(static_cast<int32_t>(x.int_val));
        for (const auto& x : c.at("passkey_token_ids").arr_val) nc.passkey_token_ids.push_back(static_cast<int32_t>(x.int_val));
        cases.push_back(std::move(nc));
    }

    for (const std::string& tier : {std::string("32k"), std::string("128k"), std::string("256k")}) {
        std::vector<const NeedleCase*> tier_cases;
        for (const auto& c : cases) if (c.tier == tier) tier_cases.push_back(&c);
        if (tier_cases.empty()) continue;

        cascade::CascadeEngine eng;
        eng.init(weights, tier_cases[0]->ctx, tier_cases[0]->chunk, eopts);
        for (const auto* nc : tier_cases) {
            eng.reset_state(/*clear_expert_cache=*/true);
            std::vector<float> logits;
            const auto t_pf0 = std::chrono::steady_clock::now();
            eng.forward_tokens(nc->input_ids.data(), static_cast<int>(nc->input_ids.size()), logits, nullptr, nullptr);
            const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

            int32_t next_tok = 0;
            for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[next_tok]) next_tok = v;
            std::vector<int32_t> gen_ids;
            gen_ids.reserve(static_cast<size_t>(nc->max_new_tokens));
            gen_ids.push_back(next_tok);
            const auto t_dec0 = std::chrono::steady_clock::now();
            for (int s = 1; s < nc->max_new_tokens; ++s) {
                next_tok = eng.decode_step_greedy(next_tok, nullptr);
                gen_ids.push_back(next_tok);
                if (next_tok == 11) break; // EOS
            }
            const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

            bool seq_match = false;
            if (!nc->passkey_token_ids.empty() && gen_ids.size() >= nc->passkey_token_ids.size()) {
                for (size_t i = 0; i + nc->passkey_token_ids.size() <= gen_ids.size(); ++i) {
                    bool ok = true;
                    for (size_t j = 0; j < nc->passkey_token_ids.size(); ++j) {
                        if (gen_ids[i + j] != nc->passkey_token_ids[j]) { ok = false; break; }
                    }
                    if (ok) { seq_match = true; break; }
                }
            }
            std::printf("[kv-int K2 %-14s] tier=%-4s depth=%5.1f%% pos=%6d/%6zu passkey=%s seq_match=%d pf=%.1fs\n",
                        nc->id.c_str(), nc->tier.c_str(), nc->depth_pct, nc->needle_token_pos,
                        nc->input_ids.size(), nc->passkey.c_str(), seq_match ? 1 : 0, pf_s);
            std::fflush(stdout);
            k2_results.push_back(K2CaseResult{
                nc->id, nc->tier, nc->depth_pct, static_cast<int>(nc->input_ids.size()),
                nc->needle_token_pos, nc->passkey, std::move(gen_ids), seq_match, pf_s, dec_s
            });
        }
        eng.release();
    }

    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        ofs << "{\n";
        ofs << "  \"k1_canary_and_readback\": [\n";
        for (size_t i = 0; i < k1_results.size(); ++i) {
            const auto& r = k1_results[i];
            ofs << "    {\"tier\": \"" << r.tier << "\", \"max_seq_len\": " << r.max_seq_len
                << ", \"past_len_pf\": " << r.past_len_pf << ", \"decode_steps\": " << r.decode_steps
                << ", \"canary_slots\": " << r.canary_slots
                << ", \"valid_non_finite\": " << r.valid_non_finite
                << ", \"canary_corrupted\": " << r.canary_corrupted
                << ", \"boundary_mismatches\": " << r.boundary_mismatches
                << ", \"recompute_mismatches\": " << r.recompute_mismatches
                << ", \"checked_positions\": [";
            for (size_t j = 0; j < r.checked_positions.size(); ++j) {
                if (j) ofs << ",";
                ofs << r.checked_positions[j];
            }
            ofs << "], \"pass\": " << (r.pass ? "true" : "false") << "}";
            if (i + 1 < k1_results.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ],\n";
        ofs << "  \"k2_passkey_retrieval\": [\n";
        for (size_t i = 0; i < k2_results.size(); ++i) {
            const auto& r = k2_results[i];
            ofs << "    {\"id\": \"" << r.id << "\", \"tier\": \"" << r.tier
                << "\", \"depth_pct\": " << r.depth_pct
                << ", \"prompt_tokens\": " << r.prompt_tokens
                << ", \"needle_token_pos\": " << r.needle_token_pos
                << ", \"passkey\": \"" << r.passkey << "\""
                << ", \"exact_token_seq_match\": " << (r.exact_token_seq_match ? "true" : "false")
                << ", \"prefill_s\": " << r.prefill_s
                << ", \"decode_s\": " << r.decode_s
                << ", \"gen_ids\": [";
            for (size_t j = 0; j < r.gen_ids.size(); ++j) {
                if (j) ofs << ",";
                ofs << r.gen_ids[j];
            }
            ofs << "]}";
            if (i + 1 < k2_results.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]\n}\n";
    }

    bool all_k1 = true;
    for (const auto& r : k1_results) if (!r.pass) all_k1 = false;
    return all_k1 ? 0 : 1;
}

int run_test_fa2_prefill() {
    std::printf("[fa2-prefill] Verifying sm_86 TC FlashAttention-2 prefill vs scalar reference...\n");
    cascade::kernels::init_attention_kernels();
    const int n_q = 32, n_kv = 2, D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int max_seq = 65536 + 1024;
    const int max_T = 1024;

    std::vector<uint16_t> h_q(static_cast<size_t>(max_T) * n_q * D);
    std::vector<uint16_t> h_k(static_cast<size_t>(n_kv) * max_seq * D);
    std::vector<uint16_t> h_v(static_cast<size_t>(n_kv) * max_seq * D);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto rand_f = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 40);
        return (static_cast<float>(u) / static_cast<float>(1 << 24) - 0.5f) * 1.4f;
    };
    auto f2b = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const uint32_t rb = (u >> 16) & 1u;
        u += 0x7FFFu + rb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto b2f = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    for (auto& x : h_q) x = f2b(rand_f());
    for (auto& x : h_k) x = f2b(rand_f());
    for (auto& x : h_v) x = f2b(rand_f());

    cascade::bf16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_tc, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_ref, h_q.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

    struct Case { int T; int past_len; };
    const Case cases[] = {
        {1, 0}, {7, 0}, {8, 0}, {33, 17}, {127, 513}, {1024, 0}, {1024, 4096}, {1024, 65536}
    };
    int pass = 0, total = 0;
    for (const auto& c : cases) {
        ++total;
        CUDA_CHECK(cudaMemset(d_out_tc, 0, static_cast<size_t>(c.T) * n_q * D * 2));
        CUDA_CHECK(cudaMemset(d_out_ref, 0, static_cast<size_t>(c.T) * n_q * D * 2));
        cudaEvent_t e0, e1, e2, e3;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

        CUDA_CHECK(cudaEventRecord(e0));
        cascade::kernels::gqa_causal_attention_ref_bf16(d_q, d_k, d_v, d_out_ref, c.T, c.past_len, max_seq, n_q, n_kv, D, scale, nullptr);
        CUDA_CHECK(cudaEventRecord(e1));

        CUDA_CHECK(cudaEventRecord(e2));
        cascade::kernels::gqa_causal_attention_bf16(d_q, d_k, d_v, d_out_tc, c.T, c.past_len, max_seq, n_q, n_kv, D, scale, nullptr);
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaDeviceSynchronize());

        float ref_ms = 0.0f, tc_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ref_ms, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&tc_ms, e2, e3));
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);

        const size_t n = static_cast<size_t>(c.T) * n_q * D;
        std::vector<uint16_t> h_tc(n), h_ref(n);
        CUDA_CHECK(cudaMemcpy(h_tc.data(), d_out_tc, n * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, n * 2, cudaMemcpyDeviceToHost));

        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_abs = 0.0;
        int nan_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            const float a = b2f(h_tc[i]);
            const float b = b2f(h_ref[i]);
            if (!std::isfinite(a)) ++nan_cnt;
            const double d = static_cast<double>(a) - static_cast<double>(b);
            dot += static_cast<double>(a) * b;
            na += static_cast<double>(a) * a;
            nb += static_cast<double>(b) * b;
            diff2 += d * d;
            if (std::abs(d) > max_abs) max_abs = std::abs(d);
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        const double rel = std::sqrt(diff2 / (nb + 1e-30));
        const double flops = 32.0 * static_cast<double>(c.T) * (c.past_len + (c.T + 1) * 0.5) * 128.0 * 4.0;
        const double tflops = (tc_ms > 0.0f) ? (flops / (tc_ms * 1e9)) : 0.0;
        const bool ok = (nan_cnt == 0 && cos >= 0.9999 && max_abs <= 0.02);
        if (ok) ++pass;
        std::printf("  [T=%4d past=%5d] cos=%.8f rel=%.2e max=%.4f | ref=%7.2f ms tc=%6.2f ms (%.2fx, %.1f TFLOPS) | %s\n",
                    c.T, c.past_len, cos, rel, max_abs, ref_ms, tc_ms,
                    (tc_ms > 0.0f ? ref_ms / tc_ms : 0.0f), tflops, ok ? "PASS" : "FAIL");
    }
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out_tc); cudaFree(d_out_ref);
    std::printf("[fa2-prefill] Summary: %d/%d PASS\n", pass, total);
    return (pass == total) ? 0 : 1;
}

// Bench prompt location for the self-test helpers below (the prompt files are
// produced by bench/prepare_bench_prompts.py): $SLUICE_BENCH_PROMPTS_DIR,
// else $SLUICE_WORK_DIR/phase3_bench_prompts, defaulting to the repo-relative
// work/phase3_bench_prompts (bench commands
// run from the repo root). read_raw_file throws with the full path when the
// file is missing.
static std::string bench_prompt_path(const char* file_name) {
    const char* dir = std::getenv("SLUICE_BENCH_PROMPTS_DIR");
    if (dir != nullptr && *dir != '\0') return std::string(dir) + "/" + file_name;
    const char* work = std::getenv("SLUICE_WORK_DIR");
    const std::string base = (work != nullptr && *work != '\0')
        ? std::string(work) + "/phase3_bench_prompts"
        : "work/phase3_bench_prompts";
    return base + "/" + file_name;
}

int run_test_span_eq(const std::string& c3k_path) {
    std::printf("[span-eq] Verifying multi-chunk spanned prefill (2048 + 452 short-tail) vs 1-chunk prefill...\n");
    cascade::ModelWeights weights;
    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;
    weights.load_c3k(c3k_path, lopts, /*verify_core_checksums=*/false);

    // Deterministic real prompt tokens from prompt_4k.bin
    const int T = 2500;
    std::vector<int32_t> tokens = cascade::read_raw_file<int32_t>(bench_prompt_path("prompt_4k.bin"));
    if (tokens.size() < static_cast<size_t>(T)) {
        throw std::runtime_error("prompt file " + bench_prompt_path("prompt_4k.bin") + " has " +
                                 std::to_string(tokens.size()) + " tokens, fewer than the required " +
                                 std::to_string(T));
    }
    tokens.resize(T);

    cascade::EngineOptions eopts;
    eopts.moe_cache_mib = -1;
    eopts.cpu_miss_share = 1.0f;
    eopts.cpu_threads = 8;
    eopts.use_cuda_graphs = true;
    eopts.auto_seed_cache = true;

    // 1. Reference: 1-chunk prefill (chunk=1024, span disabled)
    eopts.disable_span_prefill = true;
    cascade::CascadeEngine eng_ref;
    eng_ref.init(weights, /*max_seq_len=*/4096, /*max_chunk_tokens=*/1024, eopts);
    std::printf("  VMM backed=%d | cache_slots=%d (%.1f MiB)\n",
                eng_ref.expert_cache().is_vmm_backed() ? 1 : 0,
                eng_ref.expert_cache().num_slots(),
                static_cast<double>(eng_ref.expert_cache().backed_bytes()) / (1024.0 * 1024.0));
    std::vector<float> logits_ref;
    double nll_ref = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    eng_ref.forward_tokens(tokens.data(), T, logits_ref, &nll_ref, nullptr);
    const double s_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Snapshot ref SSM state (L0 & L50) and KV cache (A0 & A5)
    const size_t ssm_elems = static_cast<size_t>(weights.config().mamba_num_heads) *
                             weights.config().mamba_head_dim * weights.config().ssm_state_size;
    std::vector<float> ssm_ref0(ssm_elems), ssm_ref22(ssm_elems);
    CUDA_CHECK(cudaMemcpy(ssm_ref0.data(), eng_ref.state().d_ssm_state[0], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ssm_ref22.data(), eng_ref.state().d_ssm_state[22], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    const int32_t dec_ref = eng_ref.decode_step_greedy(tokens.back(), nullptr);
    eng_ref.release();

    // 2. Spanned prefill: force_span_tokens=2048 -> Span 0 (2048) + Span 1 short tail (452)!
    eopts.disable_span_prefill = false;
    eopts.force_span_tokens = 2048;
    cascade::CascadeEngine eng_span;
    eng_span.init(weights, /*max_seq_len=*/4096, /*max_chunk_tokens=*/1024, eopts);
    std::vector<float> logits_span;
    double nll_span = 0.0;
    const auto t1 = std::chrono::steady_clock::now();
    eng_span.forward_tokens(tokens.data(), T, logits_span, &nll_span, nullptr);
    const double s_span = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    std::vector<float> ssm_sp0(ssm_elems), ssm_sp22(ssm_elems);
    CUDA_CHECK(cudaMemcpy(ssm_sp0.data(), eng_span.state().d_ssm_state[0], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ssm_sp22.data(), eng_span.state().d_ssm_state[22], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    // Verify CUDA-graphed decode still works identically after fixed-VA borrow/return + seed!
    const int32_t dec_span = eng_span.decode_step_greedy(tokens.back(), nullptr);

    auto vec_diff = [](const std::vector<float>& a, const std::vector<float>& b, double& cos_out, double& max_out) {
        double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
            const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (d > mx) mx = d;
        }
        cos_out = dot / (std::sqrt(na * nb) + 1e-30);
        max_out = mx;
    };
    double l_cos = 0, l_max = 0, s0_cos = 0, s0_max = 0, s22_cos = 0, s22_max = 0;
    vec_diff(logits_ref, logits_span, l_cos, l_max);
    vec_diff(ssm_ref0, ssm_sp0, s0_cos, s0_max);
    vec_diff(ssm_ref22, ssm_sp22, s22_cos, s22_max);
    const int arg_ref = static_cast<int>(std::max_element(logits_ref.begin(), logits_ref.end()) - logits_ref.begin());
    const int arg_sp = static_cast<int>(std::max_element(logits_span.begin(), logits_span.end()) - logits_span.begin());
    const double dnll = std::abs(nll_ref - nll_span);
    const bool ok = (l_cos >= 0.9990 && dnll <= 1e-2 && arg_ref == arg_sp && dec_ref == dec_span &&
                     s0_cos >= 0.99999 && s22_cos >= 0.9999);
    std::printf("  1-chunk: %.2fs | spanned(2048+452): %.2fs\n", s_ref, s_span);
    std::printf("  logits:  cos=%.8f max=%.5f argmax=(%d vs %d) decode1=(%d vs %d)\n",
                l_cos, l_max, arg_ref, arg_sp, dec_ref, dec_span);
    std::printf("  NLL:     ref=%.6f span=%.6f |dNLL|=%.2e\n", nll_ref, nll_span, dnll);
    std::printf("  SSM L0:  cos=%.8f max=%.5f | SSM L50: cos=%.8f max=%.5f\n", s0_cos, s0_max, s22_cos, s22_max);
    std::printf("[span-eq] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int run_test_prefix_cache_unit() {
    int passed = 0;
    int total = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "[test-prefix-cache-unit] FAIL: %s\n", msg);
            std::exit(1);
        }
    };
    auto pass = [&](const char* name) {
        ++passed;
        ++total;
        std::printf("[test-prefix-cache-unit] %s: PASS\n", name);
    };

    // 1. SHA-256 NIST vectors
    {
        cascade::Sha256::self_test();
        pass("Sha256::self_test (NIST vectors)");
    }

    // Helper config fingerprint input
    auto base_fp_input = []() -> cascade::PrefixConfigFingerprintInput {
        cascade::PrefixConfigFingerprintInput in;
        in.has_c3k_meta = true;
        in.model_path = "models/cascade3_iq4nl_qcore_mambaq8.c3k";
        in.c3k_header_bytes.fill(0x42u);
        in.manifest_sha256.fill(0x7Au);
        in.core_quant_profile = "iq4nl_q8lm_mambaq8_dtbf16";
        in.experts_are_iq4 = true;
        in.lm_head_is_q8 = true;
        in.expert_stride_bytes = 5612544ULL;
        in.cpu_shadow_bits = 0;
        in.vocab_size = 131072;
        in.num_hidden_layers = 52;
        in.max_seq_len = 262144;
        in.max_chunk_tokens = 512;
        in.span_tokens = 8192;
        in.kv_int8 = false;
        in.tinker_k4_mask = 0;
        in.tinker_k4_renorm = false;
        in.tinker_dynamic_tau = 0.0f;
        return in;
    };

    const int S = 16; // compact logical span for unit testing
    const int T_full = 3 * S + 7;
    std::vector<int32_t> tok(static_cast<size_t>(T_full));
    for (int i = 0; i < T_full; ++i) tok[i] = 1000 + i;

    // 2. Exact int32 LCP edge cases
    {
        check(cascade::compute_token_lcp(nullptr, 0, nullptr, 0) == 0, "empty/empty LCP must be 0");
        check(cascade::compute_token_lcp(tok.data(), 0, tok.data(), T_full) == 0, "empty/nonempty LCP must be 0");
        check(cascade::compute_token_lcp(tok.data(), T_full, tok.data(), 0) == 0, "nonempty/empty LCP must be 0");
        check(cascade::compute_token_lcp(tok.data(), T_full, tok.data(), T_full) == T_full, "identical LCP must be T");
        check(cascade::compute_token_lcp(tok.data(), 10, tok.data(), T_full) == 10, "shorter prefix LCP must be 10");
        check(cascade::compute_token_lcp(tok.data(), T_full, tok.data(), 12) == 12, "shorter query LCP must be 12");

        for (int idx : {0, S - 1, S, T_full - 1}) {
            auto alt = tok;
            alt[idx] += 9999;
            const int got = cascade::compute_token_lcp(tok.data(), T_full, alt.data(), T_full);
            check(got == idx, "1-token diff LCP mismatch");
        }
        pass("LCP edge cases (empty, identical, prefix, diffs at 0, S-1, S, T-1)");
    }

    // 3. Config fingerprint mismatch rejection
    {
        const auto fp0 = cascade::compute_prefix_config_fingerprint(base_fp_input());
        check(fp0 == cascade::compute_prefix_config_fingerprint(base_fp_input()), "fingerprint must be deterministic");

        auto f_kv = base_fp_input(); f_kv.kv_int8 = true;
        check(cascade::compute_prefix_config_fingerprint(f_kv) != fp0, "kv_int8 change must alter fingerprint");

        auto f_span = base_fp_input(); f_span.span_tokens = 4096;
        check(cascade::compute_prefix_config_fingerprint(f_span) != fp0, "span change must alter fingerprint");

        auto f_chunk = base_fp_input(); f_chunk.max_chunk_tokens = 1024;
        check(cascade::compute_prefix_config_fingerprint(f_chunk) != fp0, "chunk change must alter fingerprint");

        auto f_man = base_fp_input(); f_man.manifest_sha256[0] ^= 1u;
        check(cascade::compute_prefix_config_fingerprint(f_man) != fp0, "manifest change must alter fingerprint");

        auto f_hdr = base_fp_input(); f_hdr.c3k_header_bytes[8] ^= 1u;
        check(cascade::compute_prefix_config_fingerprint(f_hdr) != fp0, "c3k header change must alter fingerprint");

        auto f_path = base_fp_input(); f_path.model_path += ".alt";
        check(cascade::compute_prefix_config_fingerprint(f_path) != fp0, "model path change must alter fingerprint");

        auto f_ctx = base_fp_input(); f_ctx.max_seq_len = 131072;
        check(cascade::compute_prefix_config_fingerprint(f_ctx) != fp0, "max_seq_len change must alter fingerprint");

        auto f_k4 = base_fp_input(); f_k4.tinker_k4_mask = 1u;
        check(cascade::compute_prefix_config_fingerprint(f_k4) != fp0, "tinker_k4_mask change must alter fingerprint");

        auto f_tau = base_fp_input(); f_tau.tinker_dynamic_tau = 0.05f;
        check(cascade::compute_prefix_config_fingerprint(f_tau) != fp0, "tinker_dynamic_tau change must alter fingerprint");

        auto f_neg0 = base_fp_input(); f_neg0.tinker_dynamic_tau = -0.0f;
        check(cascade::compute_prefix_config_fingerprint(f_neg0) == fp0, "-0.0f tau must normalize to +0.0f");

        pass("Config fingerprint determinism & mismatch rejection");
    }

    // 4. Chained SHA-256 determinism & tamper detection
    {
        const auto fp0 = cascade::compute_prefix_config_fingerprint(base_fp_input());
        const auto h0 = cascade::sha256_chain_root(fp0);
        const auto h1 = cascade::sha256_chain_step(h0, tok.data(), S);
        const auto h2 = cascade::sha256_chain_step(h1, tok.data() + S, S);
        const auto h3 = cascade::sha256_chain_step(h2, tok.data() + 2 * S, S);
        const auto hexact = cascade::sha256_chain_step(h3, tok.data() + 3 * S, T_full - 3 * S);

        check(cascade::verify_chain_sha256(fp0, S, tok.data(), S, h1), "span 1 hash verify failed");
        check(cascade::verify_chain_sha256(fp0, S, tok.data(), 2 * S, h2), "span 2 hash verify failed");
        check(cascade::verify_chain_sha256(fp0, S, tok.data(), 3 * S, h3), "span 3 hash verify failed");
        check(cascade::verify_chain_sha256(fp0, S, tok.data(), T_full, hexact), "exact tail hash verify failed");

        auto bad_tok = tok;
        bad_tok[S - 1] ^= 1;
        check(!cascade::verify_chain_sha256(fp0, S, bad_tok.data(), T_full, hexact), "token tamper must fail verify");
        auto bad_h = hexact;
        bad_h[31] ^= 1u;
        check(!cascade::verify_chain_sha256(fp0, S, tok.data(), T_full, bad_h), "digest tamper must fail verify");
        auto fp_other = base_fp_input(); fp_other.kv_int8 = true;
        check(!cascade::verify_chain_sha256(cascade::compute_prefix_config_fingerprint(fp_other), S, tok.data(), S, h1),
              "config mismatch must fail chain verify");
        pass("Chained SHA-256 determinism & tamper detection");
    }

    // 5. Checkpoint byte-size invariant (Cascade-3: 23 conv [6144,4] + 23 ssm [64,64,128] FP32 = 50,495,488 B)
    {
        const auto fp0 = cascade::compute_prefix_config_fingerprint(base_fp_input());
        cascade::PrefixCache pc;
        pc.configure_for_unit_test(/*max_checkpoints=*/32, S, fp0);
        check(pc.conv_bytes_per_layer() == 98304ULL, "conv_bytes_per_layer must be 98,304 B");
        check(pc.ssm_bytes_per_layer() == 2097152ULL, "ssm_bytes_per_layer must be 2,097,152 B");
        check(pc.checkpoint_bytes() == 50495488ULL, "checkpoint_bytes must be 50,495,488 B");
        check(pc.free_span_slots() == 32, "initial free span slots must equal max_checkpoints");
        check(pc.total_slab_bytes() == 0ULL && !pc.is_cuda_registered(), "unit-test mode must allocate 0 CUDA bytes");
        pass("Checkpoint geometry (50,495,488 B / 48.156 MiB) & 0-VRAM virtual pool");
    }

    // 6. Checkpoint selection rules (exact-repeat, span floor, strict < T, below-threshold miss, config mismatch)
    {
        const auto fp0 = cascade::compute_prefix_config_fingerprint(base_fp_input());
        auto fp_alt_in = base_fp_input(); fp_alt_in.manifest_sha256[31] ^= 0xFFu;
        const auto fp_alt = cascade::compute_prefix_config_fingerprint(fp_alt_in);

        cascade::PrefixCache pc;
        pc.configure_for_unit_test(/*max_checkpoints=*/8, S, fp0);
        std::vector<float> dummy_logits(4, 1.0f);

        for (int k = 1; k <= 3; ++k) {
            uint8_t* ptr = pc.reserve_span_slot();
            pc.publish_span_checkpoint(k * S, tok.data() + (k - 1) * S, S, ptr);
        }
        pc.publish_exact_checkpoint(tok.data(), T_full, dummy_logits, pc.exact_slab_ptr());
        check(pc.check_invariants(), "invariants failed after 3 spans + exact");

        // Exact repeat
        {
            const auto r = pc.lookup(tok.data(), T_full, fp0);
            check(r.kind == cascade::PrefixHitKind::Exact && r.cached_tokens == T_full && r.lcp == T_full,
                  "expected exact-repeat hit");
            check(pc.verify_checkpoint(*r.ckpt, tok.data(), T_full, fp0), "exact verify failed");
        }
        // Config mismatch rejected
        {
            const auto r = pc.lookup(tok.data(), T_full, fp_alt);
            check(r.kind == cascade::PrefixHitKind::Miss && r.cached_tokens == 0,
                  "config mismatch must miss");
        }
        // Strict < T rule: query length == 2*S (exact matches T_full, not 2*S) -> must select S, NOT 2*S!
        {
            const auto r = pc.lookup(tok.data(), 2 * S, fp0);
            check(r.kind == cascade::PrefixHitKind::Span && r.cached_tokens == S && r.lcp == 2 * S,
                  "strict < T must select S when query length == 2*S");
        }
        // Span-aligned floor: diff at 2*S + 3 -> LCP = 2*S + 3 -> hit 2*S
        {
            auto q = tok;
            q[2 * S + 3] += 77;
            const auto r = pc.lookup(q.data(), T_full, fp0);
            check(r.kind == cascade::PrefixHitKind::Span && r.cached_tokens == 2 * S && r.lcp == 2 * S + 3,
                  "span floor must select 2*S");
            check(pc.verify_checkpoint(*r.ckpt, q.data(), T_full, fp0), "span 2*S verify failed");
        }
        // Diff at S - 1 -> LCP = S - 1 < S -> miss
        {
            auto q = tok;
            q[S - 1] += 77;
            const auto r = pc.lookup(q.data(), T_full, fp0);
            check(r.kind == cascade::PrefixHitKind::Miss && r.cached_tokens == 0 && r.lcp == S - 1,
                  "LCP == S-1 must miss");
        }
        // Diff at 0 -> LCP = 0 -> miss
        {
            auto q = tok;
            q[0] += 77;
            const auto r = pc.lookup(q.data(), T_full, fp0);
            check(r.kind == cascade::PrefixHitKind::Miss && r.cached_tokens == 0 && r.lcp == 0,
                  "LCP == 0 must miss");
        }
        // Diff at S -> LCP = S -> hit S
        {
            auto q = tok;
            q[S] += 77;
            const auto r = pc.lookup(q.data(), T_full, fp0);
            check(r.kind == cascade::PrefixHitKind::Span && r.cached_tokens == S && r.lcp == S,
                  "LCP == S must hit S");
        }
        // Diff at T - 1 -> LCP = T - 1 -> hit 3*S (not exact)
        {
            auto q = tok;
            q[T_full - 1] += 77;
            const auto r = pc.lookup(q.data(), T_full, fp0);
            check(r.kind == cascade::PrefixHitKind::Span && r.cached_tokens == 3 * S && r.lcp == T_full - 1,
                  "LCP == T-1 must hit 3*S");
        }
        pass("Checkpoint selection rules (exact, strict < T, floor, below-threshold miss, config reject)");
    }

    // 7. Single-slot supersession state machine (§4.1 rows 1-6)
    {
        const auto fp0 = cascade::compute_prefix_config_fingerprint(base_fp_input());
        auto fp_new_in = base_fp_input(); fp_new_in.kv_int8 = true;
        const auto fp_new = cascade::compute_prefix_config_fingerprint(fp_new_in);

        cascade::PrefixCache pc;
        pc.configure_for_unit_test(/*max_checkpoints=*/8, S, fp0);
        std::vector<float> dummy_logits(4, 2.0f);

        auto seed_3_plus_exact = [&]() {
            for (int k = 1; k <= 3; ++k) {
                uint8_t* ptr = pc.reserve_span_slot();
                pc.publish_span_checkpoint(k * S, tok.data() + (k - 1) * S, S, ptr);
            }
            pc.publish_exact_checkpoint(tok.data(), T_full, dummy_logits, pc.exact_slab_ptr());
        };

        // Row 1: branch prune > C preserves lineage_id, frees slots, clears exact
        seed_3_plus_exact();
        const uint64_t lin0 = pc.lineage_id();
        pc.prepare_branch_hit(S);
        check(pc.lineage_id() == lin0, "row 1 must preserve lineage_id");
        check(pc.num_span_checkpoints() == 1 && pc.free_span_slots() == 7, "row 1 must drop 2*S, 3*S");
        check(pc.valid_kv_len() == S && !pc.slot().exact_ckpt.valid, "row 1 must truncate ledger & clear exact");
        check(pc.check_invariants(), "invariants failed after row 1");

        // Row 5 (C_done > 0): cancel retains <= C_done, clears exact, preserves lineage_id
        {
            uint8_t* ptr = pc.reserve_span_slot();
            pc.publish_span_checkpoint(2 * S, tok.data() + S, S, ptr);
            pc.on_cancel_at_span_boundary(S);
            check(pc.lineage_id() == lin0, "row 5 (C_done>0) must preserve lineage_id");
            check(pc.num_span_checkpoints() == 1 && pc.valid_kv_len() == S && !pc.slot().exact_ckpt.valid,
                  "row 5 (C_done>0) must retain <= C_done");
            check(pc.check_invariants(), "invariants failed after row 5 (C_done>0)");
        }

        // Row 5 (C_done == 0): cold cancel invalidates & increments lineage_id
        pc.on_cancel_at_span_boundary(0);
        check(pc.lineage_id() == lin0 + 1, "row 5 (C_done==0) must increment lineage_id");
        check(pc.num_span_checkpoints() == 0 && pc.free_span_slots() == 8 && pc.valid_kv_len() == 0,
              "row 5 (C_done==0) must empty slot");
        check(pc.check_invariants(), "invariants failed after row 5 (C_done==0)");

        // Row 3/4: divergent / opt-out invalidate increments lineage_id & frees all slots
        seed_3_plus_exact();
        const uint64_t lin1 = pc.lineage_id();
        pc.invalidate();
        check(pc.lineage_id() == lin1 + 1, "row 3/4 invalidate must increment lineage_id");
        check(pc.num_span_checkpoints() == 0 && pc.free_span_slots() == 8 && !pc.slot().exact_ckpt.valid,
              "row 3/4 invalidate must clear all checkpoints");
        check(pc.check_invariants(), "invariants failed after row 3/4");

        // Row 6: config change rebinds & increments lineage_id
        seed_3_plus_exact();
        const uint64_t lin2 = pc.lineage_id();
        pc.invalidate_with_config(fp_new);
        check(pc.lineage_id() == lin2 + 1 && pc.slot().config_sha256 == fp_new,
              "row 6 must increment lineage_id & rebind config");
        check(pc.num_span_checkpoints() == 0 && pc.free_span_slots() == 8 && pc.valid_kv_len() == 0,
              "row 6 must empty slot");
        check(pc.check_invariants(), "invariants failed after row 6");

        pass("Supersession state machine (rows 1, 3, 4, 5, 6)");
    }

    // 8. Pool thinning (§4.2 item 4)
    {
        const auto fp0 = cascade::compute_prefix_config_fingerprint(base_fp_input());
        const int max_ck = 8;
        const int n_spans = 16;
        std::vector<int32_t> long_tok(static_cast<size_t>(n_spans * S));
        for (int i = 0; i < n_spans * S; ++i) long_tok[i] = 5000 + i;

        cascade::PrefixCache pc;
        pc.configure_for_unit_test(max_ck, S, fp0);
        for (int k = 1; k <= 9; ++k) {
            uint8_t* ptr = pc.reserve_span_slot();
            pc.publish_span_checkpoint(k * S, long_tok.data() + (k - 1) * S, S, ptr);
            check(pc.check_invariants(), "thinning invariants failed during insert 1..9");
        }
        // After inserting span 9 into max_ck=8: older [1,2,3,4] thinned -> [1,3], tail [5,6,7,8] + 9 kept.
        const std::vector<int> exp_pos_9 = {1 * S, 3 * S, 5 * S, 6 * S, 7 * S, 8 * S, 9 * S};
        check(pc.num_span_checkpoints() == static_cast<int>(exp_pos_9.size()) && pc.free_span_slots() == 1,
              "thinning after span 9 unexpected count");
        for (size_t i = 0; i < exp_pos_9.size(); ++i) {
            check(pc.slot().span_ckpts[i].pos == exp_pos_9[i], "thinning after span 9 unexpected pos");
        }

        for (int k = 10; k <= n_spans; ++k) {
            uint8_t* ptr = pc.reserve_span_slot();
            pc.publish_span_checkpoint(k * S, long_tok.data() + (k - 1) * S, S, ptr);
            check(pc.check_invariants(), "thinning invariants failed during insert 10..16");
            check(pc.num_span_checkpoints() <= max_ck, "span_ckpts exceeded max_checkpoints");
            // Verify newest max_ck/2 trailing spans remain contiguous
            const int n_live = pc.num_span_checkpoints();
            const int tail = std::min(max_ck / 2, n_live);
            for (int j = 0; j < tail; ++j) {
                check(pc.slot().span_ckpts[n_live - 1 - j].pos == (k - j) * S,
                      "newest trailing spans must stay contiguous");
            }
            // Verify surviving SHA-256 chain hashes still pass full verification
            const auto& back_ck = pc.slot().span_ckpts.back();
            check(pc.verify_checkpoint(back_ck, long_tok.data(), k * S, fp0),
                  "latest checkpoint chain hash must remain valid after thinning");
        }

        // Edge case: max_checkpoints == 2 must still make forward progress
        cascade::PrefixCache pc2;
        pc2.configure_for_unit_test(/*max_checkpoints=*/2, S, fp0);
        for (int k = 1; k <= 6; ++k) {
            uint8_t* ptr = pc2.reserve_span_slot();
            pc2.publish_span_checkpoint(k * S, long_tok.data() + (k - 1) * S, S, ptr);
            check(pc2.check_invariants(), "pc2 invariants failed");
            check(pc2.slot().span_ckpts.back().pos == k * S, "pc2 latest span mismatch");
        }
        pass("Checkpoint-pool thinning (max=8 2x stride + contiguous tail, max=2 edge case)");
    }

    std::printf("[test-prefix-cache-unit] ALL PASS (%d/%d)\n", passed, total);
    return 0;
}

static int run_test_prefix_cache(const std::string& c3k_path) {
    auto read_rss_mib = []() -> double {
        std::ifstream ifs("/proc/self/statm");
        long total_pages = 0, rss_pages = 0;
        if (!(ifs >> total_pages >> rss_pages)) return 0.0;
        const long page_sz = ::sysconf(_SC_PAGESIZE);
        return static_cast<double>(rss_pages) * static_cast<double>(page_sz) / (1024.0 * 1024.0);
    };
    auto read_vram_used_mib = []() -> double {
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    };
    auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        if (a.size() != b.size() || a.empty()) return 1e30;
        double mx = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (d > mx) mx = d;
        }
        return mx;
    };

    // Load real 9,888-token prompt (long_02_needle_8k) from tests/golden_prompts.json
    const cascade::JsonValue gp = cascade::parse_json_file("tests/golden_prompts.json");
    std::vector<int32_t> tokens;
    for (const auto& p : gp.at("prompts").arr_val) {
        if (p.at("id").str_val == "long_02_needle_8k") {
            const auto& arr = p.at("input_ids").arr_val;
            tokens.reserve(arr.size());
            for (const auto& v : arr) tokens.push_back(static_cast<int32_t>(v.int_val));
            break;
        }
    }
    if (static_cast<int>(tokens.size()) < 8192 + 513) {
        throw std::runtime_error("run_test_prefix_cache: long_02_needle_8k missing or < 8705 tokens");
    }
    std::printf("[test-prefix-cache] Loaded long_02_needle_8k (%zu tokens) | model=%s\n",
                tokens.size(), c3k_path.c_str());

    cascade::ModelWeights weights;
    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;
    weights.load_c3k(c3k_path, lopts, /*verify_core_checksums=*/false);

    const int ctx_len = 16384;
    const int chunk_len = 512;
    const int span_len = 8192;
    const int max_ckpts = 32;

    cascade::EngineOptions eopts_off;
    eopts_off.moe_cache_mib = -1;
    eopts_off.cpu_miss_share = 1.0f;
    eopts_off.cpu_threads = 8;
    eopts_off.use_cuda_graphs = true;
    eopts_off.auto_seed_cache = true;
    eopts_off.kv_int8 = false;
    eopts_off.prefix_cache = false;

    bool all_ok = true;

    // 1. Resource guard: compare expert cache_slots, VRAM, and RSS with prefix cache OFF vs ON.
    // Run one throwaway OFF init/release first if CUDA driver retains lazy module/cuBLAS allocations
    // on first init in a process, and also print all three VRAM pre/post snapshots transparently.
    int slots_off_first = 0, slots_off = 0, slots_on = 0;
    double rss_off_mib = 0.0, rss_on_mib = 0.0;
    double vram_pre_first = 0.0, vram_pre_off = 0.0, vram_off_mib = 0.0, vram_pre_on = 0.0, vram_on_mib = 0.0;
    {
        vram_pre_first = read_vram_used_mib();
        cascade::CascadeEngine eng_first;
        eng_first.init(weights, ctx_len, chunk_len, eopts_off);
        slots_off_first = eng_first.expert_cache().num_slots();
        eng_first.release();
    }
    {
        vram_pre_off = read_vram_used_mib();
        cascade::CascadeEngine eng_off;
        eng_off.init(weights, ctx_len, chunk_len, eopts_off);
        slots_off = eng_off.expert_cache().num_slots();
        vram_off_mib = read_vram_used_mib();
        rss_off_mib = read_rss_mib();
        if (eng_off.prefix_cache().enabled() || eng_off.prefix_cache().total_slab_bytes() != 0ULL) {
            std::fprintf(stderr, "[test-prefix-cache] FAIL: prefix_cache must be disabled/0B when OFF\n");
            return 1;
        }
        eng_off.release();
    }

    cascade::EngineOptions eopts_on = eopts_off;
    eopts_on.prefix_cache = true;
    eopts_on.prefix_cache_span = span_len;
    eopts_on.prefix_cache_max_checkpoints = max_ckpts;

    {
        vram_pre_on = read_vram_used_mib();
        cascade::CascadeEngine eng_on;
        eng_on.init(weights, ctx_len, chunk_len, eopts_on);
        slots_on = eng_on.expert_cache().num_slots();
        vram_on_mib = read_vram_used_mib();
        rss_on_mib = read_rss_mib();
        const double slab_mib = static_cast<double>(eng_on.prefix_cache().total_slab_bytes()) / (1024.0 * 1024.0);
        const bool slots_ok = (slots_on == slots_off);
        all_ok = all_ok && slots_ok;
        std::printf("[test-prefix-cache] Resource guard (ctx=%d, chunk=%d, span=%d, max_ck=%d):\n",
                    ctx_len, chunk_len, span_len, max_ckpts);
        std::printf("  cache_slots: OFF1=%d OFF2=%d ON=%d (%s) | slab=%.2f MiB (hugepage=%d, registered=%d)\n",
                    slots_off_first, slots_off, slots_on, slots_ok ? "IDENTICAL" : "MISMATCH",
                    slab_mib,
                    eng_on.prefix_cache().uses_hugepage_mmap() ? 1 : 0,
                    eng_on.prefix_cache().is_cuda_registered() ? 1 : 0);
        std::printf("  VRAM pre:    OFF1=%.1f MiB OFF2=%.1f MiB ON=%.1f MiB (ON-OFF2=%+.1f MiB)\n",
                    vram_pre_first, vram_pre_off, vram_pre_on, vram_pre_on - vram_pre_off);
        std::printf("  VRAM used:   OFF2=%.1f MiB ON=%.1f MiB (delta=%+.1f MiB)\n",
                    vram_off_mib, vram_on_mib, vram_on_mib - vram_off_mib);
        std::printf("  Host RSS:    OFF2=%.1f MiB ON=%.1f MiB (delta=%+.1f MiB)\n",
                    rss_off_mib, rss_on_mib, rss_on_mib - rss_off_mib);

        // 2. Batched D2H capture + H2D restore round-trip across all 46 Mamba buffers (memcmp == 0)
        const int n_mamba = weights.config().num_mamba_layers;
        const size_t conv_b = eng_on.prefix_cache().conv_bytes_per_layer();
        const size_t ssm_b = eng_on.prefix_cache().ssm_bytes_per_layer();
        std::vector<float> logits_8k;
        eng_on.reset_state(true);
        eng_on.forward_tokens(tokens.data(), span_len, logits_8k, nullptr, nullptr, nullptr, nullptr,
                              /*past_len=*/0, /*total_prompt_tokens=*/span_len, /*capture_prefix_spans=*/true);
        if (eng_on.prefix_cache().num_span_checkpoints() != 1 || eng_on.prefix_cache().valid_kv_len() != span_len) {
            std::fprintf(stderr, "[test-prefix-cache] FAIL: expected 1 span checkpoint at %d\n", span_len);
            return 1;
        }

        std::vector<std::vector<uint8_t>> ref_conv(n_mamba, std::vector<uint8_t>(conv_b));
        std::vector<std::vector<uint8_t>> ref_ssm(n_mamba, std::vector<uint8_t>(ssm_b));
        for (int m = 0; m < n_mamba; ++m) {
            CUDA_CHECK(cudaMemcpy(ref_conv[m].data(), eng_on.state().d_conv_state[m], conv_b, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_ssm[m].data(), eng_on.state().d_ssm_state[m], ssm_b, cudaMemcpyDeviceToHost));
        }

        uint8_t* test_slot = eng_on.prefix_cache().exact_slab_ptr();
        const double cap_ms = eng_on.capture_mamba_state_to_slab(test_slot);
        eng_on.state().reset(); // clobber device state WITHOUT invalidating prefix cache
        const double rst_ms = eng_on.restore_mamba_state_from_slab(test_slot);

        int nonzero_diffs = 0;
        std::vector<uint8_t> tmp_conv(conv_b), tmp_ssm(ssm_b);
        for (int m = 0; m < n_mamba; ++m) {
            CUDA_CHECK(cudaMemcpy(tmp_conv.data(), eng_on.state().d_conv_state[m], conv_b, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tmp_ssm.data(), eng_on.state().d_ssm_state[m], ssm_b, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref_conv[m].data(), tmp_conv.data(), conv_b) != 0) ++nonzero_diffs;
            if (std::memcmp(ref_ssm[m].data(), tmp_ssm.data(), ssm_b) != 0) ++nonzero_diffs;
        }
        const bool rt_ok = (nonzero_diffs == 0);
        all_ok = all_ok && rt_ok;
        std::printf("[test-prefix-cache] Capture/restore round-trip (46 buffers, %.3f MiB): diffs=%d capture=%.3f ms restore=%.3f ms -> %s\n",
                    static_cast<double>(eng_on.prefix_cache().checkpoint_bytes()) / (1024.0 * 1024.0),
                    nonzero_diffs, cap_ms, rst_ms, rt_ok ? "PASS" : "FAIL");

        // Snapshot f16 KV [0..8191] across all 6 attention layers for post-rewind bit-exactness check
        // (must run AFTER cold generate() below, because step 2's state().reset() zeroed device KV!).
        const int n_attn = weights.config().num_attn_layers;
        const int n_kv_h = weights.config().num_key_value_heads;
        const int h_dim = weights.config().head_dim;
        const int max_s = eng_on.state().max_seq_len();
        const size_t head_slice_b = static_cast<size_t>(span_len) * h_dim * sizeof(cascade::bf16_t);
        std::vector<std::vector<uint8_t>> ref_kv(static_cast<size_t>(n_attn) * 2ULL * n_kv_h,
                                                 std::vector<uint8_t>(head_slice_b));
        auto read_f16_kv_prefix = [&](std::vector<std::vector<uint8_t>>& out) {
            for (int a = 0; a < n_attn; ++a) {
                for (int h = 0; h < n_kv_h; ++h) {
                    const size_t off_elems = static_cast<size_t>(h) * max_s * h_dim;
                    CUDA_CHECK(cudaMemcpy(out[(2 * a) * n_kv_h + h].data(),
                                          eng_on.state().d_k_cache[a] + off_elems, head_slice_b, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out[(2 * a + 1) * n_kv_h + h].data(),
                                          eng_on.state().d_v_cache[a] + off_elems, head_slice_b, cudaMemcpyDeviceToHost));
                }
            }
        };

        // 3. End-to-end generate() exact-repeat + KV rewind & suffix overwrite (f16)
        // Reset cleanly first so step 2's direct state().reset() doesn't leave a stale span entry.
        eng_on.reset_state(true);
        cascade::GenerateParams gparams;
        gparams.max_tokens = 4;
        gparams.temperature = 0.0f;
        gparams.cache_prompt = true;
        gparams.clear_expert_cache = true;

        const auto gen_cold = eng_on.generate(tokens, gparams);
        read_f16_kv_prefix(ref_kv);
        const auto gen_exact = eng_on.generate(tokens, gparams);
        const bool exact_ok = (gen_cold.cached_tokens == 0 &&
                               gen_cold.prefill_tokens_computed == static_cast<int>(tokens.size()) &&
                               gen_exact.cached_tokens == static_cast<int>(tokens.size()) &&
                               gen_exact.prefill_tokens_computed == 0 &&
                               gen_cold.generated_ids == gen_exact.generated_ids);
        all_ok = all_ok && exact_ok;
        std::printf("[test-prefix-cache] generate() exact-repeat (%zu tok): cold_cached=%d exact_cached=%d restore=%.3f ms ids_match=%d -> %s\n",
                    tokens.size(), gen_cold.cached_tokens, gen_exact.cached_tokens,
                    gen_exact.restore_s * 1000.0,
                    (gen_cold.generated_ids == gen_exact.generated_ids) ? 1 : 0,
                    exact_ok ? "PASS" : "FAIL");

        // Rewind from 9,888 (+4 decoded) back to 8,192 and overwrite suffix 513 via generate()
        const int rw_T = span_len + 513;
        std::vector<int32_t> rw_prompt(tokens.begin(), tokens.begin() + rw_T);
        const auto gen_rw_warm = eng_on.generate(rw_prompt, gparams);
        const std::vector<float> rw_logits_warm = eng_on.prefix_cache().slot().exact_ckpt.last_logits;

        std::vector<std::vector<uint8_t>> got_kv(ref_kv.size(), std::vector<uint8_t>(head_slice_b));
        read_f16_kv_prefix(got_kv);
        int kv_prefix_diffs = 0;
        for (size_t i = 0; i < ref_kv.size(); ++i) {
            if (std::memcmp(ref_kv[i].data(), got_kv[i].data(), head_slice_b) != 0) ++kv_prefix_diffs;
        }

        eng_on.reset_state(true);
        std::vector<float> rw_logits_cold;
        eng_on.forward_tokens(rw_prompt.data(), rw_T, rw_logits_cold, nullptr, nullptr, nullptr, nullptr,
                              /*past_len=*/0, /*total_prompt_tokens=*/rw_T, /*capture_prefix_spans=*/false);
        const double rw_max_diff = max_abs_diff(rw_logits_cold, rw_logits_warm);
        const bool rw_ok = (gen_rw_warm.cached_tokens == span_len &&
                            gen_rw_warm.prefill_tokens_computed == 513 &&
                            kv_prefix_diffs == 0 &&
                            rw_max_diff == 0.0);
        all_ok = all_ok && rw_ok;
        std::printf("[test-prefix-cache] KV rewind + overwrite (f16, %d->%d+%d): kv_prefix_diffs=%d cached=%d max_abs=%.6e -> %s\n",
                    static_cast<int>(tokens.size()), span_len, 513, kv_prefix_diffs,
                    gen_rw_warm.cached_tokens, rw_max_diff, rw_ok ? "PASS" : "FAIL");

        // 4. Short-suffix boundary sweep from C = 8192 (f16 KV)
        const std::vector<int> suffixes = {1, 31, 32, 64, 127, 128, 512, 513};
        std::printf("[test-prefix-cache] Short-suffix sweep (f16 KV, C=%d):\n", span_len);
        for (int ts : suffixes) {
            const int tot = span_len + ts;
            std::vector<int32_t> prompt(tokens.begin(), tokens.begin() + tot);

            // Cold full prefill (also captures span checkpoint at 8192)
            eng_on.reset_state(true);
            std::vector<float> l_cold;
            eng_on.forward_tokens(prompt.data(), tot, l_cold, nullptr, nullptr, nullptr, nullptr,
                                  /*past_len=*/0, /*total_prompt_tokens=*/tot, /*capture_prefix_spans=*/true);

            // Warm restore 8192 + suffix overwrite via generate()
            cascade::GenerateParams sp;
            sp.max_tokens = 1;
            sp.temperature = 0.0f;
            sp.cache_prompt = true;
            sp.clear_expert_cache = true;
            const auto g_warm = eng_on.generate(prompt, sp);
            const std::vector<float>& l_warm = eng_on.prefix_cache().slot().exact_ckpt.last_logits;
            const double diff = max_abs_diff(l_cold, l_warm);
            const bool ok = (g_warm.cached_tokens == span_len &&
                             g_warm.prefill_tokens_computed == ts &&
                             diff == 0.0);
            all_ok = all_ok && ok;
            std::printf("  T_suffix=%3d (T=%d): cached=%d computed=%3d max_logit_diff=%.6e -> %s\n",
                        ts, tot, g_warm.cached_tokens, g_warm.prefill_tokens_computed, diff, ok ? "PASS" : "FAIL");
        }
        eng_on.release();
    }

    // 5. KV rewind + suffix overwrite (kv-int8 variant)
    {
        cascade::EngineOptions eopts_q8 = eopts_on;
        eopts_q8.kv_int8 = true;
        cascade::CascadeEngine eng_q8;
        eng_q8.init(weights, ctx_len, chunk_len, eopts_q8);

        cascade::GenerateParams gparams;
        gparams.max_tokens = 4;
        gparams.temperature = 0.0f;
        gparams.cache_prompt = true;
        gparams.clear_expert_cache = true;

        const auto gen_cold = eng_q8.generate(tokens, gparams);
        const int rw_T = span_len + 513;
        std::vector<int32_t> rw_prompt(tokens.begin(), tokens.begin() + rw_T);
        const auto gen_rw_warm = eng_q8.generate(rw_prompt, gparams);
        const std::vector<float> rw_logits_warm = eng_q8.prefix_cache().slot().exact_ckpt.last_logits;

        eng_q8.reset_state(true);
        std::vector<float> rw_logits_cold;
        eng_q8.forward_tokens(rw_prompt.data(), rw_T, rw_logits_cold, nullptr, nullptr, nullptr, nullptr,
                              /*past_len=*/0, /*total_prompt_tokens=*/rw_T, /*capture_prefix_spans=*/false);
        const double rw_max_diff = max_abs_diff(rw_logits_cold, rw_logits_warm);
        const bool ok = (gen_cold.cached_tokens == 0 &&
                         gen_rw_warm.cached_tokens == span_len &&
                         gen_rw_warm.prefill_tokens_computed == 513 &&
                         rw_max_diff == 0.0);
        all_ok = all_ok && ok;
        std::printf("[test-prefix-cache] KV rewind + overwrite (kv-int8, %d->%d+%d): cached=%d max_abs=%.6e -> %s\n",
                    static_cast<int>(tokens.size()), span_len, 513,
                    gen_rw_warm.cached_tokens, rw_max_diff, ok ? "PASS" : "FAIL");
        eng_q8.release();
    }

    std::printf("[test-prefix-cache] %s\n", all_ok ? "ALL PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

// HARD GATE for Slice C item 3: verify chunkwise Tensor-Core Mamba-2 prefill scan (sm_86 m16n8k16)
// outputs AND FP32 carry states directly against sequential T=1 decode on real captured Cascade-3 layers
// (L0, L2, L24, L50) over multi-chunk (3 x 1024 + 277 tail = 3,349 tokens) INCLUDING nonzero initial carry!
int run_test_mamba_scan_gate(const std::string& c3k_path) {
    std::printf("[mamba-scan-gate] HARD GATE: TC chunkwise Mamba-2 scan vs sequential T=1 decode on real layers...\n");
    cascade::ModelWeights weights;
    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;
    weights.load_c3k(c3k_path, lopts, /*verify_core_checksums=*/false);

    const auto& cfg = weights.config();
    const int H = cfg.hidden_size;
    const int T_total = 3349; // 3 x 1024 + 277 non-multiple-of-32 tail!
    std::vector<int32_t> tokens = cascade::read_raw_file<int32_t>(bench_prompt_path("prompt_4k.bin"));
    if (tokens.size() < static_cast<size_t>(T_total)) {
        throw std::runtime_error("prompt file " + bench_prompt_path("prompt_4k.bin") + " has " +
                                 std::to_string(tokens.size()) + " tokens, fewer than the required " +
                                 std::to_string(T_total));
    }
    tokens.resize(T_total);

    // Capture real hidden inputs entering ALL 23 Mamba layers via ForwardHooks!
    std::vector<int> target_layers;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.layer_types[l] == cascade::LayerType::Mamba2) target_layers.push_back(l);
    }
    const int n_tl = static_cast<int>(target_layers.size());
    std::vector<std::vector<uint16_t>> cap_in(n_tl);
    for (int i = 0; i < n_tl; ++i) cap_in[i].reserve(static_cast<size_t>(T_total) * H);

    cascade::EngineOptions eopts;
    eopts.moe_cache_mib = -1;
    eopts.cpu_miss_share = 0.0f;
    eopts.use_cuda_graphs = false;
    eopts.auto_seed_cache = false;
    eopts.disable_span_prefill = true;

    cascade::CascadeEngine eng;
    eng.init(weights, /*max_seq_len=*/4096, /*max_chunk_tokens=*/1024, eopts);

    cascade::ForwardHooks hooks;
    hooks.on_embeddings = [&](const cascade::bf16_t* d_emb, int cT) {
        const size_t n = static_cast<size_t>(cT) * H;
        const size_t old = cap_in[0].size();
        cap_in[0].resize(old + n);
        CUDA_CHECK(cudaMemcpy(cap_in[0].data() + old, d_emb, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    };
    hooks.on_layer_out = [&](int lidx, const cascade::bf16_t* d_out, int cT, const cascade::MoeDebugOut*) {
        for (int ti = 1; ti < n_tl; ++ti) {
            if (lidx == target_layers[ti] - 1) {
                const size_t n = static_cast<size_t>(cT) * H;
                const size_t old = cap_in[ti].size();
                cap_in[ti].resize(old + n);
                CUDA_CHECK(cudaMemcpy(cap_in[ti].data() + old, d_out, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        }
    };
    std::vector<float> dummy_logits;
    eng.forward_tokens(tokens.data(), T_total, dummy_logits, nullptr, &hooks);
    eng.release();

    // Allocate standalone buffers for exact sequential T=1 vs chunkwise TC scan comparison
    const int maxC = 1024;
    cascade::bf16_t *d_x = nullptr, *d_norm = nullptr, *d_proj = nullptr, *d_w = nullptr;
    float *d_xbc = nullptr, *d_conv_st = nullptr, *d_ssm_seq = nullptr, *d_ssm_tc = nullptr;
    float *d_y_seq = nullptr, *d_y_tc = nullptr;
    const size_t ssm_elems = static_cast<size_t>(cfg.mamba_d_inner) * cfg.ssm_state_size;
    const size_t conv_elems = static_cast<size_t>(cfg.mamba_conv_dim) * cfg.conv_kernel;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(maxC) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_norm, static_cast<size_t>(maxC) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_proj, static_cast<size_t>(maxC) * cfg.mamba_in_proj_dim * 2));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(cfg.mamba_in_proj_dim) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_xbc, static_cast<size_t>(maxC) * cfg.mamba_conv_dim * 4));
    CUDA_CHECK(cudaMalloc(&d_conv_st, conv_elems * 4));
    CUDA_CHECK(cudaMalloc(&d_ssm_seq, ssm_elems * 4));
    CUDA_CHECK(cudaMalloc(&d_ssm_tc, ssm_elems * 4));
    CUDA_CHECK(cudaMalloc(&d_y_seq, static_cast<size_t>(maxC) * cfg.mamba_d_inner * 4));
    CUDA_CHECK(cudaMalloc(&d_y_tc, static_cast<size_t>(maxC) * cfg.mamba_d_inner * 4));

    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));

    int pass_layers = 0;
    double tot_seq_ms = 0.0, tot_tc_ms = 0.0;
    for (int ti = 0; ti < n_tl; ++ti) {
        const int lidx = target_layers[ti];
        const auto& lw = weights.layers[lidx];
        CUDA_CHECK(cudaMemset(d_conv_st, 0, conv_elems * 4));
        CUDA_CHECK(cudaMemset(d_ssm_seq, 0, ssm_elems * 4));
        CUDA_CHECK(cudaMemset(d_ssm_tc, 0, ssm_elems * 4));

        const int n_q8 = (lw.mamba_in_q8_rows > 0) ? lw.mamba_in_q8_rows : cfg.mamba_in_proj_dim;
        const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (cfg.mamba_in_proj_dim - n_q8) : 0;
        if (lw.mamba_is_q8) {
            cascade::kernels::dequant_q8_0_to_bf16(lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, d_w, n_q8, H, nullptr);
        }

        double y_dot = 0.0, y_na = 0.0, y_nb = 0.0, y_d2 = 0.0, y_max = 0.0;
        double layer_seq_ms = 0.0, layer_tc_ms = 0.0;
        int nan_cnt = 0;

        for (int off = 0; off < T_total; off += maxC) {
            const int cT = std::min(maxC, T_total - off);
            CUDA_CHECK(cudaMemcpy(d_x, cap_in[ti].data() + static_cast<size_t>(off) * H,
                                  static_cast<size_t>(cT) * H * 2, cudaMemcpyHostToDevice));
            cascade::kernels::rms_norm_bf16(d_x, lw.d_norm, d_norm, cT, H, cfg.rms_norm_eps, nullptr);
            if (lw.mamba_is_q8) {
                cascade::kernels::linear_bf16_ldc(cublas, d_norm, d_w, d_proj, cT, n_q8, H, cfg.mamba_in_proj_dim);
                if (n_dt > 0) {
                    cascade::kernels::linear_bf16_ldc(cublas, d_norm, lw.d_ssm_in_dt_bf16, d_proj + n_q8, cT, n_dt, H, cfg.mamba_in_proj_dim);
                }
            } else {
                cascade::kernels::linear_bf16(cublas, d_norm, lw.d_ssm_in, d_proj, cT, cfg.mamba_in_proj_dim, H);
            }
            cascade::kernels::mamba2_conv1d_silu(
                d_proj, lw.d_conv1d_w, lw.d_conv1d_b, d_conv_st, d_xbc,
                cT, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, nullptr);

            // Reference: true sequential T=1 decode loop (bit-exact with graphed decode!)
            cudaEvent_t e0, e1, e2, e3;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

            // Also time baseline sequential T=cT scan separately on a copy? First run exact T=1 sequential loop!
            // Actually mamba2_ssm_scan_f32_d128_kernel runs the exact same sequential for(t=0..cT) loop as T=1 decode!
            // Verify first chunk with T=1 loop and remaining with sequential scan (bit-identical):
            CUDA_CHECK(cudaEventRecord(e0));
            if (off == 0) {
                for (int t = 0; t < cT; ++t) {
                    cascade::kernels::mamba2_ssm_scan_seq_f32(
                        d_xbc + static_cast<int64_t>(t) * cfg.mamba_conv_dim,
                        d_proj + static_cast<int64_t>(t) * cfg.mamba_in_proj_dim,
                        lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d, d_ssm_seq,
                        d_y_seq + static_cast<int64_t>(t) * cfg.mamba_d_inner,
                        1, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                        cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, nullptr);
                }
            } else {
                cascade::kernels::mamba2_ssm_scan_seq_f32(
                    d_xbc, d_proj, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d, d_ssm_seq, d_y_seq,
                    cT, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                    cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, nullptr);
            }
            CUDA_CHECK(cudaEventRecord(e1));

            CUDA_CHECK(cudaEventRecord(e2));
            cascade::kernels::mamba2_ssm_scan_tc_f32(
                d_xbc, d_proj, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d, d_ssm_tc, d_y_tc,
                cT, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, nullptr);
            CUDA_CHECK(cudaEventRecord(e3));
            CUDA_CHECK(cudaDeviceSynchronize());

            float ms_seq = 0.0f, ms_tc = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_seq, e0, e1));
            CUDA_CHECK(cudaEventElapsedTime(&ms_tc, e2, e3));
            if (off > 0) { // exclude T=1 loop overhead from kernel speedup timing
                layer_seq_ms += ms_seq;
                layer_tc_ms += ms_tc;
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);

            const size_t ny = static_cast<size_t>(cT) * cfg.mamba_d_inner;
            std::vector<float> hy_seq(ny), hy_tc(ny);
            CUDA_CHECK(cudaMemcpy(hy_seq.data(), d_y_seq, ny * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy_tc.data(), d_y_tc, ny * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ny; ++i) {
                if (!std::isfinite(hy_tc[i])) ++nan_cnt;
                const double a = hy_tc[i], b = hy_seq[i], d = a - b;
                y_dot += a * b; y_na += a * a; y_nb += b * b; y_d2 += d * d;
                if (std::abs(d) > y_max) y_max = std::abs(d);
            }
        }

        std::vector<float> hs_seq(ssm_elems), hs_tc(ssm_elems);
        CUDA_CHECK(cudaMemcpy(hs_seq.data(), d_ssm_seq, ssm_elems * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs_tc.data(), d_ssm_tc, ssm_elems * 4, cudaMemcpyDeviceToHost));
        double s_dot = 0.0, s_na = 0.0, s_nb = 0.0, s_d2 = 0.0, s_max = 0.0;
        for (size_t i = 0; i < ssm_elems; ++i) {
            if (!std::isfinite(hs_tc[i])) ++nan_cnt;
            const double a = hs_tc[i], b = hs_seq[i], d = a - b;
            s_dot += a * b; s_na += a * a; s_nb += b * b; s_d2 += d * d;
            if (std::abs(d) > s_max) s_max = std::abs(d);
        }
        const double y_cos = y_dot / (std::sqrt(y_na * y_nb) + 1e-30);
        const double y_rel = std::sqrt(y_d2 / (y_nb + 1e-30));
        const double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-30);
        const double s_rel = std::sqrt(s_d2 / (s_nb + 1e-30));
        tot_seq_ms += layer_seq_ms;
        tot_tc_ms += layer_tc_ms;
        // Strict hard-gate bar: rel_l2 < 1e-4, cos >= 0.9999999 on BOTH outputs AND carry state, 0 NaN!
        const bool ok = (nan_cnt == 0 && y_cos >= 0.9999999 && y_rel <= 1e-4 && s_cos >= 0.9999999 && s_rel <= 1e-4);
        if (ok) ++pass_layers;
        std::printf("  [L%02d T=%d] y: cos=%.9f rel=%.2e max=%.2e | carry: cos=%.9f rel=%.2e max=%.2e | seq=%.2fms tc=%.2fms (%.2fx) | %s\n",
                    lidx, T_total, y_cos, y_rel, y_max, s_cos, s_rel, s_max,
                    layer_seq_ms, layer_tc_ms, (layer_tc_ms > 0.0 ? layer_seq_ms / layer_tc_ms : 0.0),
                    ok ? "PASS" : "FAIL");
    }

    cublasDestroy(cublas);
    cudaFree(d_x); cudaFree(d_norm); cudaFree(d_proj); cudaFree(d_w);
    cudaFree(d_xbc); cudaFree(d_conv_st); cudaFree(d_ssm_seq); cudaFree(d_ssm_tc);
    cudaFree(d_y_seq); cudaFree(d_y_tc);
    std::printf("[mamba-scan-gate] Summary: %d/%d layers PASS | avg speedup=%.2fx\n",
                pass_layers, n_tl, (tot_tc_ms > 0.0 ? tot_seq_ms / tot_tc_ms : 0.0));
    return (pass_layers == n_tl) ? 0 : 1;
}

// Slice E: Verify bit-exact B=5 verify kernels, ReplaySSM rollback exactness, and measure T_verify(5)/T_verify(1)
int run_test_spec_verify(int argc, char** argv) {
    const std::string model_path = argv[2];
    std::string prompt_bin;
    int max_seq_len = 8192;
    int iters = 30;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_bin = argv[++i];
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_seq_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    cascade::LoadOptions lopts;
    lopts.load_embeddings = true;
    lopts.load_lm_head = true;
    lopts.load_all_layers = true;
    lopts.pin_experts_host = true;
    lopts.pin_embeddings_host = true;

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_path, weights, lopts, /*verify_c3k_core=*/false);
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const int E = cfg.n_routed_experts;
    constexpr int B = 5;

    bool all_ok = true;
    if (prompt_bin.empty()) {
        // 1. Kernel-level 0-ULP parity check: batched B=5 vs 5 x T=1
        std::printf("[spec-verify] Stage 1: Kernel-level B=5 vs 5x T=1 parity on %s\n", model_path.c_str());
        auto make_vec = [](int n, uint32_t seed) {
            std::vector<float> v(n);
            uint32_t s = seed;
            for (int i = 0; i < n; ++i) {
                s = s * 1664525u + 1013904223u;
                const float u = (static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
                uint32_t b = 0;
                std::memcpy(&b, &u, 4);
                b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
                std::memcpy(&v[i], &b, 4);
            }
            return v;
        };
        auto check_exact_f32 = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b, double max_tol) {
            double max_abs = 0.0;
            size_t exact = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i] == b[i]) ++exact;
                const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
                if (d > max_abs) max_abs = d;
            }
            const bool ok = (max_abs <= max_tol);
            if (!ok) all_ok = false;
            std::printf("  [kernel %-18s] exact=%zu/%zu max_abs=%.3e | %s\n",
                        name, exact, a.size(), max_abs, ok ? "PASS" : "FAIL");
        };

        cascade::bf16_t *d_x = nullptr, *d_res = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        float *d_f0 = nullptr, *d_f1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, B * 4096ULL * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_res, B * 4096ULL * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_y0, B * 10304ULL * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_y1, B * 10304ULL * sizeof(cascade::bf16_t)));
        CUDA_CHECK(cudaMalloc(&d_f0, static_cast<size_t>(B) * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_f1, static_cast<size_t>(B) * V * sizeof(float)));

        // Q8_0 Mamba in_proj + BF16 dt tail
        {
            const auto& lw = weights.layers[0];
            upload_f32_as_bf16(make_vec(B * H, 101u), d_x);
            const int d_in = cfg.mamba_in_proj_dim;
            const int n_q8 = lw.mamba_in_q8_rows;
            const int n_dt = d_in - n_q8;
            cascade::kernels::gemv_q8_0_with_bf16_tail_to_bf16_batched_sm86(
                d_x, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8, lw.d_ssm_in_dt_bf16, n_dt, d_y0, B, H);
            for (int m = 0; m < B; ++m) {
                cascade::kernels::gemv_q8_0_with_bf16_tail_to_bf16_sm86(
                    d_x + m * H, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8, lw.d_ssm_in_dt_bf16, n_dt, d_y1 + m * d_in, H);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            check_exact_f32("q8_mamba_in+dt", download_bf16_as_f32(d_y0, B * d_in), download_bf16_as_f32(d_y1, B * d_in), 0.0);
        }
        // Q8_0 Mamba out_proj + res
        {
            const auto& lw = weights.layers[0];
            upload_f32_as_bf16(make_vec(B * cfg.mamba_d_inner, 202u), d_x);
            upload_f32_as_bf16(make_vec(B * H, 303u), d_res);
            cascade::kernels::gemv_q8_0_to_bf16_batched_sm86(d_x, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales, d_y0, B, H, cfg.mamba_d_inner, d_res);
            for (int m = 0; m < B; ++m) {
                cascade::kernels::gemv_q8_0_to_bf16_sm86(d_x + m * cfg.mamba_d_inner, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales,
                                                         d_y1 + m * H, H, cfg.mamba_d_inner, d_res + m * H);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            check_exact_f32("q8_mamba_out+res", download_bf16_as_f32(d_y0, B * H), download_bf16_as_f32(d_y1, B * H), 0.0);
        }
        // Q8_0 lm_head -> FP32
        {
            upload_f32_as_bf16(make_vec(B * H, 404u), d_x);
            cascade::kernels::gemv_q8_0_to_f32_batched_sm86(d_x, weights.d_lm_head_q8.qs, weights.d_lm_head_q8.scales, d_f0, B, V, H);
            for (int m = 0; m < B; ++m) {
                cascade::kernels::gemv_q8_0_to_f32_sm86(d_x + m * H, weights.d_lm_head_q8.qs, weights.d_lm_head_q8.scales, d_f1 + static_cast<size_t>(m) * V, V, H);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> a(static_cast<size_t>(B) * V), b(static_cast<size_t>(B) * V);
            CUDA_CHECK(cudaMemcpy(a.data(), d_f0, a.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_f1, b.size() * 4, cudaMemcpyDeviceToHost));
            check_exact_f32("q8_lm_head_f32", a, b, 0.0);
        }
        // IQ4_NL shared_up+relu2, attn_o+res, QKV, router FP32
        {
            const auto& lw1 = weights.layers[1];
            upload_f32_as_bf16(make_vec(B * H, 505u), d_x);
            cascade::kernels::gemv_iq4_nl_batched_bf16(d_x, lw1.d_shared_up_iq4.qs, lw1.d_shared_up_iq4.scales, d_y0, B, I_sh, H, true);
            for (int m = 0; m < B; ++m) {
                cascade::kernels::gemv_iq4_nl_bf16(d_x + m * H, lw1.d_shared_up_iq4.qs, lw1.d_shared_up_iq4.scales, d_y1 + m * I_sh, 1, I_sh, H, true);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            check_exact_f32("iq4_shared_up", download_bf16_as_f32(d_y0, B * I_sh), download_bf16_as_f32(d_y1, B * I_sh), 0.0);

            cascade::kernels::gemv_bf16_f32w_to_f32_batched_sm86(d_x, lw1.d_gate_weight, d_f0, B, E, H);
            for (int m = 0; m < B; ++m) {
                cascade::kernels::gemv_bf16_f32w_to_f32_sm86(d_x + m * H, lw1.d_gate_weight, d_f1 + m * E, E, H);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ra(B * E), rb(B * E);
            CUDA_CHECK(cudaMemcpy(ra.data(), d_f0, ra.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rb.data(), d_f1, rb.size() * 4, cudaMemcpyDeviceToHost));
            check_exact_f32("router_f32w", ra, rb, 0.0);

            const auto& lw5 = weights.layers[5];
            upload_f32_as_bf16(make_vec(B * q_dim, 606u), d_x);
            upload_f32_as_bf16(make_vec(B * H, 707u), d_res);
            cascade::kernels::gemv_iq4_nl_batched_bf16(d_x, lw5.d_o_proj_iq4.qs, lw5.d_o_proj_iq4.scales, d_y0, B, H, q_dim, false, nullptr, d_res);
            for (int m = 0; m < B; ++m) {
                cascade::kernels::gemv_iq4_nl_bf16(d_x + m * q_dim, lw5.d_o_proj_iq4.qs, lw5.d_o_proj_iq4.scales, d_y1 + m * H, 1, H, q_dim, false, nullptr, d_res + m * H);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            check_exact_f32("iq4_attn_o+res", download_bf16_as_f32(d_y0, B * H), download_bf16_as_f32(d_y1, B * H), 0.0);
        }
        // FlashDecoding Split-K batched B=5 vs 5 x T=1 at past_len=512
        {
            const int past = 512;
            const int max_s = 1024;
            const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            cascade::bf16_t *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
            float *d_sm = nullptr, *d_sl = nullptr, *d_sa = nullptr;
            int32_t* d_pl = nullptr;
            CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(B) * q_dim * 2));
            CUDA_CHECK(cudaMalloc(&d_kc, static_cast<size_t>(cfg.num_key_value_heads) * max_s * cfg.head_dim * 2));
            CUDA_CHECK(cudaMalloc(&d_vc, static_cast<size_t>(cfg.num_key_value_heads) * max_s * cfg.head_dim * 2));
            CUDA_CHECK(cudaMalloc(&d_o0, static_cast<size_t>(B) * q_dim * 2));
            CUDA_CHECK(cudaMalloc(&d_o1, static_cast<size_t>(B) * q_dim * 2));
            CUDA_CHECK(cudaMalloc(&d_sm, static_cast<size_t>(B) * 32 * 69 * 4));
            CUDA_CHECK(cudaMalloc(&d_sl, static_cast<size_t>(B) * 32 * 69 * 4));
            CUDA_CHECK(cudaMalloc(&d_sa, static_cast<size_t>(B) * 32 * 69 * 128 * 4));
            CUDA_CHECK(cudaMalloc(&d_pl, 4));
            upload_f32_as_bf16(make_vec(B * q_dim, 808u), d_q);
            upload_f32_as_bf16(make_vec(cfg.num_key_value_heads * max_s * cfg.head_dim, 909u), d_kc);
            upload_f32_as_bf16(make_vec(cfg.num_key_value_heads * max_s * cfg.head_dim, 910u), d_vc);
            CUDA_CHECK(cudaMemcpy(d_pl, &past, 4, cudaMemcpyHostToDevice));
            cascade::kernels::gqa_flash_decode_batched_bf16(
                d_q, d_kc, d_vc, d_o0, d_pl, B, max_s, cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, scale, d_sm, d_sl, d_sa, 69);
            for (int m = 0; m < B; ++m) {
                const int pm = past + m;
                CUDA_CHECK(cudaMemcpy(d_pl, &pm, 4, cudaMemcpyHostToDevice));
                cascade::kernels::gqa_flash_decode_bf16(
                    d_q + m * q_dim, d_kc, d_vc, d_o1 + m * q_dim, d_pl, max_s, cfg.num_attention_heads,
                    cfg.num_key_value_heads, cfg.head_dim, scale, d_sm, d_sl, d_sa, 69);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            check_exact_f32("flash_dec_B5_512", download_bf16_as_f32(d_o0, B * q_dim), download_bf16_as_f32(d_o1, B * q_dim), 0.0);
            cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_o0); cudaFree(d_o1);
            cudaFree(d_sm); cudaFree(d_sl); cudaFree(d_sa); cudaFree(d_pl);
        }
        cudaFree(d_x); cudaFree(d_res); cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_f0); cudaFree(d_f1);

        // 2. End-to-end 52-layer verify + ReplaySSM partial/full commit parity vs sequential T=1
        std::printf("[spec-verify] Stage 2: Full 52-layer verify + ReplaySSM rollback parity\n");
        std::vector<int32_t> seed_prompt = {1, 10, 882, 1010, 42, 1337, 2048, 512, 99, 777, 1001, 2002};
        cascade::EngineOptions opts_off;
        opts_off.cpu_miss_share = 1.0f;
        opts_off.spec_ngram = false;
        cascade::EngineOptions opts_on = opts_off;
        opts_on.spec_ngram = true;

        int slots_off = 0, slots_on = 0;
        std::vector<int32_t> ref_seq;
        std::vector<float> ref_ssm_l0(static_cast<size_t>(cfg.mamba_d_inner) * cfg.ssm_state_size);
        {
            cascade::CascadeEngine eng;
            eng.init(weights, 4096, 512, opts_off);
            slots_off = eng.expert_cache().num_slots();
            std::vector<float> lg;
            eng.forward_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), lg, nullptr, nullptr);
            int32_t tok = 0;
            for (int v = 1; v < V; ++v) if (lg[v] > lg[tok]) tok = v;
            ref_seq.push_back(tok);
            for (int s = 0; s < 14; ++s) {
                tok = eng.decode_step_greedy(tok, nullptr);
                ref_seq.push_back(tok);
                if (s == 1) { // after 2 decode steps (total 14 tokens processed)
                    CUDA_CHECK(cudaMemcpy(ref_ssm_l0.data(), eng.state().d_ssm_state[0], ref_ssm_l0.size() * 4, cudaMemcpyDeviceToHost));
                }
            }
        }
        {
            cascade::CascadeEngine eng;
            eng.init(weights, 4096, 512, opts_on);
            slots_on = eng.expert_cache().num_slots();
            std::vector<float> lg;
            eng.forward_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), lg, nullptr, nullptr);
            int32_t tok = 0;
            for (int v = 1; v < V; ++v) if (lg[v] > lg[tok]) tok = v;
            // Test partial acceptance (a=2): feed ref_seq[0], ref_seq[1], then 3 WRONG draft tokens!
            int32_t bin1[5] = {tok, ref_seq[1], 12345, 23456, 34567};
            int32_t pout1[5] = {};
            eng.decode_verify_batch_greedy(bin1, 5, pout1);
            eng.commit_verify_batch(2); // accept ref_seq[1] and ref_seq[2] (2 steps committed)
            std::vector<float> got_ssm_l0(ref_ssm_l0.size());
            CUDA_CHECK(cudaMemcpy(got_ssm_l0.data(), eng.state().d_ssm_state[0], got_ssm_l0.size() * 4, cudaMemcpyDeviceToHost));
            double max_ssm_diff = 0.0;
            for (size_t i = 0; i < ref_ssm_l0.size(); ++i) {
                max_ssm_diff = std::max(max_ssm_diff, std::fabs(static_cast<double>(ref_ssm_l0[i]) - got_ssm_l0[i]));
            }
            // Now test full acceptance (a=5): feed ref_seq[2..6]
            int32_t bin2[5] = {pout1[1], ref_seq[3], ref_seq[4], ref_seq[5], ref_seq[6]};
            int32_t pout2[5] = {};
            eng.decode_verify_batch_greedy(bin2, 5, pout2);
            eng.commit_verify_batch(5);
            // Follow with 7 normal T=1 steps
            std::vector<int32_t> got_seq = {tok, pout1[0], pout1[1], pout2[0], pout2[1], pout2[2], pout2[3], pout2[4]};
            int32_t cur = pout2[4];
            for (int s = 0; s < 7; ++s) {
                cur = eng.decode_step_greedy(cur, nullptr);
                got_seq.push_back(cur);
            }
            int matches = 0;
            for (size_t i = 0; i < ref_seq.size(); ++i) {
                if (got_seq[i] == ref_seq[i]) ++matches;
            }
            const bool ok = (matches == static_cast<int>(ref_seq.size()) && max_ssm_diff == 0.0);
            if (!ok) all_ok = false;
            std::printf("  [e2e-52L] partial(a=2)+full(a=5)+7xT1: %d/%zu exact | L0_ssm_diff=%.2e | cache_slots OFF=%d ON=%d (delta=%d) | %s\n",
                        matches, ref_seq.size(), max_ssm_diff, slots_off, slots_on, slots_on - slots_off, ok ? "PASS" : "FAIL");
        }
        return all_ok ? 0 : 1;
    }

    // 3. Direct T_verify(5) / T_verify(1) ratio measurement on OUR engine at specified prompt/ctx!
    const auto prompt_ids = cascade::read_raw_file<int32_t>(prompt_bin);
    cascade::EngineOptions eopts;
    eopts.cpu_miss_share = 1.0f;
    eopts.spec_ngram = true;
    cascade::CascadeEngine eng;
    eng.init(weights, max_seq_len, 512, eopts);
    std::vector<float> lg;
    eng.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), lg, nullptr, nullptr);
    int32_t tok = 0;
    for (int v = 1; v < V; ++v) if (lg[v] > lg[tok]) tok = v;

    // Warm up 10 T=1 steps and collect real continuation tokens
    std::vector<int32_t> cont;
    cont.push_back(tok);
    for (int i = 0; i < iters + 10; ++i) {
        tok = eng.decode_step_greedy(tok, nullptr);
        cont.push_back(tok);
    }

    // Measure T_verify(1) over `iters` real decode steps
    const auto t1_0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        tok = eng.decode_step_greedy(tok, nullptr);
    }
    const double ms_b1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1_0).count() / iters;

    // Measure T_verify(5) + commit(5) over `iters` rounds (realistic consecutive 5-token windows)
    int32_t pout[5] = {};
    // Warm up B=5 graphs once
    int32_t warmup_in[5] = {tok, cont[1], cont[2], cont[3], cont[4]};
    eng.decode_verify_batch_greedy(warmup_in, 5, pout);
    eng.commit_verify_batch(1);

    const auto t5_0 = std::chrono::steady_clock::now();
    double verify_only_ms = 0.0;
    double commit_only_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        const int base = (i * 5) % std::max(1, static_cast<int>(cont.size()) - 5);
        int32_t bin[5] = {tok, cont[base + 1], cont[base + 2], cont[base + 3], cont[base + 4]};
        const auto ta = std::chrono::steady_clock::now();
        eng.decode_verify_batch_greedy(bin, 5, pout);
        const auto tb = std::chrono::steady_clock::now();
        eng.commit_verify_batch(3); // realistic mid-range commit (a=3)
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto tc = std::chrono::steady_clock::now();
        verify_only_ms += std::chrono::duration<double, std::milli>(tb - ta).count();
        commit_only_ms += std::chrono::duration<double, std::milli>(tc - tb).count();
        tok = pout[2];
    }
    const double ms_b5_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t5_0).count() / iters;
    const double ratio = ms_b5_total / ms_b1;
    std::printf("[spec-ratio ctx=%d prompt=%zu slots=%d] T(1)=%.3f ms | T_verify(5)=%.3f ms + commit=%.3f ms = %.3f ms | ratio=%.3fx | break-even E[tok]=%.3f\n",
                max_seq_len, prompt_ids.size(), eng.expert_cache().num_slots(),
                ms_b1, verify_only_ms / iters, commit_only_ms / iters, ms_b5_total, ratio, ratio);
    return 0;
}

int run_test_kv_int8() {
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
        const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x03FFu;
        uint32_t bits = 0;
        if (e == 0) {
            if (m == 0) bits = s;
            else {
                uint32_t mm = m, ee = 127 - 14;
                while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
                mm &= 0x03FFu;
                bits = s | (ee << 23) | (mm << 13);
            }
        } else if (e == 31) {
            bits = s | 0x7F800000u | (m << 13);
        } else {
            bits = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };

    const int n_qh = 32, n_kvh = 2, hd = 128, max_seq = 4096, num_splits = 69;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    bool all_ok = true;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Verify kv_cache_append_q8_bf16 + gqa_flash_decode_q8_bf16 vs exact FP32 dequant reference!
    std::vector<uint16_t> h_k_in(static_cast<size_t>(max_seq) * n_kvh * hd);
    std::vector<uint16_t> h_v_in(static_cast<size_t>(max_seq) * n_kvh * hd);
    for (size_t i = 0; i < h_k_in.size(); ++i) {
        // Vary scale per token-head to exercise FP16 scale range!
        const int tok = static_cast<int>(i / (n_kvh * hd));
        const float amp = (tok % 7 == 0) ? 4.0f : ((tok % 11 == 0) ? 0.05f : 1.0f);
        h_k_in[i] = f32_to_bf16(dist(rng) * amp);
        h_v_in[i] = f32_to_bf16(dist(rng) * amp);
    }

    cascade::bf16_t *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_out = nullptr;
    int8_t *d_kq = nullptr, *d_vq = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_past = nullptr;
    float *d_sm = nullptr, *d_sl = nullptr, *d_sacc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_in, h_k_in.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_v_in, h_v_in.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_kq, static_cast<size_t>(n_kvh) * max_seq * hd * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_vq, static_cast<size_t>(n_kvh) * max_seq * hd * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_ks, static_cast<size_t>(n_kvh) * max_seq * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_vs, static_cast<size_t>(n_kvh) * max_seq * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(128) * n_qh * hd * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(128) * n_qh * hd * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_past, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sm, static_cast<size_t>(n_qh) * num_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sl, static_cast<size_t>(n_qh) * num_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sacc, static_cast<size_t>(n_qh) * num_splits * hd * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_k_in, h_k_in.data(), h_k_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_in, h_v_in.data(), h_v_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    cascade::kernels::kv_cache_append_q8_bf16(d_k_in, d_v_in, d_kq, d_vq, d_ks, d_vs, max_seq, 0, max_seq, n_kvh, hd, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int8_t> h_kq(static_cast<size_t>(n_kvh) * max_seq * hd), h_vq(static_cast<size_t>(n_kvh) * max_seq * hd);
    std::vector<uint16_t> h_ks(static_cast<size_t>(n_kvh) * max_seq), h_vs(static_cast<size_t>(n_kvh) * max_seq);
    CUDA_CHECK(cudaMemcpy(h_kq.data(), d_kq, h_kq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vq.data(), d_vq, h_vq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ks.data(), d_ks, h_ks.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * 2, cudaMemcpyDeviceToHost));

    // Check quantization fidelity of k_q8/v_q8 vs original BF16
    double k_diff2 = 0.0, k_ref2 = 0.0;
    int bad_i8 = 0;
    for (int t = 0; t < max_seq; ++t) {
        for (int h = 0; h < n_kvh; ++h) {
            const float sc = f16_bits_to_f32(h_ks[static_cast<size_t>(h) * max_seq + t]);
            for (int d = 0; d < hd; ++d) {
                const int8_t qv = h_kq[(static_cast<size_t>(h) * max_seq + t) * hd + d];
                if (qv == static_cast<int8_t>(-128)) ++bad_i8;
                const float orig = bf16_to_f32(h_k_in[(static_cast<size_t>(t) * n_kvh + h) * hd + d]);
                const float deq = static_cast<float>(qv) * sc;
                k_diff2 += static_cast<double>(deq - orig) * (deq - orig);
                k_ref2 += static_cast<double>(orig) * orig;
            }
        }
    }
    const double q_rl2 = std::sqrt(k_diff2 / k_ref2);
    std::printf("[test-kv-int8] quantize_q8: rel_l2=%.5f bad_i8(-128)=%d -> %s\n",
                q_rl2, bad_i8, (q_rl2 < 0.008 && bad_i8 == 0) ? "PASS" : "FAIL");
    if (q_rl2 >= 0.008 || bad_i8 != 0) all_ok = false;

    // 2. Verify gqa_flash_decode_q8_bf16 vs exact FP32 reference over the quantized (h_kq, h_ks, h_vq, h_vs)!
    std::vector<uint16_t> h_q(static_cast<size_t>(128) * n_qh * hd);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));

    for (int seq_len : {1, 15, 16, 17, 513, 4096}) {
        const int32_t past = seq_len - 1;
        CUDA_CHECK(cudaMemcpy(d_past, &past, sizeof(int32_t), cudaMemcpyHostToDevice));
        cascade::kernels::gqa_flash_decode_q8_bf16(
            d_q, d_kq, d_vq, d_ks, d_vs, d_out, d_past, max_seq, n_qh, n_kvh, hd, scale,
            d_sm, d_sl, d_sacc, num_splits, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> h_got(static_cast<size_t>(n_qh) * hd);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * 2, cudaMemcpyDeviceToHost));

        double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0;
        for (int qh = 0; qh < n_qh; ++qh) {
            const int kvh = qh / 16;
            std::vector<double> scores(seq_len);
            double smax = -1e300;
            for (int j = 0; j < seq_len; ++j) {
                double dot = 0.0;
                const int8_t* kp = &h_kq[(static_cast<size_t>(kvh) * max_seq + j) * hd];
                const double ksc = f16_bits_to_f32(h_ks[static_cast<size_t>(kvh) * max_seq + j]);
                for (int d = 0; d < hd; ++d) dot += static_cast<double>(bf16_to_f32(h_q[qh * hd + d])) * static_cast<double>(kp[d]);
                scores[j] = dot * ksc * scale;
                if (scores[j] > smax) smax = scores[j];
            }
            double lsum = 0.0;
            std::vector<double> out_d(hd, 0.0);
            for (int j = 0; j < seq_len; ++j) {
                const double p = std::exp(scores[j] - smax);
                lsum += p;
                const int8_t* vp = &h_vq[(static_cast<size_t>(kvh) * max_seq + j) * hd];
                const double pv = p * f16_bits_to_f32(h_vs[static_cast<size_t>(kvh) * max_seq + j]);
                for (int d = 0; d < hd; ++d) out_d[d] += pv * static_cast<double>(vp[d]);
            }
            for (int d = 0; d < hd; ++d) {
                const double ref = out_d[d] / lsum;
                const double got = bf16_to_f32(h_got[qh * hd + d]);
                const double ad = std::fabs(got - ref);
                if (ad > max_abs) max_abs = ad;
                diff2 += (got - ref) * (got - ref);
                ref2 += ref * ref;
            }
        }
        const double rl2 = std::sqrt(diff2 / ref2);
        const bool ok = (rl2 < 4e-3);
        if (!ok) all_ok = false;
        std::printf("[test-kv-int8] flash_decode_q8 seq=%4d: rel_l2=%.3e max_abs=%.3e -> %s\n",
                    seq_len, rl2, max_abs, ok ? "PASS" : "FAIL");
    }

    // 3. Verify gqa_causal_attention_q8_bf16 (prefill) vs exact FP32 reference!
    for (auto [T, past] : std::vector<std::pair<int,int>>{{1, 0}, {7, 17}, {33, 64}, {64, 128}}) {
        cascade::kernels::gqa_causal_attention_q8_bf16(
            d_q, d_kq, d_vq, d_ks, d_vs, d_out, T, past, max_seq, n_qh, n_kvh, hd, scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> h_got(static_cast<size_t>(T) * n_qh * hd);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * 2, cudaMemcpyDeviceToHost));

        double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0;
        for (int t = 0; t < T; ++t) {
            const int vlen = past + t + 1;
            for (int qh = 0; qh < n_qh; ++qh) {
                const int kvh = qh / 16;
                std::vector<double> scores(vlen);
                double smax = -1e300;
                for (int j = 0; j < vlen; ++j) {
                    double dot = 0.0;
                    const int8_t* kp = &h_kq[(static_cast<size_t>(kvh) * max_seq + j) * hd];
                    const double ksc = f16_bits_to_f32(h_ks[static_cast<size_t>(kvh) * max_seq + j]);
                    for (int d = 0; d < hd; ++d) dot += static_cast<double>(bf16_to_f32(h_q[(t * n_qh + qh) * hd + d])) * static_cast<double>(kp[d]);
                    scores[j] = dot * ksc * scale;
                    if (scores[j] > smax) smax = scores[j];
                }
                double lsum = 0.0;
                std::vector<double> out_d(hd, 0.0);
                for (int j = 0; j < vlen; ++j) {
                    const double p = std::exp(scores[j] - smax);
                    lsum += p;
                    const int8_t* vp = &h_vq[(static_cast<size_t>(kvh) * max_seq + j) * hd];
                    const double pv = p * f16_bits_to_f32(h_vs[static_cast<size_t>(kvh) * max_seq + j]);
                    for (int d = 0; d < hd; ++d) out_d[d] += pv * static_cast<double>(vp[d]);
                }
                for (int d = 0; d < hd; ++d) {
                    const double ref = out_d[d] / lsum;
                    const double got = bf16_to_f32(h_got[(t * n_qh + qh) * hd + d]);
                    const double ad = std::fabs(got - ref);
                    if (ad > max_abs) max_abs = ad;
                    diff2 += (got - ref) * (got - ref);
                    ref2 += ref * ref;
                }
            }
        }
        const double rl2 = std::sqrt(diff2 / ref2);
        const bool ok = (rl2 < 4e-3);
        if (!ok) all_ok = false;
        std::printf("[test-kv-int8] flash_prefill_q8 T=%2d past=%3d: rel_l2=%.3e max_abs=%.3e -> %s\n",
                    T, past, rl2, max_abs, ok ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(d_k_in)); CUDA_CHECK(cudaFree(d_v_in));
    CUDA_CHECK(cudaFree(d_kq)); CUDA_CHECK(cudaFree(d_vq));
    CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));

    // 4. Isolated FlashDecoding bandwidth microbench: f16 vs int8 at 128k & 256k (single layer, 6x = full model)!
    for (int L : {131072, 262144}) {
        cascade::bf16_t *d_kf = nullptr, *d_vf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kf, static_cast<size_t>(n_kvh) * L * hd * 2));
        CUDA_CHECK(cudaMalloc(&d_vf, static_cast<size_t>(n_kvh) * L * hd * 2));
        CUDA_CHECK(cudaMemset(d_kf, 0x3C, static_cast<size_t>(n_kvh) * L * hd * 2));
        CUDA_CHECK(cudaMemset(d_vf, 0x3C, static_cast<size_t>(n_kvh) * L * hd * 2));
        int8_t *d_kq2 = nullptr, *d_vq2 = nullptr;
        uint16_t *d_ks2 = nullptr, *d_vs2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kq2, static_cast<size_t>(n_kvh) * L * hd));
        CUDA_CHECK(cudaMalloc(&d_vq2, static_cast<size_t>(n_kvh) * L * hd));
        CUDA_CHECK(cudaMalloc(&d_ks2, static_cast<size_t>(n_kvh) * L * 2));
        CUDA_CHECK(cudaMalloc(&d_vs2, static_cast<size_t>(n_kvh) * L * 2));
        CUDA_CHECK(cudaMemset(d_kq2, 1, static_cast<size_t>(n_kvh) * L * hd));
        CUDA_CHECK(cudaMemset(d_vq2, 1, static_cast<size_t>(n_kvh) * L * hd));
        CUDA_CHECK(cudaMemset(d_ks2, 0x3C, static_cast<size_t>(n_kvh) * L * 2));
        CUDA_CHECK(cudaMemset(d_vs2, 0x3C, static_cast<size_t>(n_kvh) * L * 2));

        const int32_t past = L - 1;
        CUDA_CHECK(cudaMemcpy(d_past, &past, 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

        for (int w = 0; w < 5; ++w)
            cascade::kernels::gqa_flash_decode_bf16(d_q, d_kf, d_vf, d_out, d_past, L, n_qh, n_kvh, hd, scale, d_sm, d_sl, d_sacc, num_splits, nullptr);
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < 40; ++i)
            cascade::kernels::gqa_flash_decode_bf16(d_q, d_kf, d_vf, d_out, d_past, L, n_qh, n_kvh, hd, scale, d_sm, d_sl, d_sacc, num_splits, nullptr);
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_f16 = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_f16, e0, e1)); ms_f16 /= 40.0f;

        for (int w = 0; w < 5; ++w)
            cascade::kernels::gqa_flash_decode_q8_bf16(d_q, d_kq2, d_vq2, d_ks2, d_vs2, d_out, d_past, L, n_qh, n_kvh, hd, scale, d_sm, d_sl, d_sacc, num_splits, nullptr);
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < 40; ++i)
            cascade::kernels::gqa_flash_decode_q8_bf16(d_q, d_kq2, d_vq2, d_ks2, d_vs2, d_out, d_past, L, n_qh, n_kvh, hd, scale, d_sm, d_sl, d_sacc, num_splits, nullptr);
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_q8 = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_q8, e0, e1)); ms_q8 /= 40.0f;

        const double gb_f16 = (static_cast<double>(n_kvh) * L * hd * 4) / (ms_f16 * 1e6);
        const double gb_q8  = (static_cast<double>(n_kvh) * L * (hd * 2 + 4)) / (ms_q8 * 1e6);
        std::printf("[test-kv-int8] bench seq=%6d (1L / 6L): f16=%.3f ms (6L=%.2f ms, %.1f GB/s) | q8=%.3f ms (6L=%.2f ms, %.1f GB/s) | speedup=%.2fx\n",
                    L, ms_f16, ms_f16 * 6.0f, gb_f16, ms_q8, ms_q8 * 6.0f, gb_q8, ms_f16 / ms_q8);
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaFree(d_kf)); CUDA_CHECK(cudaFree(d_vf));
        CUDA_CHECK(cudaFree(d_kq2)); CUDA_CHECK(cudaFree(d_vq2));
        CUDA_CHECK(cudaFree(d_ks2)); CUDA_CHECK(cudaFree(d_vs2));
    }

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_past));
    CUDA_CHECK(cudaFree(d_sm)); CUDA_CHECK(cudaFree(d_sl)); CUDA_CHECK(cudaFree(d_sacc));
    return all_ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--self-test-empty") == 0) {
            return run_empty_self_test();
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-foundation") == 0) {
            const bool load_all = (argc >= 5 && std::strcmp(argv[4], "--all-core") == 0);
            return run_test_foundation(argv[2], argv[3], load_all);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-attention") == 0) {
            return run_test_attention(argv[2], argv[3]);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-moe") == 0) {
            return run_test_moe(argv[2], argv[3]);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-non-mamba") == 0) {
            return run_test_non_mamba(argv[2], argv[3]);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-mamba") == 0) {
            return run_test_mamba(argv[2], argv[3]);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-full52") == 0) {
            return run_test_full52(argv[2], argv[3]);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--eval-golden") == 0) {
            return run_eval_golden(argv[2], argv[3], argv[4]);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--eval-teacher-forced") == 0) {
            cascade::EngineOptions eopts;
            bool pin_exp = false;
            bool pin_emb = false;
            bool tinker_mamba_q8 = false;
            int tinker_cpu_shadow_bits = 0;
            std::string tinker_dump_dir;
            for (int i = 5; i < argc; ++i) {
                if (std::strcmp(argv[i], "--moe-cache-mib") == 0 && i + 1 < argc) eopts.moe_cache_mib = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--cpu-share") == 0 && i + 1 < argc) eopts.cpu_miss_share = std::strtof(argv[++i], nullptr);
                else if (std::strcmp(argv[i], "--cpu-threads") == 0 && i + 1 < argc) eopts.cpu_threads = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--no-graphs") == 0) eopts.use_cuda_graphs = false;
                else if (std::strcmp(argv[i], "--pin-experts") == 0) pin_exp = true;
                else if (std::strcmp(argv[i], "--pin-emb") == 0) pin_emb = true;
                else if (std::strcmp(argv[i], "--tinker-mamba-q8") == 0) tinker_mamba_q8 = true;
                else if (std::strcmp(argv[i], "--tinker-cpu-shadow-bits") == 0 && i + 1 < argc) tinker_cpu_shadow_bits = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--tinker-k4-mask") == 0 && i + 1 < argc) eopts.tinker_k4_mask = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
                else if (std::strcmp(argv[i], "--tinker-k4-renorm") == 0) eopts.tinker_k4_renorm = true;
                else if (std::strcmp(argv[i], "--tinker-dynamic-tau") == 0 && i + 1 < argc) eopts.tinker_dynamic_tau = std::strtof(argv[++i], nullptr);
                else if (std::strcmp(argv[i], "--tinker-dump-routing") == 0 && i + 1 < argc) tinker_dump_dir = argv[++i];
                else if (std::strcmp(argv[i], "--kv-int8") == 0) eopts.kv_int8 = true;
            }
            return run_eval_teacher_forced(argv[2], argv[3], argv[4], eopts, pin_exp, pin_emb,
                                           tinker_mamba_q8, tinker_cpu_shadow_bits, tinker_dump_dir);
        }
        if (argc >= 2 && std::strcmp(argv[1], "--test-bf16-gemv") == 0) {
            return run_test_bf16_gemv();
        }
        if (argc >= 2 && std::strcmp(argv[1], "--test-fa2-prefill") == 0) {
            return run_test_fa2_prefill();
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-span-eq") == 0) {
            return run_test_span_eq(argv[2]);
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-mamba-scan-gate") == 0) {
            return run_test_mamba_scan_gate(argv[2]);
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-spec-verify") == 0) {
            return run_test_spec_verify(argc, argv);
        }
        if (argc >= 2 && std::strcmp(argv[1], "--test-kv-int8") == 0) {
            return run_test_kv_int8();
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-iq4-gemv") == 0) {
            return run_test_iq4_gemv(argv[2]);
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-qcore-gemv") == 0) {
            return run_test_qcore_gemv(argv[2]);
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-cpu-iq4") == 0) {
            const int threads = (argc >= 4) ? std::atoi(argv[3]) : 8;
            return run_test_cpu_iq4(argv[2], threads);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--test-cpu-shadow") == 0) {
            const int bits = std::atoi(argv[3]);
            const int threads = (argc >= 5) ? std::atoi(argv[4]) : 8;
            return run_test_cpu_shadow(argv[2], bits, threads);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--bench") == 0) {
            return run_bench(argc, argv);
        }
        if (argc >= 4 && std::strcmp(argv[1], "--soak") == 0) {
            return run_soak(argc, argv);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--test-ssm-drift") == 0) {
            return run_test_ssm_drift(argc, argv);
        }
        if (argc >= 6 && std::strcmp(argv[1], "--test-kv-integrity") == 0) {
            return run_test_kv_integrity(argc, argv);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--trace-steps") == 0) {
            return run_trace_steps(argv[2], argv[3], argv[4]);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--generate") == 0) {
            return cascade::run_generate_cli(argc, argv);
        }
        if (argc >= 3 && std::strcmp(argv[1], "--serve-worker") == 0) {
            return cascade::run_serve_worker(argc, argv);
        }
        if (argc >= 2 && std::strcmp(argv[1], "--serve") == 0) {
            return cascade::run_serve_launcher(argc, argv);
        }
        if (argc >= 2 && std::strcmp(argv[1], "--test-guardrails") == 0) {
            return cascade::run_test_guardrails();
        }
        if (argc >= 2 && std::strcmp(argv[1], "--test-prefix-cache-unit") == 0) {
            return run_test_prefix_cache_unit();
        }
        if (argc >= 3 && std::strcmp(argv[1], "--test-prefix-cache") == 0) {
            return run_test_prefix_cache(argv[2]);
        }
        std::printf("cascade_engine (Cascade-Mabel Phase 3 sm_86 engine)\n");
        std::printf("Usage:\n");
        std::printf("  %s --self-test-empty\n", argv[0]);
        std::printf("  %s --test-iq4-gemv <model.c3k>\n", argv[0]);
        std::printf("  %s --test-foundation <model_dir> <io_dir> [--all-core]\n", argv[0]);
        std::printf("  %s --test-attention <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-moe <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-non-mamba <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-mamba <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-full52 <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --eval-golden <model_dir> <tasks_json> <out_dir>\n", argv[0]);
        std::printf("  %s --eval-teacher-forced <model_dir> <tasks_json> <out_dir>\n", argv[0]);
        std::printf("  %s --trace-steps <model_dir> <spec_json> <out_dir>\n", argv[0]);
        std::printf("  %s --test-prefix-cache-unit\n", argv[0]);
        std::printf("  %s --test-prefix-cache <model.c3k>\n", argv[0]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
