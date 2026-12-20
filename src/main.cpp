#include "c3k_format.h"
#include "common.h"
#include "engine.h"
#include "json_min.h"
#include "kernels.h"
#include "model_config.h"
#include "safetensors_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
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
                            const cascade::EngineOptions& eopts = {}, bool pin_experts = false, bool pin_emb = false) {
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

    cascade::ModelWeights weights;
    const auto cfg = load_model_auto(model_dir, weights, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk, eopts);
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
    for (int s = 0; s < n_dec_calls; ++s) {
        next_tok = engine.decode_step_greedy(next_tok, nullptr);
        gen_ids.push_back(next_tok);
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
    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = true;
    opts.load_all_layers = false;
    opts.only_layers = {1, 5, 20, 42};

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

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_y0)); CUDA_CHECK(cudaFree(d_y1));
    CUDA_CHECK(cudaFree(d_w_f32)); CUDA_CHECK(cudaFree(d_x_f32)); CUDA_CHECK(cudaFree(d_y_f32));
    CUDA_CHECK(cudaFree(d_lg0)); CUDA_CHECK(cudaFree(d_lg1));
    CUBLAS_CHECK(cublasDestroy(cublas));
    std::printf("[qcore-gemv] Summary: %d/%d unit checks %s\n", checks, checks, all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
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
            for (int i = 5; i < argc; ++i) {
                if (std::strcmp(argv[i], "--moe-cache-mib") == 0 && i + 1 < argc) eopts.moe_cache_mib = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--cpu-share") == 0 && i + 1 < argc) eopts.cpu_miss_share = std::strtof(argv[++i], nullptr);
                else if (std::strcmp(argv[i], "--cpu-threads") == 0 && i + 1 < argc) eopts.cpu_threads = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--no-graphs") == 0) eopts.use_cuda_graphs = false;
                else if (std::strcmp(argv[i], "--pin-experts") == 0) pin_exp = true;
                else if (std::strcmp(argv[i], "--pin-emb") == 0) pin_emb = true;
            }
            return run_eval_teacher_forced(argv[2], argv[3], argv[4], eopts, pin_exp, pin_emb);
        }
        if (argc >= 2 && std::strcmp(argv[1], "--test-bf16-gemv") == 0) {
            return run_test_bf16_gemv();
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
        if (argc >= 4 && std::strcmp(argv[1], "--bench") == 0) {
            return run_bench(argc, argv);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--trace-steps") == 0) {
            return run_trace_steps(argv[2], argv[3], argv[4]);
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
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
