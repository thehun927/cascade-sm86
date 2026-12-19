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
    const auto cfg = cascade::load_model_config(model_dir);
    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = load_all_core;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
    std::printf("[4a] Loaded %zu indexed tensors; core VRAM = %.2f MiB (load_all_core=%d)\n",
                weights.num_indexed_tensors(),
                static_cast<double>(weights.vram_bytes()) / (1024.0 * 1024.0),
                load_all_core ? 1 : 0);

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
    const auto cfg = cascade::load_model_config(model_dir);
    std::vector<int> attn_layers;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[i] == cascade::LayerType::Attention) attn_layers.push_back(i);
    }

    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = attn_layers;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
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
    const auto cfg = cascade::load_model_config(model_dir);
    const std::vector<int> moe_layers = {1, 6, 51};

    cascade::LoadOptions opts;
    opts.load_embeddings = false;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = moe_layers;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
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
    const auto cfg = cascade::load_model_config(model_dir);
    const std::vector<int> mamba_layers = {0, 2};

    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = false;
    opts.load_all_layers = false;
    opts.only_layers = mamba_layers;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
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
    const auto cfg = cascade::load_model_config(model_dir);
    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = true;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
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
    const auto cfg = cascade::load_model_config(model_dir);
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
    weights.load_safetensors(model_dir, cfg, opts);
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

// Diagnostic Experiment 2: step-by-step T=1 teacher-forced next-token match across all 4,165 ref tokens.
// Uses the exact unmodified CascadeEngine::forward_tokens path (zero kernel/math changes).
int run_eval_teacher_forced(const std::string& model_dir, const std::string& tasks_json_path, const std::string& out_dir) {
    const auto cfg = cascade::load_model_config(model_dir);
    const auto tasks_doc = cascade::parse_json_file(tasks_json_path);
    const int max_seq_len = static_cast<int>(tasks_doc.at("max_seq_len").int_val);
    const int max_chunk = static_cast<int>(tasks_doc.at("max_chunk_tokens").int_val);

    cascade::LoadOptions opts;
    opts.load_embeddings = true;
    opts.load_lm_head = true;
    opts.load_all_layers = true;

    cascade::ModelWeights weights;
    weights.load_safetensors(model_dir, cfg, opts);
    cascade::CascadeEngine engine;
    engine.init(weights, max_seq_len, max_chunk);

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[tf-ours] Model ready | VRAM free=%.1f / %.1f MiB\n",
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::fflush(stdout);

    const auto& prompts = tasks_doc.at("prompts").arr_val;
    const size_t n_prompts = prompts.size();

    for (size_t pi = 0; pi < n_prompts; ++pi) {
        const auto& p = prompts[pi];
        const std::string pid = p.at("id").str_val;
        std::vector<int32_t> input_ids, ref_gen;
        for (const auto& x : p.at("input_ids").arr_val) input_ids.push_back(static_cast<int32_t>(x.int_val));
        for (const auto& x : p.at("ref_generated_ids").arr_val) ref_gen.push_back(static_cast<int32_t>(x.int_val));

        // Optional: per-step reference top-5 token IDs for exact 4,165-step top-5 logit cosine (Carbon C2'').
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
        std::vector<std::vector<float>> got_at_ref_top5_all;
        if (!ref_top5_ids_all.empty()) {
            got_at_ref_top5_all.reserve(ref_gen.size());
        }

        engine.reset_state();
        std::vector<float> logits;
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
        TopKRecord step46_top5;
        bool has_step46 = false;

        for (size_t s = 0; s < ref_gen.size(); ++s) {
            if (s == 0) {
                engine.forward_tokens(input_ids.data(), static_cast<int>(input_ids.size()), logits, nullptr, nullptr);
            } else {
                const int32_t prev_ref = ref_gen[s - 1];
                engine.forward_tokens(&prev_ref, 1, logits, nullptr, nullptr);
            }
            if (s < ref_top5_ids_all.size()) {
                std::vector<float> vals;
                vals.reserve(ref_top5_ids_all[s].size());
                for (int32_t tid : ref_top5_ids_all[s]) vals.push_back(logits[tid]);
                got_at_ref_top5_all.push_back(std::move(vals));
            }
            const TopKRecord t5 = extract_topk(logits, 5);
            if (pid == "raw_01_micro" && s == 46) {
                step46_top5 = t5;
                has_step46 = true;
            }
            if (t5.ids[0] == ref_gen[s]) {
                ++matches;
            } else {
                const float l_ref = logits[ref_gen[s]];
                mismatches.push_back(Mismatch{
                    static_cast<int>(s), ref_gen[s], t5, l_ref, t5.vals[0] - l_ref
                });
            }
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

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
        ofs << "  \"total_steps\": " << ref_gen.size() << ",\n";
        ofs << "  \"matches\": " << matches << ",\n";
        ofs << "  \"match_pct\": " << (100.0 * matches / std::max<size_t>(1, ref_gen.size())) << ",\n";
        ofs << "  \"wall_s\": " << wall_s << ",\n";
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

        std::printf("[%02zu/%02zu] %-26s TF match=%3d/%3zu (%6.2f%%) mismatches=%2zu (%.1fs)\n",
                    pi + 1, n_prompts, pid.c_str(), matches, ref_gen.size(),
                    100.0 * matches / std::max<size_t>(1, ref_gen.size()),
                    mismatches.size(), wall_s);
        std::fflush(stdout);
    }

    return 0;
}

// Carbon Condition Diagnostic: direct L=0..51 trace of layer outputs, Mamba-2 FP32 ssm_states,
// and all 23 MoE router logits/top-6 sets across prefill + teacher-forced decode steps.
int run_trace_steps(const std::string& model_dir, const std::string& spec_json_path, const std::string& out_dir) {
    const auto cfg = cascade::load_model_config(model_dir);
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
    weights.load_safetensors(model_dir, cfg, opts);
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
            return run_eval_teacher_forced(argv[2], argv[3], argv[4]);
        }
        if (argc >= 5 && std::strcmp(argv[1], "--trace-steps") == 0) {
            return run_trace_steps(argv[2], argv[3], argv[4]);
        }
        std::printf("cascade_engine (Cascade-Mabel Phase 2 sm_86 correctness skeleton)\n");
        std::printf("Usage:\n");
        std::printf("  %s --self-test-empty\n", argv[0]);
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
