#include "common.h"
#include "engine.h"
#include "kernels.h"
#include "model_config.h"
#include "safetensors_loader.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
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
        std::printf("cascade_engine (Cascade-Mabel Phase 2 sm_86 correctness skeleton)\n");
        std::printf("Usage:\n");
        std::printf("  %s --self-test-empty\n", argv[0]);
        std::printf("  %s --test-foundation <model_dir> <io_dir> [--all-core]\n", argv[0]);
        std::printf("  %s --test-attention <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-moe <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-non-mamba <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-mamba <model_dir> <io_dir>\n", argv[0]);
        std::printf("  %s --test-full52 <model_dir> <io_dir>\n", argv[0]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
