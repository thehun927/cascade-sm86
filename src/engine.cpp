#include "engine.h"
#include "kernels.h"
#include "memcpy_batch.h"
#include "vmm_arena.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <utility>

namespace cascade {

namespace {

inline double elapsed_ms(const std::chrono::steady_clock::time_point& t0,
                         const std::chrono::steady_clock::time_point& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline double event_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return static_cast<double>(ms);
}

} // namespace

CascadeEngine::~CascadeEngine() {
    release();
}

void CascadeEngine::init(const ModelWeights& weights, int max_seq_len, int max_chunk_tokens,
                         const EngineOptions& opts) {
    release();
    weights_ = &weights;
    opts_ = opts;
    max_chunk_tokens_ = max_chunk_tokens;

    CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
    int prio_lo = 0, prio_hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&d2h_stream_, cudaStreamNonBlocking, prio_hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&h2d_stream_, cudaStreamNonBlocking, prio_lo));
    kernels::init_attention_kernels();
    kernels::init_iq4_q8_kernels();
    kernels::init_mamba_kernels();

    CUBLAS_CHECK(cublasCreate(&cublas_));
    // Enable sm_86 BF16 Tensor Cores (CUBLAS_COMPUTE_32F, strict FP32 accumulation) while still
    // disallowing reduced-precision BF16/FP16 accumulation.
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    CUBLAS_CHECK(cublasSetStream(cublas_, compute_stream_));

    CUDA_CHECK(cudaEventCreateWithFlags(&ev_router_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_d2h_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_w_ready_, cudaEventDisableTiming));
    for (int i = 0; i < 6; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_miss_ready_[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_bypass_done_[i], cudaEventDisableTiming));
        bypass_used_[i] = false;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_buf_ready_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_buf_done_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_bank_done_[i], cudaEventDisableTiming));
        for (int b = 0; b < kSpanBankBatches; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_bank_batch_ready_[i][b], cudaEventDisableTiming));
        }
    }
    for (int i = 0; i < 23; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_eslot_hits_done_[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < kBgPromoEventRing; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_bg_promo_done_[i], cudaEventDisableTiming));
        bg_ev_seq_[i] = 0;
    }
    bg_promo_seq_ = 0;
    n_tok_cpu_misses_ = 0;
    drip_head_ = 0;
    drip_count_ = 0;
    f32_scratch_aliased_ = false;
    n_scratch_slots_ = 0;
    needs_seed_ = true;
    last_seeded_slots_ = 0;
    last_seed_s_ = 0.0;
    CUDA_CHECK(cudaEventCreate(&ev_prof_a_));
    CUDA_CHECK(cudaEventCreate(&ev_prof_b_));

    if (opts_.kv_int8 && opts_.spec_ngram) {
        throw std::runtime_error("CascadeEngine::init: --kv-int8 cannot currently be combined with --spec-ngram");
    }
    state_.allocate(weights_->config(), max_seq_len, opts_.kv_int8);

    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    auto alloc = [&](auto** ptr, size_t count) {
        const size_t nbytes = count * sizeof(**ptr);
        CUDA_CHECK(cudaMalloc(ptr, nbytes));
        workspace_bytes_ += nbytes;
    };
    auto alloc_host = [&](auto** ptr, size_t count) {
        CUDA_CHECK(cudaMallocHost(ptr, count * sizeof(**ptr)));
    };

    // Pinned host control buffers (zero per-token host allocations)
    alloc_host(&h_emb_stage_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc_host(&h_tok_id_pinned_, 1);
    alloc_host(&h_past_len_pinned_, 1);
    alloc_host(&h_argmax_pinned_, 1);
    alloc_host(&h_nonfinite_pinned_, 1);
    *h_nonfinite_pinned_ = 0ULL;
    alloc_host(&h_topk_idx_pinned_, static_cast<size_t>(cfg.num_experts_per_tok));
    alloc_host(&h_topk_w_pinned_, static_cast<size_t>(cfg.num_experts_per_tok));
    alloc_host(&h_sorted_w_pinned_, static_cast<size_t>(cfg.num_experts_per_tok));
    alloc_host(&h_norm_x_pinned_, static_cast<size_t>(H));
    alloc_host(&h_cpu_exp_out_pinned_, static_cast<size_t>(cfg.num_experts_per_tok) * H);
    alloc_host(&h_pf_topk_idx_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc_host(&h_pf_topk_w_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc_host(&h_pf_bucket_tok_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc_host(&h_pf_bucket_w_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);

    // Core workspace buffers
    alloc(&d_token_ids_, static_cast<size_t>(max_chunk_tokens_));
    alloc(&d_past_len_, 1);
    alloc(&d_hidden_a_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_hidden_b_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_norm_buf_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_mixer_out_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_logits_slice_, static_cast<size_t>(32) * cfg.vocab_size);
    alloc(&d_argmax_vals_, 128);
    alloc(&d_argmax_idx_, 128);
    alloc(&d_argmax_out_, 1);
    alloc(&d_nonfinite_count_, 1);
    CUDA_CHECK(cudaMemset(d_nonfinite_count_, 0, sizeof(unsigned long long)));

    alloc(&d_q_, static_cast<size_t>(max_chunk_tokens_) * q_dim);
    alloc(&d_k_, static_cast<size_t>(max_chunk_tokens_) * kv_dim);
    alloc(&d_v_, static_cast<size_t>(max_chunk_tokens_) * kv_dim);
    alloc(&d_attn_out_, static_cast<size_t>(max_chunk_tokens_) * q_dim);
    alloc(&d_attn_split_m_, static_cast<size_t>(cfg.num_attention_heads) * kAttnFlashSplits);
    alloc(&d_attn_split_l_, static_cast<size_t>(cfg.num_attention_heads) * kAttnFlashSplits);
    alloc(&d_attn_split_acc_, static_cast<size_t>(cfg.num_attention_heads) * kAttnFlashSplits * cfg.head_dim);

    // MoE workspace & staging buffers
    alloc(&d_norm_f32_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_router_logits_, static_cast<size_t>(max_chunk_tokens_) * cfg.n_routed_experts);
    alloc(&d_topk_indices_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc(&d_topk_weights_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc(&d_sorted_w_, static_cast<size_t>(cfg.num_experts_per_tok));
    alloc(&d_exp_mid_slots_, static_cast<size_t>(cfg.num_experts_per_tok) * cfg.moe_intermediate_size);
    alloc(&d_exp_slot_out_, static_cast<size_t>(cfg.num_experts_per_tok) * H);
    // Defer prefill-only FP32 scratch allocation so full .c3k models can alias it onto the tail
    // of ExpertCache::d_pool_ (+11..14 decode cache slots at 0 B extra peak VRAM!).
    const bool need_f32_scratch = (weights_->experts_are_iq4() || weights_->has_quantized_core());
    size_t max_w_f32 = 0;
    size_t io_f32_elems = 0;
    if (need_f32_scratch) {
        if (weights_->experts_are_iq4()) {
            alloc(&d_exp_iq4_slab_, 2ULL * weights_->expert_stride_bytes());
        }
        max_w_f32 = weights_->has_quantized_core()
            ? std::max<size_t>({static_cast<size_t>(q_dim) * H,
                                static_cast<size_t>(cfg.moe_shared_expert_intermediate_size) * H,
                                static_cast<size_t>(cfg.moe_intermediate_size) * H,
                                4096ULL * H})
            : static_cast<size_t>(cfg.moe_intermediate_size) * H;
        const size_t max_io_cols = weights_->has_quantized_core()
            ? std::max<size_t>({static_cast<size_t>(H), static_cast<size_t>(q_dim),
                                static_cast<size_t>(cfg.moe_shared_expert_intermediate_size)})
            : static_cast<size_t>(H);
        // Round float counts to multiples of 64 (256 B) so every aliased pointer is 256-byte aligned for cuBLAS
        max_w_f32 = (max_w_f32 + 63ULL) & ~63ULL;
        io_f32_elems = (static_cast<size_t>(max_chunk_tokens_) * max_io_cols + 63ULL) & ~63ULL;
    } else {
        alloc(&d_exp_w_up_, static_cast<size_t>(cfg.moe_intermediate_size) * H);
        alloc(&d_exp_w_down_, static_cast<size_t>(H) * cfg.moe_intermediate_size);
    }
    alloc(&d_exp_in_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_exp_mid_, static_cast<size_t>(max_chunk_tokens_) * cfg.moe_intermediate_size);
    alloc(&d_exp_out_, static_cast<size_t>(max_chunk_tokens_) * H);
    alloc(&d_exp_tok_idx_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc(&d_exp_tok_w_, static_cast<size_t>(max_chunk_tokens_) * cfg.num_experts_per_tok);
    alloc(&d_shared_mid_, static_cast<size_t>(max_chunk_tokens_) * cfg.moe_shared_expert_intermediate_size);
    alloc(&d_shared_out_, static_cast<size_t>(max_chunk_tokens_) * H);

    // Mamba-2 workspace buffers
    alloc(&d_ssm_proj_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_in_proj_dim);
    alloc(&d_ssm_xbc_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_conv_dim);
    alloc(&d_ssm_y_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_d_inner);
    alloc(&d_ssm_normed_, static_cast<size_t>(max_chunk_tokens_) * cfg.mamba_d_inner);

    // Slice E: Lazy speculative verify scratch (ONLY when opts_.spec_ngram == true; 0 B / 0 slots when OFF!)
    if (opts_.spec_ngram) {
        if (max_chunk_tokens_ < kSpecMaxB) {
            throw std::runtime_error("CascadeEngine::init: spec_ngram requires max_chunk_tokens >= 5");
        }
        alloc_host(&h_spec_argmax_pinned_, static_cast<size_t>(kSpecMaxB));
        alloc_host(&h_spec_topk_idx_pinned_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok);
        alloc_host(&h_spec_topk_w_pinned_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok);
        alloc_host(&h_spec_sorted_w_pinned_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok);
        alloc_host(&h_spec_norm_x_pinned_, static_cast<size_t>(kSpecMaxB) * H);
        alloc_host(&h_spec_cpu_exp_out_pinned_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok * H);

        alloc(&d_spec_in_proj_, static_cast<size_t>(cfg.num_mamba_layers) * kSpecMaxB * cfg.mamba_in_proj_dim);
        alloc(&d_spec_attn_split_m_, static_cast<size_t>(kSpecMaxB) * cfg.num_attention_heads * kSpecAttnFlashSplits);
        alloc(&d_spec_attn_split_l_, static_cast<size_t>(kSpecMaxB) * cfg.num_attention_heads * kSpecAttnFlashSplits);
        alloc(&d_spec_attn_split_acc_, static_cast<size_t>(kSpecMaxB) * cfg.num_attention_heads * kSpecAttnFlashSplits * cfg.head_dim);
        alloc(&d_spec_sorted_w_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok);
        alloc(&d_spec_exp_mid_slots_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok * cfg.moe_intermediate_size);
        alloc(&d_spec_exp_slot_out_, static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok * H);
        alloc(&d_spec_argmax_vals_, static_cast<size_t>(kSpecMaxB) * 128);
        alloc(&d_spec_argmax_idx_, static_cast<size_t>(kSpecMaxB) * 128);
        alloc(&d_spec_argmax_out_, static_cast<size_t>(kSpecMaxB));
        CUDA_CHECK(cudaMemset(d_spec_exp_slot_out_, 0,
                              static_cast<size_t>(kSpecMaxB) * cfg.num_experts_per_tok * H * sizeof(bf16_t)));
        spec_scratch_allocated_ = true;
    }

    // Allocate VRAM hot-expert LRFU cache (for full .c3k models) strictly inside <= 7.50 GiB cap
    const bool has_all_layers = (weights_->has_lm_head() &&
                                 static_cast<int>(weights_->layers.size()) == cfg.num_hidden_layers &&
                                 weights_->layers[0].d_norm != nullptr &&
                                 weights_->layers[cfg.num_hidden_layers - 1].d_norm != nullptr);
    if (weights_->experts_are_iq4() && has_all_layers) {
        const size_t slot_b = weights_->expert_stride_bytes();
        const size_t f32_scratch_bytes = (max_w_f32 + 2ULL * io_f32_elems) * sizeof(float);
        const int n_scratch_slots = static_cast<int>((f32_scratch_bytes + slot_b - 1ULL) / slot_b);

        int num_slots = 0;
        if (opts_.moe_cache_mib > 0) {
            num_slots = static_cast<int>((static_cast<size_t>(opts_.moe_cache_mib) * 1024ULL * 1024ULL) / slot_b);
        } else if (opts_.moe_cache_mib < 0) {
            // Step 6c redesign: Auto-fit strictly inside <= 7.50 GiB (7,680 MiB) total VRAM cap.
            // Sizing BEFORE allocating prefill-only FP32 scratch reclaims +11..14 cache slots via tail aliasing!
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const size_t reserve_b = 320ULL * 1024ULL * 1024ULL;
            if (free_b > reserve_b) {
                const size_t avail_b = free_b - reserve_b;
                const size_t gran = VmmPool::query_granularity();
                const size_t aligned_avail = (avail_b / gran) * gran;
                num_slots = static_cast<int>(aligned_avail / slot_b);
            }
        }

        if (num_slots >= 12 + n_scratch_slots) {
            expert_cache_.allocate(cfg.num_moe_layers * cfg.n_routed_experts, num_slots, slot_b);
            f32_scratch_aliased_ = true;
            n_scratch_slots_ = n_scratch_slots;
            float* alias_base = reinterpret_cast<float*>(expert_cache_.slot_ptr(num_slots - n_scratch_slots));
            d_exp_w_f32_ = alias_base;
            d_exp_in_f32_ = d_exp_w_f32_ + max_w_f32;
            d_exp_out_f32_ = d_exp_in_f32_ + io_f32_elems;
        } else {
            // Explicit tiny/disabled cache: allocate dedicated FP32 prefill scratch separately
            alloc(&d_exp_w_f32_, max_w_f32);
            alloc(&d_exp_in_f32_, io_f32_elems);
            alloc(&d_exp_out_f32_, io_f32_elems);
            if (num_slots >= 12) {
                expert_cache_.allocate(cfg.num_moe_layers * cfg.n_routed_experts, num_slots, slot_b);
            }
        }

        if (opts_.cpu_miss_share > 0.0f) {
            if (weights_->cpu_shadow_bits() == 3 || weights_->cpu_shadow_bits() == 2) {
                cpu_pool_.init(opts_.cpu_threads, H, cfg.moe_intermediate_size,
                               weights_->shadow_up_qs_bytes(), weights_->shadow_up_bytes(), weights_->shadow_dn_qs_bytes(),
                               weights_->cpu_shadow_bits());
            } else {
                cpu_pool_.init(opts_.cpu_threads, H, cfg.moe_intermediate_size,
                               weights_->expert_up_qs_bytes(), weights_->expert_up_bytes(), weights_->expert_dn_qs_bytes(),
                               4);
            }
        }
        // Ensure d_exp_slot_out_ starts finite/zeroed for safe K<6 tinker probing
        if (d_exp_slot_out_ != nullptr) {
            CUDA_CHECK(cudaMemset(d_exp_slot_out_, 0, static_cast<size_t>(cfg.num_experts_per_tok) * H * sizeof(bf16_t)));
        }

        if (opts_.use_cuda_graphs) {
            init_decode_graphs();
        }
    } else if (need_f32_scratch) {
        alloc(&d_exp_w_f32_, max_w_f32);
        alloc(&d_exp_in_f32_, io_f32_elems);
        alloc(&d_exp_out_f32_, io_f32_elems);
    }

    reset_decode_stats();

    // Slice P: Lazy prefix-cache slab allocation ONLY when explicitly enabled (0 B host RAM when OFF).
    if (opts_.prefix_cache) {
        if (max_chunk_tokens_ <= 0) {
            throw std::runtime_error("CascadeEngine::init: prefix_cache requires max_chunk_tokens > 0");
        }
        if (opts_.prefix_cache_span < max_chunk_tokens_ ||
            (opts_.prefix_cache_span % max_chunk_tokens_) != 0 ||
            opts_.prefix_cache_span > 32768) {
            throw std::runtime_error("CascadeEngine::init: prefix_cache_span (" +
                                     std::to_string(opts_.prefix_cache_span) +
                                     ") must be a multiple of max_chunk_tokens (" +
                                     std::to_string(max_chunk_tokens_) + ") in [chunk, 32768]");
        }
        if (opts_.prefix_cache_max_checkpoints < 1) {
            throw std::runtime_error("CascadeEngine::init: prefix_cache_max_checkpoints must be >= 1");
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ckpt_ready_, cudaEventDisableTiming));
        prefix_config_sha256_ = build_prefix_config_fingerprint();
        prefix_cache_.allocate(cfg, opts_.prefix_cache_max_checkpoints, opts_.prefix_cache_span,
                               prefix_config_sha256_);
        const size_t n_dma = static_cast<size_t>(cfg.num_mamba_layers) * 2ULL;
        ckpt_dma_dsts_.reserve(n_dma);
        ckpt_dma_srcs_.reserve(n_dma);
        ckpt_dma_lens_.reserve(n_dma);
    }
}

std::array<uint8_t, 32> CascadeEngine::build_prefix_config_fingerprint() const {
    const auto& cfg = weights_->config();
    PrefixConfigFingerprintInput in;
    C3kFingerprintMeta meta;
    if (get_model_c3k_fingerprint_inputs(weights_, meta)) {
        in.has_c3k_meta = true;
        in.model_path = meta.model_path;
        in.c3k_header_bytes = meta.header_bytes;
        in.manifest_sha256 = meta.manifest_sha256;
    }
    in.core_quant_profile = weights_->core_quant_profile();
    in.experts_are_iq4 = weights_->experts_are_iq4();
    in.lm_head_is_q8 = weights_->lm_head_is_q8();
    in.expert_stride_bytes = weights_->expert_stride_bytes();
    in.cpu_shadow_bits = weights_->cpu_shadow_bits();
    in.vocab_size = cfg.vocab_size;
    in.num_hidden_layers = cfg.num_hidden_layers;
    in.max_seq_len = state_.max_seq_len();
    in.max_chunk_tokens = max_chunk_tokens_;
    in.span_tokens = opts_.prefix_cache_span;
    in.kv_int8 = opts_.kv_int8;
    in.tinker_k4_mask = opts_.tinker_k4_mask;
    in.tinker_k4_renorm = opts_.tinker_k4_renorm;
    in.tinker_dynamic_tau = opts_.tinker_dynamic_tau;
    return compute_prefix_config_fingerprint(in);
}

double CascadeEngine::capture_mamba_state_to_slab(uint8_t* h_slab_ptr) {
    if (!prefix_cache_.enabled()) {
        throw std::runtime_error("capture_mamba_state_to_slab: prefix cache not enabled");
    }
    const auto t0 = std::chrono::steady_clock::now();
    prefix_cache_.build_checkpoint_dma_ptrs(h_slab_ptr, state_, /*d2h=*/true,
                                              ckpt_dma_dsts_, ckpt_dma_srcs_, ckpt_dma_lens_);
    CUDA_CHECK(cudaEventRecord(ev_ckpt_ready_, compute_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, ev_ckpt_ready_, 0));
    memcpy_batch_async(ckpt_dma_dsts_.data(), ckpt_dma_srcs_.data(), ckpt_dma_lens_.data(),
                       ckpt_dma_dsts_.size(), cudaMemcpyDeviceToHost, d2h_stream_);
    CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
    return elapsed_ms(t0, std::chrono::steady_clock::now());
}

double CascadeEngine::restore_mamba_state_from_slab(const uint8_t* h_slab_ptr) {
    if (!prefix_cache_.enabled()) {
        throw std::runtime_error("restore_mamba_state_from_slab: prefix cache not enabled");
    }
    const auto t0 = std::chrono::steady_clock::now();
    prefix_cache_.build_checkpoint_dma_ptrs(const_cast<uint8_t*>(h_slab_ptr), state_, /*d2h=*/false,
                                              ckpt_dma_dsts_, ckpt_dma_srcs_, ckpt_dma_lens_);
    memcpy_batch_async(ckpt_dma_dsts_.data(), ckpt_dma_srcs_.data(), ckpt_dma_lens_.data(),
                       ckpt_dma_dsts_.size(), cudaMemcpyHostToDevice, h2d_stream_);
    CUDA_CHECK(cudaStreamSynchronize(h2d_stream_));
    return elapsed_ms(t0, std::chrono::steady_clock::now());
}

bool CascadeEngine::capture_span_checkpoint(int span_end_global, const int32_t* span_tokens_ptr,
                                            int span_len, const std::atomic<bool>* cancel_flag) {
    if (!prefix_cache_.enabled()) return false;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire);
    };
    if (is_cancelled()) return false;

    struct SlotGuard {
        PrefixCache* cache = nullptr;
        uint8_t* ptr = nullptr;
        ~SlotGuard() {
            if (cache != nullptr && ptr != nullptr) {
                cache->return_unused_span_slot(ptr);
            }
        }
    } slot_guard{&prefix_cache_, prefix_cache_.reserve_span_slot()};

    (void)capture_mamba_state_to_slab(slot_guard.ptr);
    if (is_cancelled()) {
        return false; // slot_guard returns unused slab slot without publishing
    }
    prefix_cache_.publish_span_checkpoint(span_end_global, span_tokens_ptr, span_len, slot_guard.ptr);
    slot_guard.ptr = nullptr;
    return true;
}

bool CascadeEngine::capture_exact_checkpoint(const int32_t* full_prompt_ids, int T,
                                             const std::vector<float>& last_logits,
                                             const std::atomic<bool>* cancel_flag) {
    if (!prefix_cache_.enabled() || last_logits.empty()) return false;
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) return false;

    uint8_t* exact_ptr = prefix_cache_.exact_slab_ptr();
    (void)capture_mamba_state_to_slab(exact_ptr);
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) return false;
    prefix_cache_.publish_exact_checkpoint(full_prompt_ids, T, last_logits, exact_ptr);
    return true;
}

bool CascadeEngine::restore_prefix_checkpoint(const MambaCheckpoint& ckpt,
                                              const int32_t* prompt_ids, int T,
                                              const std::array<uint8_t, 32>& cur_fp,
                                              double& out_restore_s) {
    out_restore_s = 0.0;
    if (!prefix_cache_.enabled()) return false;
    if (!prefix_cache_.verify_checkpoint(ckpt, prompt_ids, T, cur_fp)) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Shared non-state housekeeping without calling state_.reset() or invalidating prefix_cache_.
    reset_state_housekeeping(/*clear_expert_cache=*/false);
    const int n_attn = weights_->config().num_attn_layers;
    for (int aslot = 0; aslot < n_attn; ++aslot) {
        state_.set_attn_seq_len(aslot, ckpt.pos);
    }
    (void)restore_mamba_state_from_slab(ckpt.h_slab_ptr);
    out_restore_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void CascadeEngine::reset_state_housekeeping(bool clear_expert_cache) {
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
    CUDA_CHECK(cudaStreamSynchronize(h2d_stream_));
    expert_cache_.reset_prefill_counts();
    expert_cache_.reset_fence_metadata();
    bypass_used_[0] = false;
    bypass_used_[1] = false;
    bg_promo_seq_ = 0;
    std::memset(bg_ev_seq_, 0, sizeof(bg_ev_seq_));
    n_tok_cpu_misses_ = 0;
    drip_head_ = 0;
    drip_count_ = 0;
    last_seeded_slots_ = 0;
    last_seed_s_ = 0.0;
    spec_verify_past_len_ = 0;
    spec_verify_B_ = 0;
    // Lossy CPU shadow misses are not 0-ULP identical to GPU cache hits; force clear.
    if (weights_->cpu_shadow_bits() != 0) clear_expert_cache = true;
    if (clear_expert_cache && expert_cache_.enabled()) {
        expert_cache_.clear();
        needs_seed_ = true;
    } else {
        needs_seed_ = !expert_cache_.has_any_cached();
    }
    cpu_miss_credit_ = 0.0f;
}

void CascadeEngine::reset_state(bool clear_expert_cache) {
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
    CUDA_CHECK(cudaStreamSynchronize(h2d_stream_));
    state_.reset();
    reset_state_housekeeping(clear_expert_cache);
    if (prefix_cache_.enabled()) {
        prefix_cache_.invalidate();
    }
}

void CascadeEngine::reset_decode_stats() {
    stats_ = {};
    expert_cache_.reset_stats();
}

void CascadeEngine::reset_nonfinite_logit_count() {
    if (h_nonfinite_pinned_ != nullptr) {
        *h_nonfinite_pinned_ = 0ULL;
    }
    if (d_nonfinite_count_ != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(d_nonfinite_count_, 0, sizeof(unsigned long long), compute_stream_));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    }
}

uint64_t CascadeEngine::nonfinite_logit_count() const {
    if (d_nonfinite_count_ == nullptr) return 0ULL;
    unsigned long long val = 0ULL;
    CUDA_CHECK(cudaMemcpy(&val, d_nonfinite_count_, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    return static_cast<uint64_t>(val);
}

void CascadeEngine::project_attn_kv_t1(int layer_idx, const bf16_t* d_x_in,
                                       std::vector<uint16_t>& h_k_out, std::vector<uint16_t>& h_v_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
    if (lw.attn_is_iq4) {
        kernels::gemv_iq4_nl_qkv_bf16(
            d_norm_buf_,
            lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_q_, q_dim,
            lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_k_, kv_dim,
            lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_v_, kv_dim,
            H, compute_stream_);
    } else {
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_k_proj, d_k_, kv_dim, H, false, nullptr, compute_stream_);
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_v_proj, d_v_, kv_dim, H, false, nullptr, compute_stream_);
    }
    h_k_out.resize(static_cast<size_t>(kv_dim));
    h_v_out.resize(static_cast<size_t>(kv_dim));
    CUDA_CHECK(cudaMemcpyAsync(h_k_out.data(), d_k_, static_cast<size_t>(kv_dim) * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_v_out.data(), d_v_, static_cast<size_t>(kv_dim) * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

void CascadeEngine::destroy_decode_graphs() {
    for (auto& g : seg_pre_moe_exec_) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    seg_pre_moe_exec_.clear();
    for (auto& g : moe_shared_exec_) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    moe_shared_exec_.clear();
    if (tail_argmax_exec_ != nullptr) {
        cudaGraphExecDestroy(tail_argmax_exec_);
        tail_argmax_exec_ = nullptr;
    }
    if (tail_logits_exec_ != nullptr) {
        cudaGraphExecDestroy(tail_logits_exec_);
        tail_logits_exec_ = nullptr;
    }
    graphs_ready_ = false;
    destroy_spec_graphs();
}

void CascadeEngine::destroy_spec_graphs() {
    for (auto& g : spec_seg_pre_moe_exec_) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    spec_seg_pre_moe_exec_.clear();
    for (auto& g : spec_moe_shared_exec_) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    spec_moe_shared_exec_.clear();
    if (spec_tail_argmax_exec_ != nullptr) {
        cudaGraphExecDestroy(spec_tail_argmax_exec_);
        spec_tail_argmax_exec_ = nullptr;
    }
    for (int i = 0; i < kSpecMaxB; ++i) {
        if (spec_mamba_commit_exec_[i] != nullptr) {
            cudaGraphExecDestroy(spec_mamba_commit_exec_[i]);
            spec_mamba_commit_exec_[i] = nullptr;
        }
    }
    spec_graphs_ready_ = false;
}

void CascadeEngine::init_spec_graphs() {
    destroy_spec_graphs();
    if (!opts_.spec_ngram || !spec_scratch_allocated_) return;

    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int E = cfg.n_routed_experts;
    const int K_top = cfg.num_experts_per_tok;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    constexpr int B = kSpecMaxB;

    spec_seg_pre_moe_exec_.resize(cfg.num_moe_layers, nullptr);
    spec_moe_shared_exec_.resize(cfg.num_moe_layers, nullptr);

    auto capture = [&](auto&& fn) -> cudaGraphExec_t {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeRelaxed));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return exec;
    };

    int seg_start = 0;
    for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
        if (cfg.layer_types[lidx] != LayerType::MoE) continue;
        const int eslot = cfg.layer_type_slot[lidx];

        spec_seg_pre_moe_exec_[eslot] = capture([&]() {
            for (int l = seg_start; l < lidx; ++l) {
                const bf16_t* d_in = (l % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
                bf16_t* d_out = (l % 2 == 0) ? d_hidden_b_ : d_hidden_a_;
                const auto& lw = weights_->layers[l];
                if (lw.type == LayerType::Mamba2) {
                    const int mslot = cfg.layer_type_slot[l];
                    bf16_t* d_ip = d_spec_in_proj_ + static_cast<size_t>(mslot) * B * cfg.mamba_in_proj_dim;
                    kernels::rms_norm_bf16(d_in, lw.d_norm, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
                    if (lw.mamba_is_q8) {
                        const int n_q8 = (lw.mamba_in_q8_rows > 0) ? lw.mamba_in_q8_rows : cfg.mamba_in_proj_dim;
                        const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (cfg.mamba_in_proj_dim - n_q8) : 0;
                        kernels::gemv_q8_0_with_bf16_tail_to_bf16_batched_sm86(
                            d_norm_buf_, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8,
                            lw.d_ssm_in_dt_bf16, n_dt, d_ip, B, H, compute_stream_);
                    } else {
                        kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_ssm_in, d_ip, B, cfg.mamba_in_proj_dim, H, false, nullptr, compute_stream_);
                    }
                    // Strictly READ-ONLY Mamba-2 conv1d & SSM scan (state stays untouched until commit!)
                    kernels::mamba2_conv1d_silu_ro(
                        d_ip, lw.d_conv1d_w, lw.d_conv1d_b,
                        state_.d_conv_state[mslot], d_ssm_xbc_,
                        B, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
                    kernels::mamba2_ssm_scan_seq_ro_f32(
                        d_ssm_xbc_, d_ip, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
                        state_.d_ssm_state[mslot], d_ssm_y_,
                        B, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                        cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
                    kernels::mamba2_gated_group_rmsnorm(
                        d_ssm_y_, d_ip, lw.d_ssm_norm, d_ssm_normed_,
                        B, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.n_groups, cfg.rms_norm_eps, compute_stream_);
                    if (lw.mamba_is_q8) {
                        kernels::gemv_q8_0_to_bf16_batched_sm86(d_ssm_normed_, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales,
                                                                d_out, B, H, cfg.mamba_d_inner, d_in, compute_stream_);
                    } else {
                        kernels::gemv_bf16_batched_sm86(d_ssm_normed_, lw.d_ssm_out, d_out, B, H, cfg.mamba_d_inner, false, d_in, compute_stream_);
                    }
                } else if (lw.type == LayerType::Attention) {
                    const int aslot = cfg.layer_type_slot[l];
                    kernels::rms_norm_bf16(d_in, lw.d_norm, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
                    if (lw.attn_is_iq4) {
                        kernels::gemv_iq4_nl_qkv_batched_bf16(
                            d_norm_buf_,
                            lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_q_, q_dim,
                            lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_k_, kv_dim,
                            lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_v_, kv_dim,
                            B, H, compute_stream_);
                    } else {
                        kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_q_proj, d_q_, B, q_dim, H, false, nullptr, compute_stream_);
                        kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_k_proj, d_k_, B, kv_dim, H, false, nullptr, compute_stream_);
                        kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_v_proj, d_v_, B, kv_dim, H, false, nullptr, compute_stream_);
                    }
                    kernels::kv_cache_append_batched_decode_bf16(
                        d_k_, d_v_, state_.d_k_cache[aslot], state_.d_v_cache[aslot],
                        d_past_len_, B, state_.max_seq_len(), cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
                    kernels::gqa_flash_decode_batched_bf16(
                        d_q_, state_.d_k_cache[aslot], state_.d_v_cache[aslot], d_attn_out_,
                        d_past_len_, B, state_.max_seq_len(),
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, attn_scale,
                        d_spec_attn_split_m_, d_spec_attn_split_l_, d_spec_attn_split_acc_, kSpecAttnFlashSplits, compute_stream_);
                    if (lw.attn_is_iq4) {
                        kernels::gemv_iq4_nl_batched_bf16(d_attn_out_, lw.d_o_proj_iq4.qs, lw.d_o_proj_iq4.scales,
                                                          d_out, B, H, q_dim, false, compute_stream_, d_in);
                    } else {
                        kernels::gemv_bf16_batched_sm86(d_attn_out_, lw.d_o_proj, d_out, B, H, q_dim, false, d_in, compute_stream_);
                    }
                }
            }
            const bf16_t* d_moe_in = (lidx % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
            const auto& mlw = weights_->layers[lidx];
            kernels::rms_norm_bf16(d_moe_in, mlw.d_norm, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
            kernels::gemv_bf16_f32w_to_f32_batched_sm86(d_norm_buf_, mlw.d_gate_weight, d_router_logits_, B, E, H, compute_stream_);
            kernels::moe_router_topk_f32(
                d_router_logits_, mlw.d_e_score_correction_bias, d_topk_indices_, d_topk_weights_,
                B, E, K_top, cfg.routed_scaling_factor, compute_stream_);
        });

        const auto& mlw = weights_->layers[lidx];
        spec_moe_shared_exec_[eslot] = capture([&]() {
            if (mlw.shared_is_iq4) {
                kernels::gemv_iq4_nl_batched_bf16(d_norm_buf_, mlw.d_shared_up_iq4.qs, mlw.d_shared_up_iq4.scales,
                                                  d_shared_mid_, B, I_sh, H, /*fuse_relu2=*/true, compute_stream_);
                kernels::gemv_iq4_nl_batched_bf16(d_shared_mid_, mlw.d_shared_down_iq4.qs, mlw.d_shared_down_iq4.scales,
                                                  d_shared_out_, B, H, I_sh, false, compute_stream_);
            } else {
                kernels::gemv_bf16_batched_sm86(d_norm_buf_, mlw.d_shared_up, d_shared_mid_, B, I_sh, H, /*fuse_relu2=*/true, nullptr, compute_stream_);
                kernels::gemv_bf16_batched_sm86(d_shared_mid_, mlw.d_shared_down, d_shared_out_, B, H, I_sh, false, nullptr, compute_stream_);
            }
        });

        seg_start = lidx + 1;
    }

    spec_tail_argmax_exec_ = capture([&]() {
        kernels::rms_norm_bf16(d_hidden_a_, weights_->d_norm_f, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
        if (weights_->lm_head_is_q8()) {
            kernels::gemv_q8_0_to_f32_batched_sm86(d_norm_buf_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                                   d_logits_slice_, B, cfg.vocab_size, H, compute_stream_);
        } else {
            kernels::gemv_bf16_to_f32_batched_sm86(d_norm_buf_, weights_->d_lm_head, d_logits_slice_, B, cfg.vocab_size, H, compute_stream_);
        }
        kernels::argmax_f32_batched(d_logits_slice_, B, cfg.vocab_size,
                                    d_spec_argmax_vals_, d_spec_argmax_idx_, d_spec_argmax_out_,
                                    compute_stream_, d_nonfinite_count_);
    });

    // Zero-copy ReplaySSM Mamba commit graphs for a in {1, 2, 3, 4, 5} accepted tokens
    for (int a = 1; a <= kSpecMaxB; ++a) {
        spec_mamba_commit_exec_[a - 1] = capture([&]() {
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto& lw = weights_->layers[l];
                if (lw.type != LayerType::Mamba2) continue;
                const int mslot = cfg.layer_type_slot[l];
                const bf16_t* d_ip = d_spec_in_proj_ + static_cast<size_t>(mslot) * B * cfg.mamba_in_proj_dim;
                kernels::mamba2_conv1d_silu(
                    d_ip, lw.d_conv1d_w, lw.d_conv1d_b,
                    state_.d_conv_state[mslot], d_ssm_xbc_,
                    a, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
                kernels::mamba2_ssm_scan_commit_f32(
                    d_ssm_xbc_, d_ip, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
                    state_.d_ssm_state[mslot],
                    a, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                    cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
            }
        });
    }

    spec_graphs_ready_ = true;
}

void CascadeEngine::init_decode_graphs() {
    destroy_decode_graphs();
    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int E = cfg.n_routed_experts;
    const int K_top = cfg.num_experts_per_tok;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

    // Warm up cuBLAS once on compute_stream_ before capture so internal heuristics/handles are initialized
    CUDA_CHECK(cudaMemsetAsync(d_hidden_a_, 0, static_cast<size_t>(H) * sizeof(bf16_t), compute_stream_));
    CUDA_CHECK(cudaMemsetAsync(d_norm_f32_, 0, static_cast<size_t>(H) * sizeof(float), compute_stream_));
    CUDA_CHECK(cudaMemsetAsync(d_past_len_, 0, sizeof(int32_t), compute_stream_));
    if (weights_->layers[0].d_ssm_in != nullptr) {
        kernels::linear_bf16(cublas_, d_hidden_a_, weights_->layers[0].d_ssm_in, d_ssm_proj_, 1, cfg.mamba_in_proj_dim, H);
    } else if (weights_->layers[0].d_ssm_in_dt_bf16 != nullptr) {
        kernels::linear_bf16(cublas_, d_hidden_a_, weights_->layers[0].d_ssm_in_dt_bf16, d_ssm_proj_, 1, cfg.mamba_num_heads, H);
    }
    kernels::linear_f32(cublas_, d_norm_f32_, weights_->layers[1].d_gate_weight, d_router_logits_, 1, E, H);
    if (weights_->lm_head_is_q8()) {
        kernels::gemv_q8_0_to_f32_sm86(d_hidden_a_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                       d_logits_slice_, cfg.vocab_size, H, compute_stream_);
    } else {
        kernels::linear_bf16_to_f32(cublas_, d_hidden_a_, weights_->d_lm_head, d_logits_slice_, 1, cfg.vocab_size, H);
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

    seg_pre_moe_exec_.resize(cfg.num_moe_layers, nullptr);
    moe_shared_exec_.resize(cfg.num_moe_layers, nullptr);

    // Helper to capture compute_stream_ into an instantiated cudaGraphExec_t
    auto capture = [&](auto&& fn) -> cudaGraphExec_t {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeRelaxed));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return exec;
    };

    // Walk all 52 layers; each inter-MoE segment ends right after MoE router+topk!
    int seg_start = 0;
    for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
        if (cfg.layer_types[lidx] != LayerType::MoE) continue;
        const int eslot = cfg.layer_type_slot[lidx];

        // Capture [seg_start .. lidx-1] dense layers + lidx MoE pre-RMSNorm + FP32 router + topk
        seg_pre_moe_exec_[eslot] = capture([&]() {
            for (int l = seg_start; l < lidx; ++l) {
                const bf16_t* d_in = (l % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
                bf16_t* d_out = (l % 2 == 0) ? d_hidden_b_ : d_hidden_a_;
                const auto& lw = weights_->layers[l];
                if (lw.type == LayerType::Mamba2) {
                    const int mslot = cfg.layer_type_slot[l];
                    kernels::rms_norm_bf16(d_in, lw.d_norm, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
                    if (lw.mamba_is_q8) {
                        const int n_q8 = (lw.mamba_in_q8_rows > 0) ? lw.mamba_in_q8_rows : cfg.mamba_in_proj_dim;
                        const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (cfg.mamba_in_proj_dim - n_q8) : 0;
                        kernels::gemv_q8_0_with_bf16_tail_to_bf16_sm86(
                            d_norm_buf_, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8,
                            lw.d_ssm_in_dt_bf16, n_dt, d_ssm_proj_, H, compute_stream_);
                    } else {
                        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_ssm_in, d_ssm_proj_, cfg.mamba_in_proj_dim, H, false, nullptr, compute_stream_);
                    }
                    kernels::mamba2_conv1d_silu(
                        d_ssm_proj_, lw.d_conv1d_w, lw.d_conv1d_b,
                        state_.d_conv_state[mslot], d_ssm_xbc_,
                        1, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
                    kernels::mamba2_ssm_scan_f32(
                        d_ssm_xbc_, d_ssm_proj_, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
                        state_.d_ssm_state[mslot], d_ssm_y_,
                        1, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                        cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
                    kernels::mamba2_gated_group_rmsnorm(
                        d_ssm_y_, d_ssm_proj_, lw.d_ssm_norm, d_ssm_normed_,
                        1, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.n_groups, cfg.rms_norm_eps, compute_stream_);
                    if (lw.mamba_is_q8) {
                        kernels::gemv_q8_0_to_bf16_sm86(d_ssm_normed_, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales,
                                                        d_out, H, cfg.mamba_d_inner, d_in, compute_stream_);
                    } else {
                        kernels::gemv_bf16_sm86(d_ssm_normed_, lw.d_ssm_out, d_out, H, cfg.mamba_d_inner, false, d_in, compute_stream_);
                    }
                } else if (lw.type == LayerType::Attention) {
                    const int aslot = cfg.layer_type_slot[l];
                    kernels::rms_norm_bf16(d_in, lw.d_norm, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
                    if (lw.attn_is_iq4) {
                        kernels::gemv_iq4_nl_qkv_bf16(
                            d_norm_buf_,
                            lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_q_, q_dim,
                            lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_k_, kv_dim,
                            lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_v_, kv_dim,
                            H, compute_stream_);
                    } else {
                        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_q_proj, d_q_, q_dim, H, false, nullptr, compute_stream_);
                        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_k_proj, d_k_, kv_dim, H, false, nullptr, compute_stream_);
                        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_v_proj, d_v_, kv_dim, H, false, nullptr, compute_stream_);
                    }
                    if (opts_.kv_int8) {
                        kernels::kv_cache_append_q8_decode_bf16(
                            d_k_, d_v_,
                            state_.d_k_cache_q8[aslot], state_.d_v_cache_q8[aslot],
                            state_.d_k_scale_q8[aslot], state_.d_v_scale_q8[aslot],
                            d_past_len_, state_.max_seq_len(), cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
                        kernels::gqa_flash_decode_q8_bf16(
                            d_q_,
                            state_.d_k_cache_q8[aslot], state_.d_v_cache_q8[aslot],
                            state_.d_k_scale_q8[aslot], state_.d_v_scale_q8[aslot],
                            d_attn_out_, d_past_len_, state_.max_seq_len(),
                            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, attn_scale,
                            d_attn_split_m_, d_attn_split_l_, d_attn_split_acc_, kAttnFlashSplits, compute_stream_);
                    } else {
                        kernels::kv_cache_append_decode_bf16(
                            d_k_, d_v_, state_.d_k_cache[aslot], state_.d_v_cache[aslot],
                            d_past_len_, state_.max_seq_len(), cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
                        kernels::gqa_flash_decode_bf16(
                            d_q_, state_.d_k_cache[aslot], state_.d_v_cache[aslot], d_attn_out_,
                            d_past_len_, state_.max_seq_len(),
                            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, attn_scale,
                            d_attn_split_m_, d_attn_split_l_, d_attn_split_acc_, kAttnFlashSplits, compute_stream_);
                    }
                    if (lw.attn_is_iq4) {
                        kernels::gemv_iq4_nl_bf16(d_attn_out_, lw.d_o_proj_iq4.qs, lw.d_o_proj_iq4.scales, d_out, 1, H, q_dim, false, compute_stream_, d_in);
                    } else {
                        kernels::gemv_bf16_sm86(d_attn_out_, lw.d_o_proj, d_out, H, q_dim, false, d_in, compute_stream_);
                    }
                }
            }
            // Now layer `lidx` (MoE): pre-RMSNorm + fused FP32 router GEMV + top-6 selection
            const bf16_t* d_moe_in = (lidx % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
            const auto& mlw = weights_->layers[lidx];
            kernels::rms_norm_bf16(d_moe_in, mlw.d_norm, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
            kernels::gemv_bf16_f32w_to_f32_sm86(d_norm_buf_, mlw.d_gate_weight, d_router_logits_, E, H, compute_stream_);
            kernels::moe_router_topk_f32(
                d_router_logits_, mlw.d_e_score_correction_bias, d_topk_indices_, d_topk_weights_,
                1, E, K_top, cfg.routed_scaling_factor, compute_stream_);
        });

        // Capture shared expert for MoE layer `lidx` (fused shared_up+relu2 -> shared_down!)
        const auto& mlw = weights_->layers[lidx];
        moe_shared_exec_[eslot] = capture([&]() {
            if (mlw.shared_is_iq4) {
                kernels::gemv_iq4_nl_bf16(d_norm_buf_, mlw.d_shared_up_iq4.qs, mlw.d_shared_up_iq4.scales,
                                          d_shared_mid_, 1, I_sh, H, /*fuse_relu2=*/true, compute_stream_);
                kernels::gemv_iq4_nl_bf16(d_shared_mid_, mlw.d_shared_down_iq4.qs, mlw.d_shared_down_iq4.scales,
                                          d_shared_out_, 1, H, I_sh, false, compute_stream_);
            } else {
                kernels::gemv_bf16_sm86(d_norm_buf_, mlw.d_shared_up, d_shared_mid_, I_sh, H, /*fuse_relu2=*/true, nullptr, compute_stream_);
                kernels::gemv_bf16_sm86(d_shared_mid_, mlw.d_shared_down, d_shared_out_, H, I_sh, false, nullptr, compute_stream_);
            }
        });

        seg_start = lidx + 1;
    }

    // Final tail graphs: layer 51 is odd (MoE -> writes d_hidden_a_), so norm_f always reads d_hidden_a_!
    tail_argmax_exec_ = capture([&]() {
        kernels::rms_norm_bf16(d_hidden_a_, weights_->d_norm_f, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
        if (weights_->lm_head_is_q8()) {
            kernels::gemv_q8_0_to_f32_sm86(d_norm_buf_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                           d_logits_slice_, cfg.vocab_size, H, compute_stream_);
        } else {
            kernels::gemv_bf16_to_f32_sm86(d_norm_buf_, weights_->d_lm_head, d_logits_slice_, cfg.vocab_size, H, compute_stream_);
        }
        kernels::argmax_f32(d_logits_slice_, cfg.vocab_size, d_argmax_vals_, d_argmax_idx_, d_argmax_out_, compute_stream_, d_nonfinite_count_);
    });
    tail_logits_exec_ = capture([&]() {
        kernels::rms_norm_bf16(d_hidden_a_, weights_->d_norm_f, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
        if (weights_->lm_head_is_q8()) {
            kernels::gemv_q8_0_to_f32_sm86(d_norm_buf_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                           d_logits_slice_, cfg.vocab_size, H, compute_stream_);
        } else {
            kernels::gemv_bf16_to_f32_sm86(d_norm_buf_, weights_->d_lm_head, d_logits_slice_, cfg.vocab_size, H, compute_stream_);
        }
    });

    graphs_ready_ = true;
    if (opts_.spec_ngram && spec_scratch_allocated_) {
        init_spec_graphs();
    }
}

void CascadeEngine::release() {
    if (compute_stream_ != nullptr) cudaStreamSynchronize(compute_stream_);
    if (d2h_stream_ != nullptr) cudaStreamSynchronize(d2h_stream_);
    if (h2d_stream_ != nullptr) cudaStreamSynchronize(h2d_stream_);
    if (ev_ckpt_ready_ != nullptr) {
        cudaEventDestroy(ev_ckpt_ready_);
        ev_ckpt_ready_ = nullptr;
    }
    prefix_cache_.release();
    prefix_config_sha256_ = {};
    ckpt_dma_dsts_.clear();
    ckpt_dma_srcs_.clear();
    ckpt_dma_lens_.clear();
    destroy_decode_graphs();
    cpu_pool_.shutdown();
    if (f32_scratch_aliased_) {
        d_exp_w_f32_ = nullptr;
        d_exp_in_f32_ = nullptr;
        d_exp_out_f32_ = nullptr;
        f32_scratch_aliased_ = false;
        n_scratch_slots_ = 0;
    }
    expert_cache_.release();

    auto free_ptr = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    auto free_host = [](auto*& p) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    };
    free_host(h_emb_stage_);
    free_host(h_tok_id_pinned_);
    free_host(h_past_len_pinned_);
    free_host(h_argmax_pinned_);
    free_host(h_nonfinite_pinned_);
    free_host(h_topk_idx_pinned_);
    free_host(h_topk_w_pinned_);
    free_host(h_sorted_w_pinned_);
    free_host(h_norm_x_pinned_);
    free_host(h_cpu_exp_out_pinned_);
    free_host(h_pf_topk_idx_);
    free_host(h_pf_topk_w_);
    free_host(h_pf_bucket_tok_);
    free_host(h_pf_bucket_w_);
    free_host(h_span_topk_idx_);
    free_host(h_span_topk_w_);
    free_host(h_span_buck_tok_);
    free_host(h_span_buck_w_);
    span_host_cap_ = 0;
    free_host(h_spec_argmax_pinned_);
    free_host(h_spec_topk_idx_pinned_);
    free_host(h_spec_topk_w_pinned_);
    free_host(h_spec_sorted_w_pinned_);
    free_host(h_spec_norm_x_pinned_);
    free_host(h_spec_cpu_exp_out_pinned_);

    free_ptr(d_token_ids_);
    free_ptr(d_past_len_);
    free_ptr(d_hidden_a_);
    free_ptr(d_hidden_b_);
    free_ptr(d_norm_buf_);
    free_ptr(d_mixer_out_);
    free_ptr(d_logits_slice_);
    free_ptr(d_argmax_vals_);
    free_ptr(d_argmax_idx_);
    free_ptr(d_argmax_out_);
    free_ptr(d_nonfinite_count_);
    free_ptr(d_q_);
    free_ptr(d_k_);
    free_ptr(d_v_);
    free_ptr(d_attn_out_);
    free_ptr(d_attn_split_m_);
    free_ptr(d_attn_split_l_);
    free_ptr(d_attn_split_acc_);
    free_ptr(d_norm_f32_);
    free_ptr(d_router_logits_);
    free_ptr(d_topk_indices_);
    free_ptr(d_topk_weights_);
    free_ptr(d_sorted_w_);
    free_ptr(d_exp_mid_slots_);
    free_ptr(d_exp_slot_out_);
    free_ptr(d_exp_w_up_);
    free_ptr(d_exp_w_down_);
    free_ptr(d_exp_iq4_slab_);
    free_ptr(d_exp_w_f32_);
    free_ptr(d_exp_in_f32_);
    free_ptr(d_exp_out_f32_);
    free_ptr(d_exp_in_);
    free_ptr(d_exp_mid_);
    free_ptr(d_exp_out_);
    free_ptr(d_exp_tok_idx_);
    free_ptr(d_exp_tok_w_);
    free_ptr(d_shared_mid_);
    free_ptr(d_shared_out_);
    free_ptr(d_ssm_proj_);
    free_ptr(d_ssm_xbc_);
    free_ptr(d_ssm_y_);
    free_ptr(d_ssm_normed_);
    free_ptr(d_spec_in_proj_);
    free_ptr(d_spec_attn_split_m_);
    free_ptr(d_spec_attn_split_l_);
    free_ptr(d_spec_attn_split_acc_);
    free_ptr(d_spec_sorted_w_);
    free_ptr(d_spec_exp_mid_slots_);
    free_ptr(d_spec_exp_slot_out_);
    free_ptr(d_spec_argmax_vals_);
    free_ptr(d_spec_argmax_idx_);
    free_ptr(d_spec_argmax_out_);
    spec_scratch_allocated_ = false;
    workspace_bytes_ = 0;

    auto destroy_ev = [](cudaEvent_t& e) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
    };
    destroy_ev(ev_router_done_);
    destroy_ev(ev_d2h_done_);
    destroy_ev(ev_w_ready_);
    for (int i = 0; i < 6; ++i) destroy_ev(ev_miss_ready_[i]);
    for (int i = 0; i < 2; ++i) {
        destroy_ev(ev_bypass_done_[i]);
        destroy_ev(ev_pf_buf_ready_[i]);
        destroy_ev(ev_pf_buf_done_[i]);
        destroy_ev(ev_bank_done_[i]);
        for (int b = 0; b < kSpanBankBatches; ++b) {
            destroy_ev(ev_bank_batch_ready_[i][b]);
        }
    }
    for (int i = 0; i < 23; ++i) destroy_ev(ev_eslot_hits_done_[i]);
    for (int i = 0; i < kBgPromoEventRing; ++i) destroy_ev(ev_bg_promo_done_[i]);
    destroy_ev(ev_prof_a_);
    destroy_ev(ev_prof_b_);

    if (cublas_ != nullptr) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (compute_stream_ != nullptr) {
        cudaStreamDestroy(compute_stream_);
        compute_stream_ = nullptr;
    }
    if (d2h_stream_ != nullptr) {
        cudaStreamDestroy(d2h_stream_);
        d2h_stream_ = nullptr;
    }
    if (h2d_stream_ != nullptr) {
        cudaStreamDestroy(h2d_stream_);
        h2d_stream_ = nullptr;
    }
    state_.release();
    weights_ = nullptr;
    max_chunk_tokens_ = 0;
}

void CascadeEngine::forward_embeddings(const int32_t* h_token_ids, int T, bf16_t* d_out) {
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_embeddings: invalid T");
    }
    const int H = weights_->config().hidden_size;
    if (weights_->embeddings_on_host()) {
        if (T == 1) {
            const uint16_t* src = weights_->h_embeddings_pinned + static_cast<size_t>(h_token_ids[0]) * H;
            CUDA_CHECK(cudaMemcpyAsync(d_out, src, static_cast<size_t>(H) * sizeof(bf16_t),
                                       cudaMemcpyHostToDevice, compute_stream_));
        } else {
            for (int t = 0; t < T; ++t) {
                const uint16_t* src = weights_->h_embeddings_pinned + static_cast<size_t>(h_token_ids[t]) * H;
                std::memcpy(h_emb_stage_ + static_cast<size_t>(t) * H, src, static_cast<size_t>(H) * sizeof(uint16_t));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_out, h_emb_stage_, static_cast<size_t>(T) * H * sizeof(bf16_t),
                                       cudaMemcpyHostToDevice, compute_stream_));
        }
        return;
    }
    if (!weights_->d_embeddings) {
        throw std::runtime_error("forward_embeddings: embeddings weight not loaded");
    }
    CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_token_ids, static_cast<size_t>(T) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream_));
    kernels::embedding_lookup_bf16(weights_->d_embeddings, d_token_ids_, d_out, T, H, compute_stream_);
}

void CascadeEngine::launch_iq4_linear_bf16(const bf16_t* d_x, const Iq4DeviceMatrix& w, bf16_t* d_y,
                                           int T, int N, int K, bool fuse_relu2, const bf16_t* residual) {
    if (T == 1) {
        kernels::gemv_iq4_nl_bf16(d_x, w.qs, w.scales, d_y, 1, N, K, fuse_relu2, compute_stream_, residual);
        return;
    }
    bf16_t* d_w_bf16 = reinterpret_cast<bf16_t*>(d_exp_w_f32_);
    kernels::dequant_iq4_nl_to_bf16(w.qs, w.scales, d_w_bf16, N, K, compute_stream_, /*streaming_ldcs=*/true);
    kernels::linear_bf16(cublas_, d_x, d_w_bf16, d_y, T, N, K);
    if (fuse_relu2) {
        kernels::relu2_bf16_inplace(d_y, static_cast<int64_t>(T) * N, compute_stream_);
    } else if (residual != nullptr) {
        kernels::add_residual_bf16(residual, d_y, d_y, static_cast<int64_t>(T) * N, compute_stream_);
    }
}

void CascadeEngine::launch_q8_lm_head_f32(const bf16_t* d_x, float* d_logits, int T) {
    const auto& cfg = weights_->config();
    const int V = cfg.vocab_size;
    const int H = cfg.hidden_size;
    if (T == 1) {
        kernels::gemv_q8_0_to_f32_sm86(d_x, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                       d_logits, V, H, compute_stream_);
        return;
    }
    kernels::cast_bf16_to_f32(d_x, d_exp_in_f32_, static_cast<int64_t>(T) * H, compute_stream_);
    constexpr int kRowTile = 4096;
    const int nb = H / 32;
    for (int row0 = 0; row0 < V; row0 += kRowTile) {
        const int n_tile = std::min(kRowTile, V - row0);
        const int8_t* qs_tile = weights_->d_lm_head_q8.qs + static_cast<size_t>(row0) * H;
        const uint16_t* sc_tile = weights_->d_lm_head_q8.scales + static_cast<size_t>(row0) * nb;
        kernels::dequant_q8_0_to_f32(qs_tile, sc_tile, d_exp_w_f32_, n_tile, H, compute_stream_);
        kernels::linear_f32_ldc(cublas_, d_exp_in_f32_, d_exp_w_f32_, d_logits + row0, T, n_tile, H, V);
    }
}

void CascadeEngine::forward_attention_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    if (lw.type != LayerType::Attention || (!lw.d_q_proj && !lw.attn_is_iq4)) {
        throw std::runtime_error("forward_attention_layer: invalid or unloaded attention layer " + std::to_string(layer_idx));
    }
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_attention_layer: invalid T");
    }

    const int attn_slot = cfg.layer_type_slot[layer_idx];
    const int past_len = state_.attn_seq_len(attn_slot);
    if (past_len + T > state_.max_seq_len()) {
        throw std::runtime_error("forward_attention_layer: KV cache overflow");
    }

    const int H = cfg.hidden_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, T, H, cfg.rms_norm_eps, compute_stream_);
    if (lw.attn_is_iq4) {
        if (T == 1) {
            kernels::gemv_iq4_nl_qkv_bf16(
                d_norm_buf_,
                lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_q_, q_dim,
                lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_k_, kv_dim,
                lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_v_, kv_dim,
                H, compute_stream_);
        } else {
            launch_iq4_linear_bf16(d_norm_buf_, lw.d_q_proj_iq4, d_q_, T, q_dim, H);
            launch_iq4_linear_bf16(d_norm_buf_, lw.d_k_proj_iq4, d_k_, T, kv_dim, H);
            launch_iq4_linear_bf16(d_norm_buf_, lw.d_v_proj_iq4, d_v_, T, kv_dim, H);
        }
    } else if (T == 1) {
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_q_proj, d_q_, q_dim, H, false, nullptr, compute_stream_);
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_k_proj, d_k_, kv_dim, H, false, nullptr, compute_stream_);
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_v_proj, d_v_, kv_dim, H, false, nullptr, compute_stream_);
    } else {
        kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_q_proj, d_q_, T, q_dim, H);
        kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_k_proj, d_k_, T, kv_dim, H);
        kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_v_proj, d_v_, T, kv_dim, H);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    if (opts_.kv_int8) {
        int8_t* k_q8 = state_.d_k_cache_q8[attn_slot];
        int8_t* v_q8 = state_.d_v_cache_q8[attn_slot];
        uint16_t* k_sc = state_.d_k_scale_q8[attn_slot];
        uint16_t* v_sc = state_.d_v_scale_q8[attn_slot];
        kernels::kv_cache_append_q8_bf16(d_k_, d_v_, k_q8, v_q8, k_sc, v_sc,
                                         T, past_len, state_.max_seq_len(),
                                         cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
        if (T == 1) {
            *h_past_len_pinned_ = past_len;
            CUDA_CHECK(cudaMemcpyAsync(d_past_len_, h_past_len_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream_));
            kernels::gqa_flash_decode_q8_bf16(
                d_q_, k_q8, v_q8, k_sc, v_sc, d_attn_out_, d_past_len_, state_.max_seq_len(),
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, scale,
                d_attn_split_m_, d_attn_split_l_, d_attn_split_acc_, kAttnFlashSplits, compute_stream_);
            state_.set_attn_seq_len(attn_slot, past_len + 1);
            if (lw.attn_is_iq4) {
                kernels::gemv_iq4_nl_bf16(d_attn_out_, lw.d_o_proj_iq4.qs, lw.d_o_proj_iq4.scales, d_x_out, 1, H, q_dim, false, compute_stream_, d_x_in);
            } else {
                kernels::gemv_bf16_sm86(d_attn_out_, lw.d_o_proj, d_x_out, H, q_dim, false, d_x_in, compute_stream_);
            }
        } else {
            kernels::gqa_causal_attention_q8_bf16(
                d_q_, k_q8, v_q8, k_sc, v_sc, d_attn_out_, T, past_len, state_.max_seq_len(),
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, scale, compute_stream_);
            state_.set_attn_seq_len(attn_slot, past_len + T);
            if (lw.attn_is_iq4) {
                launch_iq4_linear_bf16(d_attn_out_, lw.d_o_proj_iq4, d_x_out, T, H, q_dim, false, d_x_in);
            } else {
                kernels::linear_bf16(cublas_, d_attn_out_, lw.d_o_proj, d_mixer_out_, T, H, q_dim);
                kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H, compute_stream_);
            }
        }
        return;
    }

    bf16_t* k_cache = state_.d_k_cache[attn_slot];
    bf16_t* v_cache = state_.d_v_cache[attn_slot];
    kernels::kv_cache_append_bf16(d_k_, d_v_, k_cache, v_cache, T, past_len, state_.max_seq_len(),
                                  cfg.num_key_value_heads, cfg.head_dim, compute_stream_);

    if (T == 1) {
        *h_past_len_pinned_ = past_len;
        CUDA_CHECK(cudaMemcpyAsync(d_past_len_, h_past_len_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream_));
        kernels::gqa_flash_decode_bf16(
            d_q_, k_cache, v_cache, d_attn_out_, d_past_len_, state_.max_seq_len(),
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, scale,
            d_attn_split_m_, d_attn_split_l_, d_attn_split_acc_, kAttnFlashSplits, compute_stream_);
        state_.set_attn_seq_len(attn_slot, past_len + 1);
        if (lw.attn_is_iq4) {
            kernels::gemv_iq4_nl_bf16(d_attn_out_, lw.d_o_proj_iq4.qs, lw.d_o_proj_iq4.scales, d_x_out, 1, H, q_dim, false, compute_stream_, d_x_in);
        } else {
            kernels::gemv_bf16_sm86(d_attn_out_, lw.d_o_proj, d_x_out, H, q_dim, false, d_x_in, compute_stream_);
        }
    } else {
        kernels::gqa_causal_attention_bf16(
            d_q_, k_cache, v_cache, d_attn_out_, T, past_len, state_.max_seq_len(),
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, scale, compute_stream_);
        state_.set_attn_seq_len(attn_slot, past_len + T);
        if (lw.attn_is_iq4) {
            launch_iq4_linear_bf16(d_attn_out_, lw.d_o_proj_iq4, d_x_out, T, H, q_dim, false, d_x_in);
        } else {
            kernels::linear_bf16(cublas_, d_attn_out_, lw.d_o_proj, d_mixer_out_, T, H, q_dim);
            kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H, compute_stream_);
        }
    }
}

void CascadeEngine::forward_moe_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out, MoeDebugOut* dbg,
                                      int chunk_offset, int total_prompt_tokens) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    if (lw.type != LayerType::MoE || !lw.d_gate_weight) {
        throw std::runtime_error("forward_moe_layer: invalid or unloaded MoE layer " + std::to_string(layer_idx));
    }
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_moe_layer: invalid T");
    }

    const int H = cfg.hidden_size;
    const int E = cfg.n_routed_experts;
    const int K = cfg.num_experts_per_tok;
    const int I_exp = cfg.moe_intermediate_size;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const int eslot = cfg.layer_type_slot[layer_idx];

    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, T, H, cfg.rms_norm_eps, compute_stream_);
    kernels::cast_bf16_to_f32(d_norm_buf_, d_norm_f32_, static_cast<int64_t>(T) * H, compute_stream_);
    kernels::linear_f32(cublas_, d_norm_f32_, lw.d_gate_weight, d_router_logits_, T, E, H);
    kernels::moe_router_topk_f32(
        d_router_logits_, lw.d_e_score_correction_bias, d_topk_indices_, d_topk_weights_,
        T, E, K, cfg.routed_scaling_factor, compute_stream_);

    // 1. Launch pinned async router D2H + host doorbell BEFORE shared expert projections (upstream 5360eb660 pattern, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all)
    const size_t tk_elems = static_cast<size_t>(T) * K;
    CUDA_CHECK(cudaEventRecord(ev_router_done_, compute_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, ev_router_done_, 0));
    CUDA_CHECK(cudaMemcpyAsync(h_pf_topk_idx_, d_topk_indices_, tk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, d2h_stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_pf_topk_w_, d_topk_weights_, tk_elems * sizeof(float), cudaMemcpyDeviceToHost, d2h_stream_));
    CUDA_CHECK(cudaEventRecord(ev_d2h_done_, d2h_stream_));

    // 2. IMMEDIATELY queue shared expert + mixer zeroing on compute_stream_ while router D2H + CPU bucketing run!
    if (lw.shared_is_iq4) {
        launch_iq4_linear_bf16(d_norm_buf_, lw.d_shared_up_iq4, d_shared_mid_, T, I_sh, H, /*fuse_relu2=*/true);
        launch_iq4_linear_bf16(d_shared_mid_, lw.d_shared_down_iq4, d_shared_out_, T, H, I_sh);
    } else {
        kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_shared_up, d_shared_mid_, T, I_sh, H);
        kernels::relu2_bf16_inplace(d_shared_mid_, static_cast<int64_t>(T) * I_sh, compute_stream_);
        kernels::linear_bf16(cublas_, d_shared_mid_, lw.d_shared_down, d_shared_out_, T, H, I_sh);
    }
    CUDA_CHECK(cudaMemsetAsync(d_mixer_out_, 0, static_cast<size_t>(T) * H * sizeof(bf16_t), compute_stream_));

    // 3. Wait for router D2H on d2h_stream_ (overlapped with shared expert TC GEMMs!)
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_done_));

    if (dbg != nullptr) {
        dbg->router_logits.resize(static_cast<size_t>(T) * E);
        CUDA_CHECK(cudaMemcpyAsync(dbg->router_logits.data(), d_router_logits_,
                                   dbg->router_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, d2h_stream_));
        CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
        dbg->topk_indices.assign(h_pf_topk_idx_, h_pf_topk_idx_ + tk_elems);
        dbg->topk_weights.assign(h_pf_topk_w_, h_pf_topk_w_ + tk_elems);
    }

    if (opts_.tinker_dump_routing) {
        if (tinker_pf_counts_.size() != 2944) tinker_pf_counts_.assign(2944, 0);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                ++tinker_pf_counts_[static_cast<size_t>(eslot) * E + h_pf_topk_idx_[t * K + k]];
            }
        }
    }

    // 4. Two-pass zero-allocation counting sort into flat pinned bucket arrays (ascending expert-ID order 0..127)
    const bool layer_k4 = ((opts_.tinker_k4_mask >> eslot) & 1u) != 0u;
    int exp_cnt[128] = {};
    int exp_off[128] = {};
    int exp_cur[128] = {};
    int total_pairs = 0;

    auto token_k_keep = [&](int t, float& out_renorm) -> int {
        int k_keep = layer_k4 ? 4 : K;
        float sum_all = 0.0f;
        for (int k = 0; k < K; ++k) sum_all += h_pf_topk_w_[t * K + k];
        if (!layer_k4 && opts_.tinker_dynamic_tau > 0.0f && eslot > 0 && sum_all > 0.0f) {
            while (k_keep > 4 && (h_pf_topk_w_[t * K + (k_keep - 1)] / sum_all) < opts_.tinker_dynamic_tau) {
                --k_keep;
            }
        }
        out_renorm = 1.0f;
        if (k_keep < K && opts_.tinker_k4_renorm) {
            float sum_k = 0.0f;
            for (int k = 0; k < k_keep; ++k) sum_k += h_pf_topk_w_[t * K + k];
            if (sum_k > 1e-12f) out_renorm = sum_all / sum_k;
        }
        return k_keep;
    };

    for (int t = 0; t < T; ++t) {
        float dummy_rn = 1.0f;
        const int k_keep = token_k_keep(t, dummy_rn);
        for (int k = 0; k < k_keep; ++k) {
            ++exp_cnt[h_pf_topk_idx_[t * K + k]];
        }
    }
    for (int e = 0; e < E; ++e) {
        exp_off[e] = total_pairs;
        exp_cur[e] = total_pairs;
        total_pairs += exp_cnt[e];
    }
    for (int t = 0; t < T; ++t) {
        float renorm_scale = 1.0f;
        const int k_keep = token_k_keep(t, renorm_scale);
        for (int k = 0; k < k_keep; ++k) {
            const int e = h_pf_topk_idx_[t * K + k];
            const int pos = exp_cur[e]++;
            h_pf_bucket_tok_[pos] = t;
            h_pf_bucket_w_[pos] = h_pf_topk_w_[t * K + k] * renorm_scale;
        }
    }

    // Upload ALL 128 buckets' routing indices & weights in TWO pinned async H2D calls (zero pageable stalls!)
    if (total_pairs > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_exp_tok_idx_, h_pf_bucket_tok_, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, d2h_stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_exp_tok_w_, h_pf_bucket_w_, static_cast<size_t>(total_pairs) * sizeof(float),
                                   cudaMemcpyHostToDevice, d2h_stream_));
        CUDA_CHECK(cudaEventRecord(ev_w_ready_, d2h_stream_));
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_w_ready_, 0));
    }

    const bool use_iq4 = weights_->experts_are_iq4();
    const size_t exp_w_bytes = static_cast<size_t>(I_exp) * H * sizeof(bf16_t);

    if (use_iq4) {
        // Build list of active experts in ascending expert-ID order (0..127)
        int active_es[128];
        int n_act = 0;
        for (int e = 0; e < E; ++e) {
            if (exp_cnt[e] > 0) active_es[n_act++] = e;
        }
        const size_t stride = weights_->expert_stride_bytes();
        uint8_t* pf_buf[2] = {d_exp_iq4_slab_, d_exp_iq4_slab_ + stride};

        // Double-buffered async prefetch on h2d_stream_ overlapping H2D of expert i+1 with compute of expert i
        const uint8_t* cached_ptr[128];
        int uncached_pos[128];
        int n_uncached = 0;
        for (int i = 0; i < n_act; ++i) {
            const int cslot = expert_cache_.peek_slot(eslot * E + active_es[i]);
            cached_ptr[i] = (cslot >= 0) ? expert_cache_.slot_ptr(cslot) : nullptr;
            if (cached_ptr[i] == nullptr) uncached_pos[n_uncached++] = i;
        }

        // Tail-2048 prefill frequency tracking (Step 6c redesign)
        if (opts_.track_prefill_counts && T > 1 && expert_cache_.enabled()) {
            const int tot = (total_prompt_tokens > 0) ? total_prompt_tokens : (chunk_offset + T);
            const int tail_start = std::max(0, tot - 2048);
            const int hot_start = std::max(0, tot - 512);
            if (chunk_offset + T > tail_start) {
                const int t0 = std::max(0, tail_start - chunk_offset);
                for (int t = t0; t < T; ++t) {
                    const uint32_t w = ((chunk_offset + t) >= hot_start) ? 4u : 1u;
                    for (int k = 0; k < K; ++k) {
                        expert_cache_.record_prefill_use(eslot * E + h_pf_topk_idx_[t * K + k], w);
                    }
                }
            }
        }

        // Prime first uncached expert into pf_buf[0]
        if (n_uncached > 0) {
            const int e0 = active_es[uncached_pos[0]];
            CUDA_CHECK(cudaMemcpyAsync(pf_buf[0], lw.h_expert_iq4[e0], stride, cudaMemcpyHostToDevice, h2d_stream_));
            CUDA_CHECK(cudaEventRecord(ev_pf_buf_ready_[0], h2d_stream_));
        }

        bf16_t* d_w_bf16 = reinterpret_cast<bf16_t*>(d_exp_w_f32_);
        int u_idx = 0;
        for (int i = 0; i < n_act; ++i) {
            const int e = active_es[i];
            const int M = exp_cnt[e];
            const int32_t* d_tok_e = d_exp_tok_idx_ + exp_off[e];
            const float* d_w_e = d_exp_tok_w_ + exp_off[e];
            kernels::moe_gather_tokens_bf16(d_norm_buf_, d_tok_e, d_exp_in_, M, H, compute_stream_);

            const uint8_t* d_slab = cached_ptr[i];
            int used_bslot = -1;
            if (d_slab == nullptr) {
                used_bslot = u_idx & 1;
                const int nxt_bslot = used_bslot ^ 1;
                if (u_idx + 1 < n_uncached) {
                    if (u_idx >= 1) {
                        CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_pf_buf_done_[nxt_bslot], 0));
                    }
                    const int e_nxt = active_es[uncached_pos[u_idx + 1]];
                    CUDA_CHECK(cudaMemcpyAsync(pf_buf[nxt_bslot], lw.h_expert_iq4[e_nxt], stride, cudaMemcpyHostToDevice, h2d_stream_));
                    CUDA_CHECK(cudaEventRecord(ev_pf_buf_ready_[nxt_bslot], h2d_stream_));
                }
                CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_pf_buf_ready_[used_bslot], 0));
                d_slab = pf_buf[used_bslot];
                ++u_idx;
            }

            const uint8_t* d_up_qs = d_slab;
            const uint16_t* d_up_sc = reinterpret_cast<const uint16_t*>(d_slab + weights_->expert_up_qs_bytes());
            const uint8_t* d_dn_qs = d_slab + weights_->expert_up_bytes();
            const uint16_t* d_dn_sc = reinterpret_cast<const uint16_t*>(d_dn_qs + weights_->expert_dn_qs_bytes());

            if (M == 1) {
                kernels::gemv_iq4_nl_bf16(d_exp_in_, d_up_qs, d_up_sc, d_exp_mid_, 1, I_exp, H, /*fuse_relu2=*/true, compute_stream_);
                kernels::gemv_iq4_nl_bf16(d_exp_mid_, d_dn_qs, d_dn_sc, d_exp_out_, 1, H, I_exp, /*fuse_relu2=*/false, compute_stream_);
            } else {
                kernels::dequant_iq4_nl_to_bf16(d_up_qs, d_up_sc, d_w_bf16, I_exp, H, compute_stream_, /*streaming_ldcs=*/true);
                kernels::linear_bf16(cublas_, d_exp_in_, d_w_bf16, d_exp_mid_, M, I_exp, H);
                kernels::relu2_bf16_inplace(d_exp_mid_, static_cast<int64_t>(M) * I_exp, compute_stream_);
                kernels::dequant_iq4_nl_to_bf16(d_dn_qs, d_dn_sc, d_w_bf16, H, I_exp, compute_stream_, /*streaming_ldcs=*/true);
                kernels::linear_bf16(cublas_, d_exp_mid_, d_w_bf16, d_exp_out_, M, H, I_exp);
            }
            if (used_bslot >= 0) {
                CUDA_CHECK(cudaEventRecord(ev_pf_buf_done_[used_bslot], compute_stream_));
            }
            kernels::moe_scatter_weighted_add_bf16(d_exp_out_, d_tok_e, d_w_e, d_mixer_out_, M, H, compute_stream_);
        }
    } else {
        for (int e = 0; e < E; ++e) {
            const int M = exp_cnt[e];
            if (M == 0) continue;
            const int32_t* d_tok_e = d_exp_tok_idx_ + exp_off[e];
            const float* d_w_e = d_exp_tok_w_ + exp_off[e];
            kernels::moe_gather_tokens_bf16(d_norm_buf_, d_tok_e, d_exp_in_, M, H, compute_stream_);
            CUDA_CHECK(cudaMemcpyAsync(d_exp_w_up_, lw.h_expert_up[e], exp_w_bytes, cudaMemcpyHostToDevice, compute_stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_exp_w_down_, lw.h_expert_down[e], exp_w_bytes, cudaMemcpyHostToDevice, compute_stream_));
            kernels::linear_bf16(cublas_, d_exp_in_, d_exp_w_up_, d_exp_mid_, M, I_exp, H);
            kernels::relu2_bf16_inplace(d_exp_mid_, static_cast<int64_t>(M) * I_exp, compute_stream_);
            kernels::linear_bf16(cublas_, d_exp_mid_, d_exp_w_down_, d_exp_out_, M, H, I_exp);
            kernels::moe_scatter_weighted_add_bf16(d_exp_out_, d_tok_e, d_w_e, d_mixer_out_, M, H, compute_stream_);
        }
    }

    kernels::add_residual_bf16(d_mixer_out_, d_shared_out_, d_mixer_out_, static_cast<int64_t>(T) * H, compute_stream_);
    kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H, compute_stream_);
}

// Fast streaming T=1 MoE execution (Step 6c):
//   - Assumes pre-RMSNorm + FP32 router + topk ALREADY ran on compute_stream_ (via graph or profiled op).
//   - Dual hardware copy engines: high-priority d2h_stream_ (router topk/norm D2H + 24B sorted_w H2D) and
//     normal-priority h2d_stream_ (5.61 MB expert DMAs & decoupled async background promotions).
//   - Segmented SLRU + Hysteresis TinyLFU (always enforced!), deadline-aware dynamic miss split
//     (M<=3 -> g=0,c=M; M>=4 -> g=1,c=M-1), and race-free two-fence async background promotion.
//   - Zero per-token host allocations; exact HF ascending expert-ID BF16 combine order (numerically transparent).
void CascadeEngine::forward_moe_decode_streaming(int layer_idx, int eslot, const bf16_t* d_x_in, bf16_t* d_x_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    const int H = cfg.hidden_size;
    const int E = cfg.n_routed_experts;
    const int I_exp = cfg.moe_intermediate_size;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const size_t stride = weights_->expert_stride_bytes();
    const bool prof = opts_.enable_profile_timing;

    // 1. Signal high-priority d2h_stream_ to pull top-6 indices/weights (+ x_norm if CPU share active)
    CUDA_CHECK(cudaEventRecord(ev_router_done_, compute_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, ev_router_done_, 0));
    CUDA_CHECK(cudaMemcpyAsync(h_topk_idx_pinned_, d_topk_indices_, 6 * sizeof(int32_t), cudaMemcpyDeviceToHost, d2h_stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_topk_w_pinned_, d_topk_weights_, 6 * sizeof(float), cudaMemcpyDeviceToHost, d2h_stream_));
    if (opts_.cpu_miss_share > 0.0f) {
        CUDA_CHECK(cudaMemcpyAsync(h_norm_x_pinned_, d_norm_buf_, static_cast<size_t>(H) * sizeof(bf16_t),
                                   cudaMemcpyDeviceToHost, d2h_stream_));
        expert_cache_.stats().pcie_misc_bytes += static_cast<size_t>(H) * sizeof(bf16_t);
    }
    CUDA_CHECK(cudaEventRecord(ev_d2h_done_, d2h_stream_));

    // 2. IMMEDIATELY launch shared expert on compute_stream_ (hides D2H + SLRU lookup + H2D/CPU startup!)
    if (prof) {
        CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
    }
    if (graphs_ready_ && !prof) {
        CUDA_CHECK(cudaGraphLaunch(moe_shared_exec_[eslot], compute_stream_));
    } else if (lw.shared_is_iq4) {
        kernels::gemv_iq4_nl_bf16(d_norm_buf_, lw.d_shared_up_iq4.qs, lw.d_shared_up_iq4.scales,
                                  d_shared_mid_, 1, I_sh, H, /*fuse_relu2=*/true, compute_stream_);
        kernels::gemv_iq4_nl_bf16(d_shared_mid_, lw.d_shared_down_iq4.qs, lw.d_shared_down_iq4.scales,
                                  d_shared_out_, 1, H, I_sh, false, compute_stream_);
    } else {
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_shared_up, d_shared_mid_, I_sh, H, /*fuse_relu2=*/true, nullptr, compute_stream_);
        kernels::gemv_bf16_sm86(d_shared_mid_, lw.d_shared_down, d_shared_out_, H, I_sh, false, nullptr, compute_stream_);
    }
    if (prof) {
        CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
    }

    // 3. Wait for router D2H on d2h_stream_ (~8 us, finishes well before shared expert finishes)
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_done_));

    // Tinker routing telemetry & Lever 2 K=6->4 / dynamic tail-drop (before ascending-ID sort!)
    if (opts_.tinker_dump_routing) {
        if (tinker_dec_counts_.size() != 2944) tinker_dec_counts_.assign(2944, 0);
        for (int k = 0; k < 6; ++k) {
            ++tinker_dec_counts_[static_cast<size_t>(eslot) * E + h_topk_idx_pinned_[k]];
            tinker_top6_weights_.push_back(h_topk_w_pinned_[k]);
        }
    }

    int k_active = (((opts_.tinker_k4_mask >> eslot) & 1u) != 0u) ? 4 : 6;
    float sum_all_w = 0.0f;
    for (int k = 0; k < 6; ++k) sum_all_w += h_topk_w_pinned_[k];
    if (k_active == 6 && opts_.tinker_dynamic_tau > 0.0f && eslot > 0 && sum_all_w > 0.0f) {
        while (k_active > 4 && (h_topk_w_pinned_[k_active - 1] / sum_all_w) < opts_.tinker_dynamic_tau) {
            --k_active;
        }
    }
    float k_renorm = 1.0f;
    if (k_active < 6 && opts_.tinker_k4_renorm) {
        float sum_k_w = 0.0f;
        for (int k = 0; k < k_active; ++k) sum_k_w += h_topk_w_pinned_[k];
        if (sum_k_w > 1e-12f) k_renorm = sum_all_w / sum_k_w;
    }
    tinker_kept_experts_sum_ += static_cast<uint64_t>(k_active);
    ++tinker_kept_layers_sum_;

    // Insertion-sort the k_active selected experts in strict ascending expert-ID order (zero allocations)
    int32_t s_idx[6];
    float s_w[6];
    for (int k = 0; k < k_active; ++k) {
        s_idx[k] = h_topk_idx_pinned_[k];
        s_w[k] = h_topk_w_pinned_[k] * k_renorm;
    }
    for (int i = 1; i < k_active; ++i) {
        const int32_t ki = s_idx[i];
        const float wi = s_w[i];
        int j = i - 1;
        while (j >= 0 && s_idx[j] > ki) {
            s_idx[j + 1] = s_idx[j];
            s_w[j + 1] = s_w[j];
            --j;
        }
        s_idx[j + 1] = ki;
        s_w[j + 1] = wi;
    }
    for (int k = 0; k < k_active; ++k) h_sorted_w_pinned_[k] = s_w[k];
    for (int k = k_active; k < 6; ++k) h_sorted_w_pinned_[k] = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(d_sorted_w_, h_sorted_w_pinned_, 6 * sizeof(float), cudaMemcpyHostToDevice, d2h_stream_));
    CUDA_CHECK(cudaEventRecord(ev_w_ready_, d2h_stream_));

    // 4. Continuous Exponential LRFU Cache classification (zero allocations)
    struct HitItem { int slot_k; const uint8_t* d_slab; };
    struct MissItem {
        int slot_k;
        int e;
        uint8_t* d_dst;
        int bypass_slot;   // -1 if admitted into cache slot, 0 or 1 if using d_exp_iq4_slab_[0..1]
        bool deferred_h2d; // true only in gpu_only mode when n_gpu_bypass >= 2
    };
    HitItem hits[6];
    MissItem gpu_misses[6];
    CpuExpertTask cpu_tasks[6];
    int cpu_slot_k[6];
    int n_hits = 0, n_gpu_miss = 0, n_cpu = 0;

    // First pass: lookup hits so all hit slots are pinned BEFORE any victim eviction!
    int miss_slot_ks[6];
    int miss_es[6];
    int n_total_miss = 0;
    for (int k = 0; k < k_active; ++k) {
        const int e = s_idx[k];
        const int key = eslot * E + e;
        const int cslot = expert_cache_.lookup_hit(key);
        if (cslot >= 0) {
            // Write-before-Read fence for any slot previously promoted asynchronously on h2d_stream_
            const int8_t ev_id = expert_cache_.slot_inflight_ev(cslot);
            if (ev_id >= 0) {
                if (bg_ev_seq_[ev_id] == expert_cache_.slot_inflight_seq(cslot)) {
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_bg_promo_done_[ev_id], 0));
                } else {
                    const int oldest_ev = static_cast<int>((bg_promo_seq_ + 1ULL) & (kBgPromoEventRing - 1));
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_bg_promo_done_[oldest_ev], 0));
                }
                expert_cache_.set_slot_inflight_ev(cslot, -1);
            }
            expert_cache_.set_slot_last_read_eslot(cslot, static_cast<int8_t>(eslot));
            hits[n_hits++] = HitItem{k, expert_cache_.slot_ptr(cslot)};
        } else {
            miss_slot_ks[n_total_miss] = k;
            miss_es[n_total_miss] = e;
            ++n_total_miss;
        }
    }

    // Second pass: sort misses descending by Continuous LRFU score (stable insertion sort -> deterministic!)
    for (int i = 1; i < n_total_miss; ++i) {
        const int sk = miss_slot_ks[i];
        const int se = miss_es[i];
        const float sf = expert_cache_.key_score(eslot * E + se);
        int j = i - 1;
        while (j >= 0 && expert_cache_.key_score(eslot * E + miss_es[j]) < sf) {
            miss_slot_ks[j + 1] = miss_slot_ks[j];
            miss_es[j + 1] = miss_es[j];
            --j;
        }
        miss_slot_ks[j + 1] = sk;
        miss_es[j + 1] = se;
    }

    // Recalibrated deadline-aware dynamic miss partition (Step 6c redesign):
    //   - cpu_miss_share <= 0.0: GPU-only ablation (g = M, c = 0).
    //   - dynamic_miss_partition (61.3 GB/s cold DDR5 = 91.5 us/miss vs 244 us PCIe+GEMV):
    //       M in {1, 2}       -> g = 0, c = M (zero sync PCIe stalls!)
    //       M in {3, 4, 5, 6} -> g = 1, c = M - 1 (1 hottest miss via PCIe + M-1 CPU)
    int target_cpu = 0;
    if (opts_.cpu_miss_share > 0.0f && n_total_miss > 0) {
        if (opts_.dynamic_miss_partition) {
            target_cpu = (n_total_miss <= 2) ? n_total_miss : (n_total_miss - 1);
        } else {
            for (int m = 0; m < n_total_miss; ++m) {
                cpu_miss_credit_ += opts_.cpu_miss_share;
                if (cpu_miss_credit_ >= 1.0f) {
                    cpu_miss_credit_ -= 1.0f;
                    ++target_cpu;
                }
            }
        }
    }
    const int target_gpu = n_total_miss - target_cpu;

    int n_gpu_bypass = 0;
    for (int m = 0; m < n_total_miss; ++m) {
        const int k = miss_slot_ks[m];
        const int e = miss_es[m];
        const int key = eslot * E + e;

        if (m >= target_gpu) {
            cpu_slot_k[n_cpu] = k;
            const uint8_t* cpu_slab = (!lw.h_expert_shadow.empty() && lw.h_expert_shadow[e] != nullptr)
                ? lw.h_expert_shadow[e] : lw.h_expert_iq4[e];
            cpu_tasks[n_cpu] = CpuExpertTask{
                cpu_slab,
                h_cpu_exp_out_pinned_ + static_cast<size_t>(n_cpu) * H
            };
            if (n_tok_cpu_misses_ < 138) {
                tok_cpu_misses_[n_tok_cpu_misses_++] = static_cast<int16_t>(key);
            }
            ++n_cpu;
            ++expert_cache_.stats().cpu_misses;
        } else {
            // Zero-lockout admission on already-paid synchronous PCIe misses (margin = 0.0f)
            const bool admit = expert_cache_.enabled() &&
                               expert_cache_.should_admit(key, ExpertCache::kAdmitMarginSync);
            uint8_t* d_dst = nullptr;
            int bypass_slot = -1;
            bool deferred_h2d = false;
            if (admit) {
                const int vslot = expert_cache_.allocate_victim_slot(key);
                const int8_t prev_eslot = expert_cache_.slot_last_read_eslot(vslot);
                if (prev_eslot >= 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_eslot_hits_done_[prev_eslot], 0));
                }
                expert_cache_.set_slot_inflight_ev(vslot, -1);
                expert_cache_.set_slot_last_read_eslot(vslot, static_cast<int8_t>(eslot));
                d_dst = expert_cache_.slot_ptr(vslot);
                CUDA_CHECK(cudaMemcpyAsync(d_dst, lw.h_expert_iq4[e], stride, cudaMemcpyHostToDevice, h2d_stream_));
                CUDA_CHECK(cudaEventRecord(ev_miss_ready_[n_gpu_miss], h2d_stream_));
            } else {
                // Reuse pre-allocated 2-slot d_exp_iq4_slab_ with ping-pong fences (eliminates 32 MiB uncached pool!)
                bypass_slot = n_gpu_bypass & 1;
                d_dst = d_exp_iq4_slab_ + static_cast<size_t>(bypass_slot) * stride;
                if (n_gpu_bypass < 2) {
                    if (bypass_used_[bypass_slot]) {
                        CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_bypass_done_[bypass_slot], 0));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_dst, lw.h_expert_iq4[e], stride, cudaMemcpyHostToDevice, h2d_stream_));
                    CUDA_CHECK(cudaEventRecord(ev_miss_ready_[n_gpu_miss], h2d_stream_));
                } else {
                    deferred_h2d = true;
                }
                ++n_gpu_bypass;
            }
            gpu_misses[n_gpu_miss++] = MissItem{k, e, d_dst, bypass_slot, deferred_h2d};
            ++expert_cache_.stats().gpu_misses;
            expert_cache_.stats().pcie_expert_bytes += stride;
        }
    }

    // 5. Kick off persistent AVX-512 CPU threads IMMEDIATELY (overlapping with GPU shared + hits + PCIe DMA!)
    if (n_cpu > 0) {
        cpu_pool_.submit(h_norm_x_pinned_, cpu_tasks, n_cpu);
    }

    // 6. Queue ALL GPU cache hits in ONE batched up_proj+relu2 and ONE batched down_proj launch
    if (prof) {
        CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
        stats_.moe_shared_ms += event_ms(ev_prof_a_, ev_prof_b_);
        CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
    }

    if (n_hits > 0) {
        kernels::MultiIq4ExpertBatch up_batch{};
        kernels::MultiIq4ExpertBatch dn_batch{};
        up_batch.count = n_hits;
        dn_batch.count = n_hits;
        for (int h = 0; h < n_hits; ++h) {
            const uint8_t* d_slab = hits[h].d_slab;
            const int slot_k = hits[h].slot_k;
            bf16_t* d_mid = d_exp_mid_slots_ + static_cast<size_t>(slot_k) * I_exp;
            bf16_t* d_dst = d_exp_slot_out_ + static_cast<size_t>(slot_k) * H;
            up_batch.qs[h] = d_slab;
            up_batch.scales[h] = reinterpret_cast<const uint16_t*>(d_slab + weights_->expert_up_qs_bytes());
            up_batch.x[h] = d_norm_buf_;
            up_batch.y[h] = d_mid;

            const uint8_t* d_dn = d_slab + weights_->expert_up_bytes();
            dn_batch.qs[h] = d_dn;
            dn_batch.scales[h] = reinterpret_cast<const uint16_t*>(d_dn + weights_->expert_dn_qs_bytes());
            dn_batch.x[h] = d_mid;
            dn_batch.y[h] = d_dst;
        }
        kernels::gemv_iq4_nl_multi_bf16(up_batch, I_exp, H, /*fuse_relu2=*/true, compute_stream_);
        kernels::gemv_iq4_nl_multi_bf16(dn_batch, H, I_exp, /*fuse_relu2=*/false, compute_stream_);
    }

    // 7. Queue GPU misses on compute_stream_, each waiting only for its own PCIe DMA event
    for (int m = 0; m < n_gpu_miss; ++m) {
        const auto& gm = gpu_misses[m];
        if (gm.deferred_h2d) {
            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_bypass_done_[gm.bypass_slot], 0));
            CUDA_CHECK(cudaMemcpyAsync(gm.d_dst, lw.h_expert_iq4[gm.e], stride, cudaMemcpyHostToDevice, h2d_stream_));
            CUDA_CHECK(cudaEventRecord(ev_miss_ready_[m], h2d_stream_));
        }
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_miss_ready_[m], 0));
        const uint8_t* d_slab = gm.d_dst;
        const int slot_k = gm.slot_k;
        const uint8_t* d_up_qs = d_slab;
        const uint16_t* d_up_sc = reinterpret_cast<const uint16_t*>(d_slab + weights_->expert_up_qs_bytes());
        const uint8_t* d_dn_qs = d_slab + weights_->expert_up_bytes();
        const uint16_t* d_dn_sc = reinterpret_cast<const uint16_t*>(d_dn_qs + weights_->expert_dn_qs_bytes());
        bf16_t* d_dst_out = d_exp_slot_out_ + static_cast<size_t>(slot_k) * H;
        kernels::gemv_iq4_nl_bf16(d_norm_buf_, d_up_qs, d_up_sc, d_exp_mid_, 1, I_exp, H, /*fuse_relu2=*/true, compute_stream_);
        kernels::gemv_iq4_nl_bf16(d_exp_mid_, d_dn_qs, d_dn_sc, d_dst_out, 1, H, I_exp, /*fuse_relu2=*/false, compute_stream_);
        if (gm.bypass_slot >= 0) {
            CUDA_CHECK(cudaEventRecord(ev_bypass_done_[gm.bypass_slot], compute_stream_));
            bypass_used_[gm.bypass_slot] = true;
        }
    }

    // Record completion of all cached-slot reads in this MoE layer (for Read-before-Overwrite fences)
    CUDA_CHECK(cudaEventRecord(ev_eslot_hits_done_[eslot], compute_stream_));

    if (prof) {
        CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
    }

    // 8. Wait for CPU AVX-512 workers (if any) and upload tiny 5.3 KB results directly on compute_stream_
    CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_w_ready_, 0));
    if (n_cpu > 0) {
        const auto t_cw0 = std::chrono::steady_clock::now();
        cpu_pool_.wait();
        if (prof) {
            stats_.moe_cpu_wait_ms += elapsed_ms(t_cw0, std::chrono::steady_clock::now());
        }
        for (int c = 0; c < n_cpu; ++c) {
            bf16_t* d_dst_out = d_exp_slot_out_ + static_cast<size_t>(cpu_slot_k[c]) * H;
            CUDA_CHECK(cudaMemcpyAsync(d_dst_out, h_cpu_exp_out_pinned_ + static_cast<size_t>(c) * H,
                                       static_cast<size_t>(H) * sizeof(bf16_t), cudaMemcpyHostToDevice, compute_stream_));
            expert_cache_.stats().pcie_misc_bytes += static_cast<size_t>(H) * sizeof(bf16_t);
        }
    }

    // 8b. Step 6c redesign: Deterministic Post-wait() CPU-Idle Drip & End-of-Token Global Top-B Burst!
    //     Launched STRICTLY AFTER cpu_pool_.wait() so PCIe H2D DMAs NEVER contend with Zen 4 DDR5 reads!
    //     Current-layer active slots remain pinned until unpin_all_active() right below.
    if (opts_.cpu_miss_share > 0.0f && expert_cache_.enabled() && opts_.max_bg_promos_per_tok > 0) {
        auto issue_async_bg_promo = [&](int promo_key) -> bool {
            if (!expert_cache_.should_admit(promo_key, ExpertCache::kAdmitMarginBg)) return false;
            const uint8_t* h_src = weights_->all_h_expert_iq4[promo_key];
            if (h_src == nullptr) return false;
            const int vslot = expert_cache_.allocate_victim_slot(promo_key);
            const int8_t prev_eslot = expert_cache_.slot_last_read_eslot(vslot);
            if (prev_eslot >= 0) {
                CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_eslot_hits_done_[prev_eslot], 0));
            }
            CUDA_CHECK(cudaMemcpyAsync(expert_cache_.slot_ptr(vslot), h_src, stride,
                                       cudaMemcpyHostToDevice, h2d_stream_));
            const uint64_t seq = ++bg_promo_seq_;
            const int ev_id = static_cast<int>(seq & (kBgPromoEventRing - 1));
            CUDA_CHECK(cudaEventRecord(ev_bg_promo_done_[ev_id], h2d_stream_));
            bg_ev_seq_[ev_id] = seq;
            expert_cache_.set_slot_inflight_ev(vslot, static_cast<int8_t>(ev_id));
            expert_cache_.set_slot_inflight_seq(vslot, seq);
            expert_cache_.set_slot_last_read_eslot(vslot, -1);
            ++expert_cache_.stats().bg_promotions;
            expert_cache_.stats().pcie_expert_bytes += stride;
            return true;
        };

        if (eslot < cfg.num_moe_layers - 1) {
            // Inter-MoE CPU-idle gap (256-647 us): drip at most 1 promotion (229 us) when target_gpu == 0
            if (target_gpu == 0) {
                while (drip_head_ < drip_count_) {
                    const int pk = drip_queue_[drip_head_++];
                    if (issue_async_bg_promo(pk)) break;
                }
            }
        } else {
            // End-of-token (eslot == 22, 1,315 us LM-Head + L0 Mamba CPU-idle window):
            // Globally rank all uncached CPU-served misses from this token across all 23 layers!
            int16_t cands[138];
            int n_cand = 0;
            for (int i = 0; i < n_tok_cpu_misses_; ++i) {
                const int k = tok_cpu_misses_[i];
                if (expert_cache_.peek_slot(k) < 0) {
                    cands[n_cand++] = static_cast<int16_t>(k);
                }
            }
            std::sort(cands, cands + n_cand, [&](int16_t a, int16_t b) {
                const float sa = expert_cache_.key_score(a);
                const float sb = expert_cache_.key_score(b);
                if (sa != sb) return sa > sb;
                return a < b;
            });

            const int B = std::min(n_cand, std::min(32, opts_.max_bg_promos_per_tok));
            // Place any eslot == 0 candidates first so they finish inside LM Head before Token t+1 hits eslot 0
            std::stable_partition(cands, cands + B, [&](int16_t k) {
                return (k / E) == 0;
            });

            const int n_burst = (target_gpu == 0) ? 4 : 3;
            int burst_issued = 0;
            drip_head_ = 0;
            drip_count_ = 0;
            for (int i = 0; i < B; ++i) {
                const int k = cands[i];
                if (burst_issued < n_burst) {
                    if (issue_async_bg_promo(k)) {
                        ++burst_issued;
                    }
                } else {
                    drip_queue_[drip_count_++] = static_cast<int16_t>(k);
                }
            }
            // Sort remaining drip candidates by ascending eslot so Token t+1 drips each layer ahead of its use
            std::sort(drip_queue_, drip_queue_ + drip_count_, [&](int16_t a, int16_t b) {
                const int ea = a / E;
                const int eb = b / E;
                if (ea != eb) return ea < eb;
                const float sa = expert_cache_.key_score(a);
                const float sb = expert_cache_.key_score(b);
                if (sa != sb) return sa > sb;
                return a < b;
            });
        }
    }

    expert_cache_.unpin_all_active();

    if (prof) {
        CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
        stats_.moe_routed_gpu_ms += event_ms(ev_prof_a_, ev_prof_b_);
        CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
    }

    // 9. Fused exact ascending expert-ID BF16 combine + shared + block residual
    kernels::moe_combine_6_bf16(d_exp_slot_out_, d_sorted_w_, d_shared_out_, d_x_in, d_x_out, H, compute_stream_);

    if (prof) {
        CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
        CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
        stats_.moe_combine_ms += event_ms(ev_prof_a_, ev_prof_b_);
    }
}

void CascadeEngine::forward_mamba_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    if (lw.type != LayerType::Mamba2 || (!lw.d_ssm_in && !lw.mamba_is_q8)) {
        throw std::runtime_error("forward_mamba_layer: invalid or unloaded Mamba-2 layer " + std::to_string(layer_idx));
    }
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_mamba_layer: invalid T");
    }

    const int mslot = cfg.layer_type_slot[layer_idx];
    const int H = cfg.hidden_size;

    // Helper for T > 1 Q8_0_SOA32 tiled BF16 dequant + cuBLAS pedantic GEMM using existing d_exp_w_f32_ scratch
    auto launch_q8_linear_bf16 = [&](const bf16_t* d_x, const Q8DeviceMatrix& wq8, bf16_t* d_y, int N, int K, int ldc) {
        bf16_t* d_w_bf16 = reinterpret_cast<bf16_t*>(d_exp_w_f32_);
        const int max_rows = (K == H) ? 5120 : 2688; // 5120*2688*2 = 27.5 MB <= 44 MB; 2688*4096*2 = 22.0 MB <= 44 MB
        const int nb = K / 32;
        for (int r0 = 0; r0 < N; r0 += max_rows) {
            const int rn = std::min(max_rows, N - r0);
            kernels::dequant_q8_0_to_bf16(
                wq8.qs + static_cast<int64_t>(r0) * K,
                wq8.scales + static_cast<int64_t>(r0) * nb,
                d_w_bf16, rn, K, compute_stream_);
            kernels::linear_bf16_ldc(cublas_, d_x, d_w_bf16, d_y + r0, T, rn, K, ldc);
        }
    };

    kernels::rms_norm_bf16(d_x_in, lw.d_norm, d_norm_buf_, T, H, cfg.rms_norm_eps, compute_stream_);
    if (lw.mamba_is_q8) {
        const int n_q8 = (lw.mamba_in_q8_rows > 0) ? lw.mamba_in_q8_rows : cfg.mamba_in_proj_dim;
        const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (cfg.mamba_in_proj_dim - n_q8) : 0;
        if (T == 1) {
            kernels::gemv_q8_0_with_bf16_tail_to_bf16_sm86(
                d_norm_buf_, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8,
                lw.d_ssm_in_dt_bf16, n_dt, d_ssm_proj_, H, compute_stream_);
        } else {
            launch_q8_linear_bf16(d_norm_buf_, lw.d_ssm_in_q8, d_ssm_proj_, n_q8, H, cfg.mamba_in_proj_dim);
            if (n_dt > 0) {
                kernels::linear_bf16_ldc(cublas_, d_norm_buf_, lw.d_ssm_in_dt_bf16, d_ssm_proj_ + n_q8,
                                         T, n_dt, H, cfg.mamba_in_proj_dim);
            }
        }
    } else if (T == 1) {
        kernels::gemv_bf16_sm86(d_norm_buf_, lw.d_ssm_in, d_ssm_proj_, cfg.mamba_in_proj_dim, H, false, nullptr, compute_stream_);
    } else {
        kernels::linear_bf16(cublas_, d_norm_buf_, lw.d_ssm_in, d_ssm_proj_, T, cfg.mamba_in_proj_dim, H);
    }
    kernels::mamba2_conv1d_silu(
        d_ssm_proj_, lw.d_conv1d_w, lw.d_conv1d_b,
        state_.d_conv_state[mslot], d_ssm_xbc_,
        T, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
    kernels::mamba2_ssm_scan_f32(
        d_ssm_xbc_, d_ssm_proj_,
        lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
        state_.d_ssm_state[mslot], d_ssm_y_,
        T, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
        cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
    kernels::mamba2_gated_group_rmsnorm(
        d_ssm_y_, d_ssm_proj_, lw.d_ssm_norm, d_ssm_normed_,
        T, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.n_groups, cfg.rms_norm_eps, compute_stream_);
    if (lw.mamba_is_q8) {
        if (T == 1) {
            kernels::gemv_q8_0_to_bf16_sm86(d_ssm_normed_, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales,
                                            d_x_out, H, cfg.mamba_d_inner, d_x_in, compute_stream_);
        } else {
            launch_q8_linear_bf16(d_ssm_normed_, lw.d_ssm_out_q8, d_mixer_out_, H, cfg.mamba_d_inner, H);
            kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H, compute_stream_);
        }
    } else if (T == 1) {
        kernels::gemv_bf16_sm86(d_ssm_normed_, lw.d_ssm_out, d_x_out, H, cfg.mamba_d_inner, false, d_x_in, compute_stream_);
    } else {
        kernels::linear_bf16(cublas_, d_ssm_normed_, lw.d_ssm_out, d_mixer_out_, T, H, cfg.mamba_d_inner);
        kernels::add_residual_bf16(d_x_in, d_mixer_out_, d_x_out, static_cast<int64_t>(T) * H, compute_stream_);
    }
}

void CascadeEngine::forward_lm_head(const bf16_t* d_x_in, int T, bool last_only, bf16_t* d_norm_out, float* d_logits_out) {
    if (T <= 0 || T > max_chunk_tokens_) {
        throw std::runtime_error("forward_lm_head: invalid T");
    }
    if (!weights_->d_norm_f || !weights_->has_lm_head()) {
        throw std::runtime_error("forward_lm_head: norm_f or lm_head weight not loaded");
    }
    const auto& cfg = weights_->config();
    bf16_t* norm_dst = d_norm_out ? d_norm_out : d_norm_buf_;
    kernels::rms_norm_bf16(d_x_in, weights_->d_norm_f, norm_dst, T, cfg.hidden_size, cfg.rms_norm_eps, compute_stream_);

    if (d_logits_out != nullptr) {
        if (last_only) {
            const bf16_t* last_row = norm_dst + static_cast<int64_t>(T - 1) * cfg.hidden_size;
            if (weights_->lm_head_is_q8()) {
                launch_q8_lm_head_f32(last_row, d_logits_out, 1);
            } else {
                kernels::linear_bf16_to_f32(cublas_, last_row, weights_->d_lm_head, d_logits_out, 1, cfg.vocab_size, cfg.hidden_size);
            }
        } else {
            if (weights_->lm_head_is_q8()) {
                launch_q8_lm_head_f32(norm_dst, d_logits_out, T);
            } else {
                kernels::linear_bf16_to_f32(cublas_, norm_dst, weights_->d_lm_head, d_logits_out, T, cfg.vocab_size, cfg.hidden_size);
            }
        }
    }
}

int32_t CascadeEngine::decode_step_greedy(int32_t token_id, std::vector<float>* h_logits_out) {
    const auto t_tot0 = std::chrono::steady_clock::now();
    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int past_len = state_.attn_seq_len(0);
    if (past_len + 1 > state_.max_seq_len()) {
        throw std::runtime_error("decode_step_greedy: KV cache overflow at seq_len=" + std::to_string(past_len));
    }

    const bool prof = opts_.enable_profile_timing;
    expert_cache_.begin_decode_token();
    n_tok_cpu_misses_ = 0;

    // 1. Update device-side past_len and load embedding into d_hidden_a_ (zero host allocations)
    if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
    *h_past_len_pinned_ = past_len;
    CUDA_CHECK(cudaMemcpyAsync(d_past_len_, h_past_len_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream_));
    if (weights_->embeddings_on_host()) {
        const uint16_t* src = weights_->h_embeddings_pinned + static_cast<size_t>(token_id) * H;
        CUDA_CHECK(cudaMemcpyAsync(d_hidden_a_, src, static_cast<size_t>(H) * sizeof(bf16_t),
                                   cudaMemcpyHostToDevice, compute_stream_));
    } else {
        *h_tok_id_pinned_ = token_id;
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tok_id_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream_));
        kernels::embedding_lookup_bf16(weights_->d_embeddings, d_token_ids_, d_hidden_a_, 1, H, compute_stream_);
    }
    if (prof) {
        CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
        CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
        stats_.embed_ms += event_ms(ev_prof_a_, ev_prof_b_);
    }

    // 2. Run all 52 layers via fused CUDA graphs (or per-layer profiled mode)
    if (graphs_ready_ && !prof) {
        for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
            if (cfg.layer_types[lidx] != LayerType::MoE) continue;
            const int eslot = cfg.layer_type_slot[lidx];
            CUDA_CHECK(cudaGraphLaunch(seg_pre_moe_exec_[eslot], compute_stream_));
            const bf16_t* d_in = (lidx % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
            bf16_t* d_out = (lidx % 2 == 0) ? d_hidden_b_ : d_hidden_a_;
            forward_moe_decode_streaming(lidx, eslot, d_in, d_out);
        }
        for (int aslot = 0; aslot < cfg.num_attn_layers; ++aslot) {
            state_.set_attn_seq_len(aslot, past_len + 1);
        }
    } else {
        bf16_t* d_cur = d_hidden_a_;
        bf16_t* d_nxt = d_hidden_b_;
        for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
            const LayerType lt = cfg.layer_types[lidx];
            if (lt == LayerType::Mamba2) {
                if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
                forward_mamba_layer(lidx, d_cur, 1, d_nxt);
                if (prof) {
                    CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
                    CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
                    stats_.mamba_ms += event_ms(ev_prof_a_, ev_prof_b_);
                }
            } else if (lt == LayerType::Attention) {
                if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
                forward_attention_layer(lidx, d_cur, 1, d_nxt);
                if (prof) {
                    CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
                    CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
                    stats_.attn_ms += event_ms(ev_prof_a_, ev_prof_b_);
                }
            } else {
                const int eslot = cfg.layer_type_slot[lidx];
                const auto& mlw = weights_->layers[lidx];
                if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
                kernels::rms_norm_bf16(d_cur, mlw.d_norm, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
                kernels::gemv_bf16_f32w_to_f32_sm86(d_norm_buf_, mlw.d_gate_weight, d_router_logits_, cfg.n_routed_experts, H, compute_stream_);
                kernels::moe_router_topk_f32(
                    d_router_logits_, mlw.d_e_score_correction_bias, d_topk_indices_, d_topk_weights_,
                    1, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.routed_scaling_factor, compute_stream_);
                if (prof) {
                    CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
                    CUDA_CHECK(cudaEventSynchronize(ev_prof_b_));
                    stats_.moe_router_ms += event_ms(ev_prof_a_, ev_prof_b_);
                }
                forward_moe_decode_streaming(lidx, eslot, d_cur, d_nxt);
            }
            std::swap(d_cur, d_nxt);
        }
    }

    // 3. Final norm + LM head + GPU argmax (or full logits copy if requested)
    if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_a_, compute_stream_));
    int32_t next_tok = 0;
    if (h_logits_out != nullptr) {
        if (graphs_ready_ && !prof) {
            CUDA_CHECK(cudaGraphLaunch(tail_logits_exec_, compute_stream_));
        } else {
            kernels::rms_norm_bf16(d_hidden_a_, weights_->d_norm_f, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
            if (weights_->lm_head_is_q8()) {
                kernels::gemv_q8_0_to_f32_sm86(d_norm_buf_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                               d_logits_slice_, V, H, compute_stream_);
            } else {
                kernels::gemv_bf16_to_f32_sm86(d_norm_buf_, weights_->d_lm_head, d_logits_slice_, V, H, compute_stream_);
            }
        }
        h_logits_out->resize(V);
        CUDA_CHECK(cudaMemcpyAsync(h_logits_out->data(), d_logits_slice_,
                                   static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
        if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        float best_v = (*h_logits_out)[0];
        for (int v = 1; v < V; ++v) {
            if ((*h_logits_out)[v] > best_v) {
                best_v = (*h_logits_out)[v];
                next_tok = v;
            }
        }
    } else {
        if (graphs_ready_ && !prof) {
            CUDA_CHECK(cudaGraphLaunch(tail_argmax_exec_, compute_stream_));
        } else {
            kernels::rms_norm_bf16(d_hidden_a_, weights_->d_norm_f, d_norm_buf_, 1, H, cfg.rms_norm_eps, compute_stream_);
            if (weights_->lm_head_is_q8()) {
                kernels::gemv_q8_0_to_f32_sm86(d_norm_buf_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                               d_logits_slice_, V, H, compute_stream_);
            } else {
                kernels::gemv_bf16_to_f32_sm86(d_norm_buf_, weights_->d_lm_head, d_logits_slice_, V, H, compute_stream_);
            }
            kernels::argmax_f32(d_logits_slice_, V, d_argmax_vals_, d_argmax_idx_, d_argmax_out_, compute_stream_, d_nonfinite_count_);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (h_nonfinite_pinned_ != nullptr && d_nonfinite_count_ != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(h_nonfinite_pinned_, d_nonfinite_count_, sizeof(unsigned long long),
                                       cudaMemcpyDeviceToHost, compute_stream_));
        }
        if (prof) CUDA_CHECK(cudaEventRecord(ev_prof_b_, compute_stream_));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        next_tok = *h_argmax_pinned_;
    }

    if (prof) {
        stats_.lm_head_ms += event_ms(ev_prof_a_, ev_prof_b_);
    }
    ++stats_.decode_tokens;
    stats_.cache = expert_cache_.stats();
    stats_.total_decode_ms += elapsed_ms(t_tot0, std::chrono::steady_clock::now());
    return next_tok;
}

void CascadeEngine::forward_moe_verify_readonly(int layer_idx, int eslot, int B,
                                                const bf16_t* d_x_in, bf16_t* d_x_out) {
    const auto& cfg = weights_->config();
    const auto& lw = weights_->layers[layer_idx];
    const int H = cfg.hidden_size;
    const int E = cfg.n_routed_experts;
    const int K = cfg.num_experts_per_tok;
    const int I_exp = cfg.moe_intermediate_size;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const size_t stride = weights_->expert_stride_bytes();

    // 1. Copy routing decisions [B, 6] + optional normalized x [B, H] D2H on d2h_stream_
    CUDA_CHECK(cudaEventRecord(ev_router_done_, compute_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, ev_router_done_, 0));
    CUDA_CHECK(cudaMemcpyAsync(h_spec_topk_idx_pinned_, d_topk_indices_,
                               static_cast<size_t>(B * K) * sizeof(int32_t), cudaMemcpyDeviceToHost, d2h_stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_spec_topk_w_pinned_, d_topk_weights_,
                               static_cast<size_t>(B * K) * sizeof(float), cudaMemcpyDeviceToHost, d2h_stream_));
    if (opts_.cpu_miss_share > 0.0f) {
        CUDA_CHECK(cudaMemcpyAsync(h_spec_norm_x_pinned_, d_norm_buf_,
                                   static_cast<size_t>(B * H) * sizeof(bf16_t), cudaMemcpyDeviceToHost, d2h_stream_));
    }
    CUDA_CHECK(cudaEventRecord(ev_d2h_done_, d2h_stream_));

    // 2. Launch batched shared expert on compute_stream_ (overlaps with D2H + host routing!)
    if (spec_graphs_ready_ && B == kSpecMaxB) {
        CUDA_CHECK(cudaGraphLaunch(spec_moe_shared_exec_[eslot], compute_stream_));
    } else if (lw.shared_is_iq4) {
        kernels::gemv_iq4_nl_batched_bf16(d_norm_buf_, lw.d_shared_up_iq4.qs, lw.d_shared_up_iq4.scales,
                                          d_shared_mid_, B, I_sh, H, /*fuse_relu2=*/true, compute_stream_);
        kernels::gemv_iq4_nl_batched_bf16(d_shared_mid_, lw.d_shared_down_iq4.qs, lw.d_shared_down_iq4.scales,
                                          d_shared_out_, B, H, I_sh, false, compute_stream_);
    } else {
        kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_shared_up, d_shared_mid_, B, I_sh, H, /*fuse_relu2=*/true, nullptr, compute_stream_);
        kernels::gemv_bf16_batched_sm86(d_shared_mid_, lw.d_shared_down, d_shared_out_, B, H, I_sh, false, nullptr, compute_stream_);
    }

    // 3. Wait for D2H, sort each token's 6 experts ascending, and deduplicate unique experts across B tokens
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_done_));

    struct UniqueExp {
        int e;
        int cslot;
        int m;
        uint8_t tok[kSpecMaxB];
        uint8_t out_s[kSpecMaxB];
    };
    UniqueExp uniq[30];
    int n_uniq = 0;
    int8_t e_to_u[128];
    std::memset(e_to_u, -1, sizeof(e_to_u));

    for (int b = 0; b < B; ++b) {
        int32_t s_idx[6];
        float s_w[6];
        for (int k = 0; k < K; ++k) {
            s_idx[k] = h_spec_topk_idx_pinned_[b * K + k];
            s_w[k] = h_spec_topk_w_pinned_[b * K + k];
        }
        for (int i = 1; i < K; ++i) {
            const int32_t ki = s_idx[i];
            const float wi = s_w[i];
            int j = i - 1;
            while (j >= 0 && s_idx[j] > ki) {
                s_idx[j + 1] = s_idx[j];
                s_w[j + 1] = s_w[j];
                --j;
            }
            s_idx[j + 1] = ki;
            s_w[j + 1] = wi;
        }
        for (int k = 0; k < K; ++k) {
            h_spec_sorted_w_pinned_[b * K + k] = s_w[k];
            const int e = s_idx[k];
            const int key = eslot * E + e;
            spec_routed_keys_[b][eslot * K + k] = static_cast<int16_t>(key);
            int u = static_cast<int>(e_to_u[e]);
            if (u < 0) {
                u = n_uniq++;
                e_to_u[e] = static_cast<int8_t>(u);
                // STRICTLY READ-ONLY cache lookup (Carbon Invariant b: zero LRFU/eviction/stats mutation!)
                uniq[u].e = e;
                uniq[u].cslot = expert_cache_.peek_slot(key);
                uniq[u].m = 0;
            }
            const int jm = uniq[u].m++;
            uniq[u].tok[jm] = static_cast<uint8_t>(b);
            uniq[u].out_s[jm] = static_cast<uint8_t>(b * K + k);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(d_spec_sorted_w_, h_spec_sorted_w_pinned_,
                               static_cast<size_t>(B * K) * sizeof(float), cudaMemcpyHostToDevice, d2h_stream_));
    CUDA_CHECK(cudaEventRecord(ev_w_ready_, d2h_stream_));

    int hit_u[30], miss_u[30];
    int n_hits = 0, n_miss = 0;
    for (int u = 0; u < n_uniq; ++u) {
        if (uniq[u].cslot >= 0) hit_u[n_hits++] = u;
        else miss_u[n_miss++] = u;
    }

    // Deterministic miss ordering: most-shared (highest m) first, tie-broken by expert ID ascending
    for (int i = 1; i < n_miss; ++i) {
        const int ui = miss_u[i];
        int j = i - 1;
        while (j >= 0 && (uniq[miss_u[j]].m < uniq[ui].m ||
                          (uniq[miss_u[j]].m == uniq[ui].m && uniq[miss_u[j]].e > uniq[ui].e))) {
            miss_u[j + 1] = miss_u[j];
            --j;
        }
        miss_u[j + 1] = ui;
    }

    // Partition unique misses between GPU bypass (2-slot ping-pong, read-only cache) and CPU AVX-512
    int target_gpu = n_miss;
    if (opts_.cpu_miss_share > 0.0f && n_miss > 0) {
        if (n_miss <= 2) target_gpu = 0;
        else if (n_miss <= 5) target_gpu = 1;
        else if (n_miss <= 9) target_gpu = 2;
        else target_gpu = std::min(n_miss / 3, 6);
    }
    const int target_cpu = n_miss - target_gpu;

    // 4. Kick off CPU AVX-512 batched workers IMMEDIATELY (1x DDR5 read per unique missed expert!)
    CpuBatchedExpertTask cpu_btasks[30];
    uint8_t cpu_out_slots[30];
    int n_cpu_out_slots = 0;
    for (int ci = 0; ci < target_cpu; ++ci) {
        const auto& ue = uniq[miss_u[target_gpu + ci]];
        CpuBatchedExpertTask tk{};
        tk.expert_slab = (!lw.h_expert_shadow.empty() && lw.h_expert_shadow[ue.e] != nullptr)
            ? lw.h_expert_shadow[ue.e] : lw.h_expert_iq4[ue.e];
        tk.m = ue.m;
        for (int j = 0; j < ue.m; ++j) {
            tk.tok_idx[j] = ue.tok[j];
            tk.out_bf16[j] = h_spec_cpu_exp_out_pinned_ + static_cast<size_t>(ue.out_s[j]) * H;
            cpu_out_slots[n_cpu_out_slots++] = ue.out_s[j];
        }
        cpu_btasks[ci] = tk;
    }
    if (target_cpu > 0) {
        cpu_pool_.submit_batched(h_spec_norm_x_pinned_, B, cpu_btasks, target_cpu);
    }

    // 5. Queue ALL VRAM cache hits in ONE batched up_proj+relu2 and ONE batched down_proj launch!
    if (n_hits > 0) {
        kernels::MultiIq4BatchedGroup up_grp{};
        kernels::MultiIq4BatchedGroup dn_grp{};
        up_grp.x_base = d_norm_buf_;
        up_grp.y_base = d_spec_exp_mid_slots_;
        up_grp.count = n_hits;
        dn_grp.x_base = d_spec_exp_mid_slots_;
        dn_grp.y_base = d_spec_exp_slot_out_;
        dn_grp.count = n_hits;
        for (int hi = 0; hi < n_hits; ++hi) {
            const auto& ue = uniq[hit_u[hi]];
            const uint8_t* d_slab = expert_cache_.slot_ptr(ue.cslot);
            up_grp.qs[hi] = d_slab;
            up_grp.scales[hi] = reinterpret_cast<const uint16_t*>(d_slab + weights_->expert_up_qs_bytes());
            const uint8_t* d_dn = d_slab + weights_->expert_up_bytes();
            dn_grp.qs[hi] = d_dn;
            dn_grp.scales[hi] = reinterpret_cast<const uint16_t*>(d_dn + weights_->expert_dn_qs_bytes());
            up_grp.m_count[hi] = static_cast<uint8_t>(ue.m);
            dn_grp.m_count[hi] = static_cast<uint8_t>(ue.m);
            for (int j = 0; j < ue.m; ++j) {
                up_grp.in_slot[hi][j] = ue.tok[j];
                up_grp.out_slot[hi][j] = ue.out_s[j];
                dn_grp.in_slot[hi][j] = ue.out_s[j];
                dn_grp.out_slot[hi][j] = ue.out_s[j];
            }
        }
        kernels::gemv_iq4_nl_multi_batched_bf16(up_grp, I_exp, H, /*fuse_relu2=*/true, compute_stream_);
        kernels::gemv_iq4_nl_multi_batched_bf16(dn_grp, H, I_exp, /*fuse_relu2=*/false, compute_stream_);
    }

    // Record cached-slot read completion for downstream Read-before-Overwrite fences
    CUDA_CHECK(cudaEventRecord(ev_eslot_hits_done_[eslot], compute_stream_));

    // 6. Queue GPU bypass misses using double-buffered d_exp_iq4_slab_[0..1] (NEVER mutates expert_cache_!)
    for (int gi = 0; gi < target_gpu; ++gi) {
        const auto& ue = uniq[miss_u[gi]];
        const int bs = gi & 1;
        uint8_t* d_dst = d_exp_iq4_slab_ + static_cast<size_t>(bs) * stride;
        if (bypass_used_[bs]) {
            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_bypass_done_[bs], 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_dst, lw.h_expert_iq4[ue.e], stride, cudaMemcpyHostToDevice, h2d_stream_));
        CUDA_CHECK(cudaEventRecord(ev_miss_ready_[bs], h2d_stream_));
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_miss_ready_[bs], 0));

        kernels::MultiIq4BatchedGroup up_grp{};
        kernels::MultiIq4BatchedGroup dn_grp{};
        up_grp.x_base = d_norm_buf_;
        up_grp.y_base = d_spec_exp_mid_slots_;
        up_grp.count = 1;
        up_grp.qs[0] = d_dst;
        up_grp.scales[0] = reinterpret_cast<const uint16_t*>(d_dst + weights_->expert_up_qs_bytes());
        up_grp.m_count[0] = static_cast<uint8_t>(ue.m);

        const uint8_t* d_dn = d_dst + weights_->expert_up_bytes();
        dn_grp.x_base = d_spec_exp_mid_slots_;
        dn_grp.y_base = d_spec_exp_slot_out_;
        dn_grp.count = 1;
        dn_grp.qs[0] = d_dn;
        dn_grp.scales[0] = reinterpret_cast<const uint16_t*>(d_dn + weights_->expert_dn_qs_bytes());
        dn_grp.m_count[0] = static_cast<uint8_t>(ue.m);

        for (int j = 0; j < ue.m; ++j) {
            up_grp.in_slot[0][j] = ue.tok[j];
            up_grp.out_slot[0][j] = ue.out_s[j];
            dn_grp.in_slot[0][j] = ue.out_s[j];
            dn_grp.out_slot[0][j] = ue.out_s[j];
        }
        kernels::gemv_iq4_nl_multi_batched_bf16(up_grp, I_exp, H, /*fuse_relu2=*/true, compute_stream_);
        kernels::gemv_iq4_nl_multi_batched_bf16(dn_grp, H, I_exp, /*fuse_relu2=*/false, compute_stream_);
        CUDA_CHECK(cudaEventRecord(ev_bypass_done_[bs], compute_stream_));
        bypass_used_[bs] = true;
    }

    // 7. Wait for CPU workers and upload tiny CPU output slots -> d_spec_exp_slot_out_
    CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_w_ready_, 0));
    if (target_cpu > 0) {
        cpu_pool_.wait();
        for (int i = 0; i < n_cpu_out_slots; ++i) {
            const int s = static_cast<int>(cpu_out_slots[i]);
            CUDA_CHECK(cudaMemcpyAsync(d_spec_exp_slot_out_ + static_cast<size_t>(s) * H,
                                       h_spec_cpu_exp_out_pinned_ + static_cast<size_t>(s) * H,
                                       static_cast<size_t>(H) * sizeof(bf16_t),
                                       cudaMemcpyHostToDevice, compute_stream_));
        }
    }

    // 8. Batched exact ascending expert-ID BF16 combine + shared + block residual
    kernels::moe_combine_6_batched_bf16(d_spec_exp_slot_out_, d_spec_sorted_w_, d_shared_out_,
                                        d_x_in, d_x_out, B, H, compute_stream_);
}

void CascadeEngine::decode_verify_batch_greedy(const int32_t* token_ids, int B, int32_t* pred_tokens_out) {
    if (!spec_scratch_allocated_ || B <= 0 || B > kSpecMaxB) {
        throw std::runtime_error("decode_verify_batch_greedy: invalid B or spec_ngram not enabled");
    }
    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int past_len = state_.attn_seq_len(0);
    if (past_len + B > state_.max_seq_len()) {
        throw std::runtime_error("decode_verify_batch_greedy: KV cache overflow");
    }
    spec_verify_past_len_ = past_len;
    spec_verify_B_ = B;

    // Ensure any prior async bg promotion on h2d_stream_ finished before read-only verify reads cache slots
    if (bg_promo_seq_ > 0ULL) {
        const int last_ev = static_cast<int>(bg_promo_seq_ & (kBgPromoEventRing - 1));
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_bg_promo_done_[last_ev], 0));
    }

    // 1. Upload past_len and B token embeddings
    *h_past_len_pinned_ = past_len;
    CUDA_CHECK(cudaMemcpyAsync(d_past_len_, h_past_len_pinned_, sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream_));
    if (weights_->embeddings_on_host()) {
        for (int b = 0; b < B; ++b) {
            const uint16_t* src = weights_->h_embeddings_pinned + static_cast<size_t>(token_ids[b]) * H;
            std::memcpy(h_emb_stage_ + static_cast<size_t>(b) * H, src, static_cast<size_t>(H) * sizeof(uint16_t));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hidden_a_, h_emb_stage_, static_cast<size_t>(B * H) * sizeof(bf16_t),
                                   cudaMemcpyHostToDevice, compute_stream_));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, token_ids, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, compute_stream_));
        kernels::embedding_lookup_bf16(weights_->d_embeddings, d_token_ids_, d_hidden_a_, B, H, compute_stream_);
    }

    // 2. Run all 52 layers (graphed for B==5, ungraphed batched fallback for B!=5 or --no-graphs)
    if (spec_graphs_ready_ && B == kSpecMaxB) {
        for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
            if (cfg.layer_types[lidx] != LayerType::MoE) continue;
            const int eslot = cfg.layer_type_slot[lidx];
            CUDA_CHECK(cudaGraphLaunch(spec_seg_pre_moe_exec_[eslot], compute_stream_));
            const bf16_t* d_in = (lidx % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
            bf16_t* d_out = (lidx % 2 == 0) ? d_hidden_b_ : d_hidden_a_;
            forward_moe_verify_readonly(lidx, eslot, B, d_in, d_out);
        }
        CUDA_CHECK(cudaGraphLaunch(spec_tail_argmax_exec_, compute_stream_));
    } else {
        const int q_dim = cfg.num_attention_heads * cfg.head_dim;
        const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        const int E = cfg.n_routed_experts;
        const int K_top = cfg.num_experts_per_tok;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        bf16_t* d_cur = d_hidden_a_;
        bf16_t* d_nxt = d_hidden_b_;
        for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
            const auto& lw = weights_->layers[lidx];
            if (lw.type == LayerType::Mamba2) {
                const int mslot = cfg.layer_type_slot[lidx];
                bf16_t* d_ip = d_spec_in_proj_ + static_cast<size_t>(mslot) * kSpecMaxB * cfg.mamba_in_proj_dim;
                kernels::rms_norm_bf16(d_cur, lw.d_norm, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
                if (lw.mamba_is_q8) {
                    const int n_q8 = (lw.mamba_in_q8_rows > 0) ? lw.mamba_in_q8_rows : cfg.mamba_in_proj_dim;
                    const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (cfg.mamba_in_proj_dim - n_q8) : 0;
                    kernels::gemv_q8_0_with_bf16_tail_to_bf16_batched_sm86(
                        d_norm_buf_, lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, n_q8,
                        lw.d_ssm_in_dt_bf16, n_dt, d_ip, B, H, compute_stream_);
                } else {
                    kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_ssm_in, d_ip, B, cfg.mamba_in_proj_dim, H, false, nullptr, compute_stream_);
                }
                kernels::mamba2_conv1d_silu_ro(
                    d_ip, lw.d_conv1d_w, lw.d_conv1d_b,
                    state_.d_conv_state[mslot], d_ssm_xbc_,
                    B, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
                kernels::mamba2_ssm_scan_seq_ro_f32(
                    d_ssm_xbc_, d_ip, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
                    state_.d_ssm_state[mslot], d_ssm_y_,
                    B, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                    cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
                kernels::mamba2_gated_group_rmsnorm(
                    d_ssm_y_, d_ip, lw.d_ssm_norm, d_ssm_normed_,
                    B, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.n_groups, cfg.rms_norm_eps, compute_stream_);
                if (lw.mamba_is_q8) {
                    kernels::gemv_q8_0_to_bf16_batched_sm86(d_ssm_normed_, lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales,
                                                            d_nxt, B, H, cfg.mamba_d_inner, d_cur, compute_stream_);
                } else {
                    kernels::gemv_bf16_batched_sm86(d_ssm_normed_, lw.d_ssm_out, d_nxt, B, H, cfg.mamba_d_inner, false, d_cur, compute_stream_);
                }
            } else if (lw.type == LayerType::Attention) {
                const int aslot = cfg.layer_type_slot[lidx];
                kernels::rms_norm_bf16(d_cur, lw.d_norm, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
                if (lw.attn_is_iq4) {
                    kernels::gemv_iq4_nl_qkv_batched_bf16(
                        d_norm_buf_,
                        lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_q_, q_dim,
                        lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_k_, kv_dim,
                        lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_v_, kv_dim,
                        B, H, compute_stream_);
                } else {
                    kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_q_proj, d_q_, B, q_dim, H, false, nullptr, compute_stream_);
                    kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_k_proj, d_k_, B, kv_dim, H, false, nullptr, compute_stream_);
                    kernels::gemv_bf16_batched_sm86(d_norm_buf_, lw.d_v_proj, d_v_, B, kv_dim, H, false, nullptr, compute_stream_);
                }
                kernels::kv_cache_append_batched_decode_bf16(
                    d_k_, d_v_, state_.d_k_cache[aslot], state_.d_v_cache[aslot],
                    d_past_len_, B, state_.max_seq_len(), cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
                kernels::gqa_flash_decode_batched_bf16(
                    d_q_, state_.d_k_cache[aslot], state_.d_v_cache[aslot], d_attn_out_,
                    d_past_len_, B, state_.max_seq_len(),
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, attn_scale,
                    d_spec_attn_split_m_, d_spec_attn_split_l_, d_spec_attn_split_acc_, kSpecAttnFlashSplits, compute_stream_);
                if (lw.attn_is_iq4) {
                    kernels::gemv_iq4_nl_batched_bf16(d_attn_out_, lw.d_o_proj_iq4.qs, lw.d_o_proj_iq4.scales,
                                                      d_nxt, B, H, q_dim, false, compute_stream_, d_cur);
                } else {
                    kernels::gemv_bf16_batched_sm86(d_attn_out_, lw.d_o_proj, d_nxt, B, H, q_dim, false, d_cur, compute_stream_);
                }
            } else {
                const int eslot = cfg.layer_type_slot[lidx];
                kernels::rms_norm_bf16(d_cur, lw.d_norm, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
                kernels::gemv_bf16_f32w_to_f32_batched_sm86(d_norm_buf_, lw.d_gate_weight, d_router_logits_, B, E, H, compute_stream_);
                kernels::moe_router_topk_f32(
                    d_router_logits_, lw.d_e_score_correction_bias, d_topk_indices_, d_topk_weights_,
                    B, E, K_top, cfg.routed_scaling_factor, compute_stream_);
                forward_moe_verify_readonly(lidx, eslot, B, d_cur, d_nxt);
            }
            std::swap(d_cur, d_nxt);
        }
        kernels::rms_norm_bf16(d_hidden_a_, weights_->d_norm_f, d_norm_buf_, B, H, cfg.rms_norm_eps, compute_stream_);
        if (weights_->lm_head_is_q8()) {
            kernels::gemv_q8_0_to_f32_batched_sm86(d_norm_buf_, weights_->d_lm_head_q8.qs, weights_->d_lm_head_q8.scales,
                                                   d_logits_slice_, B, V, H, compute_stream_);
        } else {
            kernels::gemv_bf16_to_f32_batched_sm86(d_norm_buf_, weights_->d_lm_head, d_logits_slice_, B, V, H, compute_stream_);
        }
        kernels::argmax_f32_batched(d_logits_slice_, B, V,
                                    d_spec_argmax_vals_, d_spec_argmax_idx_, d_spec_argmax_out_,
                                    compute_stream_, d_nonfinite_count_);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_spec_argmax_pinned_, d_spec_argmax_out_,
                               static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    if (h_nonfinite_pinned_ != nullptr && d_nonfinite_count_ != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(h_nonfinite_pinned_, d_nonfinite_count_, sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, compute_stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    for (int b = 0; b < B; ++b) {
        pred_tokens_out[b] = h_spec_argmax_pinned_[b];
    }
}

void CascadeEngine::commit_verify_batch(int commit_a) {
    if (commit_a <= 0 || commit_a > spec_verify_B_) {
        throw std::runtime_error("commit_verify_batch: invalid commit_a");
    }
    const auto& cfg = weights_->config();
    const int E = cfg.n_routed_experts;
    const int K = cfg.num_experts_per_tok;
    const size_t stride = weights_->expert_stride_bytes();

    // 1. Advance all 23 Mamba-2 conv1d + FP32 SSM states over ONLY the commit_a accepted tokens (0-ULP ReplaySSM!)
    if (spec_graphs_ready_) {
        CUDA_CHECK(cudaGraphLaunch(spec_mamba_commit_exec_[commit_a - 1], compute_stream_));
    } else {
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = weights_->layers[l];
            if (lw.type != LayerType::Mamba2) continue;
            const int mslot = cfg.layer_type_slot[l];
            const bf16_t* d_ip = d_spec_in_proj_ + static_cast<size_t>(mslot) * kSpecMaxB * cfg.mamba_in_proj_dim;
            kernels::mamba2_conv1d_silu(
                d_ip, lw.d_conv1d_w, lw.d_conv1d_b,
                state_.d_conv_state[mslot], d_ssm_xbc_,
                commit_a, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
            kernels::mamba2_ssm_scan_commit_f32(
                d_ssm_xbc_, d_ip, lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
                state_.d_ssm_state[mslot],
                commit_a, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
        }
    }

    // 2. Commit KV cache sequence length for ONLY the commit_a accepted tokens
    for (int aslot = 0; aslot < cfg.num_attn_layers; ++aslot) {
        state_.set_attn_seq_len(aslot, spec_verify_past_len_ + commit_a);
    }

    // 3. Commit ExpertCache LRFU decay/scores + accepted-only bg promotions (ZERO rejected-token pollution!)
    int16_t miss_cands[5 * 23 * 6];
    int n_cands = 0;
    for (int b = 0; b < commit_a; ++b) {
        expert_cache_.begin_decode_token();
        for (int eslot = 0; eslot < cfg.num_moe_layers; ++eslot) {
            for (int k = 0; k < K; ++k) {
                const int key = static_cast<int>(spec_routed_keys_[b][eslot * K + k]);
                const int cslot = expert_cache_.lookup_hit(key);
                if (cslot >= 0) {
                    expert_cache_.set_slot_last_read_eslot(cslot, static_cast<int8_t>(eslot));
                } else {
                    miss_cands[n_cands++] = static_cast<int16_t>(key);
                    ++expert_cache_.stats().cpu_misses;
                }
            }
        }
        expert_cache_.unpin_all_active();
    }

    if (opts_.cpu_miss_share > 0.0f && expert_cache_.enabled() && opts_.max_bg_promos_per_tok > 0 && n_cands > 0) {
        std::sort(miss_cands, miss_cands + n_cands);
        n_cands = static_cast<int>(std::unique(miss_cands, miss_cands + n_cands) - miss_cands);
        std::sort(miss_cands, miss_cands + n_cands, [&](int16_t a, int16_t b) {
            const float sa = expert_cache_.key_score(a);
            const float sb = expert_cache_.key_score(b);
            if (sa != sb) return sa > sb;
            return a < b;
        });
        const int budget = std::min(commit_a * opts_.max_bg_promos_per_tok, 4);
        int issued = 0;
        for (int i = 0; i < n_cands && issued < budget; ++i) {
            const int pk = static_cast<int>(miss_cands[i]);
            if (expert_cache_.peek_slot(pk) >= 0) continue;
            if (!expert_cache_.should_admit(pk, ExpertCache::kAdmitMarginBg)) continue;
            const uint8_t* h_src = weights_->all_h_expert_iq4[pk];
            if (h_src == nullptr) continue;
            const int vslot = expert_cache_.allocate_victim_slot(pk);
            const int8_t prev_eslot = expert_cache_.slot_last_read_eslot(vslot);
            if (prev_eslot >= 0) {
                CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_eslot_hits_done_[prev_eslot], 0));
            }
            CUDA_CHECK(cudaMemcpyAsync(expert_cache_.slot_ptr(vslot), h_src, stride,
                                       cudaMemcpyHostToDevice, h2d_stream_));
            const uint64_t seq = ++bg_promo_seq_;
            const int ev_id = static_cast<int>(seq & (kBgPromoEventRing - 1));
            CUDA_CHECK(cudaEventRecord(ev_bg_promo_done_[ev_id], h2d_stream_));
            bg_ev_seq_[ev_id] = seq;
            expert_cache_.set_slot_inflight_ev(vslot, static_cast<int8_t>(ev_id));
            expert_cache_.set_slot_inflight_seq(vslot, seq);
            expert_cache_.set_slot_last_read_eslot(vslot, -1);
            ++expert_cache_.stats().bg_promotions;
            expert_cache_.stats().pcie_expert_bytes += stride;
            ++issued;
        }
        expert_cache_.unpin_all_active();
    }

    stats_.decode_tokens += static_cast<uint64_t>(commit_a);
    stats_.cache = expert_cache_.stats();
    (void)E;
}

int CascadeEngine::seed_cache_from_prefill() {
    if (!expert_cache_.enabled() || !weights_->experts_are_iq4()) return 0;
    const auto ts0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
    CUDA_CHECK(cudaStreamSynchronize(h2d_stream_));
    bg_promo_seq_ = 0;
    std::memset(bg_ev_seq_, 0, sizeof(bg_ev_seq_));
    n_tok_cpu_misses_ = 0;
    drip_head_ = 0;
    drip_count_ = 0;
    const int seeded = expert_cache_.seed_from_prefill_counts(
        weights_->all_h_expert_iq4, weights_->config().n_routed_experts, h2d_stream_);
    last_seeded_slots_ = seeded;
    last_seed_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
    needs_seed_ = false;
    return seeded;
}

void CascadeEngine::ensure_span_host_buffers(int span_tokens) {
    if (span_tokens <= span_host_cap_) return;
    auto free_h = [](auto*& p) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    };
    free_h(h_span_topk_idx_);
    free_h(h_span_topk_w_);
    free_h(h_span_buck_tok_);
    free_h(h_span_buck_w_);
    const size_t n = static_cast<size_t>(span_tokens) * weights_->config().num_experts_per_tok;
    CUDA_CHECK(cudaMallocHost(&h_span_topk_idx_, n * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_span_topk_w_, n * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_span_buck_tok_, n * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_span_buck_w_, n * sizeof(float)));
    span_host_cap_ = span_tokens;
}

bool CascadeEngine::forward_tokens_spanned(const int32_t* h_token_ids, int T,
                                           std::vector<float>& h_last_logits_out,
                                           double* out_mean_nll,
                                           const std::atomic<bool>* cancel_flag,
                                           const std::function<void(int, int)>& on_prefill_progress,
                                           bool* out_cancelled,
                                           int past_len,
                                           int total_prompt_tokens,
                                           bool capture_prefix_spans) {
    if (out_cancelled != nullptr) *out_cancelled = false;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire);
    };
    // Parity fix #2: evaluate short-prompt bailout against total_prompt_tokens (not suffix T).
    const int eff_total = (total_prompt_tokens > 0) ? total_prompt_tokens : (past_len + T);
    if (opts_.disable_span_prefill || eff_total < 128 || !weights_->experts_are_iq4() || !expert_cache_.enabled()) {
        return false;
    }
    if (is_cancelled()) {
        if (out_cancelled != nullptr) *out_cancelled = true;
        return true;
    }

    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int E = cfg.n_routed_experts;
    const int K = cfg.num_experts_per_tok;
    const int I_exp = cfg.moe_intermediate_size;
    const int I_sh = cfg.moe_shared_expert_intermediate_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const size_t stride = weights_->expert_stride_bytes();
    if (E != 128 || (E % kSpanBankBatches) != 0) return false;

    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    constexpr int kExpTileM = 2048;
    constexpr int kDefaultMaxSpan = 32768;
    // Parity fix #1: when prefix cache is enabled, both cold and warm use prefix_cache_span.
    const int default_max_span = (opts_.prefix_cache && opts_.prefix_cache_span > 0)
        ? opts_.prefix_cache_span : kDefaultMaxSpan;
    const int span_cap = (opts_.force_span_tokens > 0) ? opts_.force_span_tokens : default_max_span;

    // Single-charge borrow-refusal gate (upstream d85e63059, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all):
    // Charge ONLY the prefill borrow against (backed_cache - locked - reserved_f32_tail).
    // Never double-charge RuntimeState KV/SSM which was already allocated before cache sizing!
    const size_t reserved_tail = f32_scratch_aliased_
        ? (static_cast<size_t>(n_scratch_slots_) * expert_cache_.slot_bytes()) : 0ULL;
    const size_t locked_b = expert_cache_.locked_bytes();
    const size_t backed_b = expert_cache_.backed_bytes();
    const size_t avail_borrow = (backed_b > locked_b + reserved_tail)
        ? (backed_b - locked_b - reserved_tail) : 0ULL;

    const size_t bank_bytes = align256(static_cast<size_t>(E) * stride);
    const size_t w_mat_bytes = align256(static_cast<size_t>(std::max(I_sh, I_exp)) * H * sizeof(bf16_t));
    const size_t exp_in_bytes = align256(static_cast<size_t>(kExpTileM) * H * sizeof(bf16_t));
    const size_t exp_mid_bytes = align256(static_cast<size_t>(kExpTileM) * I_exp * sizeof(bf16_t));
    const size_t exp_out_bytes = align256(static_cast<size_t>(kExpTileM) * H * sizeof(bf16_t));

    // Optional words-tail (upstream 88dbb98c6, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all): caches dequantized BF16 dense weights across all chunks of a span.
    const size_t words_in_bytes = align256(static_cast<size_t>(cfg.mamba_in_proj_dim) * H * sizeof(bf16_t));
    const size_t words_out_bytes = align256(static_cast<size_t>(H) * cfg.mamba_d_inner * sizeof(bf16_t));
    const size_t words_total_bytes = words_in_bytes + words_out_bytes; // ~73.8 MiB (also fits Attn Q+K+V+O = 44.6 MiB)

    auto mandatory_borrow_bytes = [&](int S) -> size_t {
        const size_t hidden_bytes = align256(static_cast<size_t>(S) * H * sizeof(bf16_t));
        const size_t meta_bytes = align256(static_cast<size_t>(S) * K * sizeof(int32_t));
        return 2ULL * bank_bytes + 4ULL * hidden_bytes + 2ULL * w_mat_bytes +
               exp_in_bytes + exp_mid_bytes + exp_out_bytes + 4ULL * meta_bytes;
    };

    // Graceful step-down to widest whole-chunk multi-chunk span that fits (never collapse all-or-nothing to 1-chunk!)
    int chosen_span = 0;
    const int max_s = std::min(T, span_cap);
    if (mandatory_borrow_bytes(max_s) <= avail_borrow) {
        chosen_span = max_s;
    } else {
        for (int s = (max_s / max_chunk_tokens_) * max_chunk_tokens_; s >= max_chunk_tokens_; s -= max_chunk_tokens_) {
            if (s > 0 && mandatory_borrow_bytes(s) <= avail_borrow) {
                chosen_span = s;
                break;
            }
        }
    }
    if (chosen_span < std::min(T, max_chunk_tokens_)) {
        return false;
    }

    // Streams-tail without words-tail fallback (upstream 88dbb98c6, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all)
    // Parity fix #4: evaluate words-tail decision against min(total_prompt_tokens, span_cap) so cold and warm agree.
    const int words_ref_span = std::min(eff_total, span_cap);
    const bool use_words_cache = (mandatory_borrow_bytes(words_ref_span) + words_total_bytes <= avail_borrow);

    // Drain elastic cache behind its fixed VA (decode CUDA Graphs never reference d_pool_!)
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
    CUDA_CHECK(cudaStreamSynchronize(h2d_stream_));
    size_t arena_bytes = 0;
    uint8_t* arena = expert_cache_.drain_for_prefill(&arena_bytes);
    if (arena == nullptr || arena_bytes < mandatory_borrow_bytes(chosen_span) + reserved_tail) {
        expert_cache_.return_from_prefill();
        return false;
    }

    // RAII guard ensures all three streams sync and expert_cache_.return_from_prefill()
    // ALWAYS runs on normal exit, cancellation, or exception unwind.
    struct PrefillArenaGuard {
        CascadeEngine* self;
        bool active = true;
        void release_clean() {
            if (!active) return;
            active = false;
            CUDA_CHECK(cudaStreamSynchronize(self->h2d_stream_));
            CUDA_CHECK(cudaStreamSynchronize(self->d2h_stream_));
            CUDA_CHECK(cudaStreamSynchronize(self->compute_stream_));
            self->expert_cache_.return_from_prefill();
            self->needs_seed_ = true;
        }
        ~PrefillArenaGuard() {
            if (!active) return;
            active = false;
            cudaStreamSynchronize(self->h2d_stream_);
            cudaStreamSynchronize(self->d2h_stream_);
            cudaStreamSynchronize(self->compute_stream_);
            self->expert_cache_.return_from_prefill();
            self->needs_seed_ = true;
        }
    } arena_guard{this, true};

    ensure_span_host_buffers(chosen_span);

    // Slice borrowed buffers sequentially from fixed-VA arena (256-byte aligned; reserved_tail untouched!)
    size_t cur_off = 0;
    auto take = [&](size_t nb) -> uint8_t* {
        uint8_t* p = arena + cur_off;
        cur_off += align256(nb);
        return p;
    };
    uint8_t* d_bank[2] = {take(bank_bytes), take(bank_bytes)};
    const size_t hidden_bytes = align256(static_cast<size_t>(chosen_span) * H * sizeof(bf16_t));
    bf16_t* d_span_hidden_a = reinterpret_cast<bf16_t*>(take(hidden_bytes));
    bf16_t* d_span_hidden_b = reinterpret_cast<bf16_t*>(take(hidden_bytes));
    bf16_t* d_span_norm = reinterpret_cast<bf16_t*>(take(hidden_bytes));
    bf16_t* d_span_shared_out = reinterpret_cast<bf16_t*>(take(hidden_bytes));
    bf16_t* d_span_w0 = reinterpret_cast<bf16_t*>(take(w_mat_bytes));
    bf16_t* d_span_w1 = reinterpret_cast<bf16_t*>(take(w_mat_bytes));
    bf16_t* d_span_exp_in = reinterpret_cast<bf16_t*>(take(exp_in_bytes));
    bf16_t* d_span_exp_mid = reinterpret_cast<bf16_t*>(take(exp_mid_bytes));
    bf16_t* d_span_exp_out = reinterpret_cast<bf16_t*>(take(exp_out_bytes));
    const size_t meta_bytes = align256(static_cast<size_t>(chosen_span) * K * sizeof(int32_t));
    int32_t* d_span_topk_idx = reinterpret_cast<int32_t*>(take(meta_bytes));
    float* d_span_topk_w = reinterpret_cast<float*>(take(meta_bytes));
    int32_t* d_span_buck_tok = reinterpret_cast<int32_t*>(take(meta_bytes));
    float* d_span_buck_w = reinterpret_cast<float*>(take(meta_bytes));

    bf16_t* d_words_in = nullptr;
    bf16_t* d_words_out = nullptr;
    if (use_words_cache) {
        d_words_in = reinterpret_cast<bf16_t*>(take(words_in_bytes));
        d_words_out = reinterpret_cast<bf16_t*>(take(words_out_bytes));
    }

    // Build eslot -> layer_idx lookup table
    int eslot_to_lidx[23];
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[i] == LayerType::MoE) {
            eslot_to_lidx[cfg.layer_type_slot[i]] = i;
        }
    }

    // Double-buffered layer-ahead bank prefetch state (survives short tail spans & span boundaries, #1146 / 34f5fc3bd, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all)
    int bank_eslot[2] = {-1, -1};
    bool bank_needs_done_wait[2] = {false, false};
    constexpr int kBatchExperts = 128 / kSpanBankBatches; // 8 experts/batch (42.8 MiB)

    auto start_bank_prefetch = [&](int bank, int target_eslot) {
        if (target_eslot < 0 || bank_eslot[bank] == target_eslot) {
            return; // Already resident or in-flight: resume without re-copying!
        }
        if (bank_needs_done_wait[bank]) {
            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_bank_done_[bank], 0));
            bank_needs_done_wait[bank] = false;
        }
        const auto& mlw = weights_->layers[eslot_to_lidx[target_eslot]];
        void* dsts[kBatchExperts];
        const void* srcs[kBatchExperts];
        size_t lens[kBatchExperts];
        for (int bi = 0; bi < kSpanBankBatches; ++bi) {
            for (int j = 0; j < kBatchExperts; ++j) {
                const int e = bi * kBatchExperts + j;
                dsts[j] = d_bank[bank] + static_cast<size_t>(e) * stride;
                srcs[j] = mlw.h_expert_iq4[e];
                lens[j] = stride;
            }
            memcpy_batch_h2d_async(dsts, srcs, lens, kBatchExperts, h2d_stream_);
            CUDA_CHECK(cudaEventRecord(ev_bank_batch_ready_[bank][bi], h2d_stream_));
        }
        bank_eslot[bank] = target_eslot;
    };

    double nll_sum = 0.0;
    int nll_count = 0;
    std::vector<float> h_slice;
    if (out_mean_nll != nullptr && T > 1) {
        h_slice.resize(static_cast<size_t>(32) * V);
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    int cur_bank = 0;
    // Prime MoE layer 0 immediately on h2d_stream_ (overlaps with embeddings + L0 Mamba!)
    start_bank_prefetch(cur_bank, 0);

    for (int span_off = 0; span_off < T; span_off += chosen_span) {
        if (is_cancelled()) {
            arena_guard.release_clean();
            if (out_cancelled != nullptr) *out_cancelled = true;
            return true;
        }
        const int span_T = std::min(chosen_span, T - span_off);
        const bool is_last_span = (span_off + span_T == T);

        bf16_t* d_cur = d_span_hidden_a;
        bf16_t* d_nxt = d_span_hidden_b;

        // Embeddings for full span in chunks of max_chunk_tokens_.
        // When embeddings live on host, forward_embeddings stages through single h_emb_stage_, so wait
        // for each async H2D copy to finish before the CPU overwrites h_emb_stage_ for the next chunk!
        for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
            if (is_cancelled()) {
                arena_guard.release_clean();
                if (out_cancelled != nullptr) *out_cancelled = true;
                return true;
            }
            const int cT = std::min(max_chunk_tokens_, span_T - c0);
            forward_embeddings(h_token_ids + span_off + c0, cT, d_cur + static_cast<int64_t>(c0) * H);
            if (weights_->embeddings_on_host() && c0 + cT < span_T) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            }
        }

        for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
            if (is_cancelled()) {
                arena_guard.release_clean();
                if (out_cancelled != nullptr) *out_cancelled = true;
                return true;
            }
            const LayerType lt = cfg.layer_types[lidx];
            const auto& lw = weights_->layers[lidx];

            if (lt == LayerType::Mamba2) {
                const int mslot = cfg.layer_type_slot[lidx];
                if (use_words_cache && lw.mamba_is_q8) {
                    const int n_q8 = (lw.mamba_in_q8_rows > 0) ? lw.mamba_in_q8_rows : cfg.mamba_in_proj_dim;
                    const int n_dt = (lw.d_ssm_in_dt_bf16 != nullptr) ? (cfg.mamba_in_proj_dim - n_q8) : 0;
                    kernels::dequant_q8_0_to_bf16(lw.d_ssm_in_q8.qs, lw.d_ssm_in_q8.scales, d_words_in, n_q8, H, compute_stream_);
                    kernels::dequant_q8_0_to_bf16(lw.d_ssm_out_q8.qs, lw.d_ssm_out_q8.scales, d_words_out, H, cfg.mamba_d_inner, compute_stream_);
                    for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                        const int cT = std::min(max_chunk_tokens_, span_T - c0);
                        const bf16_t* x_in = d_cur + static_cast<int64_t>(c0) * H;
                        bf16_t* x_out = d_nxt + static_cast<int64_t>(c0) * H;
                        kernels::rms_norm_bf16(x_in, lw.d_norm, d_norm_buf_, cT, H, cfg.rms_norm_eps, compute_stream_);
                        kernels::linear_bf16_ldc(cublas_, d_norm_buf_, d_words_in, d_ssm_proj_, cT, n_q8, H, cfg.mamba_in_proj_dim);
                        if (n_dt > 0) {
                            kernels::linear_bf16_ldc(cublas_, d_norm_buf_, lw.d_ssm_in_dt_bf16, d_ssm_proj_ + n_q8,
                                                     cT, n_dt, H, cfg.mamba_in_proj_dim);
                        }
                        kernels::mamba2_conv1d_silu(
                            d_ssm_proj_, lw.d_conv1d_w, lw.d_conv1d_b,
                            state_.d_conv_state[mslot], d_ssm_xbc_,
                            cT, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim, cfg.conv_kernel, compute_stream_);
                        kernels::mamba2_ssm_scan_f32(
                            d_ssm_xbc_, d_ssm_proj_,
                            lw.d_dt_bias, lw.d_ssm_a, lw.d_ssm_d,
                            state_.d_ssm_state[mslot], d_ssm_y_,
                            cT, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.mamba_conv_dim,
                            cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups, compute_stream_);
                        kernels::mamba2_gated_group_rmsnorm(
                            d_ssm_y_, d_ssm_proj_, lw.d_ssm_norm, d_ssm_normed_,
                            cT, cfg.mamba_in_proj_dim, cfg.mamba_d_inner, cfg.n_groups, cfg.rms_norm_eps, compute_stream_);
                        kernels::linear_bf16(cublas_, d_ssm_normed_, d_words_out, d_mixer_out_, cT, H, cfg.mamba_d_inner);
                        kernels::add_residual_bf16(x_in, d_mixer_out_, x_out, static_cast<int64_t>(cT) * H, compute_stream_);
                    }
                } else {
                    for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                        const int cT = std::min(max_chunk_tokens_, span_T - c0);
                        forward_mamba_layer(lidx, d_cur + static_cast<int64_t>(c0) * H, cT, d_nxt + static_cast<int64_t>(c0) * H);
                    }
                }
            } else if (lt == LayerType::Attention) {
                const int aslot = cfg.layer_type_slot[lidx];
                if (use_words_cache && lw.attn_is_iq4) {
                    // Dequant Q, K, V, O ONCE for the entire span into the 73.8 MiB words-tail scratch!
                    bf16_t* d_w_q = d_words_in; // 21.0 MiB
                    bf16_t* d_w_k = d_w_q + static_cast<size_t>(q_dim) * H; // 1.31 MiB
                    bf16_t* d_w_v = d_w_k + static_cast<size_t>(kv_dim) * H; // 1.31 MiB
                    bf16_t* d_w_o = d_words_out; // 21.0 MiB
                    kernels::dequant_iq4_nl_to_bf16(lw.d_q_proj_iq4.qs, lw.d_q_proj_iq4.scales, d_w_q, q_dim, H, compute_stream_, true);
                    kernels::dequant_iq4_nl_to_bf16(lw.d_k_proj_iq4.qs, lw.d_k_proj_iq4.scales, d_w_k, kv_dim, H, compute_stream_, true);
                    kernels::dequant_iq4_nl_to_bf16(lw.d_v_proj_iq4.qs, lw.d_v_proj_iq4.scales, d_w_v, kv_dim, H, compute_stream_, true);
                    kernels::dequant_iq4_nl_to_bf16(lw.d_o_proj_iq4.qs, lw.d_o_proj_iq4.scales, d_w_o, H, q_dim, compute_stream_, true);
                    bf16_t* k_cache = opts_.kv_int8 ? nullptr : state_.d_k_cache[aslot];
                    bf16_t* v_cache = opts_.kv_int8 ? nullptr : state_.d_v_cache[aslot];
                    int8_t* k_q8 = opts_.kv_int8 ? state_.d_k_cache_q8[aslot] : nullptr;
                    int8_t* v_q8 = opts_.kv_int8 ? state_.d_v_cache_q8[aslot] : nullptr;
                    uint16_t* k_sc = opts_.kv_int8 ? state_.d_k_scale_q8[aslot] : nullptr;
                    uint16_t* v_sc = opts_.kv_int8 ? state_.d_v_scale_q8[aslot] : nullptr;
                    for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                        const int cT = std::min(max_chunk_tokens_, span_T - c0);
                        const int past_len = state_.attn_seq_len(aslot);
                        if (past_len + cT > state_.max_seq_len()) {
                            throw std::runtime_error("forward_tokens_spanned: KV cache overflow");
                        }
                        const bf16_t* x_in = d_cur + static_cast<int64_t>(c0) * H;
                        bf16_t* x_out = d_nxt + static_cast<int64_t>(c0) * H;
                        kernels::rms_norm_bf16(x_in, lw.d_norm, d_norm_buf_, cT, H, cfg.rms_norm_eps, compute_stream_);
                        kernels::linear_bf16(cublas_, d_norm_buf_, d_w_q, d_q_, cT, q_dim, H);
                        kernels::linear_bf16(cublas_, d_norm_buf_, d_w_k, d_k_, cT, kv_dim, H);
                        kernels::linear_bf16(cublas_, d_norm_buf_, d_w_v, d_v_, cT, kv_dim, H);
                        if (opts_.kv_int8) {
                            kernels::kv_cache_append_q8_bf16(d_k_, d_v_, k_q8, v_q8, k_sc, v_sc,
                                                             cT, past_len, state_.max_seq_len(),
                                                             cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
                            kernels::gqa_causal_attention_q8_bf16(
                                d_q_, k_q8, v_q8, k_sc, v_sc, d_attn_out_, cT, past_len, state_.max_seq_len(),
                                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, attn_scale, compute_stream_);
                        } else {
                            kernels::kv_cache_append_bf16(d_k_, d_v_, k_cache, v_cache, cT, past_len, state_.max_seq_len(),
                                                          cfg.num_key_value_heads, cfg.head_dim, compute_stream_);
                            kernels::gqa_causal_attention_bf16(
                                d_q_, k_cache, v_cache, d_attn_out_, cT, past_len, state_.max_seq_len(),
                                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, attn_scale, compute_stream_);
                        }
                        state_.set_attn_seq_len(aslot, past_len + cT);
                        kernels::linear_bf16(cublas_, d_attn_out_, d_w_o, d_mixer_out_, cT, H, q_dim);
                        kernels::add_residual_bf16(x_in, d_mixer_out_, x_out, static_cast<int64_t>(cT) * H, compute_stream_);
                    }
                } else {
                    for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                        const int cT = std::min(max_chunk_tokens_, span_T - c0);
                        forward_attention_layer(lidx, d_cur + static_cast<int64_t>(c0) * H, cT, d_nxt + static_cast<int64_t>(c0) * H);
                    }
                }
            } else {
                // MoE layer across the full span_T tokens:
                const int eslot = cfg.layer_type_slot[lidx];

                // Ensure current bank has eslot (no-op if already prefetched) and IMMEDIATELY start
                // layer-ahead prefetch for next_eslot into the twin bank!
                start_bank_prefetch(cur_bank, eslot);
                const int nxt_bank = cur_bank ^ 1;
                const int next_eslot = (eslot + 1 < cfg.num_moe_layers) ? (eslot + 1) : (!is_last_span ? 0 : -1);
                if (next_eslot >= 0) {
                    start_bank_prefetch(nxt_bank, next_eslot);
                }

                // 1. RMSNorm + FP32 Router + Top-K across full span, then pinned async D2H doorbell BEFORE shared expert!
                kernels::rms_norm_bf16(d_cur, lw.d_norm, d_span_norm, span_T, H, cfg.rms_norm_eps, compute_stream_);
                for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                    const int cT = std::min(max_chunk_tokens_, span_T - c0);
                    kernels::cast_bf16_to_f32(d_span_norm + static_cast<int64_t>(c0) * H, d_norm_f32_,
                                              static_cast<int64_t>(cT) * H, compute_stream_);
                    kernels::linear_f32(cublas_, d_norm_f32_, lw.d_gate_weight, d_router_logits_, cT, E, H);
                    kernels::moe_router_topk_f32(
                        d_router_logits_, lw.d_e_score_correction_bias,
                        d_span_topk_idx + static_cast<int64_t>(c0) * K,
                        d_span_topk_w + static_cast<int64_t>(c0) * K,
                        cT, E, K, cfg.routed_scaling_factor, compute_stream_);
                }
                const size_t tk_elems = static_cast<size_t>(span_T) * K;
                CUDA_CHECK(cudaEventRecord(ev_router_done_, compute_stream_));
                CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, ev_router_done_, 0));
                CUDA_CHECK(cudaMemcpyAsync(h_span_topk_idx_, d_span_topk_idx, tk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, d2h_stream_));
                CUDA_CHECK(cudaMemcpyAsync(h_span_topk_w_, d_span_topk_w, tk_elems * sizeof(float), cudaMemcpyDeviceToHost, d2h_stream_));
                CUDA_CHECK(cudaEventRecord(ev_d2h_done_, d2h_stream_));

                // 2. IMMEDIATELY run shared expert (dequantized ONCE per span!) + zero d_nxt on compute_stream_!
                if (lw.shared_is_iq4) {
                    kernels::dequant_iq4_nl_to_bf16(lw.d_shared_up_iq4.qs, lw.d_shared_up_iq4.scales, d_span_w0, I_sh, H, compute_stream_, true);
                    kernels::dequant_iq4_nl_to_bf16(lw.d_shared_down_iq4.qs, lw.d_shared_down_iq4.scales, d_span_w1, H, I_sh, compute_stream_, true);
                    for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                        const int cT = std::min(max_chunk_tokens_, span_T - c0);
                        kernels::linear_bf16(cublas_, d_span_norm + static_cast<int64_t>(c0) * H, d_span_w0, d_shared_mid_, cT, I_sh, H);
                        kernels::relu2_bf16_inplace(d_shared_mid_, static_cast<int64_t>(cT) * I_sh, compute_stream_);
                        kernels::linear_bf16(cublas_, d_shared_mid_, d_span_w1, d_span_shared_out + static_cast<int64_t>(c0) * H, cT, H, I_sh);
                    }
                } else {
                    for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                        const int cT = std::min(max_chunk_tokens_, span_T - c0);
                        kernels::linear_bf16(cublas_, d_span_norm + static_cast<int64_t>(c0) * H, lw.d_shared_up, d_shared_mid_, cT, I_sh, H);
                        kernels::relu2_bf16_inplace(d_shared_mid_, static_cast<int64_t>(cT) * I_sh, compute_stream_);
                        kernels::linear_bf16(cublas_, d_shared_mid_, lw.d_shared_down, d_span_shared_out + static_cast<int64_t>(c0) * H, cT, H, I_sh);
                    }
                }
                CUDA_CHECK(cudaMemsetAsync(d_nxt, 0, static_cast<size_t>(span_T) * H * sizeof(bf16_t), compute_stream_));

                // 3. Wait for router D2H while shared expert computes, bucketize in flat pinned buffers, upload packed buckets
                CUDA_CHECK(cudaEventSynchronize(ev_d2h_done_));

                if (opts_.tinker_dump_routing) {
                    if (tinker_pf_counts_.size() != 2944) tinker_pf_counts_.assign(2944, 0);
                    for (int t = 0; t < span_T; ++t) {
                        for (int k = 0; k < K; ++k) {
                            ++tinker_pf_counts_[static_cast<size_t>(eslot) * E + h_span_topk_idx_[t * K + k]];
                        }
                    }
                }
                // Parity fix #5: use global_pos = past_len + span_off + t against total_prompt_tokens.
                if (opts_.track_prefill_counts && eff_total > 1) {
                    const int tail_start = std::max(0, eff_total - 2048);
                    const int hot_start = std::max(0, eff_total - 512);
                    if (past_len + span_off + span_T > tail_start) {
                        const int t0 = std::max(0, tail_start - (past_len + span_off));
                        for (int t = t0; t < span_T; ++t) {
                            const int global_pos = past_len + span_off + t;
                            const uint32_t w = (global_pos >= hot_start) ? 4u : 1u;
                            for (int k = 0; k < K; ++k) {
                                expert_cache_.record_prefill_use(eslot * E + h_span_topk_idx_[t * K + k], w);
                            }
                        }
                    }
                }

                const bool layer_k4 = ((opts_.tinker_k4_mask >> eslot) & 1u) != 0u;
                int exp_cnt[128] = {};
                int exp_off[128] = {};
                int exp_cur[128] = {};
                int total_pairs = 0;
                auto token_k_keep = [&](int t, float& out_renorm) -> int {
                    int k_keep = layer_k4 ? 4 : K;
                    float sum_all = 0.0f;
                    for (int k = 0; k < K; ++k) sum_all += h_span_topk_w_[t * K + k];
                    if (!layer_k4 && opts_.tinker_dynamic_tau > 0.0f && eslot > 0 && sum_all > 0.0f) {
                        while (k_keep > 4 && (h_span_topk_w_[t * K + (k_keep - 1)] / sum_all) < opts_.tinker_dynamic_tau) {
                            --k_keep;
                        }
                    }
                    out_renorm = 1.0f;
                    if (k_keep < K && opts_.tinker_k4_renorm) {
                        float sum_k = 0.0f;
                        for (int k = 0; k < k_keep; ++k) sum_k += h_span_topk_w_[t * K + k];
                        if (sum_k > 1e-12f) out_renorm = sum_all / sum_k;
                    }
                    return k_keep;
                };
                for (int t = 0; t < span_T; ++t) {
                    float dummy_rn = 1.0f;
                    const int k_keep = token_k_keep(t, dummy_rn);
                    for (int k = 0; k < k_keep; ++k) {
                        ++exp_cnt[h_span_topk_idx_[t * K + k]];
                    }
                }
                for (int e = 0; e < E; ++e) {
                    exp_off[e] = total_pairs;
                    exp_cur[e] = total_pairs;
                    total_pairs += exp_cnt[e];
                }
                for (int t = 0; t < span_T; ++t) {
                    float renorm_scale = 1.0f;
                    const int k_keep = token_k_keep(t, renorm_scale);
                    for (int k = 0; k < k_keep; ++k) {
                        const int e = h_span_topk_idx_[t * K + k];
                        const int pos = exp_cur[e]++;
                        h_span_buck_tok_[pos] = t;
                        h_span_buck_w_[pos] = h_span_topk_w_[t * K + k] * renorm_scale;
                    }
                }

                if (total_pairs > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d_span_buck_tok, h_span_buck_tok_, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, d2h_stream_));
                    CUDA_CHECK(cudaMemcpyAsync(d_span_buck_w, h_span_buck_w_, static_cast<size_t>(total_pairs) * sizeof(float),
                                               cudaMemcpyHostToDevice, d2h_stream_));
                    CUDA_CHECK(cudaEventRecord(ev_w_ready_, d2h_stream_));
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_w_ready_, 0));
                }

                // 4. Execute all 128 routed experts in ascending ID order (0..127), waiting per 8-expert batch!
                //    Each active expert is dequantized (__ldcs) ONCE for the entire span and tiled at kExpTileM=2048.
                for (int bi = 0; bi < kSpanBankBatches; ++bi) {
                    bool batch_has_work = false;
                    for (int j = 0; j < kBatchExperts; ++j) {
                        if (exp_cnt[bi * kBatchExperts + j] > 0) { batch_has_work = true; break; }
                    }
                    if (!batch_has_work) continue;
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, ev_bank_batch_ready_[cur_bank][bi], 0));

                    for (int j = 0; j < kBatchExperts; ++j) {
                        const int e = bi * kBatchExperts + j;
                        const int M = exp_cnt[e];
                        if (M == 0) continue;

                        const uint8_t* d_slab = d_bank[cur_bank] + static_cast<size_t>(e) * stride;
                        const uint8_t* d_up_qs = d_slab;
                        const uint16_t* d_up_sc = reinterpret_cast<const uint16_t*>(d_slab + weights_->expert_up_qs_bytes());
                        const uint8_t* d_dn_qs = d_slab + weights_->expert_up_bytes();
                        const uint16_t* d_dn_sc = reinterpret_cast<const uint16_t*>(d_dn_qs + weights_->expert_dn_qs_bytes());
                        const int32_t* d_tok_e = d_span_buck_tok + exp_off[e];
                        const float* d_w_e = d_span_buck_w + exp_off[e];

                        if (M == 1) {
                            kernels::moe_gather_tokens_bf16(d_span_norm, d_tok_e, d_span_exp_in, 1, H, compute_stream_);
                            kernels::gemv_iq4_nl_bf16(d_span_exp_in, d_up_qs, d_up_sc, d_span_exp_mid, 1, I_exp, H, /*fuse_relu2=*/true, compute_stream_);
                            kernels::gemv_iq4_nl_bf16(d_span_exp_mid, d_dn_qs, d_dn_sc, d_span_exp_out, 1, H, I_exp, /*fuse_relu2=*/false, compute_stream_);
                            kernels::moe_scatter_weighted_add_bf16(d_span_exp_out, d_tok_e, d_w_e, d_nxt, 1, H, compute_stream_);
                        } else {
                            kernels::dequant_iq4_nl_to_bf16(d_up_qs, d_up_sc, d_span_w0, I_exp, H, compute_stream_, /*streaming_ldcs=*/true);
                            kernels::dequant_iq4_nl_to_bf16(d_dn_qs, d_dn_sc, d_span_w1, H, I_exp, compute_stream_, /*streaming_ldcs=*/true);
                            for (int m0 = 0; m0 < M; m0 += kExpTileM) {
                                const int mt = std::min(kExpTileM, M - m0);
                                kernels::moe_gather_tokens_bf16(d_span_norm, d_tok_e + m0, d_span_exp_in, mt, H, compute_stream_);
                                kernels::linear_bf16(cublas_, d_span_exp_in, d_span_w0, d_span_exp_mid, mt, I_exp, H);
                                kernels::relu2_bf16_inplace(d_span_exp_mid, static_cast<int64_t>(mt) * I_exp, compute_stream_);
                                kernels::linear_bf16(cublas_, d_span_exp_mid, d_span_w1, d_span_exp_out, mt, H, I_exp);
                                kernels::moe_scatter_weighted_add_bf16(d_span_exp_out, d_tok_e + m0, d_w_e + m0, d_nxt, mt, H, compute_stream_);
                            }
                        }
                    }
                }
                CUDA_CHECK(cudaEventRecord(ev_bank_done_[cur_bank], compute_stream_));
                bank_needs_done_wait[cur_bank] = true;
                cur_bank = nxt_bank;

                // Exact BF16 combine order: mixer_out = bf16(routed + shared), x_out = bf16(x_in + mixer_out)
                kernels::add_residual_bf16(d_nxt, d_span_shared_out, d_nxt, static_cast<int64_t>(span_T) * H, compute_stream_);
                kernels::add_residual_bf16(d_cur, d_nxt, d_nxt, static_cast<int64_t>(span_T) * H, compute_stream_);
            }
            std::swap(d_cur, d_nxt);
            if (on_prefill_progress && ((lidx & 3) == 3)) {
                const int est_done = past_len + span_off + (span_T * (lidx + 1)) / cfg.num_hidden_layers;
                on_prefill_progress(est_done, eff_total);
            }
        }

        if (is_cancelled()) {
            arena_guard.release_clean();
            if (out_cancelled != nullptr) *out_cancelled = true;
            return true;
        }
        if (on_prefill_progress) {
            on_prefill_progress(past_len + span_off + span_T, eff_total);
        }

        // Slice P: Capture full aligned span checkpoint after lidx == 51 finishes cleanly (never partial/cancelled).
        if (capture_prefix_spans && prefix_cache_.enabled()) {
            const int active_span = prefix_cache_.span_tokens();
            const int span_end_global = past_len + span_off + span_T;
            if (active_span > 0 && span_T == active_span && (span_end_global % active_span) == 0 && !is_cancelled()) {
                capture_span_checkpoint(span_end_global, h_token_ids + span_off, span_T, cancel_flag);
            }
        }

        // Final norm + optional NLL + last logits (d_exp_w_f32_ sits untouched in reserved_tail!)
        if (out_mean_nll != nullptr && T > 1) {
            const int n_nll_in_span = is_last_span ? (span_T - 1) : span_T;
            for (int c0 = 0; c0 < span_T; c0 += max_chunk_tokens_) {
                const int cT = std::min(max_chunk_tokens_, span_T - c0);
                kernels::rms_norm_bf16(d_cur + static_cast<int64_t>(c0) * H, weights_->d_norm_f, d_norm_buf_,
                                       cT, H, cfg.rms_norm_eps, compute_stream_);
                const int n_nll_chunk = std::max(0, std::min(cT, n_nll_in_span - c0));
                for (int s0 = 0; s0 < n_nll_chunk; s0 += 32) {
                    const int sT = std::min(32, n_nll_chunk - s0);
                    const bf16_t* x_sub = d_norm_buf_ + static_cast<int64_t>(s0) * H;
                    if (weights_->lm_head_is_q8()) {
                        launch_q8_lm_head_f32(x_sub, d_logits_slice_, sT);
                    } else {
                        kernels::linear_bf16_to_f32(cublas_, x_sub, weights_->d_lm_head, d_logits_slice_, sT, V, H);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(h_slice.data(), d_logits_slice_,
                                               static_cast<size_t>(sT) * V * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                    for (int r = 0; r < sT; ++r) {
                        const float* row = h_slice.data() + static_cast<size_t>(r) * V;
                        const int target = h_token_ids[span_off + c0 + s0 + r + 1];
                        float max_v = row[0];
                        for (int v = 1; v < V; ++v) {
                            if (row[v] > max_v) max_v = row[v];
                        }
                        double sum_exp = 0.0;
                        for (int v = 0; v < V; ++v) {
                            sum_exp += std::exp(static_cast<double>(row[v] - max_v));
                        }
                        const double log_z = static_cast<double>(max_v) + std::log(sum_exp);
                        nll_sum += log_z - static_cast<double>(row[target]);
                        ++nll_count;
                    }
                }
                if (is_last_span && c0 + cT == span_T) {
                    const bf16_t* last_row = d_norm_buf_ + static_cast<int64_t>(cT - 1) * H;
                    if (weights_->lm_head_is_q8()) {
                        launch_q8_lm_head_f32(last_row, d_logits_slice_, 1);
                    } else {
                        kernels::linear_bf16_to_f32(cublas_, last_row, weights_->d_lm_head, d_logits_slice_, 1, V, H);
                    }
                    h_last_logits_out.resize(V);
                    CUDA_CHECK(cudaMemcpyAsync(h_last_logits_out.data(), d_logits_slice_,
                                               static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                }
            }
        } else if (is_last_span) {
            kernels::rms_norm_bf16(d_cur + static_cast<int64_t>(span_T - 1) * H, weights_->d_norm_f, d_norm_buf_,
                                   1, H, cfg.rms_norm_eps, compute_stream_);
            if (weights_->lm_head_is_q8()) {
                launch_q8_lm_head_f32(d_norm_buf_, d_logits_slice_, 1);
            } else {
                kernels::linear_bf16_to_f32(cublas_, d_norm_buf_, weights_->d_lm_head, d_logits_slice_, 1, V, H);
            }
            h_last_logits_out.resize(V);
            CUDA_CHECK(cudaMemcpyAsync(h_last_logits_out.data(), d_logits_slice_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        }
    }

    if (out_mean_nll != nullptr) {
        *out_mean_nll = (nll_count > 0) ? (nll_sum / static_cast<double>(nll_count)) : 0.0;
    }

    // Return borrowed fixed-VA arena cleanly to ExpertCache for decode seeding
    arena_guard.release_clean();
    return true;
}

void CascadeEngine::forward_tokens(const int32_t* h_token_ids, int T,
                                   std::vector<float>& h_last_logits_out,
                                   double* out_mean_nll,
                                   const ForwardHooks* hooks,
                                   const std::atomic<bool>* cancel_flag,
                                   const std::function<void(int, int)>& on_prefill_progress,
                                   int past_len,
                                   int total_prompt_tokens,
                                   bool capture_prefix_spans) {
    if (T <= 0) {
        throw std::runtime_error("forward_tokens: T must be positive");
    }
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire);
    };
    if (is_cancelled()) {
        h_last_logits_out.clear();
        return;
    }

    const int eff_total = (total_prompt_tokens > 0) ? total_prompt_tokens : (past_len + T);

    // Parity fix #3: fast streaming / CUDA-graphed path fires only when total_prompt_tokens == 1
    // (equivalently past_len == 0 && T == 1), never on a T_suffix == 1 continuation.
    if (eff_total == 1 && hooks == nullptr && out_mean_nll == nullptr && weights_->experts_are_iq4()) {
        decode_step_greedy(h_token_ids[0], &h_last_logits_out);
        if (on_prefill_progress) on_prefill_progress(1, 1);
        return;
    }

    // Ensure any prior decode background promotions or bypass DMAs complete before T>1 prefill,
    // and evict aliased FP32 scratch tail slots so peek_slot() never reads them during T>1 prefill!
    if (weights_->experts_are_iq4()) {
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        CUDA_CHECK(cudaStreamSynchronize(h2d_stream_));
        if (f32_scratch_aliased_ && expert_cache_.enabled()) {
            expert_cache_.evict_tail_slots(n_scratch_slots_);
        }
        expert_cache_.reset_fence_metadata();
        bypass_used_[0] = false;
        bypass_used_[1] = false;
        n_tok_cpu_misses_ = 0;
        drip_head_ = 0;
        drip_count_ = 0;
    }

    // Wide-span multi-chunk prefill via fixed-VA elastic cache borrow & double-buffered layer-ahead banks
    bool spanned_cancelled = false;
    if (hooks == nullptr &&
        forward_tokens_spanned(h_token_ids, T, h_last_logits_out, out_mean_nll,
                               cancel_flag, on_prefill_progress, &spanned_cancelled,
                               past_len, eff_total, capture_prefix_spans)) {
        if (spanned_cancelled || is_cancelled()) {
            h_last_logits_out.clear();
            return;
        }
        if (eff_total > 1 && weights_->experts_are_iq4() &&
            expert_cache_.enabled() && opts_.auto_seed_cache && needs_seed_) {
            seed_cache_from_prefill();
        }
        return;
    }

    const auto& cfg = weights_->config();
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;

    double nll_sum = 0.0;
    int nll_count = 0;
    std::vector<float> h_slice;
    if (out_mean_nll != nullptr && T > 1) {
        h_slice.resize(static_cast<size_t>(32) * V);
    }

    for (int offset = 0; offset < T; offset += max_chunk_tokens_) {
        if (is_cancelled()) {
            h_last_logits_out.clear();
            return;
        }
        const int cT = std::min(max_chunk_tokens_, T - offset);
        const bool is_last_chunk = (offset + cT == T);

        bf16_t* d_cur = d_hidden_a_;
        bf16_t* d_nxt = d_hidden_b_;

        forward_embeddings(h_token_ids + offset, cT, d_cur);
        if (hooks && hooks->on_embeddings) {
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            hooks->on_embeddings(d_cur, cT);
        }

        for (int lidx = 0; lidx < cfg.num_hidden_layers; ++lidx) {
            if (is_cancelled()) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                h_last_logits_out.clear();
                return;
            }
            const LayerType lt = cfg.layer_types[lidx];
            if (lt == LayerType::Mamba2) {
                forward_mamba_layer(lidx, d_cur, cT, d_nxt);
                if (hooks && hooks->on_layer_out) {
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                    hooks->on_layer_out(lidx, d_nxt, cT, nullptr);
                }
            } else if (lt == LayerType::Attention) {
                forward_attention_layer(lidx, d_cur, cT, d_nxt);
                if (hooks && hooks->on_layer_out) {
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                    hooks->on_layer_out(lidx, d_nxt, cT, nullptr);
                }
            } else {
                MoeDebugOut dbg;
                const bool want_dbg = (hooks && hooks->on_layer_out && hooks->capture_moe_debug_for_layer[lidx]);
                forward_moe_layer(lidx, d_cur, cT, d_nxt, want_dbg ? &dbg : nullptr, past_len + offset, eff_total);
                if (hooks && hooks->on_layer_out) {
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                    hooks->on_layer_out(lidx, d_nxt, cT, want_dbg ? &dbg : nullptr);
                }
            }
            std::swap(d_cur, d_nxt);
        }

        kernels::rms_norm_bf16(d_cur, weights_->d_norm_f, d_norm_buf_, cT, H, cfg.rms_norm_eps, compute_stream_);
        if (hooks && hooks->on_norm_f) {
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            hooks->on_norm_f(d_norm_buf_, cT);
        }

        if (out_mean_nll != nullptr && T > 1) {
            const int n_nll_in_chunk = is_last_chunk ? (cT - 1) : cT;
            for (int s0 = 0; s0 < n_nll_in_chunk; s0 += 32) {
                const int sT = std::min(32, n_nll_in_chunk - s0);
                const bf16_t* x_sub = d_norm_buf_ + static_cast<int64_t>(s0) * H;
                if (weights_->lm_head_is_q8()) {
                    launch_q8_lm_head_f32(x_sub, d_logits_slice_, sT);
                } else {
                    kernels::linear_bf16_to_f32(cublas_, x_sub, weights_->d_lm_head, d_logits_slice_, sT, V, H);
                }
                CUDA_CHECK(cudaMemcpyAsync(h_slice.data(), d_logits_slice_,
                                           static_cast<size_t>(sT) * V * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                for (int r = 0; r < sT; ++r) {
                    const float* row = h_slice.data() + static_cast<size_t>(r) * V;
                    const int target = h_token_ids[offset + s0 + r + 1];
                    float max_v = row[0];
                    for (int v = 1; v < V; ++v) {
                        if (row[v] > max_v) max_v = row[v];
                    }
                    double sum_exp = 0.0;
                    for (int v = 0; v < V; ++v) {
                        sum_exp += std::exp(static_cast<double>(row[v] - max_v));
                    }
                    const double log_z = static_cast<double>(max_v) + std::log(sum_exp);
                    nll_sum += log_z - static_cast<double>(row[target]);
                    ++nll_count;
                }
            }
        }

        if (is_last_chunk) {
            const bf16_t* last_row = d_norm_buf_ + static_cast<int64_t>(cT - 1) * H;
            if (weights_->lm_head_is_q8()) {
                launch_q8_lm_head_f32(last_row, d_logits_slice_, 1);
            } else {
                kernels::linear_bf16_to_f32(cublas_, last_row, weights_->d_lm_head, d_logits_slice_, 1, V, H);
            }
            h_last_logits_out.resize(V);
            CUDA_CHECK(cudaMemcpyAsync(h_last_logits_out.data(), d_logits_slice_,
                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        }

        if (on_prefill_progress) {
            on_prefill_progress(offset + cT, T);
        }
    }

    if (out_mean_nll != nullptr) {
        *out_mean_nll = (nll_count > 0) ? (nll_sum / static_cast<double>(nll_count)) : 0.0;
    }

    if (is_cancelled()) {
        h_last_logits_out.clear();
        return;
    }

    // Step 6c: Automatic recency-weighted SLRU cache seeding at prefill -> decode transition when cache is cold
    if (T > 1 && hooks == nullptr && weights_->experts_are_iq4() &&
        expert_cache_.enabled() && opts_.auto_seed_cache && needs_seed_) {
        seed_cache_from_prefill();
    }
}

int32_t sample_next_token_f32(const std::vector<float>& logits, float temperature, float top_p, std::mt19937_64& rng) {
    const int V = static_cast<int>(logits.size());
    if (V <= 0) {
        throw std::runtime_error("sample_next_token_f32: empty logits");
    }

    // Exact greedy argmax (lowest index wins ties, matching GPU argmax_f32 and eval CLI)
    if (temperature <= 0.0f) {
        float best_v = -3.402823466e+38f;
        int32_t best_i = 0;
        for (int v = 0; v < V; ++v) {
            const float val = logits[v];
            if (!std::isfinite(val)) {
                throw std::runtime_error("Non-finite logits detected at vocab index " + std::to_string(v));
            }
            if (val > best_v) {
                best_v = val;
                best_i = v;
            }
        }
        return best_i;
    }

    float max_l = -3.402823466e+38f;
    int32_t argmax_i = 0;
    for (int v = 0; v < V; ++v) {
        const float val = logits[v];
        if (!std::isfinite(val)) {
            throw std::runtime_error("Non-finite logits detected at vocab index " + std::to_string(v));
        }
        if (val > max_l) {
            max_l = val;
            argmax_i = v;
        }
    }

    const float inv_t = 1.0f / temperature;
    if (!std::isfinite(inv_t)) {
        return argmax_i;
    }
    const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);

    if (!use_top_p) {
        double Z = 0.0;
        std::vector<float> probs(static_cast<size_t>(V), 0.0f);
        for (int v = 0; v < V; ++v) {
            const float val = logits[v];
            if (!std::isfinite(val)) continue;
            const float scaled = (val - max_l) * inv_t;
            if (scaled > -30.0f) {
                const float p = std::exp(scaled);
                probs[v] = p;
                Z += static_cast<double>(p);
            }
        }
        if (!(Z > 0.0) || !std::isfinite(Z)) return argmax_i;
        std::uniform_real_distribution<double> dist(0.0, Z);
        const double u = dist(rng);
        double cdf = 0.0;
        for (int v = 0; v < V; ++v) {
            cdf += static_cast<double>(probs[v]);
            if (cdf >= u) return v;
        }
        return argmax_i;
    }

    struct Cand {
        float prob;
        int32_t id;
    };
    std::vector<Cand> cands;
    cands.reserve(512);
    double Z = 0.0;
    for (int v = 0; v < V; ++v) {
        const float val = logits[v];
        if (!std::isfinite(val)) continue;
        const float scaled = (val - max_l) * inv_t;
        if (scaled > -20.0f) {
            const float p = std::exp(scaled);
            Z += static_cast<double>(p);
            cands.push_back({p, v});
        }
    }
    if (cands.empty() || !(Z > 0.0) || !std::isfinite(Z)) return argmax_i;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.prob != b.prob) return a.prob > b.prob;
        return a.id < b.id;
    });

    const double cutoff = static_cast<double>(top_p) * Z;
    double kept_sum = 0.0;
    size_t kept_n = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        kept_sum += static_cast<double>(cands[i].prob);
        kept_n = i + 1;
        if (kept_sum >= cutoff) break;
    }
    if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) return cands[0].id;

    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    const double u = dist(rng);
    double cdf = 0.0;
    for (size_t i = 0; i < kept_n; ++i) {
        cdf += static_cast<double>(cands[i].prob);
        if (cdf >= u) return cands[i].id;
    }
    return cands[kept_n - 1].id;
}

RepeatCycleDetector::RepeatCycleDetector(int window, int repeats, int max_period)
    : window_(window), repeats_(repeats), max_period_(max_period) {
    if (!enabled()) return;
    constexpr uint64_t kBase = 1315423911ULL | 1ULL;
    pow_base_ = 1ULL;
    for (int i = 0; i < window_; ++i) {
        pow_base_ *= kBase;
    }
}

int RepeatCycleDetector::push_and_check(const std::vector<int32_t>& gen_ids) {
    if (!enabled() || gen_ids.empty()) return 0;
    constexpr uint64_t kBase = 1315423911ULL | 1ULL;
    auto mix = [](int32_t tok) -> uint64_t {
        return static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL;
    };

    const int n = static_cast<int>(gen_ids.size());
    const int idx = n - 1;
    const uint64_t m_in = mix(gen_ids[idx]);
    if (idx < window_) {
        cur_hash_ = cur_hash_ * kBase + m_in;
    } else {
        cur_hash_ = cur_hash_ * kBase + m_in - mix(gen_ids[idx - window_]) * pow_base_;
    }
    win_hashes_.push_back(cur_hash_);

    if (n < window_ + (repeats_ - 1)) return 0;
    const int max_p = std::min(max_period_, (n - window_) / (repeats_ - 1));
    const uint64_t h0 = win_hashes_[idx];

    for (int p = 1; p <= max_p; ++p) {
        bool hash_match = true;
        for (int k = 1; k < repeats_; ++k) {
            if (win_hashes_[idx - k * p] != h0) {
                hash_match = false;
                break;
            }
        }
        if (!hash_match) continue;

        // Exact token-by-token verification (zero hash-collision risk)
        bool exact = true;
        const int off_cur = n - window_;
        for (int k = 1; k < repeats_ && exact; ++k) {
            const int off_prev = n - k * p - window_;
            for (int j = 0; j < window_; ++j) {
                if (gen_ids[off_cur + j] != gen_ids[off_prev + j]) {
                    exact = false;
                    break;
                }
            }
        }
        // For periods longer than W, verify contiguous full-period equality so non-repeating gaps cannot false-fire
        if (exact && p > window_) {
            const int off_a = n - p;
            const int off_b = n - 2 * p;
            for (int j = 0; j < p; ++j) {
                if (gen_ids[off_a + j] != gen_ids[off_b + j]) {
                    exact = false;
                    break;
                }
            }
        }
        if (exact) return p;
    }
    return 0;
}

void apply_logit_penalties(std::vector<float>& logits,
                           const std::vector<int32_t>& seen_tokens,
                           const std::vector<int32_t>& tok_counts,
                           float frequency_penalty,
                           float presence_penalty) {
    if (frequency_penalty == 0.0f && presence_penalty == 0.0f) return;
    const int V = static_cast<int>(logits.size());
    for (int32_t v : seen_tokens) {
        if (v < 0 || v >= V) continue;
        const int32_t c = tok_counts[v];
        if (c > 0) {
            logits[v] -= frequency_penalty * static_cast<float>(c) + presence_penalty;
        }
    }
}

void NgramDrafter::init(const std::vector<int32_t>& prompt_ids) {
    head_.assign(static_cast<size_t>(kBuckets), -1);
    hist_.clear();
    prev_.clear();
    hist_.reserve(prompt_ids.size() + 1024);
    prev_.reserve(prompt_ids.size() + 1024);
    for (int32_t tok : prompt_ids) {
        push_token(tok);
    }
}

void NgramDrafter::push_token(int32_t tok) {
    const int pos = static_cast<int>(hist_.size());
    hist_.push_back(tok);
    if (pos >= 3) {
        const uint32_t b = hash4(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], tok);
        prev_.push_back(head_[b]);
        head_[b] = pos;
    } else {
        prev_.push_back(-1);
    }
}

int NgramDrafter::propose(int32_t out_draft[kDraftK], int min_n_override) const {
    const int cur = static_cast<int>(hist_.size()) - 1;
    const int n_min = (min_n_override > 0) ? min_n_override : ((hist_.size() >= 16384) ? 6 : 4);
    if (cur < n_min) return 0;

    const int32_t t3 = hist_[cur];
    const int32_t t2 = hist_[cur - 1];
    const int32_t t1 = hist_[cur - 2];
    const int32_t t0 = hist_[cur - 3];
    const uint32_t b = hash4(t0, t1, t2, t3);

    int best_p = -1;
    int best_len = 0;
    constexpr int kMaxProbe = 64;
    constexpr int kMaxMatch = 16;
    int probes = 0;
    for (int p = head_[b]; p >= n_min - 1 && probes < kMaxProbe; p = prev_[p], ++probes) {
        if (p >= cur) continue;
        if (hist_[p] != t3 || hist_[p - 1] != t2 || hist_[p - 2] != t1 || hist_[p - 3] != t0) {
            continue;
        }
        int m = 4;
        while (m < kMaxMatch && p - m >= 0 && cur - m >= 0 && hist_[p - m] == hist_[cur - m]) {
            ++m;
        }
        if (m >= n_min && m > best_len) {
            best_len = m;
            best_p = p;
            if (m == kMaxMatch) break;
        }
    }
    if (best_p < 0) return 0;

    for (int j = 0; j < kDraftK; ++j) {
        const int src_idx = best_p + 1 + j;
        if (src_idx <= cur) {
            out_draft[j] = hist_[src_idx];
        } else {
            out_draft[j] = out_draft[src_idx - cur - 1];
        }
    }
    return kDraftK;
}

GenerateResult CascadeEngine::generate(const std::vector<int32_t>& prompt_ids,
                                       const GenerateParams& params,
                                       const std::function<bool(int32_t, int)>& on_token,
                                       const std::atomic<bool>* cancel_flag,
                                       const std::function<void(int, int)>& on_prefill_progress,
                                       const std::function<void(int, double)>& on_cache_event) {
    if (weights_ == nullptr) {
        throw std::runtime_error("generate: engine not initialized");
    }
    if (prompt_ids.empty()) {
        throw std::runtime_error("generate: prompt_ids must not be empty");
    }
    const auto& cfg = weights_->config();
    const int V = cfg.vocab_size;
    const int T = static_cast<int>(prompt_ids.size());
    if (T > state_.max_seq_len()) {
        throw std::runtime_error("generate: prompt_tokens (" + std::to_string(T) +
                                 ") exceeds max_seq_len (" + std::to_string(state_.max_seq_len()) + ")");
    }
    for (int i = 0; i < T; ++i) {
        if (prompt_ids[i] < 0 || prompt_ids[i] >= V) {
            throw std::runtime_error("generate: prompt token ID out of range at index " +
                                     std::to_string(i) + ": " + std::to_string(prompt_ids[i]));
        }
    }

    auto is_eos = [&](int32_t tok) {
        for (int32_t e : params.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    GenerateResult res;
    res.prompt_tokens = T;

    const int avail_ctx = state_.max_seq_len() - T;
    const int req_max = std::max(0, params.max_tokens);
    const int eff_max = std::min(req_max, std::max(0, avail_ctx));
    if (eff_max == 0) {
        res.stop_reason = (avail_ctx <= 0 && req_max > 0) ? "ctx_limit" : "length";
        return res;
    }

    const bool prefix_active = opts_.prefix_cache && prefix_cache_.enabled();
    const bool allow_cache = prefix_active && params.cache_prompt;
    std::vector<float> logits;

    try {
        reset_decode_stats();
        reset_nonfinite_logit_count();

        if (!allow_cache) {
            // Either prefix cache is OFF (unchanged mainline path) or request opted out
            // (Row 4: mandatory slot eviction via reset_state() and no checkpoint recording).
            reset_state(params.clear_expert_cache);

            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
                res.stop_reason = "cancelled";
                res.completion_tokens = 0;
                return res;
            }
            if (on_prefill_progress) {
                on_prefill_progress(0, T);
            }

            const auto t_pf0 = std::chrono::steady_clock::now();
            forward_tokens(prompt_ids.data(), T, logits, nullptr, nullptr, cancel_flag, on_prefill_progress);
            const double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
            res.cached_tokens = 0;
            res.prefill_tokens_computed = T;
            res.restore_s = 0.0;
            res.seed_s = last_seed_s();
            res.prefill_s = std::max(1e-9, pf_wall_s - res.seed_s);
            res.prefill_tps = static_cast<double>(res.prefill_tokens_computed) / res.prefill_s;

            if ((cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) || logits.empty()) {
                res.stop_reason = "cancelled";
                res.completion_tokens = 0;
                return res;
            }
        } else {
            // Slice P: prefix cache active for this request.
            const std::array<uint8_t, 32> cur_fp = build_prefix_config_fingerprint();
            if (prefix_cache_.slot().config_sha256 != cur_fp) {
                prefix_cache_.invalidate_with_config(cur_fp);
            }
            const PrefixLookupResult hit = prefix_cache_.lookup(prompt_ids.data(), T, cur_fp);

            bool restored = false;
            PrefixHitKind restored_kind = PrefixHitKind::Miss;
            int restored_C = 0;
            double restore_s = 0.0;
            if (hit.kind != PrefixHitKind::Miss && hit.ckpt != nullptr) {
                const MambaCheckpoint ckpt_copy = *hit.ckpt;
                if (restore_prefix_checkpoint(ckpt_copy, prompt_ids.data(), T, cur_fp, restore_s)) {
                    restored = true;
                    restored_kind = hit.kind;
                    restored_C = ckpt_copy.pos;
                }
            }

            if (restored && restored_kind == PrefixHitKind::Exact) {
                // Row 2: exact-repeat hit (suffix == 0) — skip prefill and keep ExpertCache intact.
                res.cached_tokens = restored_C;
                res.prefill_tokens_computed = 0;
                res.restore_s = restore_s;
                res.seed_s = 0.0;
                res.prefill_s = 0.0;
                res.prefill_tps = 0.0;
                logits = prefix_cache_.slot().exact_ckpt.last_logits;
                if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
                    res.cached_tokens = 0;
                    res.stop_reason = "cancelled";
                    res.completion_tokens = 0;
                    return res;
                }
                if (on_prefill_progress) {
                    on_prefill_progress(T, T);
                }
            } else {
                int past_len = 0;
                if (restored && restored_kind == PrefixHitKind::Span) {
                    // Row 1: branch/extension hit at span boundary C < T.
                    prefix_cache_.prepare_branch_hit(restored_C);
                    past_len = restored_C;
                    res.cached_tokens = restored_C;
                    res.restore_s = restore_s;
                } else {
                    // Row 3 (or failed verify fallback): total eviction and cold prefill.
                    reset_state(params.clear_expert_cache);
                    past_len = 0;
                    res.cached_tokens = 0;
                    res.restore_s = 0.0;
                }

                if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
                    prefix_cache_.on_cancel_at_span_boundary(prefix_cache_.valid_kv_len());
                    res.cached_tokens = 0;
                    res.stop_reason = "cancelled";
                    res.completion_tokens = 0;
                    return res;
                }
                if (on_prefill_progress) {
                    on_prefill_progress(past_len, T);
                }

                const int suffix_len = T - past_len;
                const auto t_pf0 = std::chrono::steady_clock::now();
                forward_tokens(prompt_ids.data() + past_len, suffix_len, logits, nullptr, nullptr,
                               cancel_flag, on_prefill_progress,
                               /*past_len=*/past_len, /*total_prompt_tokens=*/T,
                               /*capture_prefix_spans=*/true);
                const double pf_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                res.prefill_tokens_computed = suffix_len;
                res.seed_s = last_seed_s();
                res.prefill_s = std::max(1e-9, pf_wall_s - res.seed_s);
                res.prefill_tps = static_cast<double>(res.prefill_tokens_computed) / res.prefill_s;

                if ((cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) || logits.empty()) {
                    // Row 5: retain completed span checkpoints <= C_done; clear exact_ckpt.
                    prefix_cache_.on_cancel_at_span_boundary(prefix_cache_.valid_kv_len());
                    res.cached_tokens = 0;
                    res.stop_reason = "cancelled";
                    res.completion_tokens = 0;
                    return res;
                }

                // Never cache non-finite logits (SF-7 / Row 6).
                bool all_finite = true;
                for (float v : logits) {
                    if (!std::isfinite(v)) {
                        all_finite = false;
                        break;
                    }
                }
                if (all_finite) {
                    capture_exact_checkpoint(prompt_ids.data(), T, logits, cancel_flag);
                    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
                        prefix_cache_.on_cancel_at_span_boundary(prefix_cache_.valid_kv_len());
                        res.cached_tokens = 0;
                        res.stop_reason = "cancelled";
                        res.completion_tokens = 0;
                        return res;
                    }
                } else {
                    prefix_cache_.invalidate();
                }
            }
        }

        const bool greedy = (params.temperature <= 0.0f);
    const bool has_penalties = (params.frequency_penalty != 0.0f || params.presence_penalty != 0.0f);
    std::mt19937_64 rng;
    if (!greedy) {
        const uint64_t seed_val = params.has_seed
            ? params.seed
            : (static_cast<uint64_t>(std::random_device{}()) ^
               static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
        rng.seed(seed_val);
    }

    std::vector<int32_t> tok_counts;
    std::vector<int32_t> seen_tokens;
    if (has_penalties) {
        tok_counts.assign(static_cast<size_t>(V), 0);
        seen_tokens.reserve(std::min(eff_max, 1024));
    }
    auto record_seen = [&](int32_t tok) {
        if (has_penalties && tok >= 0 && tok < V) {
            if (tok_counts[tok] == 0) seen_tokens.push_back(tok);
            ++tok_counts[tok];
        }
    };

    RepeatCycleDetector repeat_det(params.repeat_window, params.repeat_count, params.repeat_max_period);

    res.generated_ids.reserve(static_cast<size_t>(eff_max));
    int32_t next_tok = sample_next_token_f32(logits, params.temperature, params.top_p, rng);
    if (on_cache_event) {
        on_cache_event(res.cached_tokens, res.restore_s);
    }
    res.generated_ids.push_back(next_tok);
    record_seen(next_tok);
    repeat_det.push_and_check(res.generated_ids);

    if (is_eos(next_tok)) {
        res.stop_reason = "eos";
        res.eos_token_hit = next_tok;
    } else if (on_token && !on_token(next_tok, 0)) {
        res.stop_reason = "stop";
    } else if (opts_.spec_ngram && greedy && !has_penalties && spec_scratch_allocated_ && weights_->experts_are_iq4()) {
        // Slice E: Lossless in-engine n-gram speculative decode (B=1 fallback when no match, B=5 verify on match)
        NgramDrafter drafter;
        drafter.init(prompt_ids);
        drafter.push_token(next_tok);

        int dec_steps = 0;
        const auto t_dec0 = std::chrono::steady_clock::now();
        while (static_cast<int>(res.generated_ids.size()) < eff_max) {
            const int remain = eff_max - static_cast<int>(res.generated_ids.size());
            int32_t draft[NgramDrafter::kDraftK];
            const bool can_spec = (remain >= 2) && (state_.attn_seq_len(0) + kSpecMaxB <= state_.max_seq_len());
            const int k_draft = can_spec ? drafter.propose(draft, opts_.spec_ngram_min) : 0;

            ++res.spec_rounds;
            if (k_draft == NgramDrafter::kDraftK) {
                ++res.spec_triggered_rounds;
                res.spec_draft_proposed += static_cast<uint64_t>(k_draft);
                int32_t batch_in[kSpecMaxB] = {next_tok, draft[0], draft[1], draft[2], draft[3]};
                int32_t pred_out[kSpecMaxB] = {};
                decode_verify_batch_greedy(batch_in, kSpecMaxB, pred_out);
                if (const uint64_t nf = last_nonfinite_logit_count(); nf > 0ULL) {
                    throw std::runtime_error("Non-finite logits detected during speculative verify (count=" +
                                             std::to_string(nf) + ")");
                }

                int n_acc = 0;
                while (n_acc < k_draft && pred_out[n_acc] == draft[n_acc]) {
                    ++n_acc;
                }
                const int max_emit = std::min(n_acc + 1, remain);
                int emitted = 0;
                bool stop_now = false;
                for (int j = 0; j < max_emit; ++j) {
                    const int32_t tok = pred_out[j];
                    const int step_idx = static_cast<int>(res.generated_ids.size());
                    res.generated_ids.push_back(tok);
                    drafter.push_token(tok);
                    ++emitted;
                    ++dec_steps;
                    if (is_eos(tok)) {
                        res.stop_reason = "eos";
                        res.eos_token_hit = tok;
                        stop_now = true;
                        break;
                    }
                    if (on_token && !on_token(tok, step_idx)) {
                        res.stop_reason = "stop";
                        stop_now = true;
                        break;
                    }
                    const int rep_period = repeat_det.push_and_check(res.generated_ids);
                    if (rep_period > 0) {
                        res.stop_reason = "repeat_breaker";
                        res.repeat_breaker_fired = true;
                        res.repeat_period = rep_period;
                        res.repeat_window = params.repeat_window;
                        res.repeat_count = params.repeat_count;
                        stop_now = true;
                        break;
                    }
                }
                res.spec_draft_accepted += static_cast<uint64_t>(std::max(0, emitted - 1));
                commit_verify_batch(emitted);
                next_tok = pred_out[emitted - 1];
                if (stop_now) break;
            } else {
                const int step_idx = static_cast<int>(res.generated_ids.size());
                next_tok = decode_step_greedy(next_tok, nullptr);
                if (const uint64_t nf = last_nonfinite_logit_count(); nf > 0ULL) {
                    throw std::runtime_error("Non-finite logits detected during greedy decode (count=" +
                                             std::to_string(nf) + ")");
                }
                ++dec_steps;
                res.generated_ids.push_back(next_tok);
                drafter.push_token(next_tok);
                if (is_eos(next_tok)) {
                    res.stop_reason = "eos";
                    res.eos_token_hit = next_tok;
                    break;
                }
                if (on_token && !on_token(next_tok, step_idx)) {
                    res.stop_reason = "stop";
                    break;
                }
                const int rep_period = repeat_det.push_and_check(res.generated_ids);
                if (rep_period > 0) {
                    res.stop_reason = "repeat_breaker";
                    res.repeat_breaker_fired = true;
                    res.repeat_period = rep_period;
                    res.repeat_window = params.repeat_window;
                    res.repeat_count = params.repeat_count;
                    break;
                }
            }
        }
        res.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        res.decode_tps = (dec_steps > 0 && res.decode_s > 0.0)
            ? (static_cast<double>(dec_steps) / res.decode_s) : 0.0;
    } else {
        int dec_steps = 0;
        const auto t_dec0 = std::chrono::steady_clock::now();
        for (int step = 1; step < eff_max; ++step) {
            if (greedy && !has_penalties) {
                next_tok = decode_step_greedy(next_tok, nullptr);
                if (const uint64_t nf = last_nonfinite_logit_count(); nf > 0ULL) {
                    throw std::runtime_error("Non-finite logits detected during greedy decode (count=" +
                                             std::to_string(nf) + ")");
                }
            } else {
                decode_step_greedy(next_tok, &logits);
                if (has_penalties) {
                    apply_logit_penalties(logits, seen_tokens, tok_counts,
                                          params.frequency_penalty, params.presence_penalty);
                }
                next_tok = sample_next_token_f32(logits, params.temperature, params.top_p, rng);
            }
            ++dec_steps;
            res.generated_ids.push_back(next_tok);
            record_seen(next_tok);
            if (is_eos(next_tok)) {
                res.stop_reason = "eos";
                res.eos_token_hit = next_tok;
                break;
            }
            if (on_token && !on_token(next_tok, step)) {
                res.stop_reason = "stop";
                break;
            }
            const int rep_period = repeat_det.push_and_check(res.generated_ids);
            if (rep_period > 0) {
                res.stop_reason = "repeat_breaker";
                res.repeat_breaker_fired = true;
                res.repeat_period = rep_period;
                res.repeat_window = params.repeat_window;
                res.repeat_count = params.repeat_count;
                break;
            }
        }
        res.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        res.decode_tps = (dec_steps > 0 && res.decode_s > 0.0)
            ? (static_cast<double>(dec_steps) / res.decode_s) : 0.0;
    }

        if (res.stop_reason.empty()) {
            res.stop_reason = (eff_max < req_max) ? "ctx_limit" : "length";
        }
        res.completion_tokens = static_cast<int>(res.generated_ids.size());
        return res;
    } catch (...) {
        if (prefix_cache_.enabled()) {
            prefix_cache_.invalidate();
        }
        throw;
    }
}

} // namespace cascade
