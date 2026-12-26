#pragma once

#include "common.h"
#include "cpu_iq4_worker.h"
#include "expert_cache.h"
#include "model_config.h"
#include "prefix_cache.h"
#include "runtime_state.h"
#include "safetensors_loader.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace cascade {

struct EngineOptions {
    // VRAM hot-expert cache sizing:
    //   -1 = auto-fit inside <= 7.5 GiB total VRAM (target ~7,350 MiB total incl. desktop/context)
    //    0 = disabled (no VRAM expert cache)
    //   >0 = explicit cache budget in MiB
    int moe_cache_mib = -1;
    // Fraction of MoE cache misses dispatched concurrently to CPU AVX-512 workers (0.0 .. 1.0)
    float cpu_miss_share = 0.0f;
    // Number of persistent AVX-512 CPU worker threads (when cpu_miss_share > 0)
    int cpu_threads = 8;
    // Enable CUDA-graphed single-slot decode segments
    bool use_cuda_graphs = true;
    // Enable per-layer-family GPU/host profiling timers during decode
    bool enable_profile_timing = false;
    // Record recency-weighted expert frequencies during T>1 prefill (zero added GPU sync)
    bool track_prefill_counts = true;
    // Automatically seed VRAM SLRU cache from prefill counts at prefill -> decode transition when cold
    bool auto_seed_cache = true;
    // Step 6c redesign: Deadline-aware dynamic miss partition (M<=2 -> g=0,c=M; M>=3 -> g=1,c=M-1)
    // + global end-of-token Top-B CPU-idle paced promotion when cpu_miss_share > 0.
    // Setting cpu_miss_share == 0.0 forces GPU-only (c=0, g=M).
    bool dynamic_miss_partition = true;
    // Cap on globally ranked CPU-idle background promotions per decode token.
    // Slice C Promotion Policy A/B (bg=0 vs bg=1 = 5.35 MiB/step, upstream PR #1088 pattern (schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all)):
    // bg=1 fits inside the 1.3 ms end-of-token LM-Head/L0-Mamba idle window and beats bg=0 at
    // 4k (+1.89 tok/s -> 104.21) and 128k (+1.54 tok/s -> 89.37). Configurable via --max-bg-promos N.
    int max_bg_promos_per_tok = 1;

    // Tinker sandbox probe controls (default OFF -> bit-exact shipped behavior)
    bool tinker_dump_routing = false;   // record per-expert counts[2944] & top-6 weights across prefill+decode
    uint32_t tinker_k4_mask = 0;        // bit eslot (0..22): drop ranks 4,5 (K=6->4) on that MoE layer
    bool tinker_k4_renorm = false;      // true: rescale surviving weights to sum6; false: no-renorm (lower rel_l2!)
    float tinker_dynamic_tau = 0.0f;    // >0: on eslot>0, drop ranks 4/5 if w_rank / sum6 < tau
    bool disable_span_prefill = false;  // test-only override to force 1-chunk prefill for equivalence verification
    int force_span_tokens = 0;          // test-only cap on span tokens (0 = auto widest fitting up to 32768)

    // Slice E: In-engine n-gram/prompt-lookup speculative decoding (default OFF -> 0 extra VRAM, 0 slots lost)
    bool spec_ngram = false;
    int spec_ngram_min = 0;             // 0 = auto (4 for ctx < 16384, 6 for ctx >= 16384); >0 = explicit min n

    // Slice F: Opt-in INT8 + per-token-head FP16 scale KV cache (default OFF -> f16 KV path untouched!)
    bool kv_int8 = false;

    // Slice P: Opt-in cross-request single-slot prefix cache (default OFF -> 0 B host RAM, kDefaultMaxSpan=32768)
    bool prefix_cache = false;
    int prefix_cache_span = 8192;
    int prefix_cache_max_checkpoints = 32;
};

struct DecodeStats {
    uint64_t decode_tokens = 0;
    ExpertCacheStats cache{};
    double embed_ms = 0.0;
    double mamba_ms = 0.0;
    double attn_ms = 0.0;
    double moe_router_ms = 0.0;
    double moe_shared_ms = 0.0;
    double moe_routed_gpu_ms = 0.0;
    double moe_cpu_wait_ms = 0.0;
    double moe_combine_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_decode_ms = 0.0;
};

struct MoeDebugOut {
    std::vector<float> router_logits;  // [T, 128]
    std::vector<int32_t> topk_indices; // [T, 6]
    std::vector<float> topk_weights;   // [T, 6]
};

struct ForwardHooks {
    std::function<void(const bf16_t* d_emb, int T)> on_embeddings;
    std::function<void(int layer_idx, const bf16_t* d_out, int T, const MoeDebugOut* moe_dbg)> on_layer_out;
    std::function<void(const bf16_t* d_norm_f, int T)> on_norm_f;
    bool capture_moe_debug_for_layer[52] = {};
};

struct GenerateParams {
    int max_tokens = 256;
    float temperature = 0.0f;       // <= 0.0f -> greedy argmax (CUDA-graphed fast path when penalties == 0)
    float top_p = 1.0f;             // (0, 1.0] nucleus sampling when temperature > 0
    float frequency_penalty = 0.0f; // OpenAI [-2.0, 2.0]; 0.0 = bit-exact default fast path
    float presence_penalty = 0.0f;  // OpenAI [-2.0, 2.0]; 0.0 = bit-exact default fast path
    uint64_t seed = 0;              // explicit RNG seed when has_seed == true
    bool has_seed = false;
    std::vector<int32_t> eos_token_ids = {11, 2};
    bool clear_expert_cache = true; // per-request determinism & zero cross-request state leakage
    bool cache_prompt = true;       // Slice P: inert unless EngineOptions::prefix_cache == true
    // Verbatim token-span repetition circuit-breaker (0 disables)
    int repeat_window = 64;         // trailing window W that must repeat verbatim
    int repeat_count = 3;           // consecutive verbatim repeats K required to fire
    int repeat_max_period = 1024;   // max cycle period P searched (catches 1..1024-tok loops)
};

struct GenerateResult {
    std::vector<int32_t> generated_ids; // includes EOS token if hit
    std::string stop_reason;            // "eos", "length", "stop", "ctx_limit", "repeat_breaker"
    int32_t eos_token_hit = -1;
    bool repeat_breaker_fired = false;
    int repeat_period = 0;
    int repeat_window = 0;
    int repeat_count = 0;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
    int prefill_tokens_computed = 0;
    double restore_s = 0.0;
    double prefill_s = 0.0;
    double seed_s = 0.0;
    double decode_s = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    // Slice E speculative telemetry (0 when --spec-ngram is OFF)
    uint64_t spec_rounds = 0;
    uint64_t spec_triggered_rounds = 0;
    uint64_t spec_draft_proposed = 0;
    uint64_t spec_draft_accepted = 0;
};

// Slice E: Zero-VRAM host-side n-gram / prompt-lookup drafter (O(1) per-token linked-list 4-gram recency index).
class NgramDrafter {
public:
    static constexpr int kBuckets = 1 << 19; // 524,288 buckets = 2 MiB host RAM (only allocated when spec_ngram ON)
    static constexpr int kDraftK = 4;

    void init(const std::vector<int32_t>& prompt_ids);
    void push_token(int32_t tok);
    // Returns 4 when an exact trailing match >= min_n is found (writing 4 draft tokens into out_draft), else 0.
    int propose(int32_t out_draft[kDraftK], int min_n_override = 0) const;

private:
    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x517cc1b727220a95ULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<uint32_t>(h) & (kBuckets - 1);
    }

    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> hist_;
};

// Deterministic rolling-hash detector for exact verbatim token-span repetition cycles.
// Fires when a W-token trailing window repeats verbatim K consecutive times at constant period P in [1, max_period]
// (plus contiguous full-period equality for P > W). Returns detected period P > 0, or 0 if no cycle.
class RepeatCycleDetector {
public:
    RepeatCycleDetector(int window = 64, int repeats = 3, int max_period = 1024);
    bool enabled() const { return window_ > 0 && repeats_ >= 2 && max_period_ >= 1; }
    // Push latest token (already appended to gen_ids) and check for verbatim cycle.
    int push_and_check(const std::vector<int32_t>& gen_ids);

private:
    int window_ = 64;
    int repeats_ = 3;
    int max_period_ = 1024;
    uint64_t pow_base_ = 1ULL;
    uint64_t cur_hash_ = 0ULL;
    std::vector<uint64_t> win_hashes_;
};

// Apply OpenAI frequency_penalty and presence_penalty to logits in-place for all seen completion tokens.
void apply_logit_penalties(std::vector<float>& logits,
                           const std::vector<int32_t>& seen_tokens,
                           const std::vector<int32_t>& tok_counts,
                           float frequency_penalty,
                           float presence_penalty);

// Sample next token from FP32 logits (greedy if temperature <= 0, softmax/nucleus otherwise).
// Throws std::runtime_error if any logit is non-finite (NaN or +/-Inf).
int32_t sample_next_token_f32(const std::vector<float>& logits,
                              float temperature,
                              float top_p,
                              std::mt19937_64& rng);

class CascadeEngine {
public:
    CascadeEngine() = default;
    ~CascadeEngine();

    CascadeEngine(const CascadeEngine&) = delete;
    CascadeEngine& operator=(const CascadeEngine&) = delete;

    void init(const ModelWeights& weights, int max_seq_len, int max_chunk_tokens = 512,
              const EngineOptions& opts = {});
    void reset_state(bool clear_expert_cache = false);
    void release();

    // Per-layer-type primitives (used directly in Phase 2 bring-up AND prefill/ungraphed forward)
    void forward_embeddings(const int32_t* h_token_ids, int T, bf16_t* d_out);
    void forward_attention_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out);
    void forward_moe_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out, MoeDebugOut* dbg = nullptr,
                           int chunk_offset = 0, int total_prompt_tokens = 0);
    void forward_mamba_layer(int layer_idx, const bf16_t* d_x_in, int T, bf16_t* d_x_out);
    void forward_lm_head(const bf16_t* d_x_in, int T, bool last_only, bf16_t* d_norm_out, float* d_logits_out);

    // Full 52-layer forward pass (supports arbitrary T via chunking; T==1 routes to fast streaming/graphed decode
    // when hooks == nullptr and weights_->experts_are_iq4()).
    void forward_tokens(const int32_t* h_token_ids, int T,
                        std::vector<float>& h_last_logits_out,
                        double* out_mean_nll = nullptr,
                        const ForwardHooks* hooks = nullptr,
                        const std::atomic<bool>* cancel_flag = nullptr,
                        const std::function<void(int, int)>& on_prefill_progress = nullptr,
                        int past_len = 0,
                        int total_prompt_tokens = 0,
                        bool capture_prefix_spans = false);

    // Fast single-token greedy decode step (zero per-token host allocations; returns greedy argmax token ID directly;
    // optionally copies FP32 logits if h_logits_out != nullptr).
    int32_t decode_step_greedy(int32_t token_id, std::vector<float>* h_logits_out = nullptr);

    // Slice E: Read-only B=5 speculative verify pass + exact accepted-only state & LRFU commit.
    // Requires opts_.spec_ngram == true (lazy spec scratch allocated).
    // Does NOT mutate Mamba state, KV attn_seq_len, or ExpertCache until commit_verify_batch(commit_a) is called!
    void decode_verify_batch_greedy(const int32_t* token_ids, int B, int32_t* pred_tokens_out);
    void commit_verify_batch(int commit_a);

    // High-level single-sequence generation (prefill + decode loop).
    // Greedy (temperature <= 0) stays on the CUDA-graphed decode_step_greedy(..., nullptr) fast path.
    // Optional on_token(token_id, step_idx) runs per non-EOS generated token; returning false stops early ("stop").
    // Optional cancel_flag is polled between prefill chunks/layers/spans; optional on_prefill_progress(done, total)
    // reports prefill progress during long prompts.
    GenerateResult generate(const std::vector<int32_t>& prompt_ids,
                            const GenerateParams& params,
                            const std::function<bool(int32_t, int)>& on_token = nullptr,
                            const std::atomic<bool>* cancel_flag = nullptr,
                            const std::function<void(int, int)>& on_prefill_progress = nullptr,
                            const std::function<void(int, double)>& on_cache_event = nullptr);

    // Prefill-frequency cache seeding (populates VRAM SLRU cache from recency-weighted prefill routing counts)
    int seed_cache_from_prefill();
    int last_seeded_slots() const { return last_seeded_slots_; }
    double last_seed_s() const { return last_seed_s_; }

    void reset_decode_stats();
    void reset_nonfinite_logit_count();
    uint64_t nonfinite_logit_count() const;
    uint64_t last_nonfinite_logit_count() const {
        return (h_nonfinite_pinned_ != nullptr) ? static_cast<uint64_t>(*h_nonfinite_pinned_) : 0ULL;
    }
    // Recompute T=1 attention K,V projections (bit-exact with graphed decode path) for KV integrity verification
    void project_attn_kv_t1(int layer_idx, const bf16_t* d_x_in,
                            std::vector<uint16_t>& h_k_out, std::vector<uint16_t>& h_v_out);
    const DecodeStats& decode_stats() const { return stats_; }
    const ExpertCache& expert_cache() const { return expert_cache_; }
    const PrefixCache& prefix_cache() const { return prefix_cache_; }
    PrefixCache& prefix_cache() { return prefix_cache_; }
    const std::array<uint8_t, 32>& prefix_config_sha256() const { return prefix_config_sha256_; }
    // Explicit batched Mamba-2 checkpoint DMA helpers (23 conv + 23 ssm FP32 = 46 buffers). Returns elapsed ms.
    double capture_mamba_state_to_slab(uint8_t* h_slab_ptr);
    double restore_mamba_state_from_slab(const uint8_t* h_slab_ptr);
    const EngineOptions& options() const { return opts_; }
    void set_cpu_miss_share(float s) { opts_.cpu_miss_share = s; }

    // Tinker routing telemetry accessors
    void reset_tinker_routing() {
        tinker_pf_counts_.assign(2944, 0);
        tinker_dec_counts_.assign(2944, 0);
        tinker_top6_weights_.clear();
        tinker_kept_experts_sum_ = 0;
        tinker_kept_layers_sum_ = 0;
    }
    const std::vector<uint64_t>& tinker_pf_counts() const { return tinker_pf_counts_; }
    const std::vector<uint64_t>& tinker_dec_counts() const { return tinker_dec_counts_; }
    const std::vector<float>& tinker_top6_weights() const { return tinker_top6_weights_; }
    double tinker_mean_kept_k() const {
        return tinker_kept_layers_sum_ > 0 ? static_cast<double>(tinker_kept_experts_sum_) / static_cast<double>(tinker_kept_layers_sum_) : 6.0;
    }

    RuntimeState& state() { return state_; }
    const RuntimeState& state() const { return state_; }
    const ModelWeights& weights() const { return *weights_; }
    size_t workspace_vram_bytes() const { return workspace_bytes_; }
    size_t cache_vram_bytes() const { return expert_cache_.vram_bytes(); }

private:
    void init_decode_graphs();
    void destroy_decode_graphs();
    void init_spec_graphs();
    void destroy_spec_graphs();
    void reset_state_housekeeping(bool clear_expert_cache);
    std::array<uint8_t, 32> build_prefix_config_fingerprint() const;
    bool capture_span_checkpoint(int span_end_global, const int32_t* span_tokens_ptr, int span_len,
                                 const std::atomic<bool>* cancel_flag);
    bool capture_exact_checkpoint(const int32_t* full_prompt_ids, int T,
                                  const std::vector<float>& last_logits,
                                  const std::atomic<bool>* cancel_flag);
    bool restore_prefix_checkpoint(const MambaCheckpoint& ckpt,
                                   const int32_t* prompt_ids, int T,
                                   const std::array<uint8_t, 32>& cur_fp,
                                   double& out_restore_s);
    void forward_moe_decode_streaming(int layer_idx, int eslot, const bf16_t* d_x_in, bf16_t* d_x_out);
    void forward_moe_verify_readonly(int layer_idx, int eslot, int B, const bf16_t* d_x_in, bf16_t* d_x_out);
    bool forward_tokens_spanned(const int32_t* h_token_ids, int T,
                                std::vector<float>& h_last_logits_out,
                                double* out_mean_nll,
                                const std::atomic<bool>* cancel_flag,
                                const std::function<void(int, int)>& on_prefill_progress,
                                bool* out_cancelled,
                                int past_len = 0,
                                int total_prompt_tokens = 0,
                                bool capture_prefix_spans = false);
    void ensure_span_host_buffers(int span_tokens);
    void launch_iq4_linear_bf16(const bf16_t* d_x, const Iq4DeviceMatrix& w, bf16_t* d_y,
                                int T, int N, int K, bool fuse_relu2 = false, const bf16_t* residual = nullptr);
    void launch_q8_lm_head_f32(const bf16_t* d_x, float* d_logits, int T);

    const ModelWeights* weights_ = nullptr;
    EngineOptions opts_{};
    RuntimeState state_;
    ExpertCache expert_cache_;
    CpuIq4WorkerPool cpu_pool_;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t d2h_stream_ = nullptr; // High-priority copy engine: router topk/norm D2H + 24B sorted_w H2D
    cudaStream_t h2d_stream_ = nullptr; // Normal-priority copy engine: 5.61 MB expert slab H2D DMAs
    int max_chunk_tokens_ = 0;

    // Decode synchronization events (created once in init)
    static constexpr int kBgPromoEventRing = 64;
    cudaEvent_t ev_router_done_ = nullptr;
    cudaEvent_t ev_d2h_done_ = nullptr;
    cudaEvent_t ev_w_ready_ = nullptr;
    cudaEvent_t ev_miss_ready_[6] = {};
    cudaEvent_t ev_bypass_done_[2] = {};
    bool bypass_used_[2] = {false, false};
    cudaEvent_t ev_eslot_hits_done_[23] = {};
    cudaEvent_t ev_bg_promo_done_[kBgPromoEventRing] = {};
    uint64_t bg_ev_seq_[kBgPromoEventRing] = {};
    uint64_t bg_promo_seq_ = 0;
    bool needs_seed_ = true;
    int last_seeded_slots_ = 0;
    double last_seed_s_ = 0.0;
    // Step 6c redesign: zero-allocation end-of-token global ranking & CPU-idle drip queue
    int16_t tok_cpu_misses_[138] = {};
    int n_tok_cpu_misses_ = 0;
    int16_t drip_queue_[32] = {};
    int drip_head_ = 0;
    int drip_count_ = 0;
    // Step 6c redesign: prefill-only FP32 scratch tail aliasing onto ExpertCache::d_pool_ (+11..14 slots, 0 extra VRAM)
    bool f32_scratch_aliased_ = false;
    int n_scratch_slots_ = 0;
    cudaEvent_t ev_pf_buf_ready_[2] = {};
    cudaEvent_t ev_pf_buf_done_[2] = {};
    // Multi-chunk span layer-ahead double-buffered bank prefetch events (16 batches x 8 experts/bank)
    static constexpr int kSpanBankBatches = 16;
    cudaEvent_t ev_bank_batch_ready_[2][kSpanBankBatches] = {};
    cudaEvent_t ev_bank_done_[2] = {};
    // Optional profiling events
    cudaEvent_t ev_prof_a_ = nullptr;
    cudaEvent_t ev_prof_b_ = nullptr;

    // CUDA graphs for single-slot T=1 decode (23 pre-MoE segments + 23 shared experts + 2 tail graphs)
    bool graphs_ready_ = false;
    std::vector<cudaGraphExec_t> seg_pre_moe_exec_; // [23]
    std::vector<cudaGraphExec_t> moe_shared_exec_;  // [23]
    cudaGraphExec_t tail_argmax_exec_ = nullptr;
    cudaGraphExec_t tail_logits_exec_ = nullptr;

    // Slice E: Lazy B=5 speculative verify & ReplaySSM (iamwavecut/ninfer-all) Mamba commit graphs (ONLY when opts_.spec_ngram == true!)
    static constexpr int kSpecMaxB = 5;
    static constexpr int kSpecAttnFlashSplits = 69; // Exact match to kAttnFlashSplits for 0-ULP T=1 FlashDecoding parity!
    bool spec_scratch_allocated_ = false;
    bool spec_graphs_ready_ = false;
    std::vector<cudaGraphExec_t> spec_seg_pre_moe_exec_; // [23]
    std::vector<cudaGraphExec_t> spec_moe_shared_exec_;  // [23]
    cudaGraphExec_t spec_tail_argmax_exec_ = nullptr;
    cudaGraphExec_t spec_mamba_commit_exec_[kSpecMaxB] = {};
    int spec_verify_past_len_ = 0;
    int spec_verify_B_ = 0;
    int16_t spec_routed_keys_[kSpecMaxB][23 * 6] = {};

    // Slice E lazy pinned host buffers (0 B when spec_ngram == false)
    int32_t* h_spec_argmax_pinned_ = nullptr;     // [5]
    int32_t* h_spec_topk_idx_pinned_ = nullptr;   // [30]
    float* h_spec_topk_w_pinned_ = nullptr;       // [30]
    float* h_spec_sorted_w_pinned_ = nullptr;     // [30]
    uint16_t* h_spec_norm_x_pinned_ = nullptr;    // [5, 2688]
    uint16_t* h_spec_cpu_exp_out_pinned_ = nullptr; // [30, 2688]

    // Slice E lazy device buffers (~6.18 MiB total when spec_ngram == true; 0 B when false!)
    bf16_t* d_spec_in_proj_ = nullptr;            // [23, 5, 10304] ReplaySSM input buffer (2.26 MiB)
    float* d_spec_attn_split_m_ = nullptr;        // [5, 32, 46]
    float* d_spec_attn_split_l_ = nullptr;        // [5, 32, 46]
    float* d_spec_attn_split_acc_ = nullptr;      // [5, 32, 46, 128]
    float* d_spec_sorted_w_ = nullptr;            // [5, 6]
    bf16_t* d_spec_exp_mid_slots_ = nullptr;      // [30, 1856]
    bf16_t* d_spec_exp_slot_out_ = nullptr;       // [30, 2688]
    float* d_spec_argmax_vals_ = nullptr;         // [5, 128]
    int32_t* d_spec_argmax_idx_ = nullptr;        // [5, 128]
    int32_t* d_spec_argmax_out_ = nullptr;        // [5]

    // Fractional credit accumulator for exact cpu_miss_share ratio across layers/tokens
    float cpu_miss_credit_ = 0.0f;
    DecodeStats stats_{};

    // Pinned host control & staging buffers (allocated once in init — ZERO per-token host allocations)
    uint16_t* h_emb_stage_ = nullptr;       // [max_chunk_tokens, 2688]
    int32_t* h_tok_id_pinned_ = nullptr;    // [1]
    int32_t* h_past_len_pinned_ = nullptr;  // [1]
    int32_t* h_argmax_pinned_ = nullptr;    // [1]
    unsigned long long* h_nonfinite_pinned_ = nullptr; // [1] piggybacked D2H copy of d_nonfinite_count_
    int32_t* h_topk_idx_pinned_ = nullptr;  // [6]
    float* h_topk_w_pinned_ = nullptr;      // [6]
    float* h_sorted_w_pinned_ = nullptr;    // [6]
    uint16_t* h_norm_x_pinned_ = nullptr;   // [2688]
    uint16_t* h_cpu_exp_out_pinned_ = nullptr; // [6, 2688]
    // Pinned host routing/bucket buffers for prefill (eliminates pageable cudaMemcpyAsync stalls)
    int32_t* h_pf_topk_idx_ = nullptr;      // [max_chunk_tokens * 6]
    float* h_pf_topk_w_ = nullptr;          // [max_chunk_tokens * 6]
    int32_t* h_pf_bucket_tok_ = nullptr;    // [max_chunk_tokens * 6]
    float* h_pf_bucket_w_ = nullptr;        // [max_chunk_tokens * 6]
    // Lazily allocated pinned host routing/bucket buffers for wide-span prefill (up to 32,768 tokens)
    int span_host_cap_ = 0;
    int32_t* h_span_topk_idx_ = nullptr;
    float* h_span_topk_w_ = nullptr;
    int32_t* h_span_buck_tok_ = nullptr;
    float* h_span_buck_w_ = nullptr;

    // Shared scratch buffers allocated once in init()
    int32_t* d_token_ids_ = nullptr; // [max_chunk_tokens]
    int32_t* d_past_len_ = nullptr;  // [1] device-side KV past_len for CUDA-graphed attention
    bf16_t* d_hidden_a_ = nullptr;   // [max_chunk_tokens, 2688]
    bf16_t* d_hidden_b_ = nullptr;   // [max_chunk_tokens, 2688]
    bf16_t* d_norm_buf_ = nullptr;   // [max_chunk_tokens, 2688]
    bf16_t* d_mixer_out_ = nullptr;  // [max_chunk_tokens, 2688]
    float* d_logits_slice_ = nullptr;// [32, 131072] FP32 (16 MiB)
    float* d_argmax_vals_ = nullptr; // [128]
    int32_t* d_argmax_idx_ = nullptr;// [128]
    int32_t* d_argmax_out_ = nullptr;// [1]
    unsigned long long* d_nonfinite_count_ = nullptr; // [1] GPU non-finite logit counter inside argmax_f32

    // Attention scratch buffers + FlashDecoding Split-K buffers (69 splits x 2 KV heads = 138 blocks = exact 3x46 SMs!)
    static constexpr int kAttnFlashSplits = 69;
    bf16_t* d_q_ = nullptr;          // [max_chunk_tokens, 4096]
    bf16_t* d_k_ = nullptr;          // [max_chunk_tokens, 256]
    bf16_t* d_v_ = nullptr;          // [max_chunk_tokens, 256]
    bf16_t* d_attn_out_ = nullptr;   // [max_chunk_tokens, 4096]
    float* d_attn_split_m_ = nullptr;   // [32, 64]
    float* d_attn_split_l_ = nullptr;   // [32, 64]
    float* d_attn_split_acc_ = nullptr; // [32, 64, 128]

    // MoE scratch & active-expert staging buffers
    float* d_norm_f32_ = nullptr;      // [max_chunk_tokens, 2688]
    float* d_router_logits_ = nullptr; // [max_chunk_tokens, 128]
    int32_t* d_topk_indices_ = nullptr;// [max_chunk_tokens, 6]
    float* d_topk_weights_ = nullptr;  // [max_chunk_tokens, 6]
    float* d_sorted_w_ = nullptr;      // [6]
    bf16_t* d_exp_mid_slots_ = nullptr;// [6, 1856] intermediate outputs for batched multi-expert hits
    bf16_t* d_exp_slot_out_ = nullptr; // [6, 2688] per-expert outputs in ascending expert-ID order
    bf16_t* d_exp_w_up_ = nullptr;     // [1856, 2688] (BF16 safetensors mode)
    bf16_t* d_exp_w_down_ = nullptr;   // [2688, 1856] (BF16 safetensors mode)
    uint8_t* d_exp_iq4_slab_ = nullptr;// [2 * 5,612,544 B] double-buffered slab (prefill prefetch + decode uncached bypass)
    float* d_exp_w_f32_ = nullptr;     // [1856 * 2688] FP32 dequant scratch for M > 1 prefill GEMM (.c3k mode)
    float* d_exp_in_f32_ = nullptr;    // [max_chunk_tokens, 2688] (.c3k mode)
    float* d_exp_out_f32_ = nullptr;   // [max_chunk_tokens, 2688] (.c3k mode)
    bf16_t* d_exp_in_ = nullptr;       // [max_chunk_tokens, 2688]
    bf16_t* d_exp_mid_ = nullptr;      // [max_chunk_tokens, 1856]
    bf16_t* d_exp_out_ = nullptr;      // [max_chunk_tokens, 2688]
    int32_t* d_exp_tok_idx_ = nullptr; // [max_chunk_tokens * 6] packed flat routing indices
    float* d_exp_tok_w_ = nullptr;     // [max_chunk_tokens * 6] packed flat routing weights
    bf16_t* d_shared_mid_ = nullptr;   // [max_chunk_tokens, 3712]
    bf16_t* d_shared_out_ = nullptr;   // [max_chunk_tokens, 2688]

    // Mamba-2 scratch buffers
    bf16_t* d_ssm_proj_ = nullptr;     // [max_chunk_tokens, 10304]
    float* d_ssm_xbc_ = nullptr;       // [max_chunk_tokens, 6144]
    float* d_ssm_y_ = nullptr;         // [max_chunk_tokens, 4096]
    bf16_t* d_ssm_normed_ = nullptr;   // [max_chunk_tokens, 4096]

    size_t workspace_bytes_ = 0;

    // Tinker routing telemetry buffers (only populated when opts_.tinker_dump_routing == true)
    std::vector<uint64_t> tinker_pf_counts_;
    std::vector<uint64_t> tinker_dec_counts_;
    std::vector<float> tinker_top6_weights_;
    uint64_t tinker_kept_experts_sum_ = 0;
    uint64_t tinker_kept_layers_sum_ = 0;

    // Slice P: Lazy single-slot prefix cache (0 B host RAM when opts_.prefix_cache == false)
    PrefixCache prefix_cache_;
    std::array<uint8_t, 32> prefix_config_sha256_{};
    cudaEvent_t ev_ckpt_ready_ = nullptr;
    std::vector<void*> ckpt_dma_dsts_;
    std::vector<const void*> ckpt_dma_srcs_;
    std::vector<size_t> ckpt_dma_lens_;
};

} // namespace cascade
