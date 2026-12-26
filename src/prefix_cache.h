#pragma once

#include "model_config.h"
#include "runtime_state.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cascade {

struct MambaCheckpoint {
    uint64_t lineage_id = 0;
    int pos = 0;                             // global token position (k * span_tokens for span_ckpts)
    std::array<uint8_t, 32> chain_sha256{};  // chained SHA-256 over config_fingerprint + tokens[0..pos-1]
    uint8_t* h_slab_ptr = nullptr;           // 48.156 MiB pinned host slot (23 conv + 23 ssm FP32)
};

struct ExactPromptCheckpoint {
    bool valid = false;
    MambaCheckpoint ckpt{};
    std::vector<float> last_logits;          // [vocab_size] FP32 (0.500 MiB for 131072)
};

struct PrefixCacheSlot {
    uint64_t lineage_id = 0;
    std::array<uint8_t, 32> config_sha256{};
    int span_tokens = 0;
    int valid_kv_len = 0;                    // committed, prefill-exact VRAM KV length
    std::vector<int32_t> tokens;             // exact prompt token IDs [0..valid_kv_len-1]
    std::vector<MambaCheckpoint> span_ckpts; // strictly ascending pos = k * span_tokens <= valid_kv_len
    ExactPromptCheckpoint exact_ckpt;
};

struct C3kFingerprintMeta {
    bool valid = false;
    std::string model_path;
    std::array<uint8_t, 64> header_bytes{};
    std::array<uint8_t, 32> manifest_sha256{};
};

void record_model_c3k_fingerprint_inputs(const void* weights_key,
                                         const std::string& model_path,
                                         const uint8_t header_bytes[64],
                                         const void* manifest_data,
                                         size_t manifest_bytes);
bool get_model_c3k_fingerprint_inputs(const void* weights_key, C3kFingerprintMeta& out);

struct PrefixConfigFingerprintInput {
    bool has_c3k_meta = false;
    std::string model_path;
    std::array<uint8_t, 64> c3k_header_bytes{};
    std::array<uint8_t, 32> manifest_sha256{};
    std::string core_quant_profile;
    bool experts_are_iq4 = false;
    bool lm_head_is_q8 = false;
    uint64_t expert_stride_bytes = 0;
    int32_t cpu_shadow_bits = 0;
    int32_t vocab_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t max_seq_len = 0;
    int32_t max_chunk_tokens = 0;
    int32_t span_tokens = 0;
    bool kv_int8 = false;
    uint32_t tinker_k4_mask = 0;
    bool tinker_k4_renorm = false;
    float tinker_dynamic_tau = 0.0f;
};

std::array<uint8_t, 32> compute_prefix_config_fingerprint(const PrefixConfigFingerprintInput& in);
std::array<uint8_t, 32> sha256_chain_root(const std::array<uint8_t, 32>& config_sha256);
std::array<uint8_t, 32> sha256_chain_step(const std::array<uint8_t, 32>& prev_h,
                                          const int32_t* tokens, int count);
bool verify_chain_sha256(const std::array<uint8_t, 32>& config_sha256,
                         int span_tokens,
                         const int32_t* tokens,
                         int target_pos,
                         const std::array<uint8_t, 32>& expected_sha256);

// Exact int32 longest-common-prefix length over [0, min(a_len, b_len)).
int compute_token_lcp(const int32_t* a, int a_len, const int32_t* b, int b_len);

enum class PrefixHitKind {
    Miss,
    Span,
    Exact,
};

struct PrefixLookupResult {
    PrefixHitKind kind = PrefixHitKind::Miss;
    int lcp = 0;
    int cached_tokens = 0;
    const MambaCheckpoint* ckpt = nullptr; // valid when kind != Miss
};

class PrefixCache {
public:
    PrefixCache() = default;
    ~PrefixCache();

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    // Allocates pinned hugepage host slab pool: (max_checkpoints + 1) * checkpoint_bytes.
    // Call lazily ONLY when engine prefix caching is enabled.
    void allocate(const ModelConfig& cfg, int max_checkpoints, int span_tokens,
                  const std::array<uint8_t, 32>& config_sha256);

    // Pure-CPU virtual slot pool for unit testing (0 VRAM, 0 CUDA calls, non-dereferenced slot tokens).
    void configure_for_unit_test(int max_checkpoints, int span_tokens,
                                 const std::array<uint8_t, 32>& config_sha256);

    void release();

    bool enabled() const { return enabled_; }
    bool is_unit_test_mode() const { return virtual_test_mode_; }
    int span_tokens() const { return slot_.span_tokens; }
    int max_checkpoints() const { return max_checkpoints_; }
    int free_span_slots() const { return static_cast<int>(free_span_slots_.size()); }
    int num_mamba_layers() const { return num_mamba_layers_; }
    size_t conv_bytes_per_layer() const { return conv_bytes_per_layer_; }
    size_t ssm_bytes_per_layer() const { return ssm_bytes_per_layer_; }
    size_t conv_total_bytes() const { return conv_total_bytes_; }
    size_t ssm_total_bytes() const { return ssm_total_bytes_; }
    size_t checkpoint_bytes() const { return checkpoint_bytes_; }
    size_t total_slab_bytes() const { return total_slab_bytes_; }
    size_t host_mmap_bytes() const { return mmap_bytes_; }
    bool uses_hugepage_mmap() const { return using_mmap_; }
    bool is_cuda_registered() const { return registered_; }
    uint8_t* exact_slab_ptr() const { return exact_slab_ptr_; }

    const PrefixCacheSlot& slot() const { return slot_; }
    uint64_t lineage_id() const { return slot_.lineage_id; }
    int valid_kv_len() const { return slot_.valid_kv_len; }
    int num_span_checkpoints() const { return static_cast<int>(slot_.span_ckpts.size()); }

    PrefixLookupResult lookup(const int32_t* prompt_ids, int T,
                              const std::array<uint8_t, 32>& current_config_sha256) const;

    bool verify_checkpoint(const MambaCheckpoint& ckpt,
                           const int32_t* prompt_ids, int T,
                           const std::array<uint8_t, 32>& current_config_sha256) const;

    // Plan §4.1 row 1: prune checkpoints > C, clear exact_ckpt, truncate ledger/valid_kv_len to C.
    void prepare_branch_hit(int C);

    // Plan §4.1 rows 3, 4, 6: total eviction, lineage_id++, clears all checkpoints & ledger.
    void invalidate();

    // Invalidates and rebinds config_sha256 (e.g. model/config mismatch).
    void invalidate_with_config(const std::array<uint8_t, 32>& new_config_sha256);

    // Plan §4.1 row 5: retain checkpoints <= C_done, clear exact_ckpt; invalidates if C_done <= 0.
    void on_cancel_at_span_boundary(int C_done);

    // Reserves a free span slab slot, running §4.2 item 4 thinning if all max_checkpoints slots are live.
    uint8_t* reserve_span_slot();
    void return_unused_span_slot(uint8_t* h_slab_ptr);

    // Publishes a completed full aligned span checkpoint and advances ledger + valid_kv_len.
    void publish_span_checkpoint(int span_end_pos, const int32_t* span_tokens_ptr,
                                 int span_len, uint8_t* h_slab_ptr);

    // Publishes the exact-repeat end-of-prompt checkpoint + cached last_logits.
    void publish_exact_checkpoint(const int32_t* full_prompt_ids, int T,
                                  const std::vector<float>& last_logits,
                                  uint8_t* h_slab_ptr);

    // Populates dsts/srcs/lens for all 2 * num_mamba_layers buffers (23 conv + 23 ssm FP32).
    // When d2h == true: device RuntimeState -> host h_slab_ptr. Else: host h_slab_ptr -> device RuntimeState.
    void build_checkpoint_dma_ptrs(uint8_t* h_slab_ptr, const RuntimeState& state,
                                   bool d2h,
                                   std::vector<void*>& dsts,
                                   std::vector<const void*>& srcs,
                                   std::vector<size_t>& lens) const;

    // Debug/invariant check helper (throws on violation in tests).
    bool check_invariants() const;

private:
    void thin_older_span_checkpoints();
    void release_all_span_slots();

    bool enabled_ = false;
    bool virtual_test_mode_ = false;
    int max_checkpoints_ = 0;
    int num_mamba_layers_ = 0;
    size_t conv_bytes_per_layer_ = 0;
    size_t ssm_bytes_per_layer_ = 0;
    size_t conv_total_bytes_ = 0;
    size_t ssm_total_bytes_ = 0;
    size_t checkpoint_bytes_ = 0;

    uint8_t* slab_base_ = nullptr;
    uint8_t* exact_slab_ptr_ = nullptr;
    size_t total_slab_bytes_ = 0;
    size_t mmap_bytes_ = 0;
    bool using_mmap_ = false;
    bool registered_ = false;

    std::vector<uint8_t*> free_span_slots_;
    PrefixCacheSlot slot_;
};

} // namespace cascade
