#pragma once

#include "common.h"
#include "vmm_arena.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cascade {

struct ExpertCacheStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t gpu_misses = 0;
    uint64_t cpu_misses = 0;
    uint64_t evictions = 0;
    uint64_t bg_promotions = 0;
    uint64_t pcie_expert_bytes = 0;
    uint64_t pcie_misc_bytes = 0;

    double hit_rate_pct() const {
        return lookups > 0 ? (100.0 * static_cast<double>(hits) / static_cast<double>(lookups)) : 0.0;
    }
};

// Continuous Exponential LRFU VRAM cache for routed IQ4_NL experts (keys 0 .. num_moe_layers*128 - 1).
// Per docs/phase3_step6c_redesign.md:
//   - score_[k] decays by gamma=0.96 once per decode token (half-life ~17 tokens) and increments by +1.0 on every lookup.
//   - Zero lockout on paid sync PCIe misses (margin=0.0f); +0.05f margin on CPU-idle background promotions.
//   - Zero per-token heap allocations; supports active-step pinning, per-slot async DMA fence metadata,
//     and tail-slot eviction for prefill-only FP32 scratch aliasing.
class ExpertCache {
public:
    static constexpr float kLrfuGamma       = 0.96f;
    static constexpr float kAdmitMarginSync = 0.00f;
    static constexpr float kAdmitMarginBg   = 0.05f;
    static constexpr float kSeedScoreMin    = 0.25f;
    static constexpr float kSeedScoreSpan   = 0.75f;

    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    void allocate(int num_total_keys, int num_slots, size_t slot_bytes);
    void release();
    void clear();
    void reset_stats();
    void reset_fence_metadata();

    // Evicts the final `n_tail` cache slots without releasing VRAM (used before T>1 prefill when
    // prefill-only FP32 scratch buffers alias onto the tail of d_pool_).
    void evict_tail_slots(int n_tail);

    // Elastic fixed-VA borrow for multi-chunk span prefill (upstream 71648837c / d85e63059 pattern, schlambos/ninfer-nemochonk-3090 / iamwavecut/ninfer-all):
    // drains LRFU mappings while preserving the fixed VA and backing handles; returns arena for decode.
    uint8_t* drain_for_prefill(size_t* out_backed_bytes = nullptr);
    void return_from_prefill();
    bool is_borrowed() const { return borrowed_for_prefill_; }
    bool is_vmm_backed() const { return vmm_pool_.is_vmm(); }

    int num_slots() const { return num_slots_; }
    int cached_count() const { return cached_count_; }
    bool has_any_cached() const { return cached_count_ > 0; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t vram_bytes() const { return static_cast<size_t>(num_slots_) * slot_bytes_; }
    size_t backed_bytes() const { return vmm_pool_.mapped_bytes(); }
    size_t locked_bytes() const { return 0; }
    bool enabled() const { return num_slots_ > 0 && d_pool_ != nullptr; }

    // Read-only slot lookup (does not update stats, LRFU score, or active pins; used during T>1 prefill & ranking).
    int peek_slot(int key) const {
        return (enabled() && key >= 0 && key < num_total_keys_) ? key_to_slot_[key] : -1;
    }

    // Per-decode-token exponential decay: score_[k] *= kLrfuGamma across all 2,944 keys (< 0.25 us).
    void begin_decode_token();

    // Returns VRAM slot index >= 0 on hit (pinning slot for active layer step), or -1 on miss.
    // Always updates stats_.lookups and increments score_[key] += 1.0f.
    int lookup_hit(int key);

    // Continuous LRFU admission check:
    //   - Always true while any unpinned empty slot exists.
    //   - Once full, true iff score_[key] >= score_[min_unpinned_victim] + margin.
    bool should_admit(int key, float margin) const;
    float key_score(int key) const { return (key >= 0 && key < num_total_keys_) ? score_[key] : 0.0f; }

    // Allocates the minimum-score unpinned victim slot (or first empty slot) for `key` and pins it.
    int allocate_victim_slot(int key);

    // Releases active-step pins after a layer finishes queuing its 6 experts and any post-wait promotions.
    void unpin_all_active();

    uint8_t* slot_ptr(int slot) const {
        return d_pool_ + static_cast<size_t>(slot) * slot_bytes_;
    }

    // Per-slot cross-stream fence metadata for race-free decoupled async background promotion.
    int8_t slot_last_read_eslot(int slot) const { return slot_last_read_eslot_[slot]; }
    void set_slot_last_read_eslot(int slot, int8_t eslot) { slot_last_read_eslot_[slot] = eslot; }
    int8_t slot_inflight_ev(int slot) const { return slot_inflight_ev_[slot]; }
    void set_slot_inflight_ev(int slot, int8_t ev_id) { slot_inflight_ev_[slot] = ev_id; }
    uint64_t slot_inflight_seq(int slot) const { return slot_inflight_seq_[slot]; }
    void set_slot_inflight_seq(int slot, uint64_t seq) { slot_inflight_seq_[slot] = seq; }

    // Tail-2048 prefill frequency tracking & per-layer [0.25f, 1.00f] normalized seeding
    void reset_prefill_counts();
    void record_prefill_use(int key, uint32_t count = 1);
    int seed_from_prefill_counts(const std::vector<const uint8_t*>& h_key_ptrs,
                                 int experts_per_layer, cudaStream_t stream);

    ExpertCacheStats& stats() { return stats_; }
    const ExpertCacheStats& stats() const { return stats_; }

private:
    int find_victim(float* out_victim_score = nullptr) const;

    VmmPool vmm_pool_;
    uint8_t* d_pool_ = nullptr;
    bool borrowed_for_prefill_ = false;
    int num_total_keys_ = 0;
    int num_slots_ = 0;
    int cached_count_ = 0;
    size_t slot_bytes_ = 0;

    std::vector<int32_t> key_to_slot_;         // [num_total_keys], -1 if not cached
    std::vector<int32_t> slot_to_key_;         // [num_slots], -1 if empty
    std::vector<uint8_t> pinned_;              // 1 if slot is active in current MoE layer step / burst
    std::vector<int32_t> pinned_list_;
    std::vector<float> score_;                 // [num_total_keys], continuous LRFU score (11.5 KiB)

    std::vector<int8_t> slot_last_read_eslot_; // [num_slots], -1 if unread since last write/reset
    std::vector<int8_t> slot_inflight_ev_;     // [num_slots], -1 if no pending bg H2D event
    std::vector<uint64_t> slot_inflight_seq_;  // [num_slots], monotonic bg_promo sequence id

    std::vector<uint64_t> prefill_counts_;
    ExpertCacheStats stats_{};
};

} // namespace cascade
