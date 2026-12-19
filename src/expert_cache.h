#pragma once

#include "common.h"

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
    uint64_t pcie_expert_bytes = 0;
    uint64_t pcie_misc_bytes = 0;

    double hit_rate_pct() const {
        return lookups > 0 ? (100.0 * static_cast<double>(hits) / static_cast<double>(lookups)) : 0.0;
    }
};

// Global O(1) LRU VRAM cache for routed IQ4_NL experts (keys 0 .. num_moe_layers*128 - 1).
// Zero per-token heap allocations; supports active-step pinning so evicting a victim for a miss
// never evicts another expert selected in the same layer.
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    void allocate(int num_total_keys, int num_slots, size_t slot_bytes);
    void release();
    void clear();
    void reset_stats();

    int num_slots() const { return num_slots_; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t vram_bytes() const { return static_cast<size_t>(num_slots_) * slot_bytes_; }
    bool enabled() const { return num_slots_ > 0 && d_pool_ != nullptr; }

    // Returns VRAM slot index >= 0 on hit (moving slot to MRU and pinning it for current step), or -1 on miss.
    int lookup_hit(int key);

    // TinyLFU scan-resistant admission check: returns true if `key` should be admitted into VRAM cache
    // (always true while cache has empty slots; once full, true iff freq[key] >= freq[lru_victim]).
    bool should_admit(int key) const;
    uint16_t key_freq(int key) const { return (key >= 0 && key < num_total_keys_) ? freq_[key] : 0u; }

    // Allocates an unpinned LRU victim slot for `key` (updating key<->slot maps, moving to MRU, and pinning it).
    int allocate_victim_slot(int key);

    // Optional frequency decay (halves counts periodically to adapt to shifting topics/contexts)
    void maybe_decay_freq();

    // Releases active-step pins after a layer finishes queuing its 6 experts.
    void unpin_all_active();

    uint8_t* slot_ptr(int slot) const {
        return d_pool_ + static_cast<size_t>(slot) * slot_bytes_;
    }

    // Optional prefill frequency tracking & seeding
    void reset_prefill_counts();
    void record_prefill_use(int key, uint32_t count = 1);
    int seed_from_prefill_counts(const std::vector<const uint8_t*>& h_key_ptrs, cudaStream_t stream);

    ExpertCacheStats& stats() { return stats_; }
    const ExpertCacheStats& stats() const { return stats_; }

private:
    void touch_mru(int slot);

    uint8_t* d_pool_ = nullptr;
    int num_total_keys_ = 0;
    int num_slots_ = 0;
    size_t slot_bytes_ = 0;

    std::vector<int32_t> key_to_slot_; // [num_total_keys], -1 if not cached
    std::vector<int32_t> slot_to_key_; // [num_slots], -1 if empty
    std::vector<int32_t> prev_;        // doubly-linked LRU list (head = MRU, tail = LRU)
    std::vector<int32_t> next_;
    std::vector<uint8_t> pinned_;      // 1 if slot is used in the active layer step
    std::vector<int32_t> pinned_list_;
    int32_t head_ = -1;
    int32_t tail_ = -1;

    std::vector<uint64_t> prefill_counts_;
    std::vector<uint16_t> freq_;
    uint64_t freq_ops_ = 0;
    ExpertCacheStats stats_{};
};

} // namespace cascade
