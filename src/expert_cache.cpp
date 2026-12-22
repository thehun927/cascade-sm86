#include "expert_cache.h"
#include "memcpy_batch.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cascade {

ExpertCache::~ExpertCache() {
    release();
}

void ExpertCache::allocate(int num_total_keys, int num_slots, size_t slot_bytes) {
    release();
    num_total_keys_ = num_total_keys;
    num_slots_ = std::max(0, std::min(num_slots, num_total_keys));
    slot_bytes_ = slot_bytes;

    key_to_slot_.assign(static_cast<size_t>(num_total_keys_), -1);
    prefill_counts_.assign(static_cast<size_t>(num_total_keys_), 0);
    score_.assign(static_cast<size_t>(num_total_keys_), 0.0f);
    if (num_slots_ == 0) {
        return;
    }

    d_pool_ = vmm_pool_.allocate(static_cast<size_t>(num_slots_) * slot_bytes_);
    borrowed_for_prefill_ = false;
    slot_to_key_.assign(static_cast<size_t>(num_slots_), -1);
    pinned_.assign(static_cast<size_t>(num_slots_), 0);
    pinned_list_.reserve(32);
    slot_last_read_eslot_.assign(static_cast<size_t>(num_slots_), -1);
    slot_inflight_ev_.assign(static_cast<size_t>(num_slots_), -1);
    slot_inflight_seq_.assign(static_cast<size_t>(num_slots_), 0ULL);

    clear();
}

void ExpertCache::release() {
    vmm_pool_.release();
    d_pool_ = nullptr;
    borrowed_for_prefill_ = false;
    num_total_keys_ = 0;
    num_slots_ = 0;
    cached_count_ = 0;
    slot_bytes_ = 0;
    key_to_slot_.clear();
    slot_to_key_.clear();
    pinned_.clear();
    pinned_list_.clear();
    score_.clear();
    slot_last_read_eslot_.clear();
    slot_inflight_ev_.clear();
    slot_inflight_seq_.clear();
    prefill_counts_.clear();
    stats_ = {};
}

void ExpertCache::reset_fence_metadata() {
    std::fill(slot_last_read_eslot_.begin(), slot_last_read_eslot_.end(), static_cast<int8_t>(-1));
    std::fill(slot_inflight_ev_.begin(), slot_inflight_ev_.end(), static_cast<int8_t>(-1));
    std::fill(slot_inflight_seq_.begin(), slot_inflight_seq_.end(), 0ULL);
}

void ExpertCache::clear() {
    borrowed_for_prefill_ = false;
    std::fill(key_to_slot_.begin(), key_to_slot_.end(), -1);
    std::fill(slot_to_key_.begin(), slot_to_key_.end(), -1);
    std::fill(pinned_.begin(), pinned_.end(), 0);
    std::fill(score_.begin(), score_.end(), 0.0f);
    reset_fence_metadata();
    cached_count_ = 0;
    pinned_list_.clear();
    stats_ = {};
}

void ExpertCache::reset_stats() {
    stats_ = {};
}

void ExpertCache::evict_tail_slots(int n_tail) {
    if (!enabled() || n_tail <= 0) return;
    const int first = std::max(0, num_slots_ - n_tail);
    for (int s = first; s < num_slots_; ++s) {
        const int old_k = slot_to_key_[s];
        if (old_k >= 0) {
            key_to_slot_[old_k] = -1;
            slot_to_key_[s] = -1;
            --cached_count_;
        }
        slot_last_read_eslot_[s] = -1;
        slot_inflight_ev_[s] = -1;
        slot_inflight_seq_[s] = 0ULL;
    }
}

uint8_t* ExpertCache::drain_for_prefill(size_t* out_backed_bytes) {
    if (!enabled()) {
        if (out_backed_bytes != nullptr) *out_backed_bytes = 0;
        return nullptr;
    }
    clear();
    borrowed_for_prefill_ = true;
    if (out_backed_bytes != nullptr) {
        *out_backed_bytes = vmm_pool_.mapped_bytes();
    }
    return d_pool_;
}

void ExpertCache::return_from_prefill() {
    borrowed_for_prefill_ = false;
    reset_fence_metadata();
}

void ExpertCache::begin_decode_token() {
    float* __restrict__ s = score_.data();
    const int n = num_total_keys_;
    for (int i = 0; i < n; ++i) {
        s[i] *= kLrfuGamma;
    }
}

int ExpertCache::find_victim(float* out_victim_score) const {
    int best_slot = -1;
    float best_score = std::numeric_limits<float>::infinity();
    const int32_t* __restrict__ s2k = slot_to_key_.data();
    const uint8_t* __restrict__ pin = pinned_.data();
    const float* __restrict__ sc = score_.data();

    for (int slot = 0; slot < num_slots_; ++slot) {
        if (pin[slot] != 0) continue;
        const int k = s2k[slot];
        if (k < 0) {
            if (out_victim_score != nullptr) *out_victim_score = -1.0f;
            return slot;
        }
        const float v = sc[k];
        if (v < best_score) {
            best_score = v;
            best_slot = slot;
        }
    }
    if (out_victim_score != nullptr) *out_victim_score = best_score;
    return best_slot;
}

int ExpertCache::lookup_hit(int key) {
    ++stats_.lookups;
    if (key >= 0 && key < num_total_keys_) {
        score_[key] += 1.0f;
    }
    if (!enabled() || key < 0 || key >= num_total_keys_) return -1;
    const int slot = key_to_slot_[key];
    if (slot < 0) return -1;

    ++stats_.hits;
    if (!pinned_[slot]) {
        pinned_[slot] = 1;
        pinned_list_.push_back(slot);
    }
    return slot;
}

bool ExpertCache::should_admit(int key, float margin) const {
    if (!enabled() || key < 0 || key >= num_total_keys_) return false;
    if (key_to_slot_[key] >= 0) return false;
    float vscore = 0.0f;
    const int vslot = find_victim(&vscore);
    if (vslot < 0) return false;
    if (vscore < 0.0f) return true; // Empty slot available: always admit
    return score_[key] >= (vscore + margin);
}

int ExpertCache::allocate_victim_slot(int key) {
    if (!enabled()) {
        throw std::runtime_error("ExpertCache::allocate_victim_slot called when cache disabled");
    }
    const int victim = find_victim();
    if (victim < 0) {
        throw std::runtime_error("ExpertCache: no unpinned victim slot available (num_slots too small)");
    }
    const int old_key = slot_to_key_[victim];
    if (old_key >= 0) {
        key_to_slot_[old_key] = -1;
        ++stats_.evictions;
    } else {
        ++cached_count_;
    }
    slot_to_key_[victim] = key;
    key_to_slot_[key] = victim;
    if (!pinned_[victim]) {
        pinned_[victim] = 1;
        pinned_list_.push_back(victim);
    }
    return victim;
}

void ExpertCache::unpin_all_active() {
    for (int s : pinned_list_) {
        pinned_[s] = 0;
    }
    pinned_list_.clear();
}

void ExpertCache::reset_prefill_counts() {
    std::fill(prefill_counts_.begin(), prefill_counts_.end(), 0);
}

void ExpertCache::record_prefill_use(int key, uint32_t count) {
    if (key >= 0 && key < num_total_keys_) {
        prefill_counts_[key] += count;
    }
}

int ExpertCache::seed_from_prefill_counts(const std::vector<const uint8_t*>& h_key_ptrs,
                                          int experts_per_layer, cudaStream_t stream) {
    if (!enabled() || num_total_keys_ <= 0 || experts_per_layer <= 0) return 0;

    const int n_layers = (num_total_keys_ + experts_per_layer - 1) / experts_per_layer;
    std::vector<uint64_t> layer_max(static_cast<size_t>(n_layers), 0ULL);
    for (int k = 0; k < num_total_keys_; ++k) {
        const int eslot = k / experts_per_layer;
        if (prefill_counts_[k] > layer_max[eslot]) {
            layer_max[eslot] = prefill_counts_[k];
        }
    }

    std::vector<float> norm_pf(static_cast<size_t>(num_total_keys_), 0.0f);
    for (int k = 0; k < num_total_keys_; ++k) {
        const uint64_t lmax = layer_max[k / experts_per_layer];
        if (lmax > 0ULL && prefill_counts_[k] > 0ULL) {
            norm_pf[k] = static_cast<float>(prefill_counts_[k]) / static_cast<float>(lmax);
        }
    }

    std::vector<int> order(static_cast<size_t>(num_total_keys_));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (norm_pf[a] != norm_pf[b]) return norm_pf[a] > norm_pf[b];
        if (prefill_counts_[a] != prefill_counts_[b]) return prefill_counts_[a] > prefill_counts_[b];
        return a < b;
    });

    std::vector<int> chosen;
    chosen.reserve(static_cast<size_t>(num_slots_));
    for (int key : order) {
        if (prefill_counts_[key] == 0ULL) break;
        if (static_cast<int>(chosen.size()) >= num_slots_) break;
        if (key < static_cast<int>(h_key_ptrs.size()) && h_key_ptrs[key] != nullptr) {
            chosen.push_back(key);
        }
    }

    clear();
    const int n_seed = static_cast<int>(chosen.size());
    if (n_seed == 0) {
        reset_stats();
        return 0;
    }

    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> lens;
    dsts.reserve(static_cast<size_t>(n_seed));
    srcs.reserve(static_cast<size_t>(n_seed));
    lens.reserve(static_cast<size_t>(n_seed));
    for (int i = 0; i < n_seed; ++i) {
        const int key = chosen[i];
        slot_to_key_[i] = key;
        key_to_slot_[key] = i;
        ++cached_count_;
        score_[key] = kSeedScoreMin + kSeedScoreSpan * norm_pf[key]; // [0.25f, 1.00f]
        dsts.push_back(slot_ptr(i));
        srcs.push_back(h_key_ptrs[key]);
        lens.push_back(slot_bytes_);
    }
    memcpy_batch_h2d_async(dsts.data(), srcs.data(), lens.data(), dsts.size(), stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    reset_fence_metadata();
    reset_stats();
    return n_seed;
}

} // namespace cascade
