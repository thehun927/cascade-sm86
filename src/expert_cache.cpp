#include "expert_cache.h"

#include <algorithm>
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
    freq_.assign(static_cast<size_t>(num_total_keys_), 0);
    freq_ops_ = 0;
    if (num_slots_ == 0) {
        return;
    }

    CUDA_CHECK(cudaMalloc(&d_pool_, static_cast<size_t>(num_slots_) * slot_bytes_));
    slot_to_key_.assign(static_cast<size_t>(num_slots_), -1);
    prev_.resize(static_cast<size_t>(num_slots_));
    next_.resize(static_cast<size_t>(num_slots_));
    pinned_.assign(static_cast<size_t>(num_slots_), 0);
    pinned_list_.reserve(16);

    clear();
}

void ExpertCache::release() {
    if (d_pool_ != nullptr) {
        cudaFree(d_pool_);
        d_pool_ = nullptr;
    }
    num_total_keys_ = 0;
    num_slots_ = 0;
    slot_bytes_ = 0;
    key_to_slot_.clear();
    slot_to_key_.clear();
    prev_.clear();
    next_.clear();
    pinned_.clear();
    pinned_list_.clear();
    prefill_counts_.clear();
    freq_.clear();
    freq_ops_ = 0;
    head_ = -1;
    tail_ = -1;
    stats_ = {};
}

void ExpertCache::clear() {
    std::fill(key_to_slot_.begin(), key_to_slot_.end(), -1);
    std::fill(slot_to_key_.begin(), slot_to_key_.end(), -1);
    std::fill(pinned_.begin(), pinned_.end(), 0);
    std::fill(freq_.begin(), freq_.end(), 0);
    freq_ops_ = 0;
    pinned_list_.clear();
    if (num_slots_ > 0) {
        for (int i = 0; i < num_slots_; ++i) {
            prev_[i] = i - 1;
            next_[i] = (i + 1 < num_slots_) ? (i + 1) : -1;
        }
        head_ = 0;
        tail_ = num_slots_ - 1;
    } else {
        head_ = -1;
        tail_ = -1;
    }
    stats_ = {};
}

void ExpertCache::reset_stats() {
    stats_ = {};
}

void ExpertCache::touch_mru(int slot) {
    if (slot == head_) return;
    const int p = prev_[slot];
    const int n = next_[slot];
    if (p >= 0) next_[p] = n;
    if (n >= 0) prev_[n] = p;
    if (slot == tail_) tail_ = p;

    prev_[slot] = -1;
    next_[slot] = head_;
    if (head_ >= 0) prev_[head_] = slot;
    head_ = slot;
    if (tail_ < 0) tail_ = slot;
}

int ExpertCache::lookup_hit(int key) {
    ++stats_.lookups;
    if (key >= 0 && key < num_total_keys_) {
        if (freq_[key] < 65535u) ++freq_[key];
        if ((++freq_ops_ & 32767ULL) == 0ULL) {
            maybe_decay_freq();
        }
    }
    if (!enabled()) return -1;
    const int slot = key_to_slot_[key];
    if (slot < 0) return -1;
    ++stats_.hits;
    touch_mru(slot);
    if (!pinned_[slot]) {
        pinned_[slot] = 1;
        pinned_list_.push_back(slot);
    }
    return slot;
}

bool ExpertCache::should_admit(int key) const {
    if (!enabled()) return false;
    int victim = tail_;
    while (victim >= 0 && pinned_[victim]) {
        victim = prev_[victim];
    }
    if (victim < 0) return false;
    const int old_key = slot_to_key_[victim];
    if (old_key < 0) return true; // Empty slot available: always admit!
    return freq_[key] >= freq_[old_key];
}

void ExpertCache::maybe_decay_freq() {
    for (auto& c : freq_) {
        c >>= 1;
    }
}

int ExpertCache::allocate_victim_slot(int key) {
    if (!enabled()) {
        throw std::runtime_error("ExpertCache::allocate_victim_slot called when cache disabled");
    }
    int victim = tail_;
    while (victim >= 0 && pinned_[victim]) {
        victim = prev_[victim];
    }
    if (victim < 0) {
        throw std::runtime_error("ExpertCache: no unpinned victim slot available (num_slots too small)");
    }
    const int old_key = slot_to_key_[victim];
    if (old_key >= 0) {
        key_to_slot_[old_key] = -1;
        ++stats_.evictions;
    }
    slot_to_key_[victim] = key;
    key_to_slot_[key] = victim;
    touch_mru(victim);
    pinned_[victim] = 1;
    pinned_list_.push_back(victim);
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

int ExpertCache::seed_from_prefill_counts(const std::vector<const uint8_t*>& h_key_ptrs, cudaStream_t stream) {
    if (!enabled() || num_total_keys_ <= 0) return 0;
    std::vector<int> order(static_cast<size_t>(num_total_keys_));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return prefill_counts_[a] > prefill_counts_[b];
    });

    clear();
    int seeded = 0;
    // Insert least-hot of the top-N first so hottest ends up at MRU head
    std::vector<int> chosen;
    chosen.reserve(static_cast<size_t>(num_slots_));
    for (int key : order) {
        if (prefill_counts_[key] == 0) break;
        if (static_cast<int>(chosen.size()) >= num_slots_) break;
        if (key < static_cast<int>(h_key_ptrs.size()) && h_key_ptrs[key] != nullptr) {
            chosen.push_back(key);
        }
    }
    for (int i = static_cast<int>(chosen.size()) - 1; i >= 0; --i) {
        const int key = chosen[i];
        const int slot = allocate_victim_slot(key);
        unpin_all_active();
        CUDA_CHECK(cudaMemcpyAsync(slot_ptr(slot), h_key_ptrs[key], slot_bytes_, cudaMemcpyHostToDevice, stream));
        // Seed initial TinyLFU warm weight gently (capped at 4) so genuinely hotter decode experts can still promote
        freq_[key] = static_cast<uint16_t>(std::min<uint64_t>(4ULL, prefill_counts_[key]));
        ++seeded;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    reset_stats();
    return seeded;
}

} // namespace cascade
