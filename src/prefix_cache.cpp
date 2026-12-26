#include "prefix_cache.h"
#include "pinned_slab.h"
#include "sha256.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace cascade {

namespace {

std::mutex g_c3k_fp_mu;
std::unordered_map<const void*, C3kFingerprintMeta> g_c3k_fp_map;

void sha_update_u8(Sha256& ctx, uint8_t v) {
    ctx.update(&v, 1);
}

void sha_update_u32_le(Sha256& ctx, uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    ctx.update(b, 4);
}

void sha_update_i32_le(Sha256& ctx, int32_t v) {
    sha_update_u32_le(ctx, static_cast<uint32_t>(v));
}

void sha_update_u64_le(Sha256& ctx, uint64_t v) {
    const uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
        static_cast<uint8_t>((v >> 32) & 0xFFu),
        static_cast<uint8_t>((v >> 40) & 0xFFu),
        static_cast<uint8_t>((v >> 48) & 0xFFu),
        static_cast<uint8_t>((v >> 56) & 0xFFu),
    };
    ctx.update(b, 8);
}

void sha_update_f32_le(Sha256& ctx, float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f -> +0.0f
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    sha_update_u32_le(ctx, bits);
}

void sha_update_str(Sha256& ctx, const std::string& s) {
    sha_update_u64_le(ctx, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        ctx.update(s.data(), s.size());
    }
}

void sha_update_tokens_le32(Sha256& ctx, const int32_t* tokens, int count) {
    if (count <= 0) return;
    uint8_t buf[256];
    int i = 0;
    while (i < count) {
        const int take = std::min(64, count - i);
        for (int j = 0; j < take; ++j) {
            const uint32_t v = static_cast<uint32_t>(tokens[i + j]);
            buf[4 * j + 0] = static_cast<uint8_t>(v & 0xFFu);
            buf[4 * j + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            buf[4 * j + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            buf[4 * j + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
        ctx.update(buf, static_cast<size_t>(take) * 4ULL);
        i += take;
    }
}

} // namespace

void record_model_c3k_fingerprint_inputs(const void* weights_key,
                                         const std::string& model_path,
                                         const uint8_t header_bytes[64],
                                         const void* manifest_data,
                                         size_t manifest_bytes) {
    if (weights_key == nullptr) return;
    C3kFingerprintMeta meta;
    meta.valid = true;
    meta.model_path = model_path;
    if (header_bytes != nullptr) {
        std::memcpy(meta.header_bytes.data(), header_bytes, meta.header_bytes.size());
    }
    Sha256 mctx;
    if (manifest_data != nullptr && manifest_bytes > 0) {
        mctx.update(manifest_data, manifest_bytes);
    }
    meta.manifest_sha256 = mctx.finish();

    std::lock_guard<std::mutex> lock(g_c3k_fp_mu);
    g_c3k_fp_map[weights_key] = std::move(meta);
}

bool get_model_c3k_fingerprint_inputs(const void* weights_key, C3kFingerprintMeta& out) {
    if (weights_key == nullptr) return false;
    std::lock_guard<std::mutex> lock(g_c3k_fp_mu);
    auto it = g_c3k_fp_map.find(weights_key);
    if (it == g_c3k_fp_map.end() || !it->second.valid) return false;
    out = it->second;
    return true;
}

std::array<uint8_t, 32> compute_prefix_config_fingerprint(const PrefixConfigFingerprintInput& in) {
    Sha256 ctx;
    static constexpr char kDomain[] = "sluice.prefix_cache.config.v1";
    ctx.update(kDomain, sizeof(kDomain) - 1);
    sha_update_u8(ctx, in.has_c3k_meta ? 1u : 0u);
    sha_update_str(ctx, in.model_path);
    ctx.update(in.c3k_header_bytes.data(), in.c3k_header_bytes.size());
    ctx.update(in.manifest_sha256.data(), in.manifest_sha256.size());
    sha_update_str(ctx, in.core_quant_profile);
    sha_update_u8(ctx, in.experts_are_iq4 ? 1u : 0u);
    sha_update_u8(ctx, in.lm_head_is_q8 ? 1u : 0u);
    sha_update_u64_le(ctx, in.expert_stride_bytes);
    sha_update_i32_le(ctx, in.cpu_shadow_bits);
    sha_update_i32_le(ctx, in.vocab_size);
    sha_update_i32_le(ctx, in.num_hidden_layers);
    sha_update_i32_le(ctx, in.max_seq_len);
    sha_update_i32_le(ctx, in.max_chunk_tokens);
    sha_update_i32_le(ctx, in.span_tokens);
    sha_update_u8(ctx, in.kv_int8 ? 1u : 0u);
    sha_update_u32_le(ctx, in.tinker_k4_mask);
    sha_update_u8(ctx, in.tinker_k4_renorm ? 1u : 0u);
    sha_update_f32_le(ctx, in.tinker_dynamic_tau);
    return ctx.finish();
}

std::array<uint8_t, 32> sha256_chain_root(const std::array<uint8_t, 32>& config_sha256) {
    Sha256 ctx;
    ctx.update(config_sha256.data(), config_sha256.size());
    return ctx.finish();
}

std::array<uint8_t, 32> sha256_chain_step(const std::array<uint8_t, 32>& prev_h,
                                          const int32_t* tokens, int count) {
    Sha256 ctx;
    ctx.update(prev_h.data(), prev_h.size());
    sha_update_tokens_le32(ctx, tokens, count);
    return ctx.finish();
}

bool verify_chain_sha256(const std::array<uint8_t, 32>& config_sha256,
                         int span_tokens,
                         const int32_t* tokens,
                         int target_pos,
                         const std::array<uint8_t, 32>& expected_sha256) {
    if (span_tokens <= 0 || target_pos < 0 || (target_pos > 0 && tokens == nullptr)) {
        return false;
    }
    std::array<uint8_t, 32> h = sha256_chain_root(config_sha256);
    const int full_end = (target_pos / span_tokens) * span_tokens;
    for (int off = 0; off < full_end; off += span_tokens) {
        h = sha256_chain_step(h, tokens + off, span_tokens);
    }
    if (target_pos > full_end) {
        h = sha256_chain_step(h, tokens + full_end, target_pos - full_end);
    }
    return h == expected_sha256;
}

int compute_token_lcp(const int32_t* a, int a_len, const int32_t* b, int b_len) {
    const int n = std::min(a_len, b_len);
    if (n <= 0 || a == nullptr || b == nullptr) return 0;
    int i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

PrefixCache::~PrefixCache() {
    release();
}

void PrefixCache::allocate(const ModelConfig& cfg, int max_checkpoints, int span_tokens,
                           const std::array<uint8_t, 32>& config_sha256) {
    release();
    if (max_checkpoints <= 0) {
        throw std::invalid_argument("PrefixCache::allocate: max_checkpoints must be >= 1");
    }
    if (span_tokens <= 0) {
        throw std::invalid_argument("PrefixCache::allocate: span_tokens must be >= 1");
    }
    if (cfg.num_mamba_layers <= 0) {
        throw std::invalid_argument("PrefixCache::allocate: num_mamba_layers must be >= 1");
    }

    num_mamba_layers_ = cfg.num_mamba_layers;
    conv_bytes_per_layer_ = static_cast<size_t>(cfg.mamba_conv_dim) * cfg.conv_kernel * sizeof(float);
    ssm_bytes_per_layer_ = static_cast<size_t>(cfg.mamba_num_heads) * cfg.mamba_head_dim *
                           cfg.ssm_state_size * sizeof(float);
    conv_total_bytes_ = static_cast<size_t>(num_mamba_layers_) * conv_bytes_per_layer_;
    ssm_total_bytes_ = static_cast<size_t>(num_mamba_layers_) * ssm_bytes_per_layer_;
    checkpoint_bytes_ = conv_total_bytes_ + ssm_total_bytes_;

    max_checkpoints_ = max_checkpoints;
    const size_t total_slots = static_cast<size_t>(max_checkpoints_) + 1ULL; // span pool + 1 exact slot
    total_slab_bytes_ = total_slots * checkpoint_bytes_;

    const bool want_hugepages = gpu_behind_translating_iommu();
    size_t mm_b = 0;
    void* addr = alloc_hugepage_mmap(total_slab_bytes_, want_hugepages, mm_b);
    if (addr != nullptr) {
        // Touch every page in parallel so hugepages back the mapping before cudaHostRegister.
        constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
        const int n_chunks = static_cast<int>((total_slab_bytes_ + kChunk - 1ULL) / kChunk);
        auto* base_u8 = static_cast<uint8_t*>(addr);
        #pragma omp parallel for schedule(static) num_threads(8)
        for (int ci = 0; ci < n_chunks; ++ci) {
            const size_t off = static_cast<size_t>(ci) * kChunk;
            const size_t len = std::min(kChunk, total_slab_bytes_ - off);
            std::memset(base_u8 + off, 0, len);
        }
        if (cudaHostRegister(addr, total_slab_bytes_, cudaHostRegisterDefault) == cudaSuccess) {
            slab_base_ = base_u8;
            mmap_bytes_ = mm_b;
            using_mmap_ = true;
            registered_ = true;
        } else {
            (void)cudaGetLastError();
            ::munmap(addr, mm_b);
        }
    }
    if (slab_base_ == nullptr) {
        void* h_ptr = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_ptr, total_slab_bytes_));
        slab_base_ = static_cast<uint8_t*>(h_ptr);
        std::memset(slab_base_, 0, total_slab_bytes_);
        mmap_bytes_ = 0;
        using_mmap_ = false;
        registered_ = false;
    }

    exact_slab_ptr_ = slab_base_ + static_cast<size_t>(max_checkpoints_) * checkpoint_bytes_;
    free_span_slots_.clear();
    free_span_slots_.reserve(static_cast<size_t>(max_checkpoints_));
    for (int i = max_checkpoints_ - 1; i >= 0; --i) {
        free_span_slots_.push_back(slab_base_ + static_cast<size_t>(i) * checkpoint_bytes_);
    }

    slot_ = {};
    slot_.lineage_id = 1;
    slot_.config_sha256 = config_sha256;
    slot_.span_tokens = span_tokens;
    enabled_ = true;
    virtual_test_mode_ = false;
}

void PrefixCache::configure_for_unit_test(int max_checkpoints, int span_tokens,
                                          const std::array<uint8_t, 32>& config_sha256) {
    release();
    if (max_checkpoints <= 0) {
        throw std::invalid_argument("PrefixCache::configure_for_unit_test: max_checkpoints must be >= 1");
    }
    if (span_tokens <= 0) {
        throw std::invalid_argument("PrefixCache::configure_for_unit_test: span_tokens must be >= 1");
    }

    num_mamba_layers_ = 23;
    conv_bytes_per_layer_ = 6144ULL * 4ULL * sizeof(float);
    ssm_bytes_per_layer_ = 64ULL * 64ULL * 128ULL * sizeof(float);
    conv_total_bytes_ = static_cast<size_t>(num_mamba_layers_) * conv_bytes_per_layer_;
    ssm_total_bytes_ = static_cast<size_t>(num_mamba_layers_) * ssm_bytes_per_layer_;
    checkpoint_bytes_ = conv_total_bytes_ + ssm_total_bytes_;

    max_checkpoints_ = max_checkpoints;
    total_slab_bytes_ = 0;
    mmap_bytes_ = 0;
    using_mmap_ = false;
    registered_ = false;
    slab_base_ = nullptr;

    // Non-null, distinct sentinel addresses (never dereferenced in unit test mode).
    constexpr uintptr_t kSentinelBase = 0x100000ULL;
    constexpr uintptr_t kSentinelStride = 0x1000ULL;
    exact_slab_ptr_ = reinterpret_cast<uint8_t*>(kSentinelBase + static_cast<uintptr_t>(max_checkpoints_) * kSentinelStride);
    free_span_slots_.clear();
    free_span_slots_.reserve(static_cast<size_t>(max_checkpoints_));
    for (int i = max_checkpoints_ - 1; i >= 0; --i) {
        free_span_slots_.push_back(reinterpret_cast<uint8_t*>(kSentinelBase + static_cast<uintptr_t>(i) * kSentinelStride));
    }

    slot_ = {};
    slot_.lineage_id = 1;
    slot_.config_sha256 = config_sha256;
    slot_.span_tokens = span_tokens;
    enabled_ = true;
    virtual_test_mode_ = true;
}

void PrefixCache::release() {
    if (slab_base_ != nullptr) {
        if (using_mmap_) {
            if (registered_) {
                (void)cudaHostUnregister(slab_base_);
            }
            if (mmap_bytes_ > 0) {
                ::munmap(slab_base_, mmap_bytes_);
            }
        } else {
            (void)cudaFreeHost(slab_base_);
        }
    }
    slab_base_ = nullptr;
    exact_slab_ptr_ = nullptr;
    total_slab_bytes_ = 0;
    mmap_bytes_ = 0;
    using_mmap_ = false;
    registered_ = false;
    free_span_slots_.clear();
    slot_ = {};
    max_checkpoints_ = 0;
    num_mamba_layers_ = 0;
    conv_bytes_per_layer_ = 0;
    ssm_bytes_per_layer_ = 0;
    conv_total_bytes_ = 0;
    ssm_total_bytes_ = 0;
    checkpoint_bytes_ = 0;
    enabled_ = false;
    virtual_test_mode_ = false;
}

PrefixLookupResult PrefixCache::lookup(const int32_t* prompt_ids, int T,
                                       const std::array<uint8_t, 32>& current_config_sha256) const {
    PrefixLookupResult res;
    if (!enabled_ || T <= 0 || prompt_ids == nullptr) return res;
    if (slot_.config_sha256 != current_config_sha256) return res;
    if (slot_.valid_kv_len <= 0 || slot_.tokens.empty()) return res;

    const int ledger_len = std::min(slot_.valid_kv_len, static_cast<int>(slot_.tokens.size()));
    const int lcp = compute_token_lcp(slot_.tokens.data(), ledger_len, prompt_ids, T);
    res.lcp = lcp;

    // 1. Exact-repeat checkpoint first (L_lcp == T == exact_ckpt.pos)
    if (slot_.exact_ckpt.valid &&
        lcp == T &&
        slot_.exact_ckpt.ckpt.pos == T &&
        slot_.exact_ckpt.ckpt.lineage_id == slot_.lineage_id &&
        slot_.exact_ckpt.ckpt.pos <= ledger_len &&
        slot_.exact_ckpt.ckpt.h_slab_ptr != nullptr &&
        !slot_.exact_ckpt.last_logits.empty()) {
        res.kind = PrefixHitKind::Exact;
        res.cached_tokens = T;
        res.ckpt = &slot_.exact_ckpt.ckpt;
        return res;
    }

    // 2. Highest span checkpoint with pos <= L_lcp && pos < T
    for (auto it = slot_.span_ckpts.rbegin(); it != slot_.span_ckpts.rend(); ++it) {
        if (it->lineage_id == slot_.lineage_id &&
            it->pos > 0 &&
            it->pos <= ledger_len &&
            it->pos <= lcp &&
            it->pos < T &&
            it->h_slab_ptr != nullptr) {
            res.kind = PrefixHitKind::Span;
            res.cached_tokens = it->pos;
            res.ckpt = &(*it);
            return res;
        }
    }

    // 3. Cold miss
    return res;
}

bool PrefixCache::verify_checkpoint(const MambaCheckpoint& ckpt,
                                    const int32_t* prompt_ids, int T,
                                    const std::array<uint8_t, 32>& current_config_sha256) const {
    if (!enabled_ || prompt_ids == nullptr || T <= 0) return false;
    if (slot_.config_sha256 != current_config_sha256) return false;
    if (ckpt.lineage_id != slot_.lineage_id) return false;
    if (ckpt.pos <= 0 || ckpt.pos > T || ckpt.pos > slot_.valid_kv_len) return false;
    if (ckpt.h_slab_ptr == nullptr) return false;
    return verify_chain_sha256(slot_.config_sha256, slot_.span_tokens, prompt_ids, ckpt.pos, ckpt.chain_sha256);
}

void PrefixCache::release_all_span_slots() {
    for (const auto& ckpt : slot_.span_ckpts) {
        if (ckpt.h_slab_ptr != nullptr) {
            free_span_slots_.push_back(ckpt.h_slab_ptr);
        }
    }
    slot_.span_ckpts.clear();
}

void PrefixCache::prepare_branch_hit(int C) {
    if (!enabled_) return;
    if (C <= 0 || C > slot_.valid_kv_len) {
        invalidate();
        return;
    }
    // Drop all span checkpoints with pos > C and return their slab pointers.
    while (!slot_.span_ckpts.empty() && slot_.span_ckpts.back().pos > C) {
        if (slot_.span_ckpts.back().h_slab_ptr != nullptr) {
            free_span_slots_.push_back(slot_.span_ckpts.back().h_slab_ptr);
        }
        slot_.span_ckpts.pop_back();
    }
    // Extra safety in case ordering were ever disturbed (should never trigger).
    auto keep_end = std::remove_if(slot_.span_ckpts.begin(), slot_.span_ckpts.end(),
                                   [&](const MambaCheckpoint& ck) {
                                       if (ck.pos > C) {
                                           if (ck.h_slab_ptr != nullptr) free_span_slots_.push_back(ck.h_slab_ptr);
                                           return true;
                                       }
                                       return false;
                                   });
    slot_.span_ckpts.erase(keep_end, slot_.span_ckpts.end());

    slot_.exact_ckpt.valid = false;
    slot_.exact_ckpt.ckpt.lineage_id = 0;
    slot_.exact_ckpt.ckpt.pos = 0;
    slot_.exact_ckpt.ckpt.chain_sha256 = {};
    slot_.exact_ckpt.last_logits.clear();

    if (static_cast<int>(slot_.tokens.size()) > C) {
        slot_.tokens.resize(static_cast<size_t>(C));
    }
    slot_.valid_kv_len = C;
}

void PrefixCache::invalidate() {
    if (!enabled_) return;
    ++slot_.lineage_id;
    release_all_span_slots();
    slot_.exact_ckpt.valid = false;
    slot_.exact_ckpt.ckpt.lineage_id = 0;
    slot_.exact_ckpt.ckpt.pos = 0;
    slot_.exact_ckpt.ckpt.chain_sha256 = {};
    slot_.exact_ckpt.last_logits.clear();
    slot_.tokens.clear();
    slot_.valid_kv_len = 0;
}

void PrefixCache::invalidate_with_config(const std::array<uint8_t, 32>& new_config_sha256) {
    if (!enabled_) return;
    invalidate();
    slot_.config_sha256 = new_config_sha256;
}

void PrefixCache::on_cancel_at_span_boundary(int C_done) {
    if (!enabled_) return;
    if (C_done <= 0) {
        invalidate();
        return;
    }
    const int c_eff = std::min(C_done, slot_.valid_kv_len);
    if (c_eff <= 0) {
        invalidate();
        return;
    }
    prepare_branch_hit(c_eff);
}

void PrefixCache::thin_older_span_checkpoints() {
    if (slot_.span_ckpts.empty()) return;
    // Plan §4.2 item 4: keep the newest max_checkpoints/2 contiguous trailing spans
    // and thin older spans at 2x stride (evict odd-indexed older entries), freeing slab slots.
    const int keep_tail = max_checkpoints_ / 2;
    const int n = static_cast<int>(slot_.span_ckpts.size());
    const int older_count = std::max(0, n - keep_tail);

    std::vector<MambaCheckpoint> kept;
    kept.reserve(static_cast<size_t>(n));
    int evicted = 0;
    for (int i = 0; i < older_count; ++i) {
        if ((i & 1) == 1) {
            if (slot_.span_ckpts[i].h_slab_ptr != nullptr) {
                free_span_slots_.push_back(slot_.span_ckpts[i].h_slab_ptr);
            }
            ++evicted;
        } else {
            kept.push_back(slot_.span_ckpts[i]);
        }
    }
    for (int i = older_count; i < n; ++i) {
        kept.push_back(slot_.span_ckpts[i]);
    }
    // Edge case when max_checkpoints <= 2 (older_count <= 1 so no odd index existed):
    // evict the single oldest entry so reserve_span_slot() always makes forward progress.
    if (evicted == 0 && !kept.empty()) {
        if (kept.front().h_slab_ptr != nullptr) {
            free_span_slots_.push_back(kept.front().h_slab_ptr);
        }
        kept.erase(kept.begin());
    }
    slot_.span_ckpts.swap(kept);
}

uint8_t* PrefixCache::reserve_span_slot() {
    if (!enabled_) return nullptr;
    if (free_span_slots_.empty()) {
        thin_older_span_checkpoints();
    }
    if (free_span_slots_.empty()) {
        throw std::runtime_error("PrefixCache::reserve_span_slot: no slab slots available after thinning");
    }
    uint8_t* ptr = free_span_slots_.back();
    free_span_slots_.pop_back();
    return ptr;
}

void PrefixCache::return_unused_span_slot(uint8_t* h_slab_ptr) {
    if (!enabled_ || h_slab_ptr == nullptr) return;
    free_span_slots_.push_back(h_slab_ptr);
}

void PrefixCache::publish_span_checkpoint(int span_end_pos, const int32_t* span_tokens_ptr,
                                          int span_len, uint8_t* h_slab_ptr) {
    if (!enabled_) {
        throw std::runtime_error("PrefixCache::publish_span_checkpoint: cache not enabled");
    }
    if (h_slab_ptr == nullptr || span_tokens_ptr == nullptr) {
        throw std::invalid_argument("PrefixCache::publish_span_checkpoint: null pointer");
    }
    if (span_len != slot_.span_tokens || (span_end_pos % slot_.span_tokens) != 0) {
        throw std::invalid_argument("PrefixCache::publish_span_checkpoint: unaligned span");
    }
    if (span_end_pos != slot_.valid_kv_len + span_len) {
        throw std::runtime_error("PrefixCache::publish_span_checkpoint: non-contiguous span publish");
    }
    if (slot_.span_ckpts.empty()) {
        if (span_end_pos != span_len) {
            throw std::runtime_error("PrefixCache::publish_span_checkpoint: first span must start at 0");
        }
    } else if (slot_.span_ckpts.back().pos != span_end_pos - span_len) {
        throw std::runtime_error("PrefixCache::publish_span_checkpoint: gap before new span checkpoint");
    }

    const std::array<uint8_t, 32> prev_h = slot_.span_ckpts.empty()
        ? sha256_chain_root(slot_.config_sha256)
        : slot_.span_ckpts.back().chain_sha256;
    const std::array<uint8_t, 32> chain_h = sha256_chain_step(prev_h, span_tokens_ptr, span_len);

    slot_.exact_ckpt.valid = false;
    slot_.exact_ckpt.ckpt.lineage_id = 0;
    slot_.exact_ckpt.ckpt.pos = 0;
    slot_.exact_ckpt.ckpt.chain_sha256 = {};
    slot_.exact_ckpt.last_logits.clear();

    slot_.tokens.insert(slot_.tokens.end(), span_tokens_ptr, span_tokens_ptr + span_len);
    slot_.valid_kv_len = span_end_pos;

    MambaCheckpoint ckpt;
    ckpt.lineage_id = slot_.lineage_id;
    ckpt.pos = span_end_pos;
    ckpt.chain_sha256 = chain_h;
    ckpt.h_slab_ptr = h_slab_ptr;
    slot_.span_ckpts.push_back(ckpt);
}

void PrefixCache::publish_exact_checkpoint(const int32_t* full_prompt_ids, int T,
                                           const std::vector<float>& last_logits,
                                           uint8_t* h_slab_ptr) {
    if (!enabled_) {
        throw std::runtime_error("PrefixCache::publish_exact_checkpoint: cache not enabled");
    }
    if (full_prompt_ids == nullptr || T <= 0 || h_slab_ptr == nullptr || last_logits.empty()) {
        throw std::invalid_argument("PrefixCache::publish_exact_checkpoint: invalid arguments");
    }
    if (h_slab_ptr != exact_slab_ptr_) {
        throw std::invalid_argument("PrefixCache::publish_exact_checkpoint: unexpected slab pointer");
    }

    const int k_last_pos = slot_.span_ckpts.empty() ? 0 : slot_.span_ckpts.back().pos;
    if (k_last_pos > T) {
        throw std::runtime_error("PrefixCache::publish_exact_checkpoint: span_ckpts exceed T");
    }
    if (k_last_pos > 0) {
        if (static_cast<int>(slot_.tokens.size()) < k_last_pos ||
            std::memcmp(slot_.tokens.data(), full_prompt_ids,
                        static_cast<size_t>(k_last_pos) * sizeof(int32_t)) != 0) {
            throw std::runtime_error("PrefixCache::publish_exact_checkpoint: token ledger mismatch vs prompt");
        }
    }

    const std::array<uint8_t, 32> prev_h = (k_last_pos == 0)
        ? sha256_chain_root(slot_.config_sha256)
        : slot_.span_ckpts.back().chain_sha256;
    const std::array<uint8_t, 32> h_exact = (T > k_last_pos)
        ? sha256_chain_step(prev_h, full_prompt_ids + k_last_pos, T - k_last_pos)
        : prev_h;

    slot_.tokens.assign(full_prompt_ids, full_prompt_ids + T);
    slot_.valid_kv_len = T;
    slot_.exact_ckpt.valid = true;
    slot_.exact_ckpt.ckpt.lineage_id = slot_.lineage_id;
    slot_.exact_ckpt.ckpt.pos = T;
    slot_.exact_ckpt.ckpt.chain_sha256 = h_exact;
    slot_.exact_ckpt.ckpt.h_slab_ptr = h_slab_ptr;
    slot_.exact_ckpt.last_logits = last_logits;
}

void PrefixCache::build_checkpoint_dma_ptrs(uint8_t* h_slab_ptr, const RuntimeState& state,
                                            bool d2h,
                                            std::vector<void*>& dsts,
                                            std::vector<const void*>& srcs,
                                            std::vector<size_t>& lens) const {
    if (!enabled_ || virtual_test_mode_ || h_slab_ptr == nullptr) {
        throw std::runtime_error("PrefixCache::build_checkpoint_dma_ptrs: invalid state");
    }
    if (static_cast<int>(state.d_conv_state.size()) != num_mamba_layers_ ||
        static_cast<int>(state.d_ssm_state.size()) != num_mamba_layers_) {
        throw std::runtime_error("PrefixCache::build_checkpoint_dma_ptrs: mamba layer count mismatch");
    }
    const size_t n = static_cast<size_t>(num_mamba_layers_);
    const size_t total = 2ULL * n;
    dsts.resize(total);
    srcs.resize(total);
    lens.resize(total);
    for (size_t m = 0; m < n; ++m) {
        uint8_t* h_conv = h_slab_ptr + m * conv_bytes_per_layer_;
        uint8_t* h_ssm = h_slab_ptr + conv_total_bytes_ + m * ssm_bytes_per_layer_;
        if (d2h) {
            dsts[m] = h_conv;
            srcs[m] = state.d_conv_state[m];
            dsts[n + m] = h_ssm;
            srcs[n + m] = state.d_ssm_state[m];
        } else {
            dsts[m] = state.d_conv_state[m];
            srcs[m] = h_conv;
            dsts[n + m] = state.d_ssm_state[m];
            srcs[n + m] = h_ssm;
        }
        lens[m] = conv_bytes_per_layer_;
        lens[n + m] = ssm_bytes_per_layer_;
    }
}

bool PrefixCache::check_invariants() const {
    if (!enabled_) return true;
    if (slot_.span_tokens <= 0) return false;
    if (slot_.valid_kv_len != static_cast<int>(slot_.tokens.size())) return false;
    if (static_cast<int>(slot_.span_ckpts.size()) + static_cast<int>(free_span_slots_.size()) != max_checkpoints_) {
        return false;
    }
    int prev_pos = 0;
    for (const auto& ck : slot_.span_ckpts) {
        if (ck.lineage_id != slot_.lineage_id) return false;
        if (ck.pos <= prev_pos || ck.pos > slot_.valid_kv_len) return false;
        if ((ck.pos % slot_.span_tokens) != 0) return false;
        if (ck.h_slab_ptr == nullptr) return false;
        prev_pos = ck.pos;
    }
    if (slot_.exact_ckpt.valid) {
        if (slot_.exact_ckpt.ckpt.lineage_id != slot_.lineage_id) return false;
        if (slot_.exact_ckpt.ckpt.pos != slot_.valid_kv_len) return false;
        if (slot_.exact_ckpt.ckpt.h_slab_ptr != exact_slab_ptr_) return false;
        if (slot_.exact_ckpt.last_logits.empty()) return false;
    }
    return true;
}

} // namespace cascade
