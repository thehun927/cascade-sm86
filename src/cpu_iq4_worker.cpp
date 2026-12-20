#include "cpu_iq4_worker.h"
#include "c3k_format.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace cascade {

namespace {

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float round_f32_to_bf16_f32(float f) {
    return bf16_to_f32_host(f32_to_bf16_rne(f));
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
// Computes 2 adjacent output rows at once (optimal for Zen 4's L1/L2 hardware stream prefetcher)
// with vectorized FP16 scale conversion (8 scales/step via _mm256_cvtph_ps -> measured ~85 GB/s on KING).
inline void iq4_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                    const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                    int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
            const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);

            {
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + b * 16));
                const __m128i q_lo = _mm_and_si128(q, mask0f);
                const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
                const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
                const __m512 d = _mm512_set1_ps(d0_arr[k]);
                const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
                acc0 = _mm512_fmadd_ps(d, p, acc0);
            }
            {
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + b * 16));
                const __m128i q_lo = _mm_and_si128(q, mask0f);
                const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
                const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
                const __m512 d = _mm512_set1_ps(d1_arr[k]);
                const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
                acc1 = _mm512_fmadd_ps(d, p, acc1);
            }
        }
    }

    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}

// Tinker Lever 1c: AVX-512 2-row Q3_NL_SOA32 (3.50 bpw: 8B lo2 + 4B hi1 + 2B fp16 scale = 14 B/32)
inline void q3_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                   const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                   const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                   int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kQ3NlValues));
    const __m128i mask03 = _mm_set1_epi8(0x03);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    auto decode_q3_block = [&](const uint8_t* qptr, __m512& w_lo, __m512& w_hi) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qptr));
        const __m128i b0 = _mm_and_si128(raw8, mask03);
        const __m128i b1 = _mm_and_si128(_mm_srli_epi16(raw8, 2), mask03);
        const __m128i b2 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask03);
        const __m128i b3 = _mm_and_si128(_mm_srli_epi16(raw8, 6), mask03);
        const __m128i lo2_0 = _mm_unpacklo_epi64(b0, b1);
        const __m128i lo2_1 = _mm_unpacklo_epi64(b2, b3);
        uint32_t hi32 = 0;
        std::memcpy(&hi32, qptr + 8, 4);
        const __m128i hi_0 = _mm_maskz_set1_epi8(static_cast<__mmask16>(hi32 & 0xFFFFu), 4);
        const __m128i hi_1 = _mm_maskz_set1_epi8(static_cast<__mmask16>(hi32 >> 16), 4);
        w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_or_si128(lo2_0, hi_0))));
        w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_or_si128(lo2_1, hi_1))));
    };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
            const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);
            __m512 w_lo, w_hi;
            decode_q3_block(qs0 + b * 12, w_lo, w_hi);
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(d0_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc0);
            decode_q3_block(qs1 + b * 12, w_lo, w_hi);
            acc1 = _mm512_fmadd_ps(_mm512_set1_ps(d1_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc1);
        }
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}

// Tinker Lever 1c: AVX-512 2-row Q2_NL_SOA32 (2.50 bpw: 8B lo2 + 2B fp16 scale = 10 B/32)
inline void q2_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                   const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                   const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                   int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kQ2NlValues));
    const __m128i mask03 = _mm_set1_epi8(0x03);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    alignas(32) float d0_arr[8];
    alignas(32) float d1_arr[8];

    auto decode_q2_block = [&](const uint8_t* qptr, __m512& w_lo, __m512& w_hi) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qptr));
        const __m128i b0 = _mm_and_si128(raw8, mask03);
        const __m128i b1 = _mm_and_si128(_mm_srli_epi16(raw8, 2), mask03);
        const __m128i b2 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask03);
        const __m128i b3 = _mm_and_si128(_mm_srli_epi16(raw8, 6), mask03);
        w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_unpacklo_epi64(b0, b1))));
        w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_unpacklo_epi64(b2, b3))));
    };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem = std::min(8, nb - b0);
        if (rem == 8) {
            _mm256_store_ps(d0_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc0 + b0))));
            _mm256_store_ps(d1_arr, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc1 + b0))));
        } else {
            for (int k = 0; k < rem; ++k) {
                d0_arr[k] = _cvtsh_ss(sc0[b0 + k]);
                d1_arr[k] = _cvtsh_ss(sc1[b0 + k]);
            }
        }
        for (int k = 0; k < rem; ++k) {
            const int b = b0 + k;
            const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
            const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);
            __m512 w_lo, w_hi;
            decode_q2_block(qs0 + b * 8, w_lo, w_hi);
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(d0_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc0);
            decode_q2_block(qs1 + b * 8, w_lo, w_hi);
            acc1 = _mm512_fmadd_ps(_mm512_set1_ps(d1_arr[k]), _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo)), acc1);
        }
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}
#else
inline float iq4_nl_dot_1row_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ sc,
                                    int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = f16_bits_to_f32(sc[b]);
        const uint8_t* q = qs + b * 16;
        const float* xb = x_f32 + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s += static_cast<float>(kIq4NlValues[q[j] & 0x0Fu]) * xb[j];
            s += static_cast<float>(kIq4NlValues[q[j] >> 4]) * xb[j + 16];
        }
        acc += d * s;
    }
    return acc;
}
inline void iq4_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                    const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                    int nb, float& out0, float& out1) {
    out0 = iq4_nl_dot_1row_avx512(x_f32, qs0, sc0, nb);
    out1 = iq4_nl_dot_1row_avx512(x_f32, qs1, sc1, nb);
}
#endif

} // namespace

CpuIq4WorkerPool::~CpuIq4WorkerPool() {
    shutdown();
}

void CpuIq4WorkerPool::init(int num_threads, int hidden_size, int moe_intermediate_size,
                            size_t up_qs_bytes, size_t up_bytes, size_t dn_qs_bytes,
                            int quant_bits) {
    shutdown();
    num_threads_ = std::max(1, num_threads);
    quant_bits_ = quant_bits;
    H_ = hidden_size;
    I_exp_ = moe_intermediate_size;
    nb_up_ = H_ / kIq4NlBlockSize;
    nb_dn_ = I_exp_ / kIq4NlBlockSize;
    up_qs_bytes_ = up_qs_bytes;
    up_bytes_ = up_bytes;
    dn_qs_bytes_ = dn_qs_bytes;

    x_f32_.assign(static_cast<size_t>(H_), 0.0f);
    mid_f32_.assign(static_cast<size_t>(kMaxTasks) * I_exp_, 0.0f);

    stop_.store(false, std::memory_order_relaxed);
    job_gen_.store(0, std::memory_order_relaxed);
    sleeping_workers_.store(0, std::memory_order_relaxed);
    phase1_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);

    // Spawn (num_threads_ - 1) background workers; main calling thread acts as worker 0 inside wait().
    const int n_bg = num_threads_ - 1;
    workers_.reserve(static_cast<size_t>(n_bg));
    for (int tid = 1; tid <= n_bg; ++tid) {
        workers_.emplace_back(&CpuIq4WorkerPool::worker_loop, this, tid);
    }
}

void CpuIq4WorkerPool::shutdown() {
    if (workers_.empty()) {
        num_threads_ = 0;
        active_ = false;
        return;
    }
    {
        std::lock_guard<std::mutex> lk(cv_mtx_);
        stop_.store(true, std::memory_order_seq_cst);
    }
    cv_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
    num_threads_ = 0;
    active_ = false;
}

void CpuIq4WorkerPool::submit(const uint16_t* x_bf16, const CpuExpertTask* tasks, int n_tasks) {
    if (n_tasks <= 0) return;
    if (n_tasks > kMaxTasks) {
        throw std::runtime_error("CpuIq4WorkerPool::submit: n_tasks exceeds kMaxTasks");
    }
    if (num_threads_ <= 0) {
        throw std::runtime_error("CpuIq4WorkerPool::submit called before init()");
    }
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= H_; i += 16) {
        const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bf16 + i));
        const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
        _mm512_storeu_ps(x_f32_.data() + i, _mm512_castsi512_ps(u32));
    }
#endif
    for (; i < H_; ++i) {
        x_f32_[i] = bf16_to_f32_host(x_bf16[i]);
    }
    for (int t = 0; t < n_tasks; ++t) {
        tasks_[t] = tasks[t];
    }
    n_tasks_ = n_tasks;
    next_up_row_.store(0, std::memory_order_relaxed);
    next_dn_row_.store(0, std::memory_order_relaxed);
    phase1_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);
    active_ = true;

    if (!workers_.empty()) {
        job_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            cv_.notify_all();
        }
    }
}

void CpuIq4WorkerPool::wait() {
    if (!active_) return;
    // Main thread joins as worker 0 immediately, zero 9-on-8 core oversubscription!
    run_phase_work();
    while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }
    active_ = false;
}

void CpuIq4WorkerPool::worker_loop(int tid) {
    (void)tid;
    uint64_t seen_gen = 0;
    while (true) {
        uint64_t cur = job_gen_.load(std::memory_order_acquire);
        if (cur == seen_gen) {
            // Step 6c: ~2.5 ms spin prevents OS futex sleeps across 128k/256k Attention segments.
            for (int spin = 0; spin < 400000; ++spin) {
                cur = job_gen_.load(std::memory_order_acquire);
                if (cur != seen_gen || stop_.load(std::memory_order_acquire)) break;
                _mm_pause();
            }
        }
        if (cur == seen_gen) {
            std::unique_lock<std::mutex> lk(cv_mtx_);
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return job_gen_.load(std::memory_order_seq_cst) != seen_gen ||
                       stop_.load(std::memory_order_seq_cst);
            });
            sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
            if (stop_.load(std::memory_order_acquire)) return;
            cur = job_gen_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_gen = cur;
        run_phase_work();
    }
}

void CpuIq4WorkerPool::run_phase_work() {
    // Step 6c: Cache-line-aligned chunking:
    //   - Phase 1 writes float mid_dst (4B/row): 16 rows = 64B (1 exact cache line) for n_t == 1, 32 rows = 128B for n_t >= 2.
    //   - Phase 2 writes uint16_t out_dst (2B/row): 32 rows = 64B (1 exact cache line, 0 false sharing) for all n_t.
    const int n_t = n_tasks_;
    const int chunk_up = (n_t == 1) ? 16 : 32;
    constexpr int chunk_dn = 32;
    const int total_up = n_t * I_exp_;
    const float* x_ptr = x_f32_.data();
    const size_t blk_qs_b = (quant_bits_ == 3) ? 12ULL : ((quant_bits_ == 2) ? 8ULL : 16ULL);
    const size_t up_row_qs = static_cast<size_t>(nb_up_) * blk_qs_b;

    auto dot2 = [&](const float* x, const uint8_t* q0, const uint16_t* s0,
                    const uint8_t* q1, const uint16_t* s1, int nb, float& v0, float& v1) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
        if (quant_bits_ == 3) {
            q3_nl_dot_2rows_avx512(x, q0, s0, q1, s1, nb, v0, v1);
            return;
        }
        if (quant_bits_ == 2) {
            q2_nl_dot_2rows_avx512(x, q0, s0, q1, s1, nb, v0, v1);
            return;
        }
#endif
        iq4_nl_dot_2rows_avx512(x, q0, s0, q1, s1, nb, v0, v1);
    };

    // Phase 1: dynamic chunk stealing across up_proj + fused exact BF16 relu2
    while (true) {
        const int idx = next_up_row_.fetch_add(chunk_up, std::memory_order_relaxed);
        if (idx >= total_up) break;
        const int t = idx / I_exp_;
        const int r0 = idx % I_exp_;
        const uint8_t* slab = tasks_[t].expert_slab;
        const uint8_t* qs_base = slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(slab + up_qs_bytes_);
        float* mid_dst = mid_f32_.data() + static_cast<size_t>(t) * I_exp_;

        for (int row = r0; row < r0 + chunk_up; row += 2) {
            float v0, v1;
            dot2(x_ptr,
                 qs_base + static_cast<size_t>(row) * up_row_qs, sc_base + static_cast<size_t>(row) * nb_up_,
                 qs_base + static_cast<size_t>(row + 1) * up_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_up_,
                 nb_up_, v0, v1);
            const float b0 = round_f32_to_bf16_f32(v0);
            const float b1 = round_f32_to_bf16_f32(v1);
            mid_dst[row + 0] = round_f32_to_bf16_f32(b0 > 0.0f ? (b0 * b0) : 0.0f);
            mid_dst[row + 1] = round_f32_to_bf16_f32(b1 > 0.0f ? (b1 * b1) : 0.0f);
        }
    }

    phase1_done_.fetch_add(1, std::memory_order_release);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }

    // Phase 2: dynamic chunk stealing across down_proj -> BF16
    const int total_dn = n_t * H_;
    const size_t dn_row_qs = static_cast<size_t>(nb_dn_) * blk_qs_b;

    while (true) {
        const int idx = next_dn_row_.fetch_add(chunk_dn, std::memory_order_relaxed);
        if (idx >= total_dn) break;
        const int t = idx / H_;
        const int r0 = idx % H_;
        const uint8_t* dn_slab = tasks_[t].expert_slab + up_bytes_;
        const uint8_t* qs_base = dn_slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(dn_slab + dn_qs_bytes_);
        const float* mid_src = mid_f32_.data() + static_cast<size_t>(t) * I_exp_;
        uint16_t* out_dst = tasks_[t].out_bf16;

        for (int row = r0; row < r0 + chunk_dn; row += 2) {
            float v0, v1;
            dot2(mid_src,
                 qs_base + static_cast<size_t>(row) * dn_row_qs, sc_base + static_cast<size_t>(row) * nb_dn_,
                 qs_base + static_cast<size_t>(row + 1) * dn_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_dn_,
                 nb_dn_, v0, v1);
            out_dst[row + 0] = f32_to_bf16_rne(v0);
            out_dst[row + 1] = f32_to_bf16_rne(v1);
        }
    }

    phase2_done_.fetch_add(1, std::memory_order_release);
}

} // namespace cascade
