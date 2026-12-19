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
    const uint16_t b = f32_to_bf16_rne(f);
    return bf16_to_f32_host(b);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
// Computes 2 adjacent output rows at once so x_f32 is loaded once per 2 rows.
inline void iq4_nl_dot_2rows_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ sc0,
                                    const uint8_t* __restrict__ qs1, const uint16_t* __restrict__ sc1,
                                    int nb, float& out0, float& out1) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
        const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);

        // Row 0
        {
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + b * 16));
            const __m128i q_lo = _mm_and_si128(q, mask0f);
            const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
            const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
            const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
            const __m512 d = _mm512_set1_ps(_cvtsh_ss(sc0[b]));
            const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
            acc0 = _mm512_fmadd_ps(d, p, acc0);
        }
        // Row 1
        {
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + b * 16));
            const __m128i q_lo = _mm_and_si128(q, mask0f);
            const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
            const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
            const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
            const __m512 d = _mm512_set1_ps(_cvtsh_ss(sc1[b]));
            const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
            acc1 = _mm512_fmadd_ps(d, p, acc1);
        }
    }

    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}

inline float iq4_nl_dot_1row_avx512(const float* __restrict__ x_f32,
                                    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ sc,
                                    int nb) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m512 x_lo = _mm512_loadu_ps(x_f32 + b * 32);
        const __m512 x_hi = _mm512_loadu_ps(x_f32 + b * 32 + 16);
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + b * 16));
        const __m128i q_lo = _mm_and_si128(q, mask0f);
        const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
        const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_lo)));
        const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, q_hi)));
        const __m512 d = _mm512_set1_ps(_cvtsh_ss(sc[b]));
        const __m512 p = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
        acc = _mm512_fmadd_ps(d, p, acc);
    }
    return _mm512_reduce_add_ps(acc);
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
                            size_t up_qs_bytes, size_t up_bytes, size_t dn_qs_bytes) {
    shutdown();
    num_threads_ = std::max(1, num_threads);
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
    phase1_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);

    // Spawn (num_threads_ - 1) background workers; main calling thread acts as tid = 0 during wait()!
    // Wait: during async submit() -> GPU launch -> wait(), we want ALL worker threads working IMMEDIATELY
    // on submit() while the main thread finishes launching GPU kernels!
    // So spawn `num_threads_` dedicated background workers (`tid = 0 .. num_threads_ - 1`).
    workers_.reserve(static_cast<size_t>(num_threads_));
    for (int tid = 0; tid < num_threads_; ++tid) {
        workers_.emplace_back(&CpuIq4WorkerPool::worker_loop, this, tid);
    }
}

void CpuIq4WorkerPool::shutdown() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(cv_mtx_);
        stop_.store(true, std::memory_order_release);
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
    if (workers_.empty()) {
        throw std::runtime_error("CpuIq4WorkerPool::submit called before init()");
    }
    for (int i = 0; i < H_; ++i) {
        x_f32_[i] = bf16_to_f32_host(x_bf16[i]);
    }
    for (int t = 0; t < n_tasks; ++t) {
        tasks_[t] = tasks[t];
    }
    n_tasks_ = n_tasks;
    phase1_done_.store(0, std::memory_order_relaxed);
    phase2_done_.store(0, std::memory_order_relaxed);
    active_ = true;

    job_gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(cv_mtx_);
        cv_.notify_all();
    }
}

void CpuIq4WorkerPool::wait() {
    if (!active_) return;
    while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }
    active_ = false;
}

void CpuIq4WorkerPool::worker_loop(int tid) {
    uint64_t seen_gen = 0;
    while (true) {
        // Hybrid short spin (~250 us to stay warm across consecutive MoE layers) + condvar sleep when idle
        uint64_t cur = job_gen_.load(std::memory_order_acquire);
        if (cur == seen_gen) {
            for (int spin = 0; spin < 50000; ++spin) {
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
        run_phase_work(tid);
    }
}

void CpuIq4WorkerPool::run_phase_work(int tid) {
    const int n_t = n_tasks_;
    const int total_up = n_t * I_exp_;
    const int up_begin = (total_up * tid) / num_threads_;
    const int up_end = (total_up * (tid + 1)) / num_threads_;

    const float* x_ptr = x_f32_.data();
    const size_t up_row_qs = static_cast<size_t>(nb_up_) * 16ULL;

    // Phase 1: up_proj + exact BF16 relu2 across all tasks
    for (int idx = up_begin; idx < up_end; ) {
        const int t = idx / I_exp_;
        const int r = idx % I_exp_;
        const int task_end = std::min(up_end, (t + 1) * I_exp_);
        const uint8_t* slab = tasks_[t].expert_slab;
        const uint8_t* qs_base = slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(slab + up_qs_bytes_);
        float* mid_dst = mid_f32_.data() + static_cast<size_t>(t) * I_exp_;

        int row = r;
        const int end_row = task_end - t * I_exp_;
        for (; row + 1 < end_row; row += 2) {
            float v0 = 0.0f, v1 = 0.0f;
            iq4_nl_dot_2rows_avx512(
                x_ptr,
                qs_base + static_cast<size_t>(row) * up_row_qs, sc_base + static_cast<size_t>(row) * nb_up_,
                qs_base + static_cast<size_t>(row + 1) * up_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_up_,
                nb_up_, v0, v1);
            // Match GPU exact BF16 boundary: bf16(up) -> relu2 -> bf16
            const float b0 = round_f32_to_bf16_f32(v0);
            const float b1 = round_f32_to_bf16_f32(v1);
            mid_dst[row] = round_f32_to_bf16_f32(b0 > 0.0f ? (b0 * b0) : 0.0f);
            mid_dst[row + 1] = round_f32_to_bf16_f32(b1 > 0.0f ? (b1 * b1) : 0.0f);
        }
        if (row < end_row) {
            const float v0 = iq4_nl_dot_1row_avx512(
                x_ptr, qs_base + static_cast<size_t>(row) * up_row_qs, sc_base + static_cast<size_t>(row) * nb_up_, nb_up_);
            const float b0 = round_f32_to_bf16_f32(v0);
            mid_dst[row] = round_f32_to_bf16_f32(b0 > 0.0f ? (b0 * b0) : 0.0f);
        }
        idx = task_end;
    }

    // Lightweight atomic barrier between Phase 1 (up_proj) and Phase 2 (down_proj)
    phase1_done_.fetch_add(1, std::memory_order_release);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
        _mm_pause();
    }

    // Phase 2: down_proj -> BF16 across all tasks
    const int total_dn = n_t * H_;
    const int dn_begin = (total_dn * tid) / num_threads_;
    const int dn_end = (total_dn * (tid + 1)) / num_threads_;
    const size_t dn_row_qs = static_cast<size_t>(nb_dn_) * 16ULL;

    for (int idx = dn_begin; idx < dn_end; ) {
        const int t = idx / H_;
        const int r = idx % H_;
        const int task_end = std::min(dn_end, (t + 1) * H_);
        const uint8_t* dn_slab = tasks_[t].expert_slab + up_bytes_;
        const uint8_t* qs_base = dn_slab;
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(dn_slab + dn_qs_bytes_);
        const float* mid_src = mid_f32_.data() + static_cast<size_t>(t) * I_exp_;
        uint16_t* out_dst = tasks_[t].out_bf16;

        int row = r;
        const int end_row = task_end - t * H_;
        for (; row + 1 < end_row; row += 2) {
            float v0 = 0.0f, v1 = 0.0f;
            iq4_nl_dot_2rows_avx512(
                mid_src,
                qs_base + static_cast<size_t>(row) * dn_row_qs, sc_base + static_cast<size_t>(row) * nb_dn_,
                qs_base + static_cast<size_t>(row + 1) * dn_row_qs, sc_base + static_cast<size_t>(row + 1) * nb_dn_,
                nb_dn_, v0, v1);
            out_dst[row] = f32_to_bf16_rne(v0);
            out_dst[row + 1] = f32_to_bf16_rne(v1);
        }
        if (row < end_row) {
            const float v0 = iq4_nl_dot_1row_avx512(
                mid_src, qs_base + static_cast<size_t>(row) * dn_row_qs, sc_base + static_cast<size_t>(row) * nb_dn_, nb_dn_);
            out_dst[row] = f32_to_bf16_rne(v0);
        }
        idx = task_end;
    }

    phase2_done_.fetch_add(1, std::memory_order_release);
}

} // namespace cascade
