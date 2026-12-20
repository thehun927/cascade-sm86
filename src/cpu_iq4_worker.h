#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace cascade {

struct CpuExpertTask {
    const uint8_t* expert_slab = nullptr; // contiguous [up_proj | down_proj] IQ4_NL_SOA32 in pinned host RAM
    uint16_t* out_bf16 = nullptr;         // output [H=2688] BF16 in pinned host RAM
};

// Persistent AVX-512 multi-threaded CPU worker pool for concurrent MoE miss sharing on 7800X3D.
// Spawns (num_threads - 1) background workers; main calling thread participates as tid=0 inside wait()
// with dynamic 32-row chunk stealing -> 8 threads on 8 physical cores, ZERO 9-on-8 SMT contention and
// ZERO straggler penalty when main thread joins after queuing GPU kernels!
class CpuIq4WorkerPool {
public:
    CpuIq4WorkerPool() = default;
    ~CpuIq4WorkerPool();

    CpuIq4WorkerPool(const CpuIq4WorkerPool&) = delete;
    CpuIq4WorkerPool& operator=(const CpuIq4WorkerPool&) = delete;

    void init(int num_threads, int hidden_size, int moe_intermediate_size,
              size_t up_qs_bytes, size_t up_bytes, size_t dn_qs_bytes,
              int quant_bits = 4);
    void shutdown();

    int num_threads() const { return num_threads_; }
    int quant_bits() const { return quant_bits_; }

    // Async dispatch of 1..6 experts on the same input x_bf16[hidden_size].
    // Background workers start immediately; calling thread joins work inside wait().
    void submit(const uint16_t* x_bf16, const CpuExpertTask* tasks, int n_tasks);
    void wait();

    void run_sync(const uint16_t* x_bf16, const CpuExpertTask* tasks, int n_tasks) {
        submit(x_bf16, tasks, n_tasks);
        wait();
    }

private:
    void worker_loop(int tid);
    void run_phase_work();

    int num_threads_ = 0;
    int quant_bits_ = 4; // 4=IQ4_NL, 3=Q3_NL, 2=Q2_NL
    int H_ = 0;
    int I_exp_ = 0;
    int nb_up_ = 0;
    int nb_dn_ = 0;
    size_t up_qs_bytes_ = 0;
    size_t up_bytes_ = 0;
    size_t dn_qs_bytes_ = 0;

    static constexpr int kMaxTasks = 8;
    CpuExpertTask tasks_[kMaxTasks]{};
    int n_tasks_ = 0;

    alignas(64) std::vector<float> x_f32_;   // [H]
    alignas(64) std::vector<float> mid_f32_; // [kMaxTasks * I_exp]

    std::vector<std::thread> workers_; // num_threads_ - 1 background threads
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> job_gen_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    alignas(64) std::atomic<int> next_up_row_{0};
    alignas(64) std::atomic<int> next_dn_row_{0};
    alignas(64) std::atomic<int> phase1_done_{0};
    alignas(64) std::atomic<int> phase2_done_{0};
    std::mutex cv_mtx_;
    std::condition_variable cv_;
    bool active_ = false;
};

} // namespace cascade
