// Read-only CUPTI Activity API LD_PRELOAD profiler for Cascade-3 prefill audit (ZERO engine edits!).
// Captures exact GPU kernel durations/counts, H2D/D2H/D2D memcpy bytes & durations, memset,
// and CUDA runtime API call durations (cudaStreamSynchronize, cudaMemcpyAsync, cudaLaunchKernel, etc.).
// Output path controlled by env var CUPTI_PROF_OUT (JSON).
// Build: g++ -O2 -shared -fPIC -I/opt/cuda/targets/x86_64-linux/include bench/tinker/cupti_prof.cpp \
//        -L/opt/cuda/targets/x86_64-linux/lib -lcupti -lcudart -ldl -pthread -o /tmp/libcupti_prof.so

#include <cupti.h>
#include <cuda_runtime.h>
#include <cxxabi.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct KernelAgg {
    uint64_t count = 0;
    uint64_t total_ns = 0;
    uint64_t min_ns = UINT64_MAX;
    uint64_t max_ns = 0;
};

struct MemcpyAgg {
    uint64_t count = 0;
    uint64_t total_ns = 0;
    uint64_t total_bytes = 0;
};

struct RuntimeAgg {
    uint64_t count = 0;
    uint64_t total_ns = 0;
};

struct ProfState {
    std::mutex mu;
    std::unordered_map<std::string, KernelAgg> kernels;
    std::unordered_map<std::string, MemcpyAgg> memcpys;
    std::unordered_map<uint32_t, RuntimeAgg> runtime_api;
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> stream_span; // streamId -> (min_start, max_end)
    uint64_t min_gpu_ts = UINT64_MAX;
    uint64_t max_gpu_ts = 0;
    uint64_t dropped_records = 0;
    uint64_t memset_count = 0;
    uint64_t memset_ns = 0;
    uint64_t memset_bytes = 0;
    std::chrono::steady_clock::time_point wall_start;
    bool initialized = false;
    bool finalized = false;
};

ProfState& state() {
    static ProfState s;
    return s;
}

std::string demangle_name(const char* name) {
    if (!name) return "(null)";
    int status = 0;
    char* dem = abi::__cxa_demangle(name, nullptr, nullptr, &status);
    if (status == 0 && dem) {
        std::string res(dem);
        std::free(dem);
        return res;
    }
    if (dem) std::free(dem);
    return std::string(name);
}

const char* memcpy_kind_name(uint8_t kind) {
    switch (kind) {
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "HtoD";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "DtoH";
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOA: return "HtoA";
        case CUPTI_ACTIVITY_MEMCPY_KIND_ATOH: return "AtoH";
        case CUPTI_ACTIVITY_MEMCPY_KIND_ATOA: return "AtoA";
        case CUPTI_ACTIVITY_MEMCPY_KIND_ATOD: return "AtoD";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOA: return "DtoA";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "DtoD";
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: return "HtoH";
        case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: return "PtoP";
        default: return "Other";
    }
}

std::string json_esc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') { o += "\\n"; }
        else { o.push_back(c); }
    }
    return o;
}

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* maxNumRecords) {
    constexpr size_t kBufSize = 4ULL * 1024ULL * 1024ULL;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 8, kBufSize) != 0) {
        *buffer = nullptr;
        *size = 0;
        *maxNumRecords = 0;
        return;
    }
    *buffer = static_cast<uint8_t*>(ptr);
    *size = kBufSize;
    *maxNumRecords = 0;
}

void CUPTIAPI buffer_completed(CUcontext ctx, uint32_t streamId, uint8_t* buffer, size_t size, size_t validSize) {
    (void)ctx;
    (void)streamId;
    (void)size;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);

    CUpti_Activity* record = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, validSize, &record)) == CUPTI_SUCCESS) {
        switch (record->kind) {
            case CUPTI_ACTIVITY_KIND_KERNEL:
            case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
                auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
                const uint64_t dur = (k->end > k->start) ? (k->end - k->start) : 0;
                auto& agg = st.kernels[k->name ? k->name : "(null)"];
                agg.count += 1;
                agg.total_ns += dur;
                if (dur < agg.min_ns) agg.min_ns = dur;
                if (dur > agg.max_ns) agg.max_ns = dur;
                if (k->start < st.min_gpu_ts) st.min_gpu_ts = k->start;
                if (k->end > st.max_gpu_ts) st.max_gpu_ts = k->end;
                auto& sp = st.stream_span[k->streamId];
                if (sp.first == 0 || k->start < sp.first) sp.first = k->start;
                if (k->end > sp.second) sp.second = k->end;
                break;
            }
            case CUPTI_ACTIVITY_KIND_MEMCPY: {
                auto* m = reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
                const uint64_t dur = (m->end > m->start) ? (m->end - m->start) : 0;
                std::string key = std::string(memcpy_kind_name(m->copyKind)) +
                                  "_stream" + std::to_string(m->streamId);
                if (m->bytes == 5612544ULL) key += "_expert5.61MB";
                else if (m->bytes >= 1000000ULL) key += "_large1MB+";
                else key += "_small";
                auto& agg = st.memcpys[key];
                agg.count += 1;
                agg.total_ns += dur;
                agg.total_bytes += m->bytes;
                if (m->start < st.min_gpu_ts) st.min_gpu_ts = m->start;
                if (m->end > st.max_gpu_ts) st.max_gpu_ts = m->end;
                break;
            }
            case CUPTI_ACTIVITY_KIND_MEMSET: {
                auto* m = reinterpret_cast<const CUpti_ActivityMemset4*>(record);
                const uint64_t dur = (m->end > m->start) ? (m->end - m->start) : 0;
                st.memset_count += 1;
                st.memset_ns += dur;
                st.memset_bytes += m->bytes;
                break;
            }
            case CUPTI_ACTIVITY_KIND_RUNTIME: {
                auto* r = reinterpret_cast<const CUpti_ActivityAPI*>(record);
                const uint64_t dur = (r->end > r->start) ? (r->end - r->start) : 0;
                auto& agg = st.runtime_api[r->cbid];
                agg.count += 1;
                agg.total_ns += dur;
                break;
            }
            default:
                break;
        }
    }
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, streamId, &dropped) == CUPTI_SUCCESS) {
        st.dropped_records += dropped;
    }
    std::free(buffer);
}

__attribute__((constructor))
void init_cupti_prof() {
    const char* out = std::getenv("CUPTI_PROF_OUT");
    if (!out || !*out) return;
    auto& st = state();
    st.wall_start = std::chrono::steady_clock::now();
    cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
    st.initialized = true;
}

__attribute__((destructor))
void fini_cupti_prof() {
    auto& st = state();
    if (!st.initialized || st.finalized) return;
    st.finalized = true;
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - st.wall_start).count();

    const char* out_path = std::getenv("CUPTI_PROF_OUT");
    if (!out_path || !*out_path) return;

    std::lock_guard<std::mutex> lk(st.mu);
    std::vector<std::pair<std::string, KernelAgg>> kvec(st.kernels.begin(), st.kernels.end());
    std::sort(kvec.begin(), kvec.end(), [](const auto& a, const auto& b) {
        return a.second.total_ns > b.second.total_ns;
    });
    std::vector<std::pair<std::string, MemcpyAgg>> mvec(st.memcpys.begin(), st.memcpys.end());
    std::sort(mvec.begin(), mvec.end(), [](const auto& a, const auto& b) {
        return a.second.total_ns > b.second.total_ns;
    });
    std::vector<std::pair<uint32_t, RuntimeAgg>> rvec(st.runtime_api.begin(), st.runtime_api.end());
    std::sort(rvec.begin(), rvec.end(), [](const auto& a, const auto& b) {
        return a.second.total_ns > b.second.total_ns;
    });

    const double gpu_span_s = (st.max_gpu_ts > st.min_gpu_ts) ? ((st.max_gpu_ts - st.min_gpu_ts) * 1e-9) : 0.0;

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"wall_s\": " << wall_s << ",\n";
    ofs << "  \"gpu_span_s\": " << gpu_span_s << ",\n";
    ofs << "  \"dropped_records\": " << st.dropped_records << ",\n";
    ofs << "  \"memset\": {\"count\": " << st.memset_count
        << ", \"total_ms\": " << (st.memset_ns * 1e-6)
        << ", \"total_bytes\": " << st.memset_bytes << "},\n";
    ofs << "  \"kernels\": [\n";
    for (size_t i = 0; i < kvec.size(); ++i) {
        const auto& [raw, a] = kvec[i];
        const std::string dem = demangle_name(raw.c_str());
        ofs << "    {\"name\": \"" << json_esc(dem) << "\", \"count\": " << a.count
            << ", \"total_ms\": " << (a.total_ns * 1e-6)
            << ", \"avg_us\": " << (a.count ? (a.total_ns * 1e-3 / a.count) : 0.0)
            << ", \"min_us\": " << (a.min_ns < UINT64_MAX ? a.min_ns * 1e-3 : 0.0)
            << ", \"max_us\": " << (a.max_ns * 1e-3) << "}"
            << (i + 1 < kvec.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"memcpys\": [\n";
    for (size_t i = 0; i < mvec.size(); ++i) {
        const auto& [k, a] = mvec[i];
        const double gb = static_cast<double>(a.total_bytes) / 1e9;
        const double gb_s = (a.total_ns > 0) ? (static_cast<double>(a.total_bytes) / static_cast<double>(a.total_ns)) : 0.0;
        ofs << "    {\"key\": \"" << json_esc(k) << "\", \"count\": " << a.count
            << ", \"total_ms\": " << (a.total_ns * 1e-6)
            << ", \"total_gb\": " << gb
            << ", \"total_bytes\": " << a.total_bytes
            << ", \"eff_gb_s\": " << gb_s << "}"
            << (i + 1 < mvec.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"runtime_api\": [\n";
    for (size_t i = 0; i < rvec.size(); ++i) {
        const auto& [cbid, a] = rvec[i];
        const char* cname = nullptr;
        cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, cbid, &cname);
        ofs << "    {\"cbid\": " << cbid
            << ", \"name\": \"" << json_esc(cname ? cname : "unknown") << "\""
            << ", \"count\": " << a.count
            << ", \"total_ms\": " << (a.total_ns * 1e-6) << "}"
            << (i + 1 < rvec.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    std::fprintf(stderr, "[cupti_prof] Wrote %s (kernels=%zu memcpys=%zu dropped=%llu)\n",
                 out_path, kvec.size(), mvec.size(), static_cast<unsigned long long>(st.dropped_records));
}

} // namespace
