#pragma once

#include "common.h"

#include <sys/mman.h>

#include <cctype>
#include <cstddef>
#include <fstream>
#include <string>

namespace cascade {

// Detect translating IOMMU (e.g. AMD-Vi / Intel VT-d DMA or DMA-FQ) on active CUDA device 0.
// Behind a translating IOMMU, 2 MiB THP backing prevents IOTLB thrash.
inline bool gpu_behind_translating_iommu() {
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    std::string bdf(bus_id);
    for (char& c : bdf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::ifstream ifs("/sys/bus/pci/devices/" + bdf + "/iommu_group/type");
    if (!ifs.is_open()) return false;
    std::string mode;
    std::getline(ifs, mode);
    return (mode.rfind("DMA", 0) == 0);
}

// Allocate anonymous host slab with MADV_HUGEPAGE (when requested), caller populates pages (parallel touch),
// then register with CUDA via cudaHostRegister (falling back to cudaMallocHost if registration fails).
inline void* alloc_hugepage_mmap(size_t nbytes, bool want_hugepages, size_t& out_mmap_bytes) {
    constexpr size_t kHugePage = 2ULL * 1024ULL * 1024ULL;
    out_mmap_bytes = ((nbytes + kHugePage - 1ULL) / kHugePage) * kHugePage;
    void* addr = ::mmap(nullptr, out_mmap_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (addr == MAP_FAILED) {
        out_mmap_bytes = 0;
        return nullptr;
    }
#ifdef MADV_HUGEPAGE
    if (want_hugepages) {
        (void)::madvise(addr, out_mmap_bytes, MADV_HUGEPAGE);
    }
#endif
    return addr;
}

} // namespace cascade
