#pragma once

#include "common.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cascade {

// Fixed-VA CUDA Virtual Memory Management (VMM) arena backing the elastic ExpertCache /
// prefill borrow pool. Virtual address never changes across drain/borrow/return cycles,
// preserving all captured decode CUDA Graphs and preventing heap fragmentation.
// Falls back cleanly to cudaMalloc if VMM is unsupported on the active device.
class VmmPool {
public:
    VmmPool() = default;
    ~VmmPool() { release(); }

    VmmPool(const VmmPool&) = delete;
    VmmPool& operator=(const VmmPool&) = delete;

    static size_t query_granularity() {
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return 2ULL * 1024ULL * 1024ULL;
        int vmm_ok = 0;
        if (cuDeviceGetAttribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS || !vmm_ok) {
            return 256ULL;
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = static_cast<int>(dev);
        size_t gran = 0;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return 2ULL * 1024ULL * 1024ULL;
        }
        return gran;
    }

    uint8_t* allocate(size_t requested_bytes) {
        release();
        if (requested_bytes == 0) return nullptr;

        CUdevice dev = 0;
        int vmm_ok = 0;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS &&
            vmm_ok) {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = static_cast<int>(dev);

            size_t gran = 0;
            if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0) {
                const size_t aligned = ((requested_bytes + gran - 1ULL) / gran) * gran;
                CUdeviceptr va = 0;
                CUmemGenericAllocationHandle handle = 0;
                if (cuMemAddressReserve(&va, aligned, gran, 0, 0) == CUDA_SUCCESS) {
                    if (cuMemCreate(&handle, aligned, &prop, 0) == CUDA_SUCCESS) {
                        if (cuMemMap(va, aligned, 0, handle, 0) == CUDA_SUCCESS) {
                            CUmemAccessDesc access{};
                            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                            access.location.id = static_cast<int>(dev);
                            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                            if (cuMemSetAccess(va, aligned, &access, 1) == CUDA_SUCCESS) {
                                use_vmm_ = true;
                                va_ = va;
                                handle_ = handle;
                                mapped_bytes_ = aligned;
                                gran_bytes_ = gran;
                                ptr_ = reinterpret_cast<uint8_t*>(va_);
                                return ptr_;
                            }
                            cuMemUnmap(va, aligned);
                        }
                        cuMemRelease(handle);
                    }
                    cuMemAddressFree(va, aligned);
                }
            }
        }

        // Fallback to standard cudaMalloc
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, requested_bytes));
        use_vmm_ = false;
        mapped_bytes_ = requested_bytes;
        gran_bytes_ = 256ULL;
        ptr_ = static_cast<uint8_t*>(p);
        return ptr_;
    }

    void release() {
        if (ptr_ == nullptr) return;
        if (use_vmm_) {
            cuMemUnmap(va_, mapped_bytes_);
            cuMemRelease(handle_);
            cuMemAddressFree(va_, mapped_bytes_);
            va_ = 0;
            handle_ = 0;
            use_vmm_ = false;
        } else {
            cudaFree(ptr_);
        }
        ptr_ = nullptr;
        mapped_bytes_ = 0;
        gran_bytes_ = 0;
    }

    uint8_t* ptr() const { return ptr_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    size_t granularity() const { return gran_bytes_; }
    bool is_vmm() const { return use_vmm_; }

private:
    bool use_vmm_ = false;
    CUdeviceptr va_ = 0;
    CUmemGenericAllocationHandle handle_ = 0;
    uint8_t* ptr_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t gran_bytes_ = 0;
};

} // namespace cascade
