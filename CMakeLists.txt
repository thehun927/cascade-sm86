cmake_minimum_required(VERSION 3.24)
project(cascade_sm86 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Hard rule (AGENTS.md): compile for sm_86 ONLY. No portability work for other GPUs.
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target CUDA architecture (sm_86 only)" FORCE)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED)

add_library(cascade_kernels STATIC
    kernels/linear.cu
    kernels/iq4_nl.cu
    kernels/rmsnorm.cu
    kernels/attention.cu
    kernels/moe.cu
    kernels/mamba2.cu
)

target_include_directories(cascade_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)

target_compile_options(cascade_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
)

target_link_libraries(cascade_kernels PUBLIC
    CUDA::cudart
    CUDA::cublas
)

add_library(cascade_core STATIC
    src/json_min.cpp
    src/model_config.cpp
    src/safetensors_loader.cpp
    src/c3k_loader.cpp
    src/expert_cache.cpp
    src/prefix_cache.cpp
    src/cpu_iq4_worker.cpp
    src/runtime_state.cpp
    src/engine.cpp
)

set_source_files_properties(src/cpu_iq4_worker.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-march=native"
)

target_include_directories(cascade_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)

target_compile_options(cascade_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
)

target_link_libraries(cascade_core PUBLIC
    cascade_kernels
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    OpenMP::OpenMP_CXX
)

add_executable(cascade_engine
    src/main.cpp
    src/server_worker.cpp
)

target_link_libraries(cascade_engine PRIVATE
    cascade_core
)

add_executable(cascade_pack
    tools/pack_c3k.cpp
    src/json_min.cpp
    src/model_config.cpp
)

target_include_directories(cascade_pack PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(cascade_pack PRIVATE
    -O3 -march=native -Wall -Wextra -Wno-unused-parameter
)

target_link_libraries(cascade_pack PRIVATE
    OpenMP::OpenMP_CXX
)
