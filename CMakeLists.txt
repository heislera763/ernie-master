cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda-12.9/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda-12.9/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures")
project(ernie55_volta LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -Wno-deprecated-gpu-targets -gencode arch=compute_70,code=sm_70 --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=-march=native,-Wall,-Wno-unused-parameter,-Wno-sign-compare")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${PCRE2_INCLUDE_DIRS}
)

# Core library: runtime + collectives + weights + SM70 kernels + model + tokenizer
add_library(ernie55_core STATIC
    src/runtime/runtime.cu
    src/comm/collectives.cu
    src/weights/safetensors_loader.cu
    src/kernels/mhc_norm_act.cu
    src/kernels/gemm_fp16.cu
    src/kernels/moe_nvfp4.cu
    src/kernels/hca_attn.cu
    src/kernels/mla_dsa_attn.cu
    src/kernels/sampler_gpu.cu
    src/model/ernie55_model.cu
    src/tokenizer/tokenizer.cpp
    src/server/http_server.cpp
)
target_link_libraries(ernie55_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    Threads::Threads
    ${PCRE2_LIBRARIES}
)

# Main engine binary (serve / bench / parity)
add_executable(ernie55_volta src/main.cpp)
target_link_libraries(ernie55_volta PRIVATE ernie55_core)

# Smoke & unit tests
add_executable(test_runtime_comm tests/test_runtime_comm.cu)
target_link_libraries(test_runtime_comm PRIVATE ernie55_core)

add_executable(test_loader tests/test_loader.cu)
target_link_libraries(test_loader PRIVATE ernie55_core)

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE ernie55_core)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE ernie55_core)
