cmake_minimum_required(VERSION 3.20)
project(tritfabric_host_g1 LANGUAGES CXX)

# Measurement harness for G1. Deliberately self-contained: it must not include
# or link llama.cpp. The PTQ1_0 layout is copied into src/ptq.h with the source
# commit recorded there.

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(host_bench
    src/main.cpp
    src/stream.cpp
    src/int8dot.cpp
    src/gemv.cpp
)

if(MSVC)
    # /O2 is required: the G1 numbers are meaningless in a debug build. The
    # binary prints the flag string it was built with and re-checks it at run
    # time.
    target_compile_options(host_bench PRIVATE /O2 /arch:AVX2 /fp:precise /W3 /EHsc /permissive-)
    target_compile_definitions(host_bench PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(host_bench PRIVATE -O2 -mavx2 -mfma -mf16c -Wall)
endif()

target_compile_definitions(host_bench PRIVATE
    TF_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    TF_CXX_FLAGS="${CMAKE_CXX_FLAGS_RELEASE}"
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # keep the binary next to the sources for easy invocation from the repo root
    set_target_properties(host_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
