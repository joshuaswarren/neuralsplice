cmake_minimum_required(VERSION 3.16)
project(neuralsplice_native LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(LS_QUALIA_Q4 "Build the experimental Qualia raw-FP32 Q4 CUDA dispatcher (SM80 only)" OFF)
if(LS_QUALIA_Q4)
    if(CMAKE_VERSION VERSION_LESS 3.18)
        message(FATAL_ERROR "LS_QUALIA_Q4 requires CMake 3.18 or newer")
    endif()
    enable_language(CUDA)
    add_library(ls_qualia_q4_verify STATIC qualia_q4_verify.cu)
    target_include_directories(ls_qualia_q4_verify PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    set_target_properties(ls_qualia_q4_verify PROPERTIES
        CUDA_ARCHITECTURES 80-real
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()

# LSP1 shared-memory mailbox library (Linux, macOS, Win32).
add_library(lsp1 STATIC lsp1.c)
target_include_directories(lsp1 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
if(WIN32)
    target_compile_definitions(lsp1 PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

add_executable(lsp1_echo lsp1_echo.c)
target_link_libraries(lsp1_echo PRIVATE lsp1)

# Optional llama.cpp LSP1 worker: supply -DLLAMA_SRC=<checkout> -DLLAMA_BUILD=<build>.
set(LLAMA_SRC "" CACHE PATH "Path to llama.cpp source checkout")
set(LLAMA_BUILD "" CACHE PATH "Path to llama.cpp CMake build directory")

if(LLAMA_SRC AND EXISTS "${LLAMA_SRC}/include/llama.h")
    if(NOT LLAMA_BUILD)
        set(LLAMA_BUILD "${LLAMA_SRC}/build-ls")
    endif()

    file(READ "${LLAMA_SRC}/include/llama.h" _llama_hdr)
    set(_llama_defs "")
    string(FIND "${_llama_hdr}" "llama_ls_set_layer_range" _pos)
    if(NOT _pos EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_LS)
    endif()
    string(FIND "${_llama_hdr}" "llama_ls_arch_split_support" _pos)
    if(NOT _pos EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_LS_ARCH)
    endif()
    string(FIND "${_llama_hdr}" "llama_state_seq_get_data" _pos)
    if(NOT _pos EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_STATE_SEQ)
    endif()
    string(FIND "${_llama_hdr}" "n_rs_seq" _pos)
    if(NOT _pos EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_RS_SEQ)
    endif()
    string(FIND "${_llama_hdr}" "n_outputs_max_per_seq" _pos1)
    string(FIND "${_llama_hdr}" "llama_get_sampled_candidates_count_ith" _pos2)
    if(NOT _pos1 EQUAL -1 AND NOT _pos2 EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_TOP2)
    endif()
    string(FIND "${_llama_hdr}" "ple_prewarm" _pos)
    if(NOT _pos EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_PLE_PREWARM)
    endif()
    string(FIND "${_llama_hdr}" "llama_moe_prefetch_active" _pos)
    if(NOT _pos EQUAL -1)
        list(APPEND _llama_defs HAVE_LLAMA_CHONK)
    endif()

    set(_llama_lib_hints
        "${LLAMA_BUILD}/bin/Release"
        "${LLAMA_BUILD}/bin"
        "${LLAMA_BUILD}/src/Release"
        "${LLAMA_BUILD}/src"
        "${LLAMA_BUILD}/ggml/src/Release"
        "${LLAMA_BUILD}/ggml/src"
        "${LLAMA_BUILD}/common/Release"
        "${LLAMA_BUILD}/common"
        "${LLAMA_BUILD}/lib/Release"
        "${LLAMA_BUILD}/lib"
    )

    find_library(LLAMA_LIB NAMES llama REQUIRED HINTS ${_llama_lib_hints} NO_DEFAULT_PATH)
    find_library(GGML_LIB NAMES ggml REQUIRED HINTS ${_llama_lib_hints} NO_DEFAULT_PATH)
    find_library(GGML_BASE_LIB NAMES ggml-base REQUIRED HINTS ${_llama_lib_hints} NO_DEFAULT_PATH)

    set(_extra_inc "")
    set(_extra_libs "")
    if(EXISTS "${LLAMA_SRC}/common/speculative.h")
        find_library(LLAMA_COMMON_LIB NAMES llama-common common HINTS ${_llama_lib_hints} NO_DEFAULT_PATH)
        if(LLAMA_COMMON_LIB)
            list(APPEND _llama_defs HAVE_LLAMA_COMMON)
            list(APPEND _extra_inc "${LLAMA_SRC}/common")
            list(APPEND _extra_libs "${LLAMA_COMMON_LIB}")
        endif()
    endif()

    add_executable(ls-worker-llamacpp ls_worker_llamacpp.cpp)
    target_include_directories(ls-worker-llamacpp PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LLAMA_SRC}/include"
        "${LLAMA_SRC}/ggml/include"
        ${_extra_inc}
    )
    target_compile_definitions(ls-worker-llamacpp PRIVATE ${_llama_defs})
    if(WIN32)
        target_compile_definitions(ls-worker-llamacpp PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
        target_link_libraries(ls-worker-llamacpp PRIVATE lsp1 "${LLAMA_LIB}" "${GGML_LIB}" "${GGML_BASE_LIB}" ${_extra_libs} kernel32)
    else()
        target_link_libraries(ls-worker-llamacpp PRIVATE lsp1 "${LLAMA_LIB}" "${GGML_LIB}" "${GGML_BASE_LIB}" ${_extra_libs})
        set_target_properties(ls-worker-llamacpp PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin")
    endif()
    message(STATUS "ls-worker-llamacpp configured against ${LLAMA_SRC} (defs: ${_llama_defs})")
else()
    message(STATUS "LLAMA_SRC not provided or missing include/llama.h; skipping ls-worker-llamacpp target")
endif()
