cmake_minimum_required(VERSION 3.21)  # 3.21+ for $<TARGET_RUNTIME_DLLS:...>
project(ConcurrentInferenceServer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
  # Scope MSVC C++ flags to C++ translation units only. If applied to all
  # languages they leak onto the nvcc command line for CUDA (.cu) files, where
  # nvcc treats /W4, /permissive-, etc. as input files and fails with
  # "A single input file is required for a non-link phase".
  #
  # /Zc:char8_t- : the pinned llama.cpp tag uses u8"..." literals that MSVC
  # treats as char8_t[] under C++20, breaking std::string/ostream use. Disabling
  # char8_t keeps them char[] (C++17 behavior). Only the C++ sources need it;
  # nvcc compiles .cu as C++17 where u8 literals are already char[].
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/W4>
    $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:char8_t->)
else()
  add_compile_options(-Wall -Wextra)
endif()

# --- Shared warning configuration (see STANDARD.md) -------------------------
# NOTE: the global add_compile_options() above is intentionally left in place.
# /Zc:char8_t- must reach the vendored llama.cpp sources (its pinned tag uses
# u8"..." literals that MSVC treats as char8_t[] under C++20), so it cannot be
# scoped to our own target. This INTERFACE target adds only the extra warnings
# we want on OUR code, plus the -Werror toggle, without touching llama.cpp.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(${PROJECT_NAME}_WERROR "Treat compiler warnings as errors" OFF)

add_library(project_warnings INTERFACE)
if(MSVC)
    if(${PROJECT_NAME}_WERROR)
        target_compile_options(project_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/WX>)
    endif()
else()
    target_compile_options(project_warnings INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
        $<$<COMPILE_LANGUAGE:CXX>:-Wnon-virtual-dtor>
        $<$<COMPILE_LANGUAGE:CXX>:-Woverloaded-virtual>
        $<$<COMPILE_LANGUAGE:CXX>:-Wnull-dereference>
        $<$<COMPILE_LANGUAGE:CXX>:-Wformat=2>
        $<$<COMPILE_LANGUAGE:CXX>:-Wcast-align>
        $<$<COMPILE_LANGUAGE:CXX>:-Wunused>)
    if(${PROJECT_NAME}_WERROR)
        target_compile_options(project_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
    endif()
endif()
# ---------------------------------------------------------------------------

include(FetchContent)

# ---------------------------------------------------------------------------
# llama.cpp is the compute kernel. We build it as a subproject and link the
# `llama` target (which brings `ggml` transitively).
#
# Pin GIT_TAG to a specific release from:
#   https://github.com/ggml-org/llama.cpp/releases   (tags look like b4200)
# A pinned tag keeps your builds reproducible and your benchmarks comparable.
# ---------------------------------------------------------------------------
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)

# --- Optional GPU backends (leave off for a CPU build) ---
# NVIDIA (needs CUDA toolkit):   set(GGML_CUDA  ON CACHE BOOL "" FORCE)
# Apple Metal is on by default on macOS.

FetchContent_Declare(
  llama
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG        b4800            # vocab-handle API (llama_vocab, *_from_file/_from_model) src/ depends on
)
FetchContent_MakeAvailable(llama)

add_executable(inference_server
  src/main.cpp
  src/inference.cpp
  src/server.cpp
)
target_include_directories(inference_server PRIVATE include)
target_link_libraries(inference_server PRIVATE llama)

# On Windows, drop the llama/ggml DLLs beside the .exe so it runs in place.
if(WIN32)
  add_custom_command(TARGET inference_server POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_RUNTIME_DLLS:inference_server> $<TARGET_FILE_DIR:inference_server>
    COMMAND_EXPAND_LISTS)
endif()

target_link_libraries(inference_server PRIVATE project_warnings)
