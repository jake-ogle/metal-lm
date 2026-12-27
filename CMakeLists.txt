cmake_minimum_required(VERSION 3.25)

project(metal-lm
  VERSION 0.1.0
  LANGUAGES C CXX OBJCXX
)

if(NOT APPLE)
  message(FATAL_ERROR "metal-lm targets Apple Silicon macOS with Metal.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Third-party: yyjson (C99 single-pair high-speed JSON parser)
add_library(yyjson STATIC third_party/yyjson/yyjson.c)
target_include_directories(yyjson PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/yyjson")
set_target_properties(yyjson PROPERTIES C_STANDARD 99)

# Embed .metal shader sources into a generated header for runtime compilation.
set(METAL_LM_SHADER_FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common.metal"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/bench.metal"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/transformer.metal"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/quant.metal"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/inkling2.metal"
)

set(METAL_LM_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(METAL_LM_SHADERS_HEADER "${METAL_LM_GENERATED_DIR}/embedded_shaders.h")

add_custom_command(
  OUTPUT "${METAL_LM_SHADERS_HEADER}"
  COMMAND ${CMAKE_COMMAND}
    "-DOUTPUT_FILE=${METAL_LM_SHADERS_HEADER}"
    "-DSHADER_FILES=${METAL_LM_SHADER_FILES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shaders.cmake"
  DEPENDS ${METAL_LM_SHADER_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shaders.cmake"
  COMMENT "Embedding Metal shader sources into embedded_shaders.h"
  VERBATIM
)

add_custom_target(metal_lm_embed_shaders DEPENDS "${METAL_LM_SHADERS_HEADER}")

# Core static library (C++20 public API)
add_library(metal_lm_core STATIC
  src/metal/metal_context.mm
  src/metal/shader_registry.cpp
  src/loader/model_config.cpp
  src/loader/quantizer.cpp
  src/loader/safetensors.cpp
  src/tokenizer/bpe.cpp
  src/model/kv_cache.cpp
  src/model/sampler.cpp
  src/model/transformer.cpp
  src/model/inkling2_model.cpp
  src/model/engine.cpp
)

add_dependencies(metal_lm_core metal_lm_embed_shaders)

target_include_directories(metal_lm_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${METAL_LM_GENERATED_DIR}"
)

target_compile_options(metal_lm_core PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

target_link_libraries(metal_lm_core
  PUBLIC
    "-framework Metal"
    "-framework Foundation"
    "-framework CoreFoundation"
    "-framework ImageIO"
    "-framework CoreGraphics"
  PRIVATE
    yyjson
)

# C-ABI shared library (libmetal_lm.dylib) for Python / Rust / Swift bindings
add_library(metal_lm_shared SHARED
  src/api/c_api.cpp
)
set_target_properties(metal_lm_shared PROPERTIES
  OUTPUT_NAME "metal_lm"
  CXX_VISIBILITY_PRESET hidden
)
target_include_directories(metal_lm_shared
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_shared PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_shared PRIVATE metal_lm_core)

# Install rule for Python wheel packaging (scikit-build-core -> metal_lm/libmetal_lm.dylib)
install(TARGETS metal_lm_shared
  LIBRARY DESTINATION metal_lm
)

# C++ direct runner executable
add_executable(metal-lm
  src/cli/main.cpp
)
target_include_directories(metal-lm PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal-lm PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal-lm PRIVATE metal_lm_core)

# Benchmark executable (microbenchmarks + E2E LLM benchmarks)
add_executable(metal-lm-bench
  src/cli/bench.cpp
)
target_include_directories(metal-lm-bench PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal-lm-bench PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal-lm-bench PRIVATE metal_lm_core)

# Tests
enable_testing()

add_executable(metal_lm_tests
  tests/test_metal.cpp
)
target_include_directories(metal_lm_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_tests PRIVATE metal_lm_core)
add_test(NAME metal_lm_metal_tests COMMAND metal_lm_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(metal_lm_phase1_tests
  tests/test_phase1.cpp
)
target_include_directories(metal_lm_phase1_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_phase1_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_phase1_tests PRIVATE metal_lm_core)
add_test(NAME metal_lm_phase1_tests COMMAND metal_lm_phase1_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(metal_lm_phase2_tests
  tests/test_phase2.cpp
)
target_include_directories(metal_lm_phase2_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_phase2_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_phase2_tests PRIVATE metal_lm_core)
add_test(NAME metal_lm_phase2_tests COMMAND metal_lm_phase2_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(metal_lm_phase4_tests
  tests/test_phase4.cpp
)
target_include_directories(metal_lm_phase4_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_phase4_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_phase4_tests PRIVATE metal_lm_core metal_lm_shared)
add_test(NAME metal_lm_phase4_tests COMMAND metal_lm_phase4_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(metal_lm_phase5_tests
  tests/test_phase5.cpp
)
target_include_directories(metal_lm_phase5_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_phase5_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_phase5_tests PRIVATE metal_lm_core metal_lm_shared)
add_test(NAME metal_lm_phase5_tests COMMAND metal_lm_phase5_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(metal_lm_production_tests
  tests/test_production.cpp
)
target_include_directories(metal_lm_production_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_production_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_production_tests PRIVATE metal_lm_core metal_lm_shared)
add_test(NAME metal_lm_production_tests COMMAND metal_lm_production_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(metal_lm_inkling2_tests
  tests/test_inkling2.cpp
)
target_include_directories(metal_lm_inkling2_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_options(metal_lm_inkling2_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metal_lm_inkling2_tests PRIVATE metal_lm_core)
add_test(NAME metal_lm_inkling2_tests COMMAND metal_lm_inkling2_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
