# SPDX-License-Identifier: Apache-2.0
# Standalone optional extensions: _mistral5_sm70 for the SM70 Nano runner and
# _onecat_sm70 for vision attention, prefill at head size 128 and the NVFP4
# expert prefill of Flash-Next.
# 1CatRT (formerly 1Cat-vLLM V2), Copyright (c) 2025-2026 1CatAI and
# contributors. The kernels are MITNC-1.0 (LicenseRef-MITNC-1.0), with the
# Apache-2.0 and MIT portions listed in their NOTICE. Build the unmodified
# sources, with the two patches applied to copies of their kernels, and
# ship LICENSES/1catrt-mitnc.txt and LICENSES/1catrt-notices.txt with the
# binaries.
cmake_minimum_required(VERSION 3.24)
project(mistral5_sm70 LANGUAGES CXX CUDA)
set(ONECAT_SOURCE "" CACHE PATH "Path to a clean 1CatRT checkout")
set(onecat_revision "008994d2ff25cc0134afeb4c6f8beeb722221082")
if(NOT EXISTS "${ONECAT_SOURCE}/.git")
  message(FATAL_ERROR "Set ONECAT_SOURCE to a 1CatRT checkout at ${onecat_revision}")
endif()
find_package(Git REQUIRED)
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${ONECAT_SOURCE}" rev-parse HEAD
  OUTPUT_VARIABLE rev OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT rev STREQUAL onecat_revision)
  message(FATAL_ERROR "Expected 1CatRT ${onecat_revision}, got ${rev}")
endif()
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${ONECAT_SOURCE}" diff --quiet HEAD -- csrc/sm70 csrc/core
  COMMAND_ERROR_IS_FATAL ANY)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
  "import pathlib,torch; print(pathlib.Path(torch.__file__).parent)"
  OUTPUT_VARIABLE torch OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(root "${ONECAT_SOURCE}/csrc/sm70")
set(core "${ONECAT_SOURCE}/csrc/core")
Python_add_library(_mistral5_sm70 MODULE bridge.cpp
  ${core}/runtime/error.cpp
  ${core}/kernels/attention/mla_indexer_topk.cu
  ${root}/kernels/attention/mla_indexer_v4.cu
  ${root}/kernels/attention/dcp_token_sparse_mqa.cu
  ${root}/kernels/ssm/gdp_step.cu
  ${root}/kernels/moe/moe_mxfp4_decode.cu
  ${root}/kernels/moe/moe_mxfp4_latent.cu
  ${root}/kernels/moe/moe_fused_dispatch.cu)

# K and V pages alternate in the KV cache, and Flash-Next's experts stay in
# TurboMind's layout: build a copy with both patched.
set(copy "${CMAKE_BINARY_DIR}/patched")
file(REMOVE_RECURSE "${copy}")
file(COPY "${root}/kernels" DESTINATION "${copy}/csrc/sm70")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}"
    "${GIT_EXECUTABLE}" apply
    "${CMAKE_CURRENT_SOURCE_DIR}/prefill_d128_pages.patch"
    "${CMAKE_CURRENT_SOURCE_DIR}/nvfp4_turbomind.patch"
  WORKING_DIRECTORY "${copy}" COMMAND_ERROR_IS_FATAL ANY)
Python_add_library(_onecat_sm70 MODULE onecat_sm70.cpp
  ${core}/runtime/error.cpp
  ${copy}/csrc/sm70/kernels/attention/paged_attn_prefill_d128.cu
  ${copy}/csrc/sm70/kernels/moe/skinny_moe_nvfp4_prefill.cu
  ${root}/kernels/vision/varlen_flash_attn.cu)

foreach(target _mistral5_sm70 _onecat_sm70)
  set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES 70-real
    CUDA_STANDARD 20 CXX_STANDARD 20 CUDA_RUNTIME_LIBRARY Shared
    CXX_VISIBILITY_PRESET hidden SKIP_BUILD_RPATH TRUE)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden,-ffunction-sections>)
  target_link_options(${target} PRIVATE -Wl,--gc-sections)
  target_include_directories(${target} PRIVATE ${root} ${core} ${core}/include
    ${torch}/include ${torch}/include/torch/csrc/api/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_directories(${target} PRIVATE ${torch}/lib)
  target_link_libraries(${target} PRIVATE torch_python torch_cpu c10 c10_cuda)
  install(TARGETS ${target} LIBRARY DESTINATION vllm)
endforeach()
