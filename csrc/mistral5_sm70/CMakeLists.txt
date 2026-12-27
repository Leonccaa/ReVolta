# SPDX-License-Identifier: Apache-2.0
# Standalone optional extension for the SM70 Nano runner.
# 1CatRT (formerly 1Cat-vLLM V2), Copyright (c) 2025-2026 1CatAI and
# contributors. Build against the unmodified Apache-2.0 sources and retain
# LICENSE and NOTICE from https://github.com/1CatAI/1CatRT at this revision.
cmake_minimum_required(VERSION 3.24)
project(mistral5_sm70 LANGUAGES CXX CUDA)
execute_process(COMMAND git -c safe.directory=* rev-parse HEAD
  WORKING_DIRECTORY "${ONECAT_SOURCE}" OUTPUT_VARIABLE rev OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT rev STREQUAL "2c1fdd7dd5edd9cb9912ad006eb70be787c5a74b")
  message(FATAL_ERROR "Set ONECAT_SOURCE to the Apache-2.0 checkout at 2c1fdd7d")
endif()
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
  "import pathlib,torch; print(pathlib.Path(torch.__file__).parent)"
  OUTPUT_VARIABLE torch OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(root "${ONECAT_SOURCE}/csrc/sm70")
Python_add_library(_mistral5_sm70 MODULE bridge.cpp
  ${root}/runtime/error.cpp
  ${root}/kernels/ssm/gdp_step.cu
  ${root}/kernels/moe/moe_mxfp4_decode.cu
  ${root}/kernels/moe/moe_mxfp4_latent.cu
  ${root}/kernels/moe/moe_fused_dispatch.cu)
set_target_properties(_mistral5_sm70 PROPERTIES CUDA_ARCHITECTURES 70-real
  CUDA_STANDARD 20 CXX_STANDARD 20 CUDA_RUNTIME_LIBRARY Shared
  CXX_VISIBILITY_PRESET hidden SKIP_BUILD_RPATH TRUE)
target_compile_options(_mistral5_sm70 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden,-ffunction-sections>)
target_link_options(_mistral5_sm70 PRIVATE -Wl,--gc-sections)
target_include_directories(_mistral5_sm70 PRIVATE ${root} ${root}/include
  ${torch}/include ${torch}/include/torch/csrc/api/include
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_directories(_mistral5_sm70 PRIVATE ${torch}/lib)
target_link_libraries(_mistral5_sm70 PRIVATE torch_python torch_cpu c10 c10_cuda)
