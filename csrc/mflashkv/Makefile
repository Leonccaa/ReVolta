# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

CXX ?= g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fPIC
LDFLAGS := -shared

CUDA ?= /usr/local/cuda
MFLASHKV_ROOT ?=
MFLASHKV_ARCH ?= sm_70
MFLASHKV_DEPTH ?= 256

BRIDGE_TARGET := libmflashkv_bridge.so

.PHONY: all clean
all: $(BRIDGE_TARGET)

$(BRIDGE_TARGET): mflashkv_bridge.cc mflashkv_bridge.h
	@test -n "$(MFLASHKV_ROOT)" || (echo "Set MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70" >&2; exit 2)
	$(CXX) $(CXXFLAGS) -DMFLASHKV_IO_DEPTH=$(MFLASHKV_DEPTH) -DMFLASHKV_CUDA_LOCAL_ONLY \
		-I$(MFLASHKV_ROOT)/include -I$(CUDA)/include \
		$(LDFLAGS) mflashkv_bridge.cc \
		$(MFLASHKV_ROOT)/build/cuda-local/$(MFLASHKV_ARCH)/d$(MFLASHKV_DEPTH)/libmflashkv_cuda.a \
		-L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -Wl,-rpath,$(CUDA)/lib64 -lcudart -lcuda \
		-o $(BRIDGE_TARGET)

clean:
	rm -f $(BRIDGE_TARGET)
