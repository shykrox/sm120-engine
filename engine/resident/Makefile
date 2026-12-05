NVCC ?= nvcc
BUILD ?= ../build
NVCCFLAGS ?= -O3 -std=c++20 -arch=sm_120 -Xcompiler=-Wall,-Wextra,-fopenmp

.PHONY: all test
all: $(BUILD)/sm120-resident

$(BUILD)/sm120-resident: main.cu kernels.cuh ../runtime/qwen.hpp ../model_formats/model.hpp ../memory/paged_kv.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

test: $(BUILD)/sm120-resident
	$(BUILD)/sm120-resident --help
	$(BUILD)/sm120-resident --help | grep -q -- --cuda-graphs
	$(BUILD)/sm120-resident missing --ids 155 --cuda-graphs --kv-nvfp4 2>&1 | grep -q "CUDA Graphs require FP32 KV"
	$(BUILD)/sm120-resident --help | grep -q -- --k-nvfp4
	$(BUILD)/sm120-resident --help | grep -q -- --v-nvfp4
	! $(BUILD)/sm120-resident missing --ids 155, --generate 4
