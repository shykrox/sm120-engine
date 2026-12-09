CXX ?= g++
BUILD ?= build
QWEN4_PROFILE_FLAGS ?=
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic -fopenmp

.PHONY: all test
all: $(BUILD)/sm120-run
test: $(BUILD)/test-runtime $(BUILD)/test-packed
	$(BUILD)/test-runtime
	$(BUILD)/test-packed

$(BUILD)/sm120-run: runtime/main.cpp runtime/qwen.hpp memory/paged_kv.hpp $(wildcard model_formats/*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-runtime: tests/runtime.cpp runtime/qwen.hpp memory/paged_kv.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

NVCC ?= nvcc
.PHONY: cuda
cuda: $(BUILD)/sm120-cuda

$(BUILD)/main-cuda.o: runtime/main.cpp runtime/qwen.hpp memory/paged_kv.hpp $(wildcard model_formats/*.hpp) backends/cuda_projection.hpp backends/nvfp4_projection.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_ENABLE_CUDA -c $< -o $@

$(BUILD)/cuda-projection.o: backends/cuda_projection.cu backends/cuda_projection.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/nvfp4-projection.o: backends/nvfp4_projection.cu backends/nvfp4_projection.hpp backends/nvfp4_pack.cuh backends/fouroversix.cuh model_formats/packed_v1.hpp model_formats/fouroversix.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 --generate-code=arch=compute_120a,code=sm_120a -c $< -o $@

$(BUILD)/sm120-cuda: $(BUILD)/main-cuda.o $(BUILD)/cuda-projection.o $(BUILD)/nvfp4-projection.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublasLt -o $@

.PHONY: prepack
prepack: $(BUILD)/sm120-pack
$(BUILD)/sm120-pack: compiler/prepack.cpp runtime/qwen.hpp memory/paged_kv.hpp $(wildcard model_formats/*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@


$(BUILD)/test-packed: tests/packed.cpp model_formats/packed_v1.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: qwen4 test-qwen4
qwen4: $(BUILD)/sm120-qwen4

$(BUILD)/sm120-qwen4: runtime/qwen4.cpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp model_formats/model.hpp model_formats/f011_ninfer_index.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp backends/qwen4_qsa_tp2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-qwen4: $(BUILD)/sm120-qwen4
	python3 -B tests/qwen4_test.py $<

$(BUILD)/test-state-transaction: tests/state_transaction.cpp memory/state_transaction.hpp memory/paged_kv.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: test-state-transaction
test-state-transaction: $(BUILD)/test-state-transaction
	$(BUILD)/test-state-transaction

$(BUILD)/test-qwen4-transaction: tests/qwen4_transaction.cpp memory/state_transaction.hpp memory/paged_kv.hpp runtime/qwen4_block.hpp runtime/qwen4_dense.hpp moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: test-qwen4-qsa
test-qwen4-qsa: $(BUILD)/test-qwen4-qsa
	python3 -B tests/qwen4_qsa_test.py $<

$(BUILD)/test-qwen4-qsa: tests/qwen4_qsa_probe.cpp runtime/qwen4_qsa.hpp runtime/qwen4_qsa_trace.hpp runtime/qwen4_dense.hpp model_formats/qwen4_weights.hpp model_formats/model.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-qwen4-graph-transaction: tests/qwen4_graph_transaction.cpp memory/state_transaction.hpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-qwen4-prefill: tests/qwen4_prefill.cpp memory/state_transaction.hpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: qwen4-cuda
qwen4-cuda: $(BUILD)/sm120-qwen4-cuda

$(BUILD)/qwen4-main-cuda.o: runtime/qwen4.cpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp model_formats/f011_ninfer_index.hpp speculative/dflash2_config.hpp $(wildcard backends/qwen4_*_cuda.hpp) backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp backends/qwen4_qsa_tp2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/qwen4-head-cuda.o: backends/qwen4_head_cuda.cu backends/qwen4_head_cuda.hpp backends/qwen4_hc_cuda.hpp runtime/qwen4_head.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/qwen4-f009-head-test.o: tests/qwen4_f009_head.cu $(wildcard runtime/qwen4_*.hpp) backends/qwen4_head_cuda.hpp backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f009-head: $(BUILD)/qwen4-f009-head-test.o $(BUILD)/qwen4-head-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/qwen4-f011-head-recovery-test.o: tests/qwen4_f011_head_recovery.cu $(wildcard runtime/qwen4_*.hpp) backends/qwen4_head_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f011-head-recovery: $(BUILD)/qwen4-f011-head-recovery-test.o $(BUILD)/qwen4-head-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -Xlinker=--wrap=cudaMemcpyPeerAsync -o $@

$(BUILD)/qwen4-f023d9d-head-recovery-test.o: tests/qwen4_f023d9d_head_recovery.cu $(wildcard runtime/qwen4_*.hpp) backends/qwen4_head_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f023d9d-head-recovery: $(BUILD)/qwen4-f023d9d-head-recovery-test.o $(BUILD)/qwen4-head-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -Xlinker=--wrap=cudaMemcpyPeerAsync -o $@

$(BUILD)/qwen4-gdn-cuda.o: backends/qwen4_gdn_cuda.cu backends/qwen4_gdn_cuda.hpp backends/qwen4_hc_cuda.hpp profiling/qwen4_cuda_events.cuh backends/qwen4_device_snapshot.hpp backends/qwen4_device_snapshot.cuh
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/qwen4-gdn-chunk-test.o: tests/qwen4_gdn_chunk.cpp backends/qwen4_gdn_cuda.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -ffp-contract=off -c $< -o $@

$(BUILD)/test-qwen4-gdn-chunk: $(BUILD)/qwen4-gdn-chunk-test.o $(BUILD)/qwen4-gdn-cuda.o
	$(NVCC) -arch=sm_120 $^ -o $@

$(BUILD)/qwen4-gdn-device-test.o: tests/qwen4_gdn_device.cu backends/qwen4_gdn_cuda.hpp backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-ffp-contract=off -c $< -o $@

$(BUILD)/test-qwen4-gdn-device: $(BUILD)/qwen4-gdn-device-test.o $(BUILD)/qwen4-gdn-cuda.o
	$(NVCC) -arch=sm_120 $^ -o $@

$(BUILD)/qwen4-gdn-prepare-cuda.o: backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_prepare_cuda.hpp backends/qwen4_gdn_alpha_trace.hpp backends/qwen4_hc_cuda.hpp backends/qwen4_device_snapshot.hpp backends/qwen4_device_snapshot.cuh
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 --fmad=false -c $< -o $@

$(BUILD)/qwen4-gdn-prepare-test.o: tests/qwen4_gdn_prepare.cu backends/qwen4_gdn_prepare_cuda.hpp backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-ffp-contract=off -c $< -o $@

$(BUILD)/test-qwen4-gdn-prepare: $(BUILD)/qwen4-gdn-prepare-test.o $(BUILD)/qwen4-gdn-prepare-cuda.o
	$(NVCC) -arch=sm_120 $^ -o $@

$(BUILD)/qwen4-experts-cuda.o: backends/qwen4_experts_cuda.cu backends/qwen4_experts_cuda.hpp moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp backends/qwen4_router_cuda.hpp backends/qwen4_experts_w4a4.cuh
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/qwen4-hc-cuda.o: backends/qwen4_hc_cuda.cu backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/qwen4-f009-hc-test.o: tests/qwen4_f009_hc.cu backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-ffp-contract=off -c $< -o $@

$(BUILD)/test-qwen4-f009-hc: $(BUILD)/qwen4-f009-hc-test.o $(BUILD)/qwen4-hc-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/qwen4-dense-cuda.o: backends/qwen4_dense_cuda.cu backends/qwen4_dense_cuda.hpp model_formats/qwen4_weights.hpp profiling/qwen4_cuda_events.cuh
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/qwen4-qsa-cuda.o: backends/qwen4_qsa_cuda.cu backends/qwen4_qsa_cuda.hpp backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/qwen4-router-cuda.o: backends/qwen4_router_cuda.cu backends/qwen4_router_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/sm120-qwen4-cuda: $(if $(findstring -DSM120_F023D5_TREE,$(QWEN4_PROFILE_FLAGS)),$(BUILD)/qwen4-gdn-tree-host.o) $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-main-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-main-cuda-bench.o: runtime/qwen4.cpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp model_formats/f011_ninfer_index.hpp speculative/dflash2_config.hpp $(wildcard backends/qwen4_*_cuda.hpp) backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp backends/qwen4_qsa_tp2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F023C3_BENCH -c $< -o $@

$(BUILD)/sm120-qwen4-cuda-bench: $(if $(findstring -DSM120_F023D5_TREE,$(QWEN4_PROFILE_FLAGS)),$(BUILD)/qwen4-gdn-tree-host.o) $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-main-cuda-bench.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-gpu-checkpoint-test.o: tests/qwen4_gpu_checkpoint.cpp $(wildcard runtime/qwen4_*.hpp) model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-gpu-checkpoint: $(BUILD)/qwen4-gpu-checkpoint-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

.PHONY: qwen4-experts-w4a4-probe
qwen4-experts-w4a4-probe: $(BUILD)/test-qwen4-experts-w4a4

$(BUILD)/qwen4-experts-w4a4-probe.o: tests/qwen4_experts_w4a4_probe.cu backends/qwen4_experts_w4a4.cuh $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/qwen4-experts-w4a4.o: backends/qwen4_experts_w4a4.cu backends/qwen4_experts_w4a4.cuh backends/nvfp4_pack.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -lineinfo --generate-code=arch=compute_120a,code=sm_120a -c $< -o $@

$(BUILD)/test-qwen4-experts-w4a4: $(BUILD)/qwen4-experts-w4a4-probe.o $(BUILD)/qwen4-experts-w4a4.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/qwen4-resident-transaction.o: tests/qwen4_resident_transaction.cpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp $(wildcard backends/qwen4_*_cuda.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-resident-transaction: $(BUILD)/qwen4-resident-transaction.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-gpu-prefill-test.o: tests/qwen4_prefill.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard backends/qwen4_*_cuda.hpp) model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-gpu-prefill: $(BUILD)/qwen4-gpu-prefill-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-qsa-batch-test.o: tests/qwen4_qsa_batch.cpp runtime/qwen4_qsa.hpp runtime/qwen4_dense.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-qsa-batch: $(BUILD)/qwen4-qsa-batch-test.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/qwen4-token-status-test.o: tests/qwen4_token_status.cu backends/qwen4_experts_cuda.cu
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-token-status: $(BUILD)/qwen4-token-status-test.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/test-qwen4-f008-router: tests/qwen4_f008_router.cu backends/qwen4_router_cuda.cu backends/qwen4_router_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_F008_ROUTER_TEST -std=c++20 -O3 -arch=sm_120 $< -o $@

$(BUILD)/qwen4-f008-w4a16-test.o: tests/qwen4_f008_w4a16.cu backends/qwen4_experts_cuda.cu backends/nvfp4_pack.cuh
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -DSM120_F008_W4A16 -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f008-w4a16: $(BUILD)/qwen4-f008-w4a16-test.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/qwen4-experts-f004.o: backends/qwen4_experts_cuda.cu backends/qwen4_experts_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -DSM120_F004_INJECT -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/qwen4-error-recovery-test.o: tests/qwen4_graph_error_recovery.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -DSM120_F004_INJECT -c $< -o $@

$(BUILD)/test-qwen4-error-recovery: $(BUILD)/qwen4-error-recovery-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-f004.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-q8-device-test.o: tests/qwen4_q8_device.cu backends/qwen4_dense_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-qwen4-q8-device: $(BUILD)/qwen4-q8-device-test.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/qwen4-f006-resident-transaction.o: tests/qwen4_f006_resident_transaction.cpp $(wildcard runtime/qwen4_*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-f006-resident-transaction: $(BUILD)/qwen4-f006-resident-transaction.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f006-error-recovery-test.o: tests/qwen4_f006_graph_error_recovery.cpp $(wildcard runtime/qwen4_*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -DSM120_F004_INJECT -c $< -o $@

$(BUILD)/test-qwen4-f006-error-recovery: $(BUILD)/qwen4-f006-error-recovery-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-f004.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-hc-error-recovery-test.o: tests/qwen4_hc_error_recovery.cpp $(wildcard runtime/qwen4_*.hpp)
	@mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-hc-error-recovery: $(BUILD)/qwen4-hc-error-recovery-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp -lcublas $^ -o $@ \
	    -Xlinker=--wrap=cudaStreamCreateWithFlags,--wrap=cudaEventRecord,--wrap=cudaStreamWaitEvent,--wrap=cudaStreamSynchronize

$(BUILD)/qwen4-f009-moe-overlap-test.o: tests/qwen4_f009_moe_overlap.cpp $(wildcard backends/qwen4_*_cuda.hpp)
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f009-moe-overlap: $(BUILD)/qwen4-f009-moe-overlap-test.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@ -Xlinker=--wrap=cudaEventRecord,--wrap=cudaStreamSynchronize

$(BUILD)/qwen4-f009-grouped-test.o: tests/qwen4_f009_grouped.cu moe/qwen4_grouped_w4a16.cuh backends/qwen4_experts_cuda.cu
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_F008_W4A16 -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f009-grouped: $(BUILD)/qwen4-f009-grouped-test.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@
$(BUILD)/qwen4-qsa-device-test.o: tests/qwen4_qsa_device.cu runtime/qwen4_qsa.hpp runtime/qwen4_dense.hpp backends/qwen4_qsa_cuda.hpp backends/qwen4_dense_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_QWEN4_CUDA -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-qsa-device: $(BUILD)/qwen4-qsa-device-test.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@ -Xlinker=--wrap=cudaMemcpyPeerAsync

$(BUILD)/qwen4-f007-resident-transaction.o: tests/qwen4_f007_resident_transaction.cpp $(wildcard runtime/qwen4_*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f007-resident-transaction: $(BUILD)/qwen4-f007-resident-transaction.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f007-error-recovery-test.o: tests/qwen4_f007_graph_error_recovery.cpp $(wildcard runtime/qwen4_*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F004_INJECT -c $< -o $@

$(BUILD)/test-qwen4-f007-error-recovery: $(BUILD)/qwen4-f007-error-recovery-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-f004.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-qsa-real-trace-test.o: tests/qwen4_qsa_real_trace.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard backends/qwen4_*_cuda.hpp) model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_QSA_TRACE -c $< -o $@

$(BUILD)/qwen4-qsa-trace-cuda.o: backends/qwen4_qsa_cuda.cu backends/qwen4_qsa_cuda.hpp runtime/qwen4_qsa_trace.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -DSM120_F007_QSA_TRACE -c $< -o $@

$(BUILD)/test-qwen4-qsa-real-trace: $(BUILD)/qwen4-qsa-real-trace-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-trace-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f007-hc-error-recovery-test.o: tests/qwen4_f007_hc_error_recovery.cpp $(wildcard runtime/qwen4_*.hpp)
	@mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f007-hc-error-recovery: $(BUILD)/qwen4-f007-hc-error-recovery-test.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp -lcublas $^ -o $@ \
	    -Xlinker=--wrap=cudaStreamCreateWithFlags,--wrap=cudaEventRecord,--wrap=cudaStreamWaitEvent,--wrap=cudaStreamSynchronize

.PHONY: test-f011-ninfer-index
test-f011-ninfer-index: $(BUILD)/sm120-f011-ninfer-probe
	python3 -B tests/f011_ninfer_index_test.py --probe $<

$(BUILD)/sm120-f011-ninfer-probe: tools/f011_ninfer_probe.cpp $(wildcard model_formats/*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-f012-q8-columns: tests/f012_q8_columns.cpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/qwen4-gdn-tp2-test.o: tests/qwen4_gdn_tp2.cu backends/qwen4_gdn_tp2.hpp
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_F013_GDN_INJECT -std=c++20 -O3 -arch=sm_120 -Xcompiler=-ffp-contract=off -c $< -o $@

$(BUILD)/test-qwen4-gdn-tp2: $(BUILD)/qwen4-gdn-tp2-test.o $(BUILD)/qwen4-gdn-cuda.o
	$(NVCC) -arch=sm_120 $^ -o $@

$(BUILD)/qwen4-q8-tp2-runtime.o: backends/qwen4_q8_tp2_runtime.cu backends/qwen4_q8_tp2_runtime.hpp backends/qwen4_q8_tp2.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/f024-q8-tp2-resident.o: tests/f024_q8_tp2_resident.cu backends/qwen4_q8_tp2_runtime.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024-q8-tp2-resident: $(BUILD)/f024-q8-tp2-resident.o $(BUILD)/qwen4-q8-tp2-runtime.o
	$(NVCC) -arch=sm_120 $^ -o $@

$(BUILD)/f024-gdn-device-checkpoint.o: tests/f024_gdn_device_checkpoint.cu backends/qwen4_gdn_tp2.hpp
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_F013_GDN_INJECT -std=c++20 -O3 -arch=sm_120 -Xcompiler=-ffp-contract=off -c $< -o $@

$(BUILD)/test-f024-gdn-device-checkpoint: $(BUILD)/f024-gdn-device-checkpoint.o $(BUILD)/qwen4-gdn-cuda.o
	$(NVCC) -arch=sm_120 $^ -o $@

$(BUILD)/f013-gdn-q8-rows.o: tests/f013_gdn_q8_rows.cu model_formats/qwen4_weights.hpp backends/qwen4_dense_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f013-gdn-q8-rows: $(BUILD)/f013-gdn-q8-rows.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/test-f013-gdn-layout: tests/f013_gdn_layout.cpp backends/qwen4_gdn_tp2_layout.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/f013-gdn-prepare.o: tests/f013_gdn_prepare.cu backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f013-gdn-prepare: $(BUILD)/f013-gdn-prepare.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/test-f013-q8-tp2: tests/f013_q8_tp2.cu backends/qwen4_q8_tp2.cuh model_formats/qwen4_weights.hpp $(BUILD)/qwen4-dense-cuda.o
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< $(BUILD)/qwen4-dense-cuda.o -lcublas -o $@

$(BUILD)/f014-combine-test.o: tests/f014_combine.cu backends/qwen4_experts_cuda.cu
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-f014-combine: $(BUILD)/f014-combine-test.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/f015-capture-recovery.o: tests/f015_capture_recovery.cu backends/qwen4_hc_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f015-capture-recovery: $(BUILD)/f015-capture-recovery.o $(BUILD)/qwen4-hc-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -Xlinker=--wrap=cudaStreamEndCapture -o $@

$(BUILD)/qwen4-f016-router-test.o: tests/qwen4_f016_router.cu $(wildcard backends/qwen4_*_cuda.hpp)
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f016-router: $(BUILD)/qwen4-f016-router-test.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -o $@

$(BUILD)/test-qwen4-f016-verify: tests/qwen4_f016_verify.cpp runtime/qwen4_verify.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/qwen4-f016-verify-real.o: tests/qwen4_f016_verify_real.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f016-verify-real: $(BUILD)/qwen4-f016-verify-real.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f016-memcheck.o: tests/qwen4_f016_memcheck.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-f016-memcheck: $(BUILD)/qwen4-f016-memcheck.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f018-localize.o: tests/qwen4_f018_localize.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f018-localize: $(BUILD)/qwen4-f018-localize.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f019-verify-long.o: tests/qwen4_f019_verify_long.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f019-verify-long: $(BUILD)/qwen4-f019-verify-long.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f019b-layer.o: tests/qwen4_f019b_layer.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f019b-layer: $(BUILD)/qwen4-f019b-layer.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f019c-warm.o: tests/qwen4_f019c_warm.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f019c-warm: $(BUILD)/qwen4-f019c-warm.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f022-stem: tests/qwen4_f022_stem.cpp runtime/qwen4_mtp_stem.hpp runtime/qwen4_dense.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-qwen4-f022-draft: tests/qwen4_f022_draft.cpp runtime/qwen4_mtp.hpp runtime/qwen4_mtp_stem.hpp $(wildcard runtime/qwen4_*.hpp) moe/qwen4_experts.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/qwen4-f022-generate.o: tests/qwen4_f022_generate.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard moe/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f022-generate: $(BUILD)/qwen4-f022-generate.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f022-cuda.o: tests/qwen4_f022_cuda.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard moe/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-f022-cuda: $(BUILD)/qwen4-f022-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f022-policy: tests/qwen4_f022_policy.cpp runtime/qwen4_mtp_generation.hpp runtime/qwen4_verify.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/qwen4-f022-errors.o: tests/qwen4_f022_errors.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard moe/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -DSM120_F004_INJECT -c $< -o $@

$(BUILD)/test-qwen4-f022-errors: $(BUILD)/qwen4-f022-errors.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-f004.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f022-eos.o: tests/qwen4_f022_eos.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard moe/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f022-eos: $(BUILD)/qwen4-f022-eos.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023-draft: tests/qwen4_f023_draft.cpp speculative/dflash2_config.hpp model_formats/model.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-qwen4-f023-tree: tests/qwen4_f023_tree.cpp speculative/conditional_tree.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-dflash2-config: speculative/dflash2_test.cpp speculative/dflash2_config.hpp model_formats/model.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/qwen4-f023b-taps.o: tests/qwen4_f023b_taps.cpp $(wildcard runtime/qwen4_*.hpp) $(wildcard moe/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023b-taps: $(BUILD)/qwen4-f023b-taps.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-dflash2-cuda.o: backends/qwen4_dflash2_cuda.cu backends/qwen4_dflash2_cuda.hpp resident/dflash2.cuh resident/dflash2_qwen4_precision.cuh speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/qwen4-f023b-forward.o: tests/qwen4_f023b_forward.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp model_formats/model.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-f023b-forward: $(BUILD)/qwen4-f023b-forward.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023b-mask: tests/qwen4_f023b_mask.cu resident/dflash2.cuh resident/dflash2_qwen4_precision.cuh speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -lcublas -o $@

$(BUILD)/test-qwen4-f023c-policy: tests/qwen4_f023c_policy.cpp runtime/qwen4_dflash2_generation.hpp runtime/qwen4_verify.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/qwen4-f023c-generate.o: tests/qwen4_f023c_generate.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023c-generate: $(BUILD)/qwen4-f023c-generate.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023c-errors.o: tests/qwen4_f023c_errors.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -DSM120_F004_INJECT -c $< -o $@

$(BUILD)/test-qwen4-f023c-errors: $(BUILD)/qwen4-f023c-errors.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-f004.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023d-layout: tests/qwen4_f023d_layout.cpp speculative/tree_verification.hpp speculative/conditional_tree.hpp runtime/qwen4_ddtree.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-qwen4-f023d-gdn-tree: tests/qwen4_f023d_gdn_tree.cu backends/qwen4_gdn_tree.cuh backends/qwen4_gdn_cuda.cu
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp tests/qwen4_f023d_gdn_tree.cu backends/qwen4_gdn_cuda.cu -o $@

$(BUILD)/test-qwen4-f023d-qsa-tree: tests/qwen4_f023d_qsa_tree.cu backends/qwen4_qsa_tree.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 tests/qwen4_f023d_qsa_tree.cu -o $@

$(BUILD)/test-qwen4-f023d1-commit: tests/qwen4_f023d1_commit.cu backends/qwen4_qsa_cuda.cu backends/qwen4_qsa_cuda.hpp backends/qwen4_qsa_tree_forward.cuh
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_F019_CACHE_TRACE -std=c++20 -O3 -arch=sm_120 tests/qwen4_f023d1_commit.cu backends/qwen4_qsa_cuda.cu -o $@

$(BUILD)/qwen4-f023d-draft-p2p.o: tests/qwen4_f023d_draft_p2p.cu backends/qwen4_dflash2_cuda.hpp backends/qwen4_head_cuda.hpp backends/qwen4_hc_cuda.hpp runtime/qwen4_head.hpp speculative/dflash2_config.hpp model_formats/qwen4_weights.hpp model_formats/model.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-qwen4-f023d-draft-p2p: $(BUILD)/qwen4-f023d-draft-p2p.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -Xlinker=--wrap=cudaMemcpyPeerAsync -o $@

$(BUILD)/qwen4-f023d-oracle.o: tests/qwen4_f023d_oracle.cpp $(wildcard runtime/qwen4_*.hpp) speculative/tree_verification.hpp speculative/conditional_tree.hpp backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d-oracle: $(BUILD)/qwen4-f023d-oracle.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023c-acceptance.o: tests/qwen4_f023c_acceptance.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023c-acceptance: $(BUILD)/qwen4-f023c-acceptance.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023c1-conv: tests/qwen4_f023c1_conv.cu resident/dflash2.cuh resident/dflash2_qwen4_precision.cuh speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -lcublas -o $@

$(BUILD)/test-qwen4-f023c1-precision: tests/qwen4_f023c1_precision.cu resident/dflash2_qwen4_precision.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -o $@

$(BUILD)/qwen4-f023c1-natural.o: tests/qwen4_f023c1_natural.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023c1-natural: $(BUILD)/qwen4-f023c1-natural.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023c1b-gemm: tests/qwen4_f023c1b_gemm.cu resident/dflash2.cuh resident/dflash2_qwen4_precision.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -lcublas -o $@

$(BUILD)/qwen4-f023c1b-capture.o: tests/qwen4_f023c1b_capture.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -c $< -o $@

$(BUILD)/test-qwen4-f023c1b-capture: $(BUILD)/qwen4-f023c1b-capture.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023c1b-condition: tests/qwen4_f023c1b_condition.cu resident/dflash2_qwen4_precision.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -lcublas -o $@

$(BUILD)/test-qwen4-f023d1-prepare: tests/qwen4_f023d1_prepare.cu backends/qwen4_qsa_tree_prepare.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -o $@

$(BUILD)/test-qwen4-f023d1-sparse: tests/qwen4_f023d1_sparse.cu backends/qwen4_qsa_tree_sparse.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 $< -o $@

$(BUILD)/test-qwen4-f023d1-attention: tests/qwen4_f023d1_qsa_tree.cu backends/qwen4_qsa_tree_attention.cuh backends/qwen4_qsa_cuda.cu
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 tests/qwen4_f023d1_qsa_tree.cu backends/qwen4_qsa_cuda.cu -o $@

$(BUILD)/test-qwen4-f023d1-real: tests/qwen4_f023d1_real.cu backends/qwen4_qsa_cuda.cu backends/qwen4_dense_cuda.cu backends/qwen4_qsa_tree_forward.cuh backends/qwen4_qsa_tree_prepare.cuh backends/qwen4_qsa_tree_sparse.cuh backends/qwen4_qsa_tree_attention.cuh backends/qwen4_qsa_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -DSM120_QWEN4_CUDA -DSM120_F007_QSA_TRACE -DSM120_F019_CACHE_TRACE -Xcompiler=-fopenmp tests/qwen4_f023d1_real.cu backends/qwen4_qsa_cuda.cu backends/qwen4_dense_cuda.cu -lcublas -o $@

$(BUILD)/test-qwen4-f023d2-ple: tests/qwen4_f023d2_ple.cpp runtime/qwen4_ple.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test-qwen4-f023d2-gdn-prepare: tests/qwen4_f023d2_gdn_prepare.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu backends/qwen4_gdn_tree_prepare.cuh backends/qwen4_gdn_tree.cuh backends/qwen4_gdn_tree_workspace.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 --fmad=false tests/qwen4_f023d2_gdn_prepare.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu -o $@

$(BUILD)/test-qwen4-f023d2-gdn-real: tests/qwen4_f023d2_gdn_real.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu backends/qwen4_dense_cuda.cu backends/qwen4_gdn_tree_prepare.cuh backends/qwen4_gdn_tree.cuh backends/qwen4_gdn_tree_workspace.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 --fmad=false -DSM120_QWEN4_CUDA -Xcompiler=-fopenmp tests/qwen4_f023d2_gdn_real.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu backends/qwen4_dense_cuda.cu -lcublas -o $@

$(BUILD)/test-qwen4-f023d3-gdn-snapshot: tests/qwen4_f023d3_gdn_snapshot.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu backends/qwen4_gdn_tree_workspace.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 --fmad=false tests/qwen4_f023d3_gdn_snapshot.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu -o $@

$(BUILD)/test-qwen4-f023d3-gdn-real: tests/qwen4_f023d3_gdn_real.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu backends/qwen4_dense_cuda.cu backends/qwen4_gdn_tree_workspace.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 --fmad=false -DSM120_QWEN4_CUDA -Xcompiler=-fopenmp tests/qwen4_f023d3_gdn_real.cu backends/qwen4_gdn_prepare_cuda.cu backends/qwen4_gdn_cuda.cu backends/qwen4_dense_cuda.cu -lcublas -o $@

$(BUILD)/qwen4-f023d4-graph-inputs.o: tests/qwen4_f023d4_graph_inputs.cpp $(wildcard runtime/qwen4_*.hpp) speculative/tree_verification.hpp speculative/conditional_tree.hpp backends/qwen4_dflash2_cuda.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d4-graph-inputs: $(BUILD)/qwen4-f023d4-graph-inputs.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d4-hc-small.o: tests/qwen4_f023d4_hc_small.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d4-hc-small: $(BUILD)/qwen4-f023d4-hc-small.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d5-layer0.o: tests/qwen4_f023d5_layer0.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d5-layer0: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d5-layer0.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-gdn-tree-host.o: backends/qwen4_gdn_tree_host.cu backends/qwen4_gdn_tree_host.hpp backends/qwen4_gdn_tree_workspace.cuh
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 --fmad=false -c $< -o $@

$(BUILD)/qwen4-f023d6-three.o: tests/qwen4_f023d6_three.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d6-three: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d6-three.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d7-four.o: tests/qwen4_f023d7_four.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d7-four: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d7-four.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d7-forty.o: tests/qwen4_f023d7_forty.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d7-forty: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d7-forty.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d8-commit.o: tests/qwen4_f023d8_commit.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d8-commit: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d8-commit.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d8b-ancestor.o: tests/qwen4_f023d8b_ancestor.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d8b-ancestor: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d8b-ancestor.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d8b-generate.o: tests/qwen4_f023d8b_generate.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d8b-generate: $(BUILD)/qwen4-f023d8b-generate.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@


$(BUILD)/qwen4-f023d8b-errors.o: tests/qwen4_f023d8b_errors.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d8b-errors: $(BUILD)/qwen4-f023d8b-errors.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@


$(BUILD)/qwen4-f023d9d-errors.o: tests/qwen4_f023d9d_errors.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9d-errors: $(BUILD)/qwen4-f023d9d-errors.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@


$(BUILD)/qwen4-f023d8b-natural.o: tests/qwen4_f023d8b_natural.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d8b-natural: $(BUILD)/qwen4-f023d8b-natural.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9a-contract.o: tests/qwen4_f023d9a_contract.cpp backends/qwen4_gdn_tree_host.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/qwen4-f023d9a-compare.o: tests/qwen4_f023d9a_compare.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9a-compare: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9a-compare.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9a-variable.o: tests/qwen4_f023d9a_variable.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9a-variable: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9a-variable.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9a-natural.o: tests/qwen4_f023d9a_natural.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9a-natural: $(BUILD)/qwen4-f023d9a-natural.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9d-generation.o: tests/qwen4_f023d9d_generation.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_dflash2_cuda.hpp speculative/dflash2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9d-generation: $(BUILD)/qwen4-f023d9d-generation.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-dflash2-cuda.o $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9a-variable40.o: tests/qwen4_f023d9a_variable40.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9a-variable40: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9a-variable40.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9a-profile.o: tests/qwen4_f023d9a_profile.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9a-profile: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9a-profile.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b-contract.o: tests/qwen4_f023d9b_contract.cpp backends/qwen4_qsa_cuda.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/qwen4-f023d9b-compare.o: tests/qwen4_f023d9b_compare.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b-compare: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b-compare.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b-variable40.o: tests/qwen4_f023d9b_variable40.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b-variable40: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b-variable40.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023d9b2-versions: tests/qwen4_f023d9b2_versions.cu backends/qwen4_qsa_cuda.cu backends/qwen4_qsa_cuda.hpp backends/qwen4_qsa_tree_forward.cuh
	mkdir -p $(BUILD)
	$(NVCC) -DSM120_F019_CACHE_TRACE -std=c++20 -O3 -arch=sm_120 tests/qwen4_f023d9b2_versions.cu backends/qwen4_qsa_cuda.cu -o $@

$(BUILD)/qwen4-f023d9b3-contract.o: tests/qwen4_f023d9b3_contract.cpp backends/qwen4_qsa_cuda.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/test-qwen4-f023d9b3-real: tests/qwen4_f023d9b3_real.cu backends/qwen4_qsa_cuda.cu backends/qwen4_dense_cuda.cu backends/qwen4_qsa_tree_forward.cuh backends/qwen4_qsa_tree_prepare.cuh backends/qwen4_qsa_tree_sparse.cuh backends/qwen4_qsa_tree_attention.cuh backends/qwen4_qsa_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -DSM120_QWEN4_CUDA -DSM120_F007_QSA_TRACE -DSM120_F019_CACHE_TRACE -Xcompiler=-fopenmp tests/qwen4_f023d9b3_real.cu backends/qwen4_qsa_cuda.cu backends/qwen4_dense_cuda.cu -lcublas -o $@

$(BUILD)/qwen4-f023d9b4-commit.o: tests/qwen4_f023d9b4_commit.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b4-commit: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b4-commit.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b4-variable40.o: tests/qwen4_f023d9b4_variable40.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b4-variable40: $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b4-variable40.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023d9b5-pool: tests/qwen4_f023d9b5_pool.cu backends/qwen4_qsa_cuda.cu backends/qwen4_dense_cuda.cu backends/qwen4_qsa_tree_forward.cuh backends/qwen4_qsa_tree_prepare.cuh backends/qwen4_qsa_tree_sparse.cuh backends/qwen4_qsa_tree_attention.cuh backends/qwen4_qsa_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=sm_120 -DSM120_QWEN4_CUDA -DSM120_F007_QSA_TRACE -DSM120_F019_CACHE_TRACE -Xcompiler=-fopenmp tests/qwen4_f023d9b5_pool.cu backends/qwen4_qsa_cuda.cu backends/qwen4_dense_cuda.cu -lcublas -o $@

$(BUILD)/qwen4-f023d9b5-variable40.o: tests/qwen4_f023d9b5_variable40.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b5-variable40: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b5-variable40.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9c-variable40.o: tests/qwen4_f023d9c_variable40.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9c-variable40: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9c-variable40.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b5-paired.o: tests/qwen4_f023d9b5_paired.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b5-paired: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b5-paired.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9c-paired.o: tests/qwen4_f023d9c_paired.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9c-paired: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9c-paired.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9d-head.o: tests/qwen4_f023d9d_head.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9d-head: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9d-head.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/f024-qwen4-layer0-output.o: tests/f024_qwen4_layer0_output.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-f024-qwen4-layer0-output: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/f024-qwen4-layer0-output.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o $(BUILD)/qwen4-q8-tp2-runtime.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b5-profile.o: tests/qwen4_f023d9b5_profile.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/qwen4-f023d9c-profile.o: tests/qwen4_f023d9c_profile.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b5-profile: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b5-profile.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-qwen4-f023d9c-profile: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9c-profile.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9d-profile.o: tests/qwen4_f023d9d_profile.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9d-profile: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9d-profile.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b5-commit-paired.o: tests/qwen4_f023d9b5_commit_paired.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-qwen4-f023d9b5-commit-paired: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b5-commit-paired.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-f023d9b5-commit.o: tests/qwen4_f023d9b5_commit.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -DSM120_F023D9B5_INJECT -c $< -o $@

$(BUILD)/test-qwen4-f023d9b5-commit: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/qwen4-f023d9b5-commit.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/f024a-trace.o: tests/f024a_trace.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-f024a-trace: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/f024a-trace.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o $(BUILD)/qwen4-q8-tp2-runtime.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/f024a2-graph.o: tests/f024a2_graph.cpp $(wildcard runtime/qwen4_*.hpp)
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-f024a2-graph: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/f024a2-graph.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o $(BUILD)/qwen4-q8-tp2-runtime.o $(BUILD)/qwen4-q8-rows-tp2.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/qwen4-q8-rows-tp2.o: backends/qwen4_q8_rows_tp2.cu backends/qwen4_q8_rows_tp2.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/f024a2-rows.o: tests/f024a2_rows.cu backends/qwen4_q8_rows_tp2.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024a2-rows: $(BUILD)/f024a2-rows.o $(BUILD)/qwen4-q8-rows-tp2.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/f024a2-bench.o: tests/f024a2_bench.cu backends/qwen4_q8_rows_tp2.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024a2-bench: $(BUILD)/f024a2-bench.o $(BUILD)/qwen4-q8-rows-tp2.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/qwen4-gdn-input-tp2.o: backends/qwen4_gdn_input_tp2.cu backends/qwen4_gdn_input_tp2.hpp backends/qwen4_dense_cuda.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/f024b-gdn-input-test.o: tests/f024b_gdn_input.cu backends/qwen4_gdn_input_tp2.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024b-gdn-input: $(BUILD)/f024b-gdn-input-test.o $(BUILD)/qwen4-gdn-input-tp2.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/qwen4-gdn-layer-tp2.o: backends/qwen4_gdn_layer_tp2.cu backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_device_snapshot.cuh backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/f024b-gdn-layer-test.o: tests/f024b_gdn_layer.cu backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024b-gdn-layer: $(BUILD)/f024b-gdn-layer-test.o $(BUILD)/qwen4-gdn-layer-tp2.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/f024b-graph.o: tests/f024b_graph.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-f024b-graph: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/f024b-graph.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o $(BUILD)/qwen4-q8-tp2-runtime.o $(BUILD)/qwen4-q8-rows-tp2.o $(BUILD)/qwen4-gdn-layer-tp2.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/test-f024c-config: tests/f024c_config_test.cpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/f024c-gdn-layers-test.o: tests/f024c_gdn_layers.cu backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024c-gdn-layers: $(BUILD)/f024c-gdn-layers-test.o $(BUILD)/qwen4-gdn-layer-tp2.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 $^ -lcublas -o $@

$(BUILD)/f024c-graph.o: tests/f024c_graph.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-f024c-graph: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/f024c-graph.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-router-cuda.o $(BUILD)/qwen4-q8-tp2-runtime.o $(BUILD)/qwen4-q8-rows-tp2.o $(BUILD)/qwen4-gdn-layer-tp2.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

ifneq ($(findstring -DSM120_F024B_GDN_TP2,$(QWEN4_PROFILE_FLAGS)),)
$(BUILD)/qwen4-main-cuda.o: backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
$(BUILD)/sm120-qwen4-cuda: $(BUILD)/qwen4-q8-tp2-runtime.o $(BUILD)/qwen4-q8-rows-tp2.o $(BUILD)/qwen4-gdn-layer-tp2.o
endif

$(BUILD)/qwen4-qsa-layer-tp2.o: backends/qwen4_qsa_layer_tp2.cu backends/qwen4_qsa_layer_tp2.hpp backends/qwen4_qsa_cuda.hpp backends/qwen4_qsa_tp2_config.hpp backends/qwen4_hc_cuda.hpp model_formats/qwen4_weights.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -std=c++20 -O3 -arch=sm_120 -c $< -o $@

$(BUILD)/test-f024d-config: tests/f024d_config_test.cpp backends/qwen4_qsa_tp2_config.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/f024d-qsa-layers-test.o: tests/f024d_qsa_layers.cu runtime/qwen4_qsa.hpp runtime/qwen4_dense.hpp backends/qwen4_qsa_layer_tp2.hpp backends/qwen4_qsa_cuda.hpp backends/qwen4_qsa_tp2_config.hpp backends/qwen4_dense_cuda.hpp
	mkdir -p $(BUILD)
	$(NVCC) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp -c $< -o $@

$(BUILD)/test-f024d-qsa-layers: $(BUILD)/f024d-qsa-layers-test.o $(BUILD)/qwen4-qsa-layer-tp2.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-dense-cuda.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

$(BUILD)/f024d-graph.o: tests/f024d_graph.cpp $(wildcard runtime/qwen4_*.hpp) backends/qwen4_qsa_layer_tp2.hpp backends/qwen4_qsa_tp2_config.hpp backends/qwen4_gdn_layer_tp2.hpp backends/qwen4_gdn_tp2_config.hpp backends/qwen4_gdn_tp2_layout.hpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(QWEN4_PROFILE_FLAGS) -DSM120_QWEN4_CUDA -DSM120_F007_TEST -c $< -o $@

$(BUILD)/test-f024d-graph: $(BUILD)/qwen4-head-cuda.o $(BUILD)/qwen4-gdn-tree-host.o $(BUILD)/f024d-graph.o $(BUILD)/qwen4-gdn-cuda.o $(BUILD)/qwen4-gdn-prepare-cuda.o $(BUILD)/qwen4-experts-cuda.o $(BUILD)/qwen4-experts-w4a4.o $(BUILD)/qwen4-hc-cuda.o $(BUILD)/qwen4-dense-cuda.o $(BUILD)/qwen4-qsa-cuda.o $(BUILD)/qwen4-qsa-layer-tp2.o $(BUILD)/qwen4-router-cuda.o $(BUILD)/qwen4-q8-tp2-runtime.o $(BUILD)/qwen4-q8-rows-tp2.o $(BUILD)/qwen4-gdn-layer-tp2.o
	$(NVCC) -arch=sm_120 -Xcompiler=-fopenmp $^ -lcublas -o $@

ifneq ($(findstring -DSM120_F024D_QSA_TP2,$(QWEN4_PROFILE_FLAGS)),)
$(BUILD)/qwen4-main-cuda.o: backends/qwen4_qsa_layer_tp2.hpp backends/qwen4_qsa_tp2_config.hpp
$(BUILD)/qwen4-main-cuda-bench.o: backends/qwen4_qsa_layer_tp2.hpp backends/qwen4_qsa_tp2_config.hpp
$(BUILD)/sm120-qwen4-cuda: $(BUILD)/qwen4-qsa-layer-tp2.o
$(BUILD)/sm120-qwen4-cuda-bench: $(BUILD)/qwen4-qsa-layer-tp2.o
endif
