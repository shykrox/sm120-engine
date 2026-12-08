#include "../backends/qwen4_gdn_layer_tp2.hpp"
#include "../backends/qwen4_dense_cuda.hpp"

#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sm120;

namespace {

void check(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}

void equal_bits(std::span<const float> a, std::span<const float> b, const char* stage) {
    if (a.size() != b.size())
        throw std::runtime_error(std::string(stage) + " size mismatch");
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]))
            throw std::runtime_error(std::string(stage) + " differs at " + std::to_string(i));
}

struct HistoricalLayerRef {
    int device = 0;
    size_t layer_index = 0;
    std::unique_ptr<Qwen4CudaGdnPrepare> prep;
    std::unique_ptr<Qwen4CudaGdn> rec;
    std::array<std::unique_ptr<Qwen4CudaDense>, 6> matrices;
    std::array<const Qwen4CudaDense*, 6> ptrs{};
    std::unique_ptr<Qwen4CudaDense> out;
    std::vector<float> conv, a_log, bias, norm;

    HistoricalLayerRef(Qwen4Weights& pack, size_t layer, int dev,
                       size_t hidden, size_t kh, size_t vh, size_t dk, size_t dv, size_t taps)
        : device(dev), layer_index(layer) {
        const size_t kw = kh * dk, vw = vh * dv, width = 2 * kw + vw;
        const std::string base = "text/layers/" + std::to_string(layer) + "/gdn/";
        conv = pack.dense(base + "convolution", std::array{taps, width}, "bf16");
        a_log = pack.dense(base + "a_log", std::array{vh}, "fp32");
        bias = pack.dense(base + "dt_bias", std::array{vh}, "fp32");
        norm = pack.dense(base + "norm", std::array{dv}, "bf16");

        prep = std::make_unique<Qwen4CudaGdnPrepare>(dev, kh, dk, vw, taps, conv, a_log, bias);
        rec = std::make_unique<Qwen4CudaGdn>(dev, kh, vh, dk, dv);
        rec->prepare_output(norm, 1e-6f);

        const std::array<const char*, 6> names{"a_projection", "b_projection", "query", "key", "value", "z"};
        const std::array<size_t, 6> rows{vh, vh, kw, kw, vw, vw};
        for (size_t i = 0; i < 6; ++i) {
            auto w = pack.packed_q8_rows(base + names[i], rows[i], hidden);
            matrices[i] = std::make_unique<Qwen4CudaDense>(
                dev, w.rows, w.columns, w.code_stride, w.scale_stride, w.codes, w.scales);
            ptrs[i] = matrices[i].get();
        }
        auto outw = pack.packed_q8_rows(base + "output", hidden, vw);
        out = std::make_unique<Qwen4CudaDense>(
            dev, outw.rows, outw.columns, outw.code_stride, outw.scale_stride, outw.codes, outw.scales);
    }

    Qwen4DeviceActivation step(Qwen4DeviceActivation input, float scale) {
        auto pr = Qwen4CudaDense::project_device_group(ptrs, input);
        auto p = prep->prepare(std::span(pr).first(5));
        auto r = rec->step_device(p.q, p.k, p.v, p.alpha, p.beta, scale);
        prep->wait_for_consumer(r);
        auto g = rec->gate_device(r, pr[5]);
        matrices[0]->wait_for_consumer(g);
        std::array<const Qwen4CudaDense*, 1> output{out.get()};
        auto res = Qwen4CudaDense::project_device_group(output, g).front();
        rec->wait_for_consumer(res);
        return res;
    }
};

struct DeviceInput {
    int device = 0;
    float* dev = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    size_t size = 0;

    DeviceInput(int d, std::span<const float> host) : device(d), size(host.size()) {
        check(cudaSetDevice(device));
        check(cudaMalloc(&dev, host.size_bytes()));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaMemcpyAsync(dev, host.data(), host.size_bytes(), cudaMemcpyHostToDevice, stream));
        check(cudaEventRecord(ready, stream));
    }
    ~DeviceInput() {
        if (cudaSetDevice(device) == cudaSuccess) {
            if (ready) cudaEventDestroy(ready);
            if (stream) cudaStreamDestroy(stream);
            if (dev) cudaFree(dev);
        }
    }
    Qwen4DeviceActivation view() const noexcept { return {dev, size, device, ready}; }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 4)
        throw std::invalid_argument("expected checkpoint, activation fixture, and optional 'bench'");
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    constexpr size_t hidden = 2048, kh = 16, vh = 32, dk = 128, dv = 128, kw = 2048, vw = 4096, taps = 4;

    if (!Qwen4CudaGdnTp2Workspace::p2p_available())
        throw std::runtime_error("bidirectional GPU0 <-> GPU1 P2P required");

    std::vector<float> x(hidden);
    std::ifstream f(argv[2]);
    for (auto& v : x)
        if (!(f >> v))
            throw std::runtime_error("missing activation fixture");

    // Layer 0 (owner=GPU0) and Layer 1 (owner=GPU1) sharing ONE persistent workspace.
    HistoricalLayerRef ref0(pack, 0, 0, hidden, kh, vh, dk, dv, taps);
    HistoricalLayerRef ref1(pack, 1, 1, hidden, kh, vh, dk, dv, taps);

    auto ws = std::make_shared<Qwen4CudaGdnTp2Workspace>(hidden, kh, vh, dk, dv, taps);
    Qwen4CudaGdnLayerTp2 tp0(pack, 0, 0, hidden, kh, vh, dk, dv, taps, 1e-6f,
                             ref0.conv, ref0.a_log, ref0.bias, ref0.norm, ws);
    Qwen4CudaGdnLayerTp2 tp1(pack, 1, 1, hidden, kh, vh, dk, dv, taps, 1e-6f,
                             ref1.conv, ref1.a_log, ref1.bias, ref1.norm, ws);

    if (tp0.owner_device() != 0 || tp1.owner_device() != 1 ||
        tp0.layer_index() != 0 || tp1.layer_index() != 1 ||
        tp0.workspace().get() != ws.get() || tp1.workspace().get() != ws.get())
        throw std::logic_error("unexpected layer metadata or shared workspace");

    DeviceInput in0(0, x);
    DeviceInput in1(1, x);

    auto verify_states = [&](HistoricalLayerRef& ref, Qwen4CudaGdnLayerTp2& tp, const char* tag) {
        auto state = ref.rec->checkpoint();
        auto left = tp.rank_recurrence(0).checkpoint();
        auto right = tp.rank_recurrence(1).checkpoint();
        equal_bits(std::span(state).first(left.size()), left, (std::string(tag) + " left state").c_str());
        equal_bits(std::span(state).last(right.size()), right, (std::string(tag) + " right state").c_str());
        auto history = gdn_split_qkv_taps(ref.prep->checkpoint(), taps - 1, kw, vw);
        equal_bits(history[0], tp.rank_prepare(0).checkpoint(), (std::string(tag) + " left conv").c_str());
        equal_bits(history[1], tp.rank_prepare(1).checkpoint(), (std::string(tag) + " right conv").c_str());
    };

    // 1. Alternating GPU0-owner (layer 0) and GPU1-owner (layer 1) across 4 steps.
    for (int token = 0; token < 4; ++token) {
        auto r0 = ref0.step(in0.view(), 0.125f);
        auto g0 = tp0.step(in0.view(), 0.125f);
        if (g0.device != 0)
            throw std::runtime_error("layer 0 TP2 output device must be GPU0");
        equal_bits(Qwen4CudaDense::read_device_group(std::array{r0}).front(),
                   Qwen4CudaDense::read_device_group(std::array{g0}).front(), "layer0 output");
        ref0.out->wait_for_consumer(r0);
        tp0.wait_for_consumer(g0);

        auto r1 = ref1.step(in1.view(), 0.125f);
        auto g1 = tp1.step(in1.view(), 0.125f);
        if (g1.device != 1)
            throw std::runtime_error("layer 1 TP2 output device must be GPU1");
        equal_bits(Qwen4CudaDense::read_device_group(std::array{r1}).front(),
                   Qwen4CudaDense::read_device_group(std::array{g1}).front(), "layer1 output");
        ref1.out->wait_for_consumer(r1);
        tp1.wait_for_consumer(g1);

        verify_states(ref0, tp0, "layer0");
        verify_states(ref1, tp1, "layer1");
    }

    // 2. Device checkpoint/restore rollback and replay across both owner directions.
    std::array<Qwen4DeviceSnapshotPtr, 2> rec0_snap{tp0.checkpoint_recurrent_device(0), tp0.checkpoint_recurrent_device(1)};
    std::array<Qwen4DeviceSnapshotPtr, 2> conv0_snap{tp0.checkpoint_convolution_device(0), tp0.checkpoint_convolution_device(1)};
    std::array<Qwen4DeviceSnapshotPtr, 2> rec1_snap{tp1.checkpoint_recurrent_device(0), tp1.checkpoint_recurrent_device(1)};
    std::array<Qwen4DeviceSnapshotPtr, 2> conv1_snap{tp1.checkpoint_convolution_device(0), tp1.checkpoint_convolution_device(1)};

    auto exp0_act = tp0.step(in0.view(), 0.125f);
    auto exp0 = Qwen4CudaDense::read_device_group(std::array{exp0_act}).front();
    tp0.wait_for_consumer(exp0_act);
    auto exp1_act = tp1.step(in1.view(), 0.125f);
    auto exp1 = Qwen4CudaDense::read_device_group(std::array{exp1_act}).front();
    tp1.wait_for_consumer(exp1_act);

    for (size_t r = 0; r < 2; ++r) {
        tp0.restore_recurrent_device(r, rec0_snap[r]);
        tp0.restore_convolution_device(r, conv0_snap[r]);
        tp1.restore_recurrent_device(r, rec1_snap[r]);
        tp1.restore_convolution_device(r, conv1_snap[r]);
    }

    auto rep0_act = tp0.step(in0.view(), 0.125f);
    auto rep0 = Qwen4CudaDense::read_device_group(std::array{rep0_act}).front();
    tp0.wait_for_consumer(rep0_act);
    auto rep1_act = tp1.step(in1.view(), 0.125f);
    auto rep1 = Qwen4CudaDense::read_device_group(std::array{rep1_act}).front();
    tp1.wait_for_consumer(rep1_act);
    equal_bits(exp0, rep0, "layer0 replay");
    equal_bits(exp1, rep1, "layer1 replay");

#ifdef SM120_F024A2_INJECT
    // 3. Coordinated shared-workspace P2P failure recovery for BOTH owner directions.
    std::array<std::vector<float>, 2> empty_host{};
    for (int target = 0; target < 2; ++target) {
        for (size_t r = 0; r < 2; ++r) {
            tp0.restore_recurrent_device(r, rec0_snap[r]);
            tp0.restore_convolution_device(r, conv0_snap[r]);
            tp1.restore_recurrent_device(r, rec1_snap[r]);
            tp1.restore_convolution_device(r, conv1_snap[r]);
        }
        const uint64_t prev_gen = ws->generation();
        bool caught = false;
        if (target == 0) {
            tp0.inject_p2p_error_once();
            try { (void)tp0.step(in0.view(), 0.125f); } catch (const std::exception&) { caught = true; }
        } else {
            auto ok0 = tp0.step(in0.view(), 0.125f);
            tp0.wait_for_consumer(ok0);
            tp1.inject_p2p_error_once();
            try { (void)tp1.step(in1.view(), 0.125f); } catch (const std::exception&) { caught = true; }
        }
        if (!caught || !ws->failed() || !tp0.failed() || !tp1.failed())
            throw std::runtime_error("injected P2P failure did not fail shared workspace");
        ws->begin_recovery();
        tp0.restore_during_recovery(rec0_snap, conv0_snap, empty_host, empty_host);
        tp1.restore_during_recovery(rec1_snap, conv1_snap, empty_host, empty_host);
        ws->finish_recovery();
        if (ws->failed() || tp0.failed() || tp1.failed() || ws->generation() != prev_gen + 1)
            throw std::runtime_error("shared workspace recovery did not restore healthy state");
        auto after0 = tp0.step(in0.view(), 0.125f);
        auto got0 = Qwen4CudaDense::read_device_group(std::array{after0}).front();
        tp0.wait_for_consumer(after0);
        auto after1 = tp1.step(in1.view(), 0.125f);
        auto got1 = Qwen4CudaDense::read_device_group(std::array{after1}).front();
        tp1.wait_for_consumer(after1);
        equal_bits(exp0, got0, "post-recovery layer0");
        equal_bits(exp1, got1, "post-recovery layer1");
    }
    std::cout << "F024C dual-owner (GPU0 and GPU1) shared-workspace P2P recovery: PASS\n";
#endif

    if (argc == 4) {
        auto bench_layer = [&](HistoricalLayerRef& ref, Qwen4CudaGdnLayerTp2& tp, DeviceInput& in, const char* name) {
            auto run = [&](bool split) {
                const auto start = std::chrono::steady_clock::now();
                Qwen4DeviceActivation result;
                if (split) {
                    result = tp.step(in.view(), 0.125f);
                    tp.wait_for_consumer(result);
                } else {
                    result = ref.step(in.view(), 0.125f);
                    ref.out->wait_for_consumer(result);
                }
                check(cudaSetDevice(ref.device));
                check(cudaEventSynchronize(static_cast<cudaEvent_t>(result.ready)));
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            };
            for (int i = 0; i < 8; ++i) { run(false); run(true); }
            for (int pair = 0; pair < 3; ++pair) {
                for (int order = 0; order < 2; ++order) {
                    const bool split = (pair % 2) == order;
                    double total = 0;
                    for (int i = 0; i < 32; ++i) total += run(split);
                    std::cout << "BENCH layer=" << name << " owner=" << ref.device
                              << " pair=" << pair << " mode=" << (split ? "full_gdn_tp2" : "historical_gdn")
                              << " mean_us=" << total / 32 << " count=32\n";
                }
            }
        };
        bench_layer(ref0, tp0, in0, "0");
        bench_layer(ref1, tp1, in1, "1");
    }

    ws->synchronize();
    std::cout << "F024C dual-owner persistent-workspace resident GDN TP2: bitwise PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
