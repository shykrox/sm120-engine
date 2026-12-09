#include "../runtime/qwen4_qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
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

struct DeviceInput {
    int device = 0;
    float* dev = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    size_t size = 0;

    DeviceInput(int d, size_t n) : device(d), size(n) {
        check(cudaSetDevice(device));
        check(cudaMalloc(&dev, size * sizeof(float)));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }
    ~DeviceInput() {
        if (cudaSetDevice(device) == cudaSuccess) {
            if (stream) cudaStreamSynchronize(stream);
            if (ready) cudaEventDestroy(ready);
            if (stream) cudaStreamDestroy(stream);
            if (dev) cudaFree(dev);
        }
    }
    Qwen4DeviceActivation upload(std::span<const float> host) {
        if (host.size() != size)
            throw std::invalid_argument("DeviceInput upload width mismatch");
        check(cudaSetDevice(device));
        check(cudaMemcpyAsync(dev, host.data(), host.size_bytes(), cudaMemcpyHostToDevice, stream));
        check(cudaEventRecord(ready, stream));
        return {dev, size, device, ready};
    }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 4)
        throw std::invalid_argument("usage: test-f024d-qsa-layers PACK.ninfer [--quick|--full] [bench]");
    bool quick = false;
    bool bench = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--quick") quick = true;
        else if (arg == "--full") quick = false;
        else if (arg == "bench") bench = true;
        else throw std::invalid_argument("unexpected option: " + std::string(arg));
    }

    if (!Qwen4CudaQsaTp2Workspace::p2p_available())
        throw std::runtime_error("bidirectional GPU0 <-> GPU1 P2P required");

    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    const size_t end = quick ? 16 : 2060;
    constexpr std::array<uint64_t, 10> ids{2229, 5631, 1725, 56485, 13, 1900, 5631, 1725, 56485, 13};
    const auto embedding = [&](size_t position) {
        auto row = pack.embedding_row(ids[position % ids.size()]);
        for (float& value : row) {
            const auto bits = std::bit_cast<uint32_t>(value);
            value = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
        }
        return row;
    };

    // Real QSA layer 3 on BOTH owner directions (owner=1 real Feyd89 owner, and owner=0),
    // plus real QSA layer 7 on owner=1, all sharing ONE persistent Qwen4CudaQsaTp2Workspace.
    Qwen4Qsa ref3_gpu1(pack, 3, 1), tp3_gpu1(pack, 3, 1);
    Qwen4Qsa ref3_gpu0(pack, 3, 0), tp3_gpu0(pack, 3, 0);
    Qwen4Qsa ref7_gpu1(pack, 7, 1), tp7_gpu1(pack, 7, 1);

    for (auto* q : {&ref3_gpu1, &tp3_gpu1, &ref7_gpu1, &tp7_gpu1}) {
        q->use_grouped_q8();
        q->use_cuda_cache(1, end, true);
    }
    for (auto* q : {&ref3_gpu0, &tp3_gpu0}) {
        q->use_grouped_q8();
        q->use_cuda_cache(0, end, true);
    }

    auto ws = tp3_gpu1.make_qsa_tp2_workspace();
    tp3_gpu1.use_cuda_full_qsa_tp2(ws);
    tp3_gpu0.use_cuda_full_qsa_tp2(ws);
    tp7_gpu1.use_cuda_full_qsa_tp2(ws);

    if (tp3_gpu1.full_qsa_tp2()->owner_device() != 1 || tp3_gpu1.full_qsa_tp2()->layer_index() != 3 ||
        tp3_gpu0.full_qsa_tp2()->owner_device() != 0 || tp3_gpu0.full_qsa_tp2()->layer_index() != 3 ||
        tp7_gpu1.full_qsa_tp2()->owner_device() != 1 || tp7_gpu1.full_qsa_tp2()->layer_index() != 7 ||
        tp3_gpu1.full_qsa_tp2()->workspace().get() != ws.get() ||
        tp3_gpu0.full_qsa_tp2()->workspace().get() != ws.get() ||
        tp7_gpu1.full_qsa_tp2()->workspace().get() != ws.get())
        throw std::logic_error("unexpected QSA TP2 layer metadata or shared workspace");

    DeviceInput in0(0, pack.hidden_size());
    DeviceInput in1(1, pack.hidden_size());

    const auto run_one = [](Qwen4Qsa& q, Qwen4DeviceActivation act) {
        const auto out = q.forward_device(act);
        if (out.device != q.cuda_device())
            throw std::runtime_error("QSA output device mismatch");
        auto host = Qwen4CudaDense::read_device_group(std::array{out}).front();
        q.finish_device(out);
        return host;
    };

    const auto compare_selection = [&](Qwen4Qsa& ref, Qwen4Qsa& tp, const char* tag) {
        Qwen4QsaTrace ref_sel, tp_sel;
        ref.trace_device_selection(ref_sel);
        tp.trace_device_selection(tp_sel);
        if (ref_sel.position != tp_sel.position || ref_sel.selected != tp_sel.selected)
            throw std::runtime_error(std::string(tag) + " selected block IDs differ");
        equal_bits(ref_sel.block_scores, tp_sel.block_scores, (std::string(tag) + " block scores").c_str());
    };

    const auto compare_state = [&](Qwen4Qsa& ref, Qwen4Qsa& tp, const char* tag) {
        if (!std::ranges::equal(ref.transaction_state(), tp.transaction_state()))
            throw std::runtime_error(std::string(tag) + " pending index sum differs");
#ifdef SM120_F019_CACHE_TRACE
        if (ref.read_valid_cache() != tp.read_valid_cache())
            throw std::runtime_error(std::string(tag) + " valid KV/pool/raw cache snapshot differs");
#endif
    };

    // 1. Alternating GPU1-owner (layer 3), GPU0-owner (layer 3), and GPU1-owner (layer 7)
    //    from position 0 through dense -> sparse boundary (2048..2059 in --full mode).
    std::vector<float> saved_out3_1_at_pub, saved_out3_0_at_pub, saved_out7_1_at_pub;
    std::vector<float> last_out3_1, last_out3_0, last_out7_1;
    std::vector<std::byte> pending3_1_before_pub;
    const size_t pub_pos = quick ? 7 : 2051; // (pos+1)%4 == 0; at 2051 also first sparse position!
    for (size_t pos = 0; pos < end; ++pos) {
        const auto host_x = embedding(pos);
        const auto x1 = in1.upload(host_x);
        const auto x0 = in0.upload(host_x);

        const auto r3_1 = run_one(ref3_gpu1, x1);
        const auto t3_1 = run_one(tp3_gpu1, x1);
        equal_bits(r3_1, t3_1, "layer3 owner=GPU1 output");

        const auto r3_0 = run_one(ref3_gpu0, x0);
        const auto t3_0 = run_one(tp3_gpu0, x0);
        equal_bits(r3_0, t3_0, "layer3 owner=GPU0 output");

        const auto r7_1 = run_one(ref7_gpu1, x1);
        const auto t7_1 = run_one(tp7_gpu1, x1);
        equal_bits(r7_1, t7_1, "layer7 owner=GPU1 output");

        if (pos == pub_pos - 1) {
            const auto p = ref3_gpu1.transaction_state();
            pending3_1_before_pub.assign(p.begin(), p.end());
        }
        if (pos == pub_pos) {
            saved_out3_1_at_pub = t3_1;
            saved_out3_0_at_pub = t3_0;
            saved_out7_1_at_pub = t7_1;
        }
        if (pos == pub_pos || pos == pub_pos + 1 || pos + 1 == end) {
            // Confirm per-layer selection is preserved even after layer 7 ran on the shared workspace!
            compare_selection(ref3_gpu1, tp3_gpu1, "layer3 GPU1");
            compare_selection(ref3_gpu0, tp3_gpu0, "layer3 GPU0");
            compare_selection(ref7_gpu1, tp7_gpu1, "layer7 GPU1");
            compare_state(ref3_gpu1, tp3_gpu1, "layer3 GPU1");
            compare_state(ref3_gpu0, tp3_gpu0, "layer3 GPU0");
            compare_state(ref7_gpu1, tp7_gpu1, "layer7 GPU1");
        }
        if (pos + 1 == end) {
            last_out3_1 = t3_1;
            last_out3_0 = t3_0;
            last_out7_1 = t7_1;
        }
    }

    // 2. Rollback across pool-publication (and sparse) boundary + alternate suffix + exact replay.
    const size_t rollback_pos = pub_pos;
    tp3_gpu1.truncate(rollback_pos);
    tp3_gpu0.truncate(rollback_pos);
    tp7_gpu1.truncate(rollback_pos);
    if (!std::ranges::equal(tp3_gpu1.transaction_state(), pending3_1_before_pub))
        throw std::runtime_error("QSA TP2 lost pending index sum after rollback across block boundary");
    {
        const auto alt_x = embedding(4);
        const auto alt3_1 = run_one(tp3_gpu1, in1.upload(alt_x));
        if (alt3_1 == saved_out3_1_at_pub)
            throw std::runtime_error("alternate token did not change QSA TP2 output");
        tp3_gpu1.truncate(rollback_pos);
        if (!std::ranges::equal(tp3_gpu1.transaction_state(), pending3_1_before_pub))
            throw std::runtime_error("QSA TP2 pending index sum corrupted after alternate suffix rollback");
    }
    for (size_t pos = rollback_pos; pos < end; ++pos) {
        const auto host_x = embedding(pos);
        const auto t3_1 = run_one(tp3_gpu1, in1.upload(host_x));
        const auto t3_0 = run_one(tp3_gpu0, in0.upload(host_x));
        const auto t7_1 = run_one(tp7_gpu1, in1.upload(host_x));
        if (pos == pub_pos) {
            equal_bits(saved_out3_1_at_pub, t3_1, "replay layer3 GPU1 at pub");
            equal_bits(saved_out3_0_at_pub, t3_0, "replay layer3 GPU0 at pub");
            equal_bits(saved_out7_1_at_pub, t7_1, "replay layer7 GPU1 at pub");
        }
        if (pos + 1 == end) {
            equal_bits(last_out3_1, t3_1, "replay layer3 GPU1 at end");
            equal_bits(last_out3_0, t3_0, "replay layer3 GPU0 at end");
            equal_bits(last_out7_1, t7_1, "replay layer7 GPU1 at end");
        }
    }
    compare_state(ref3_gpu1, tp3_gpu1, "post-replay layer3 GPU1");
    compare_state(ref3_gpu0, tp3_gpu0, "post-replay layer3 GPU0");
    compare_state(ref7_gpu1, tp7_gpu1, "post-replay layer7 GPU1");

    // 3. Non-finite activation must contaminate all outputs (exact historical contract)
    //    and recover cleanly upon truncate + replay.
    {
        tp3_gpu1.truncate(end - 1);
        tp3_gpu0.truncate(end - 1);
        auto bad = embedding(end - 1);
        bad.front() = std::numeric_limits<float>::quiet_NaN();
        const auto rej1 = run_one(tp3_gpu1, in1.upload(bad));
        const auto rej0 = run_one(tp3_gpu0, in0.upload(bad));
        if (std::ranges::any_of(rej1, [](float v) { return std::isfinite(v); }) ||
            std::ranges::any_of(rej0, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("QSA TP2 swallowed a non-finite activation");
        tp3_gpu1.truncate(end - 1);
        tp3_gpu0.truncate(end - 1);
        equal_bits(last_out3_1, run_one(tp3_gpu1, in1.upload(embedding(end - 1))), "post-NaN layer3 GPU1");
        equal_bits(last_out3_0, run_one(tp3_gpu0, in0.upload(embedding(end - 1))), "post-NaN layer3 GPU0");
    }

#ifdef SM120_F024A2_INJECT
    // 4. Coordinated shared-workspace P2P failure recovery across BOTH owner GPU directions
    //    and ALL injection stages (0=gated, 1=input, 3=output, and 2=sparse ids when sparse).
    std::vector<int> stages{0, 1, 3};
    if (!quick)
        stages.push_back(2); // Tests sparse block IDs push right after pool publication!
    for (int stage : stages) {
        for (int target = 0; target < 2; ++target) {
            const size_t test_pos = (stage == 2) ? pub_pos : (end - 1);
            tp3_gpu1.truncate(test_pos);
            tp3_gpu0.truncate(test_pos);
            tp7_gpu1.truncate(test_pos);
            const auto host_x = embedding(test_pos);
            const uint64_t prev_gen = ws->generation();
            bool caught = false;
            if (target == 0) {
                tp3_gpu1.full_qsa_tp2()->inject_p2p_error_once(stage);
                try { (void)tp3_gpu1.forward_device(in1.upload(host_x)); }
                catch (const std::exception&) { caught = true; }
                if (tp3_gpu1.size() != test_pos)
                    throw std::runtime_error("injected QSA TP2 GPU1 failure advanced cursor");
            } else {
                (void)run_one(tp3_gpu1, in1.upload(host_x));
                tp3_gpu0.full_qsa_tp2()->inject_p2p_error_once(stage);
                try { (void)tp3_gpu0.forward_device(in0.upload(host_x)); }
                catch (const std::exception&) { caught = true; }
                if (tp3_gpu0.size() != test_pos)
                    throw std::runtime_error("injected QSA TP2 GPU0 failure advanced cursor");
            }
            if (!caught || !ws->failed() ||
                !tp3_gpu1.full_qsa_tp2()->failed() ||
                !tp3_gpu0.full_qsa_tp2()->failed() ||
                !tp7_gpu1.full_qsa_tp2()->failed())
                throw std::runtime_error("injected QSA TP2 P2P failure did not fail shared workspace");

            ws->begin_recovery();
            tp3_gpu1.full_qsa_tp2()->restore_during_recovery();
            tp3_gpu0.full_qsa_tp2()->restore_during_recovery();
            tp7_gpu1.full_qsa_tp2()->restore_during_recovery();
            ws->finish_recovery();
            if (ws->failed() || ws->generation() != prev_gen + 1)
                throw std::runtime_error("shared QSA workspace recovery did not restore healthy state");

            tp3_gpu1.truncate(test_pos);
            tp3_gpu0.truncate(test_pos);
            tp7_gpu1.truncate(test_pos);
            const auto after3_1 = run_one(tp3_gpu1, in1.upload(host_x));
            const auto after3_0 = run_one(tp3_gpu0, in0.upload(host_x));
            const auto after7_1 = run_one(tp7_gpu1, in1.upload(host_x));
            const auto& exp3_1 = (test_pos == pub_pos) ? saved_out3_1_at_pub : last_out3_1;
            const auto& exp3_0 = (test_pos == pub_pos) ? saved_out3_0_at_pub : last_out3_0;
            const auto& exp7_1 = (test_pos == pub_pos) ? saved_out7_1_at_pub : last_out7_1;
            equal_bits(exp3_1, after3_1, "post-recovery layer3 GPU1");
            equal_bits(exp3_0, after3_0, "post-recovery layer3 GPU0");
            equal_bits(exp7_1, after7_1, "post-recovery layer7 GPU1");
        }
    }
    std::cout << "F024D dual-owner (GPU0 and GPU1) shared-workspace P2P recovery across "
              << stages.size() << " stage(s): PASS\n";
#endif

    if (bench) {
        const size_t bench_pos = end - 1;
        const auto x1 = in1.upload(embedding(bench_pos));
        auto run_bench = [&](bool split) {
            if (split) tp3_gpu1.truncate(bench_pos);
            else ref3_gpu1.truncate(bench_pos);
            const auto start = std::chrono::steady_clock::now();
            Qwen4DeviceActivation result = split ? tp3_gpu1.forward_device(x1)
                                                 : ref3_gpu1.forward_device(x1);
            if (split) tp3_gpu1.finish_device(result);
            else ref3_gpu1.finish_device(result);
            check(cudaSetDevice(1));
            check(cudaEventSynchronize(static_cast<cudaEvent_t>(result.ready)));
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        };
        for (int i = 0; i < 8; ++i) { run_bench(false); run_bench(true); }
        for (int pair = 0; pair < 3; ++pair) {
            for (int order = 0; order < 2; ++order) {
                const bool split = (pair % 2) == order;
                double total = 0;
                for (int i = 0; i < 32; ++i) total += run_bench(split);
                std::cout << "BENCH layer=3 owner=1 pos=" << bench_pos
                          << " pair=" << pair << " mode=" << (split ? "full_qsa_tp2" : "historical_qsa")
                          << " mean_us=" << total / 32 << " count=32\n";
            }
        }
    }

    ws->synchronize();
    std::cout << "F024D dual-owner persistent-workspace resident QSA TP2 (layers 3@GPU1, 3@GPU0, 7@GPU1, end="
              << end << "): bitwise PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
