#include "../backends/qwen4_head_cuda.hpp"
#include "../backends/qwen4_hc_cuda.hpp"
#include "../runtime/qwen4_inference.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <chrono>
#include <iostream>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

class DeviceResidual {
    float* buffer_ = nullptr;
    cudaEvent_t ready_ = nullptr;

public:
    explicit DeviceResidual(size_t size) {
        check(cudaSetDevice(1));
        check(cudaMalloc(&buffer_, size * sizeof(float)));
        const auto status = cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming);
        if (status != cudaSuccess)
            cudaFree(buffer_);
        check(status);
    }

    ~DeviceResidual() {
        cudaEventDestroy(ready_);
        cudaFree(buffer_);
    }

    sm120::Qwen4DeviceActivation upload(std::span<const float> values) const {
        check(cudaMemcpy(buffer_, values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
        check(cudaEventRecord(ready_));
        return {buffer_, values.size(), 1, ready_};
    }
};

// The draft uses the entire vocabulary, independent of the public-ID mask.
// Zero activations force ties across both Q6 shards and exercise the merge's
// global ID ordering without altering any checkpoint weights.
void check_draft_top16(sm120::Qwen4CudaHead& lower, sm120::Qwen4CudaHead& upper,
                       size_t hidden, size_t vocab) {
    int previous = 0;
    check(cudaGetDevice(&previous));
    check(cudaSetDevice(0));
    struct Resources {
        uint16_t *input = nullptr, *diagnostic = nullptr;
        int* ids = nullptr;
        float* scores = nullptr;
        cudaStream_t stream = nullptr;
        int previous;
        ~Resources() {
            cudaSetDevice(0);
            if (stream) cudaStreamSynchronize(stream);
            cudaFree(scores); cudaFree(ids); cudaFree(diagnostic); cudaFree(input);
            if (stream) cudaStreamDestroy(stream);
            cudaSetDevice(previous);
        }
    } r{.previous=previous};
    constexpr size_t count=7, top=16;
    check(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
    check(cudaMalloc(&r.input,count*hidden*sizeof(uint16_t)));
    check(cudaMalloc(&r.diagnostic,count*vocab*sizeof(uint16_t)));
    check(cudaMalloc(&r.ids,count*top*sizeof(int)));
    check(cudaMalloc(&r.scores,count*top*sizeof(float)));
    std::vector<uint16_t> activations(count*hidden), full(count*vocab);
    std::vector<int> ids(count*top);
    std::vector<float> scores(count*top);
    auto upload = [&] {
        check(cudaMemcpyAsync(r.input,activations.data(),activations.size()*sizeof(uint16_t),
                              cudaMemcpyHostToDevice,r.stream));
    };
    auto call = [&] {
        lower.project_draft_top16(r.input,count,vocab,hidden,static_cast<void*>(r.stream),
                                  upper,r.ids,r.scores,r.diagnostic);
    };
    auto verify_zero = [&] {
        upload(); call();
        check(cudaMemcpyAsync(ids.data(),r.ids,ids.size()*sizeof(int),cudaMemcpyDeviceToHost,r.stream));
        check(cudaMemcpyAsync(scores.data(),r.scores,scores.size()*sizeof(float),cudaMemcpyDeviceToHost,r.stream));
        check(cudaMemcpyAsync(full.data(),r.diagnostic,full.size()*sizeof(uint16_t),cudaMemcpyDeviceToHost,r.stream));
        check(cudaStreamSynchronize(r.stream));
        for(size_t slot=0;slot<count;++slot)
            for(size_t k=0;k<top;++k)
                require(ids[slot*top+k]==int(k) && scores[slot*top+k]==0.0f,
                        "draft top-16 global tie or score differs");
        for(uint16_t bits:full)
            require((bits & 0x7fffU)==0,"draft zero diagnostic logits differ");
    };
    verify_zero();
    for(uint16_t invalid : {uint16_t(0x7fc0),uint16_t(0x7f80)}) {
        activations[hidden]=invalid;
        upload();
        bool rejected=false;
        try { call(); } catch(const std::runtime_error&) { rejected=true; }
        require(rejected,"draft head accepted nonfinite logits");
        activations[hidden]=0;
        verify_zero();
    }
    std::cout << "draft Q6 top-16 global ties, full logits and nonfinite recovery PASS\n";
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--sanitizer"),
            "usage: test-qwen4-f009-head FEYD89_PACK [--sanitizer]");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    const sm120::Qwen4Head head(pack);
    const sm120::Qwen4TokenPolicy policy(pack);
    const size_t vocab = pack.vocab_size(), half = vocab / 2;
    sm120::Qwen4CpuGraph graph(pack, 1);
    sm120::Qwen4CudaHead lower(head, 0, 0, half), upper(head, 1, half, vocab - half);
    lower.set_public_ids(policy.public_ids);
    upper.set_public_ids(policy.public_ids);
    upper.enable_resident(lower);
    const size_t hidden = pack.hidden_size();
    check_draft_top16(lower,upper,hidden,vocab);
    if (argc == 3) {
        const DeviceResidual buffer(8 * 4 * hidden);
        std::vector<float> input(8 * 4 * hidden);
        for (size_t count : {2u, 8u}) {
            const auto view = buffer.upload(std::span(input).first(count * 4 * hidden));
            auto full = upper.evaluate_resident_batch(view, count, lower, false);
            auto best = upper.evaluate_resident_batch(view, count, lower, true);
            require(full.size() == count && best.size() == count && best[0].best,
                    "sanitizer batch output invalid");
        }
        input[4 * hidden] = std::numeric_limits<float>::infinity();
        bool rejected = false;
        try { (void)upper.evaluate_resident_batch(buffer.upload(input), 8, lower, true); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "sanitizer batch did not reject invalid residual");
        std::cout << "resident batch sanitizer cases PASS\n";
        return 0;
    }
    const DeviceResidual device_residual(4 * hidden);

    for (const uint64_t id : {2229, 5631, 1725, 56485}) {
        const auto residual = graph.step(id);
        const auto uploaded = device_residual.upload(residual);
        const auto expected = head.collapse(residual);
        const auto view = upper.collapse_device(uploaded);
        std::vector<float> activation(hidden);
        check(cudaEventSynchronize(static_cast<cudaEvent_t>(view.ready)));
        check(cudaMemcpy(activation.data(), view.data, activation.size() * sizeof(float), cudaMemcpyDeviceToHost));
        require(same_bits(activation, expected), "resident HC activation differs from F008");

        auto logits = lower.project(expected);
        const auto tail = upper.project(expected);
        logits.insert(logits.end(), tail.begin(), tail.end());
        const auto full = upper.evaluate_resident(uploaded, lower, false);
        require(same_bits(full.logits, logits), "resident Q6 logits differ from F008");

        const uint64_t token = policy.greedy(logits);
        const auto greedy = upper.evaluate_resident(uploaded, lower, true);
        require(greedy.best && greedy.best->id == token && greedy.best->logit == logits[token] &&
                greedy.logits.empty(), "resident greedy differs from F008");
        const auto eos = upper.evaluate_resident(uploaded, lower, true, std::span{&token, 1});
        require(eos.best && eos.best->id == token && same_bits(eos.logits, logits),
                "resident greedy EOS lost the final logits");
    }

    constexpr size_t batch_capacity = 8;
    const size_t width = 4 * hidden;
    const DeviceResidual device_batch(batch_capacity * width);
    std::vector<float> batch(batch_capacity * width);
    std::vector<std::vector<float>> reference;
    for (size_t t = 0; t < batch_capacity; ++t) {
        const auto residual = graph.step(std::array{2229u, 5631u, 1725u, 56485u}[t % 4]);
        std::ranges::copy(residual, batch.begin() + t * width);
        const auto activation = head.collapse(residual);
        auto logits = lower.project(activation);
        const auto tail = upper.project(activation);
        logits.insert(logits.end(), tail.begin(), tail.end());
        reference.push_back(std::move(logits));
    }
    for (size_t count = 1; count <= batch_capacity; ++count) {
        const size_t first = batch_capacity - count;
        const auto uploaded = device_batch.upload(std::span(batch).subspan(first * width));
        const auto full = upper.evaluate_resident_batch(uploaded, count, lower, false);
        const auto best = upper.evaluate_resident_batch(uploaded, count, lower, true);
        require(full.size() == count && best.size() == count, "resident head batch row count differs");
        for (size_t t = 0; t < count; ++t) {
            const auto& expected = reference[first + t];
            const auto token = size_t(policy.greedy(expected));
            require(!full[t].best && same_bits(full[t].logits, expected),
                    "resident batch Q6 logits differ from single-token projection");
            require(best[t].best && best[t].best->id == token &&
                    best[t].best->logit == expected[token] && best[t].logits.empty(),
                    "resident batch greedy differs from token policy");
        }
    }

    // Measure the head boundary including HC collapse, projection, copies and
    // required stream synchronization; these are not exclusive kernel times.
    for (size_t count : {1u, 2u, 4u, 8u}) {
        auto view = device_batch.upload(std::span(batch).first(count * width));
        auto serial = [&] {
            for (size_t i = 0; i < count; ++i)
                (void)upper.evaluate_resident({view.data + i * width, width, view.device, view.ready}, lower, false);
        };
        auto full = [&] { (void)upper.evaluate_resident_batch(view, count, lower, false); };
        auto compact = [&] { (void)upper.evaluate_resident_batch(view, count, lower, true); };
        serial(); full(); compact();
        auto measure = [](auto&& action) {
            auto start = std::chrono::steady_clock::now(); action();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        };
        for (int repeat = 0; repeat < 3; ++repeat) {
            double a, b, c;
            if (repeat % 2) { c=measure(compact); b=measure(full); a=measure(serial); }
            else { a=measure(serial); b=measure(full); c=measure(compact); }
            std::cout << "F023C2_HEAD,{\"m\":" << count << ",\"repeat\":" << repeat
                      << ",\"serial_ms\":" << a << ",\"full_ms\":" << b
                      << ",\"compact_ms\":" << c << "}\n";
        }
    }

    std::vector<float> zero(4 * hidden);
    const auto uploaded = device_residual.upload(zero);
    std::vector<bool> mask(vocab);
    mask[1] = mask[half + 1] = mask[half + 4] = true;
    lower.set_public_ids(mask);
    upper.set_public_ids(mask);
    auto tied = upper.evaluate_resident(uploaded, lower, true);
    require(tied.best && tied.best->id == 1 && tied.best->logit == 0.0f,
            "resident global tie did not choose the first public ID");
    std::vector<float> zero_batch(2 * width);
    auto batch_tie = upper.evaluate_resident_batch(device_batch.upload(zero_batch), 2, lower, true);
    for (const auto& row : batch_tie)
        require(row.best && row.best->id == 1 && row.best->logit == 0.0f,
                "batch global tie did not choose the first public ID");
    mask[1] = false;
    lower.set_public_ids(mask);
    tied = upper.evaluate_resident(uploaded, lower, true);
    require(tied.best && tied.best->id == half + 1, "resident shard tie used the wrong offset or mask");

    mask[half + 1] = mask[half + 4] = false;
    upper.set_public_ids(mask);
    bool empty_rejected = false;
    try {
        upper.evaluate_resident(uploaded, lower, true);
    } catch (const std::logic_error&) {
        empty_rejected = true;
    }
    require(empty_rejected, "resident greedy accepted empty public vocabulary");
    empty_rejected = false;
    try { upper.evaluate_resident_batch(device_batch.upload(zero_batch), 2, lower, true); }
    catch (const std::logic_error&) { empty_rejected = true; }
    require(empty_rejected, "batch greedy accepted empty public vocabulary");

    zero.front() = std::numeric_limits<float>::quiet_NaN();
    for (const bool greedy : {false, true}) {
        bool invalid_rejected = false;
        try {
            upper.evaluate_resident(device_residual.upload(zero), lower, greedy);
        } catch (const std::runtime_error& error) {
            invalid_rejected = std::string_view(error.what()) == "invalid Qwen4 head residual";
        }
        require(invalid_rejected, "resident head failed to reject nonfinite residual");
    }
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        zero_batch[width] = invalid;
        bool rejected = false;
        try { upper.evaluate_resident_batch(device_batch.upload(zero_batch), 2, lower, false); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "batch head accepted nonfinite residual");
    }
    std::cout << "resident HC bits, Q6 logits, masks, ties, EOS and invalid residual PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
