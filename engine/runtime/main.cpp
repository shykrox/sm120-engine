#include "qwen.hpp"
#include "../model_formats/model.hpp"
#ifdef SM120_ENABLE_CUDA
#include "../backends/cuda_projection.hpp"
#include "../backends/nvfp4_projection.hpp"
#endif
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string_view>

static size_t natural(std::string_view s) {
    size_t n;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (error != std::errc{} || end != s.data() + s.size()) throw std::runtime_error("Invalid integer");
    return n;
}

static std::vector<size_t> parse_ids(std::string_view s) {
    std::vector<size_t> ids;
    for (;;) {
        auto comma = s.find(',');
        ids.push_back(natural(s.substr(0, comma)));
        if (comma == s.npos) return ids;
        s.remove_prefix(comma+1);
    }
}

template<class T> void array(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error(
        "Usage: sm120-run MODEL --ids ID[,ID...] [--generate N] [--seed N] [--temperature T] [--logits] [--forced-prefill N] [--json] [--nvfp4 [--packed DIR] [--modelopt [--cuda-head] | --fouroversix]]");
    std::vector<size_t> ids, generated;
    std::filesystem::path packed_directory;
    std::string accumulator_probe;
    size_t count = 1, seed = 0, trace_prefill = 0;
    double temperature = 0;
    bool logits = false, cuda = false, fp4 = false, fp32_head = false, timings = false, modelopt = false;
    bool cuda_head = false, fouroversix = false, trace_projections = false;
    for (int i = 2; i < argc; ++i) {
        std::string_view flag(argv[i]);
        if (flag == "--json") continue;
        if (flag == "--cuda-head") { cuda_head = true; continue; }
        if (flag == "--fp32-head") { fp32_head = true; continue; }
        if (flag == "--modelopt") { modelopt = true; continue; }
        if (flag == "--fouroversix") { fouroversix = true; continue; }
        if (flag == "--nvfp4") { fp4 = true; continue; }
        if (flag == "--cuda") { cuda = true; continue; }
        if (flag == "--timings") { timings = true; continue; }
        if (flag == "--logits") { logits = true; continue; }
        if (++i == argc) throw std::runtime_error("Missing option value");
        if (flag == "--packed") packed_directory = argv[i];
        else if (flag == "--ids") ids = parse_ids(argv[i]);
        else if (flag == "--p42-trace-prefill" || flag == "--forced-prefill") {
            if (trace_prefill) throw std::runtime_error("Only one forced prefill boundary is allowed");
            trace_prefill = natural(argv[i]);
            trace_projections = flag == "--p42-trace-prefill";
            if (!trace_prefill) throw std::runtime_error("Invalid forced prefill length");
        }
        else if (flag == "--p42-accumulator-probe") accumulator_probe = argv[i];
        else if (flag == "--generate") count = natural(argv[i]);
        else if (flag == "--seed") seed = natural(argv[i]);
        else if (flag == "--temperature") {
            size_t end;
            temperature = std::stod(argv[i], &end);
            if (end != std::string_view(argv[i]).size() || temperature < 0 || !std::isfinite(temperature))
                throw std::runtime_error("Invalid temperature");
        } else throw std::runtime_error("Unknown option");
    }
    if (ids.empty() || ids.size() > 40960 || count > 40960 - ids.size())
        throw std::runtime_error("Invalid prompt or generation length");
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
    const auto start = Clock::now();
    if (cuda_head && (!modelopt || fp32_head))
        throw std::runtime_error("--cuda-head requires --modelopt and conflicts with --fp32-head");
    if (fouroversix && (!fp4 || modelopt))
        throw std::runtime_error("--fouroversix requires dynamic NVFP4 activations");
    if (modelopt && (!fp4 || packed_directory.empty() ||
                     !std::filesystem::equivalent(argv[1], packed_directory)))
        throw std::runtime_error("--modelopt requires --nvfp4 and --packed with the same model directory");
    if (trace_prefill && (trace_prefill > ids.size() || count || !logits))
        throw std::runtime_error("Forced prefill requires --generate 0, --logits and a valid boundary");
    if (trace_projections && !modelopt)
        throw std::runtime_error("--p42-trace-prefill requires ModelOpt");
    if (!accumulator_probe.empty() && !trace_projections)
        throw std::runtime_error("--p42-accumulator-probe requires --p42-trace-prefill");
    sm120::Model model{std::filesystem::path(argv[1])};
    const auto config = sm120::Config::read(model);
    if (ids.size() + count > config.context) throw std::runtime_error("Context exhausted");
    if (!packed_directory.empty() && !fp4) throw std::runtime_error("--packed requires --nvfp4");
    sm120::Projection projection = sm120::linear;
    sm120::PackedProjection packed = nullptr;
    sm120::Projection head = (fp32_head || modelopt) ? sm120::linear : nullptr;
#ifdef SM120_ENABLE_CUDA
    if (cuda && fp4) throw std::runtime_error("Choose one GPU backend");
    struct CudaScope {
        bool cuda = false, fp4 = false;
        ~CudaScope() {
            if (cuda) sm120::cuda_select(false);
            if (fp4) sm120::nvfp4_select(false);
        }
    } cuda_scope;
    if (cuda || cuda_head) {
        sm120::cuda_select(true, cuda_head ? 1 : 2);
        cuda_scope.cuda = true;
        if (cuda_head) head = sm120::cuda_linear;
        else projection = sm120::cuda_linear;
    }
    if (fp4) {
        sm120::nvfp4_select(true, fouroversix);
        cuda_scope.fp4 = true;
        projection = sm120::nvfp4_linear;
    }
    if (!packed_directory.empty()) {
        sm120::nvfp4_use_packed(packed_directory, modelopt);
        packed = sm120::nvfp4_packed_linear;
    }
#else
    if (cuda || fp4) throw std::runtime_error("CUDA backend unavailable in this binary");
#endif
    if (fp32_head && !fp4) throw std::runtime_error("--fp32-head requires --nvfp4");
    sm120::Qwen runtime(model, ids.size()+count, projection, head, packed);
    const auto loaded = Clock::now();
    sm120::Vector scores;
    std::vector<sm120::Vector> trace;
    for (size_t i = 0; i < ids.size(); ++i) {
#ifdef SM120_ENABLE_CUDA
        if (trace_projections) sm120::nvfp4_trace_position(i, ids[i], accumulator_probe);
#endif
        scores = runtime.step(ids[i], trace_prefill ? i+1 >= trace_prefill : i+1 == ids.size());
        if (trace_prefill && i+1 >= trace_prefill) trace.push_back(scores);
    }
    const auto prefilled = Clock::now();
    auto first_token_time = prefilled;
    std::vector<double> intervals;
    if (logits && !trace_prefill) trace.push_back(scores);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < count; ++i) {
        auto best = std::max_element(scores.begin(), scores.end());
        size_t token = best - scores.begin();
        if (temperature > 0) {
            std::vector<double> p;
            p.reserve(scores.size());
            for (float s : scores) p.push_back(std::exp((double(s)-*best)/temperature));
            token = std::discrete_distribution<size_t>(p.begin(), p.end())(rng);
        }
        generated.push_back(token);
        const auto emitted = Clock::now();
        if (i == 0) first_token_time = emitted;
        if (token == model.number("eos_token_id", -1) ||
            (config.vocab == 151936 && token == 151643) || i+1 == count) break;
        scores = runtime.step(token);
        intervals.push_back(ms(emitted, Clock::now()));
        if (logits) trace.push_back(scores);
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << "{\"generated_ids\":";
    array(std::cout, generated);
    if (modelopt)
        std::cout << ",\"weights\":\"sm120-p42\",\"kv\":\"fp32\",\"head\":\""
                  << (cuda_head ? "bf16-fp32-cuda" : "bf16-fp32-reference") << '"';
    if (trace_prefill) {
        std::cout << ",\"prefill_tokens\":" << trace_prefill << ",\"input_ids\":";
        array(std::cout, ids);
    }
    if (logits) {
        std::cout << ",\"prefill_logits\":";
        array(std::cout, trace.front());
        std::cout << ",\"decode_logits\":[";
        for (size_t i = 1; i < trace.size(); ++i) {
            if (i > 1) std::cout << ',';
            array(std::cout, trace[i]);
        }
        std::cout << ']';
    }
    if (timings) {
        std::cout << ",\"load_ms\":" << ms(start, loaded)
                  << ",\"prefill_ms\":" << ms(loaded, prefilled)
                  << ",\"first_token_ms\":" << ms(start, first_token_time)
                  << ",\"decode_step_ms\":";
        array(std::cout, intervals);
    }
    std::cout << "}\n";
} catch (const std::exception& e) {
    std::cerr << "sm120-run: " << e.what() << '\n';
    return 1;
}
