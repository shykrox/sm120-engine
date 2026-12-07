#include "../backends/qwen4_head_cuda.hpp"
#include "../runtime/qwen4_head.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t slots = 7;
constexpr size_t hidden = 2048;
constexpr size_t vocabulary = 248320;
constexpr size_t top_k = 16;

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4);

std::vector<float> read_activations(const std::filesystem::path& path) {
    std::array<uint16_t, slots * hidden> words{};
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(words.data()), sizeof(words)) ||
        input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("expected 7 x 2048 little-endian BF16 values in " + path.string());

    std::vector<float> values;
    values.reserve(words.size());
    for (uint16_t word : words) {
        const float value = std::bit_cast<float>(uint32_t(word) << 16);
        if (!std::isfinite(value))
            throw std::runtime_error("non-finite BF16 activation in " + path.string());
        values.push_back(value);
    }
    return values;
}

std::vector<float> project(std::span<const float> input, sm120::Qwen4CudaHead& lower, sm120::Qwen4CudaHead& upper) {
    std::vector<float> logits;
    logits.reserve(slots * vocabulary);
    for (size_t slot = 0; slot < slots; ++slot) {
        const auto row = input.subspan(slot * hidden, hidden);
        const auto first = lower.project(row), second = upper.project(row);
        if (first.size() != vocabulary / 2 || second.size() != vocabulary - vocabulary / 2)
            throw std::runtime_error("unexpected Q6 vocabulary shard size");
        logits.insert(logits.end(), first.begin(), first.end());
        logits.insert(logits.end(), second.begin(), second.end());
    }
    return logits;
}

struct Error {
    double sum_squared = 0;
    double sum_reference_squared = 0;
    double max_abs = 0;
    size_t different_bits = 0;
    size_t count = 0;

    void add(float reference, float value) {
        if (!std::isfinite(reference) || !std::isfinite(value))
            throw std::runtime_error("non-finite Q6 logit");
        const double difference = double(value) - reference;
        sum_squared += difference * difference;
        sum_reference_squared += double(reference) * reference;
        max_abs = std::max(max_abs, std::abs(difference));
        different_bits += std::bit_cast<uint32_t>(reference) != std::bit_cast<uint32_t>(value);
        ++count;
    }

    void write(std::ostream& out) const {
        out << "{\"relative_l2\":";
        if (sum_reference_squared > 0) out << std::sqrt(sum_squared / sum_reference_squared);
        else out << "null";
        out << ",\"rms\":" << std::sqrt(sum_squared / count) << ",\"max_abs\":" << max_abs
            << ",\"different_bits\":" << different_bits << ",\"count\":" << count << '}';
    }
};

std::array<size_t, top_k> top_ids(std::span<const float> logits) {
    std::vector<size_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), size_t{0});
    std::array<size_t, top_k> best{};
    std::partial_sort_copy(ids.begin(), ids.end(), best.begin(), best.end(), [&](size_t left, size_t right) {
        return logits[left] == logits[right] ? left < right : logits[left] > logits[right];
    });
    return best;
}

void write_top(std::ostream& out, const std::array<size_t, top_k>& ids, std::span<const float> logits) {
    out << '[';
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out << ',';
        const auto id = ids[i];
        out << "{\"id\":" << id << ",\"logit\":" << logits[id] << '}';
    }
    out << ']';
}

std::string report(std::span<const float> basalt, std::span<const float> sm120) {
    Error full;
    size_t matching_argmax = 0, matching_ordered_top16 = 0;
    std::ostringstream out;
    out << std::boolalpha << std::setprecision(17)
        << "{\"shape\":[" << slots << ',' << vocabulary << "],\"hidden\":" << hidden
        << ",\"logit_format\":\"bf16_rounded_in_little_endian_float32\",\"reference\":\"basalt_inputs\""
        << ",\"scope\":\"common_feyd89_q6_vocabulary_projection\",\"rows\":[\n";

    for (size_t slot = 0; slot < slots; ++slot) {
        const auto first = basalt.subspan(slot * vocabulary, vocabulary);
        const auto second = sm120.subspan(slot * vocabulary, vocabulary);
        Error row;
        for (size_t token = 0; token < vocabulary; ++token) {
            row.add(first[token], second[token]);
            full.add(first[token], second[token]);
        }

        const auto first_top = top_ids(first), second_top = top_ids(second);
        const bool same_argmax = first_top.front() == second_top.front();
        const bool same_order = first_top == second_top;
        matching_argmax += same_argmax;
        matching_ordered_top16 += same_order;
        const auto overlap = std::count_if(first_top.begin(), first_top.end(), [&](size_t id) {
            return std::find(second_top.begin(), second_top.end(), id) != second_top.end();
        });

        if (slot) out << ",\n";
        out << "{\"slot\":" << slot << ",\"argmax_match\":" << same_argmax
            << ",\"basalt_argmax_id\":" << first_top.front() << ",\"sm120_argmax_id\":" << second_top.front()
            << ",\"top16_overlap\":" << overlap << ",\"ordered_top16_match\":" << same_order
            << ",\"metrics\":";
        row.write(out);
        out << ",\"basalt_top16\":";
        write_top(out, first_top, first);
        out << ",\"sm120_top16\":";
        write_top(out, second_top, second);
        out << '}';
    }
    out << "\n],\"matching_argmax_rows\":" << matching_argmax << ",\"matching_ordered_top16_rows\":"
        << matching_ordered_top16 << ",\"metrics\":";
    full.write(out);
    out << "}\n";
    return out.str();
}

void write_file(const std::filesystem::path& path, const char* data, std::streamsize size) {
    std::ofstream output(path, std::ios::binary);
    output.write(data, size);
    output.close();
    if (!output) throw std::runtime_error("write failed for " + path.string());
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: " << argv[0] << " FEYD89_PACK BASALT_NORM.bf16 SM120_NORM.bf16 NEW_OUTPUT_DIR\n";
        return 2;
    }
    try {
        const auto basalt_activations = read_activations(argv[2]), sm120_activations = read_activations(argv[3]);
        const std::filesystem::path output = argv[4];
        if (std::filesystem::exists(std::filesystem::symlink_status(output)))
            throw std::runtime_error("output directory already exists: " + output.string());

        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const sm120::Qwen4Head head(pack);
        const auto shape = head.projection();
        if (shape.rows != vocabulary || shape.columns != hidden)
            throw std::runtime_error("unexpected Feyd89 Q6 output head shape");
        sm120::Qwen4CudaHead lower(head, 0, 0, vocabulary / 2), upper(head, 1, vocabulary / 2, vocabulary - vocabulary / 2);

        const auto basalt_logits = project(basalt_activations, lower, upper);
        const auto sm120_logits = project(sm120_activations, lower, upper);
        const auto metrics = report(basalt_logits, sm120_logits);
        if (!std::filesystem::create_directory(output))
            throw std::runtime_error("output directory already exists: " + output.string());
        write_file(output / "basalt_logits.f32", reinterpret_cast<const char*>(basalt_logits.data()),
                   basalt_logits.size() * sizeof(float));
        write_file(output / "sm120_logits.f32", reinterpret_cast<const char*>(sm120_logits.data()),
                   sm120_logits.size() * sizeof(float));
        write_file(output / "metrics.json", metrics.data(), metrics.size());
        std::cout << metrics;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
