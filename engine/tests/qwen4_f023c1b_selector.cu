#include "../resident/dflash2.cuh"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>
#include <vector>

namespace {

namespace precision = sm120::resident::dflash2;
namespace basalt_kernels = basalt::kernels;
using sm120::resident::BF16;
constexpr int slots = 7, top_k = 16, rank = 256, vocabulary = 248320;
constexpr int warp = sm120::resident::warp;
static_assert(std::endian::native == std::endian::little && sizeof(BF16) == 2 && sizeof(int) == 4);

template <typename T>
void read(std::ifstream& file, T* data, size_t count) {
    if (!file.read(reinterpret_cast<char*>(data), count * sizeof(T)))
        throw std::runtime_error("truncated selector input");
}

template <typename T>
std::vector<T> load(const std::filesystem::path& path, size_t count) {
    if (std::filesystem::file_size(path) != count * sizeof(T))
        throw std::runtime_error("unexpected selector input size: " + path.string());
    std::vector<T> values(count);
    std::ifstream input(path, std::ios::binary);
    read(input, values.data(), values.size());
    return values;
}

class Codebooks {
    std::ifstream pack_;
    size_t tensor_base_ = 0;
    size_t tensor_bytes_ = 0;
    sm120::detail::Json tensors_;

    void seek(size_t offset) {
        if (offset > size_t(std::numeric_limits<std::streamoff>::max()) || !pack_.seekg(offset))
            throw std::runtime_error("cannot seek to selector tensor");
    }

public:
    explicit Codebooks(const std::filesystem::path& path) : pack_(path, std::ios::binary) {
        const auto pack_bytes = std::filesystem::file_size(path);
        std::array<char, 64> header{};
        read(pack_, header.data(), header.size());
        uint32_t version = 0, count = 0;
        std::memcpy(&version, header.data() + 8, sizeof(version));
        std::memcpy(&count, header.data() + 12, sizeof(count));
        if (std::memcmp(header.data(), "BASALTMF", 8) || version != 2 || count > (65536 - 64) / 128)
            throw std::runtime_error("invalid Basalt pack header");

        uint64_t offset = 0, length = 0;
        int matches = 0;
        for (uint32_t i = 0; i < count; ++i) {
            std::array<char, 128> entry{};
            read(pack_, entry.data(), entry.size());
            if (std::string_view(entry.data(), 8) != std::string_view("dflash2\0", 8)) continue;
            ++matches;
            std::memcpy(&offset, entry.data() + 64, sizeof(offset));
            std::memcpy(&length, entry.data() + 72, sizeof(length));
        }
        if (matches != 1 || offset > pack_bytes || length < 8 || length > pack_bytes - offset)
            throw std::runtime_error("invalid Basalt draft section");
        seek(offset);
        uint64_t header_bytes = 0;
        read(pack_, &header_bytes, 1);
        if (header_bytes > 100'000'000 || header_bytes > length - 8)
            throw std::runtime_error("invalid draft Safetensors header");
        std::string text(header_bytes, '\0');
        read(pack_, text.data(), text.size());
        tensors_ = sm120::detail::parse(text);
        tensor_base_ = offset + 8 + header_bytes;
        tensor_bytes_ = length - 8 - header_bytes;
    }

    std::vector<BF16> rows(const char* name, const std::vector<int>& ids) {
        const auto& tensor = tensors_.at(name);
        const auto& shape = tensor.at("shape").list;
        const auto& offsets = tensor.at("data_offsets").list;
        if (tensor.at("dtype").str() != "BF16" || shape.size() != 2 ||
            shape[0].integer() != vocabulary || shape[1].integer() != rank || offsets.size() != 2)
            throw std::runtime_error(std::string("invalid selector codebook: ") + name);
        const size_t start = offsets[0].integer(), end = offsets[1].integer();
        constexpr size_t row_bytes = rank * sizeof(BF16);
        if (start % sizeof(BF16) || end > tensor_bytes_ || end < start || end - start != vocabulary * row_bytes)
            throw std::runtime_error("invalid selector codebook offsets");
        std::vector<BF16> selected(ids.size() * rank);
        for (size_t i = 0; i < ids.size(); ++i) {
            seek(tensor_base_ + start + size_t(ids[i]) * row_bytes);
            read(pack_, selected.data() + i * rank, rank);
        }
        for (const BF16 value : selected) {
            if (!std::isfinite(__bfloat162float(value))) throw std::runtime_error("non-finite codebook value");
        }
        return selected;
    }
};

template <typename T>
class Device {
    T* pointer_ = nullptr;
    size_t count_;

public:
    explicit Device(size_t count) : count_(count) {
        precision::check(cudaMalloc(&pointer_, count * sizeof(T)), "allocate selector buffer");
    }
    explicit Device(const std::vector<T>& values) : Device(values.size()) {
        precision::check(cudaMemcpy(pointer_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "upload selector input");
    }
    ~Device() { cudaFree(pointer_); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    T* get() const { return pointer_; }
    std::vector<T> download() const {
        std::vector<T> output(count_);
        precision::check(cudaMemcpy(output.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download selector result");
        return output;
    }
};

std::vector<int> cpu_candidates(const std::vector<float>& logits) {
    std::vector<int> selected(slots * top_k), ids(vocabulary);
    std::iota(ids.begin(), ids.end(), 0);
    for (int slot = 0; slot < slots; ++slot) {
        const auto* row = logits.data() + slot * vocabulary;
        const auto result = selected.begin() + slot * top_k;
        std::partial_sort_copy(ids.begin(), ids.end(), result, result + top_k, [&](int left, int right) {
            return row[left] == row[right] ? left < right : row[left] > row[right];
        });
    }
    return selected;
}

void require_id(int id) {
    if (id < 0 || id >= vocabulary) throw std::runtime_error("invalid selector vocabulary ID");
}

template <typename Range>
void print_values(const Range& values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}

void run(const std::filesystem::path& pack, const std::filesystem::path& trace,
         const std::filesystem::path& logits_path, int anchor, bool validate_only) {
    require_id(anchor);
    const auto logits = load<float>(logits_path, size_t(slots) * vocabulary);
    const auto hidden = load<float>(trace / "selector_hidden.f32", slots * rank);
    const auto expected = load<int>(trace / "proposals.i32", slots);
    const auto basalt_confidence = load<float>(trace / "confidences.f32", slots);
    if (!std::all_of(basalt_confidence.begin(), basalt_confidence.end(), [](float value) {
            return std::isfinite(value) && value >= 0.0f && value <= 1.0f;
        }))
        throw std::runtime_error("invalid Basalt confidence");
    std::vector<BF16> rounded_logits;
    rounded_logits.reserve(logits.size());
    for (float value : logits) {
        const auto rounded = __float2bfloat16_rn(value);
        if (!std::isfinite(value) || __bfloat162float(rounded) != value)
            throw std::runtime_error("expected finite common Q6 logits already rounded to BF16");
        rounded_logits.push_back(rounded);
    }
    if (!std::all_of(hidden.begin(), hidden.end(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("non-finite selector projection");
    const auto candidates = cpu_candidates(logits);
    std::array<size_t, slots> chosen_indices{};
    for (int slot = 0; slot < slots; ++slot) {
        require_id(expected[slot]);
        const auto start = candidates.begin() + slot * top_k;
        const auto chosen = std::find(start, start + top_k, expected[slot]);
        if (chosen == start + top_k)
            throw std::runtime_error("Basalt proposal is outside the common Q6 top-16");
        chosen_indices[slot] = chosen - start;
    }

    auto active_ids = candidates;
    active_ids.push_back(anchor);
    std::sort(active_ids.begin(), active_ids.end());
    active_ids.erase(std::unique(active_ids.begin(), active_ids.end()), active_ids.end());
    const auto remap = [&](int id) { return int(std::lower_bound(active_ids.begin(), active_ids.end(), id) - active_ids.begin()); };
    Codebooks codebooks(pack);
    const auto predecessor = codebooks.rows("candidate_selector.predecessor_codebook", active_ids);
    const auto successor = codebooks.rows("candidate_selector.successor_codebook", active_ids);
    if (validate_only) {
        std::cout << "{\"validated_only\":true,\"codebook_rows_each\":" << active_ids.size() << ",\"basalt_proposals\":";
        print_values(expected);
        std::cout << "}\n";
        return;
    }

    const Device<BF16> logits_bf16(rounded_logits), before(predecessor), after(successor);
    const Device<float> logits_f32(logits), features(hidden);
    constexpr int tiles = (vocabulary + precision::candidate_tile_size - 1) / precision::candidate_tile_size;
    const Device<int> tile_ids(slots * tiles * top_k), top_ids(slots * top_k), predictions(slots);
    const Device<float> unary(slots * top_k);
    precision::top_candidate_tiles<<<dim3(tiles, slots), sm120::resident::block>>>(
        logits_bf16.get(), tile_ids.get(), vocabulary, top_k);
    precision::top_candidates<true><<<slots, sm120::resident::block>>>(
        logits_bf16.get(), top_ids.get(), unary.get(), vocabulary, top_k, tile_ids.get(), tiles * top_k);
    precision::check(cudaGetLastError(), "launch native SM120 top-16");
    if (top_ids.download() != candidates) throw std::runtime_error("native SM120 top-16 differs from fixture ranking");

    const Device<int32_t> pick_ids{std::vector<int32_t>(slots, -1)};
    const Device<float> lp_rows(slots * basalt_kernels::kLogprobStride);
    const Device<float> lp_scratch(basalt_kernels::row_logprobs_scratch_floats(slots, vocabulary));
    basalt_kernels::row_logprobs(logits_f32.get(), slots, vocabulary, pick_ids.get(), top_k,
                                lp_rows.get(), lp_scratch.get(), nullptr);
    precision::check(cudaGetLastError(), "launch native Basalt log probabilities");
    const auto lp = lp_rows.download();
    std::vector<float> normalized(slots * top_k);
    std::vector<int> local_ids(slots * top_k);
    for (int slot = 0; slot < slots; ++slot) {
        for (int k = 0; k < top_k; ++k) {
            const auto offset = slot * basalt_kernels::kLogprobStride + 2 + 2 * k;
            const auto index = slot * top_k + k;
            if (std::bit_cast<int>(lp[offset]) != candidates[index] || !std::isfinite(lp[offset + 1]))
                throw std::runtime_error("native Basalt top-16 differs from native SM120 top-16");
            local_ids[index] = remap(candidates[index]);
            normalized[index] = lp[offset + 1];
        }
    }

    const Device<int> compact_candidates(local_ids);
    const Device<float> log_probabilities(normalized);
    const auto select = [&](const Device<float>& scores) {
        precision::select_path_float<<<1, top_k * warp>>>(features.get(), before.get(), after.get(),
            compact_candidates.get(), scores.get(), predictions.get(), remap(anchor), rank, top_k, slots);
        precision::check(cudaGetLastError(), "launch native SM120 selector");
        auto ids = predictions.download();
        for (int& id : ids) id = active_ids.at(id);
        return ids;
    };
    const auto raw = select(unary), norm = select(log_probabilities);
    const Device<float> outgoing(top_k);
    const auto confidence = [&](const Device<float>& scores) {
        std::array<double, slots> probabilities{};
        int previous = anchor;
        for (int slot = 0; slot < slots; ++slot) {
            precision::outgoing_scores_float<<<1, top_k * warp>>>(features.get(), before.get(), after.get(),
                compact_candidates.get(), scores.get(), outgoing.get(), remap(previous), rank, top_k, slot);
            precision::check(cudaGetLastError(), "launch native SM120 conditional candidate scores");
            const auto conditional = outgoing.download();
            if (!std::all_of(conditional.begin(), conditional.end(), [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("non-finite conditional selector score");
            const double maximum = *std::max_element(conditional.begin(), conditional.end());
            double sum = 0.0;
            for (float value : conditional) sum += std::exp(double(value) - maximum);
            const double log_normalizer = maximum + std::log(sum);
            probabilities[slot] = std::exp(double(conditional[chosen_indices[slot]]) - log_normalizer);
            previous = expected[slot];
        }
        return probabilities;
    };
    const auto raw_confidence = confidence(unary), norm_confidence = confidence(log_probabilities);
    const auto max_abs = [&](const std::array<double, slots>& actual) {
        double maximum = 0.0;
        for (int slot = 0; slot < slots; ++slot)
            maximum = std::max(maximum, std::abs(actual[slot] - basalt_confidence[slot]));
        return maximum;
    };
    std::cout << std::boolalpha << std::setprecision(17)
              << "{\"anchor\":" << anchor << ",\"codebook_rows_each\":" << active_ids.size()
              << ",\"top16_ids_exact\":true,\"basalt_proposals\":";
    print_values(expected);
    std::cout << ",\"sm120_raw_logit_proposals\":";
    print_values(raw);
    std::cout << ",\"sm120_basalt_logprob_proposals\":";
    print_values(norm);
    std::cout << ",\"raw_logits_match\":" << (raw == expected)
              << ",\"basalt_logprobs_match\":" << (norm == expected)
              << ",\"confidences_conditioned_on\":\"basalt_proposals\",\"basalt_confidences\":";
    print_values(basalt_confidence);
    std::cout << ",\"sm120_raw_logit_confidences\":";
    print_values(raw_confidence);
    std::cout << ",\"sm120_basalt_logprob_confidences\":";
    print_values(norm_confidence);
    std::cout << ",\"raw_logit_confidence_max_abs\":" << max_abs(raw_confidence)
              << ",\"basalt_logprob_confidence_max_abs\":" << max_abs(norm_confidence) << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    const bool validate_only = argc == 6 && std::string_view(argv[5]) == "--validate-only";
    if (argc != 5 && !validate_only) {
        std::cerr << "usage: " << argv[0] << " DRAFT_PACK BASALT_TRACE BASALT_LOGITS.f32 ANCHOR [--validate-only]\n";
        return 2;
    }
    try {
        int anchor = -1;
        const std::string_view encoded(argv[4]);
        const auto [end, error] = std::from_chars(encoded.begin(), encoded.end(), anchor);
        if (end != encoded.end() || error != std::errc{}) throw std::runtime_error("invalid anchor ID");
        run(argv[1], argv[2], argv[3], anchor, validate_only);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
