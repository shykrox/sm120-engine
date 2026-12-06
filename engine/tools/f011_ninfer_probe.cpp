#include "../model_formats/f011_ninfer_index.hpp"
#include "../model_formats/qwen4_weights.hpp"

#include <charconv>
#include <iostream>

namespace {
using Size = sm120::F011NinferIndex::Size;
using View = sm120::F011NinferIndex::View;
using Json = sm120::detail::Json;
using Extent = std::pair<Size, Size>;

Size add(Size a, Size b) {
    if (b > std::numeric_limits<Size>::max() - a)
        throw std::runtime_error("reference addition overflow");
    return a + b;
}

Size multiply(Size a, Size b) {
    if (a && b > std::numeric_limits<Size>::max() / a)
        throw std::runtime_error("reference multiplication overflow");
    return a * b;
}

Size align(Size value, Size multiple) {
    return add(value, (multiple - value % multiple) % multiple);
}

Size number(std::string_view text) {
    Size result{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::runtime_error("expected unsigned window offset or count");
    return result;
}

std::map<std::string, Extent> reference_planes(const Json& tensor, const View& view) {
    const auto format = tensor.at("format").str(), layout = tensor.at("layout").str();
    if (layout == "contiguous_le_v1" && (format == "bf16" || format == "fp32")) {
        const Size word = format == "bf16" ? 2 : 4;
        return {{"data", {multiply(view.first, word), multiply(view.end - view.first, word)}}};
    }
    const auto& shape = tensor.at("shape").list;
    if (shape.size() != 2)
        throw std::runtime_error("expected rank-two reference tensor");
    const Size rows = shape[0].integer(), width = shape[1].integer();
    if (!width || view.first % width || view.end % width)
        throw std::runtime_error("invalid reference row boundary");
    const Size row = view.first / width, count = (view.end - view.first) / width;
    auto extent = [&](Size base, Size stride) -> Extent {
        return {add(base, multiply(row, stride)), multiply(count, stride)};
    };
    if (layout == "block_scale_k16_m128x4_v1" && format == "nvfp4") {
        const auto field = tensor.fields.find("divisors");
        const Size divisors = field == tensor.fields.end() ? 1 : field->second.integer();
        if (!divisors || rows % divisors || !rows || width % 64)
            throw std::runtime_error("invalid reference NVFP4 geometry");
        const Size rows_per_divisor = rows / divisors;
        if (row % rows_per_divisor || count % rows_per_divisor || rows_per_divisor % 128)
            throw std::runtime_error("invalid reference NVFP4 tile or divisor boundary");
        const Size scales = align(multiply(rows, width / 2), 256);
        const Size factors = add(scales, multiply(rows, width / 16));
        return {{"codes", extent(0, width / 2)}, {"scales", extent(scales, width / 16)},
                {"divisors", {add(factors, multiply(row / rows_per_divisor, 4)),
                              multiply(count / rows_per_divisor, 4)}}};
    }
    if (layout == "row_scale_v1" && format == "fp8_e4m3fn_row_bf16")
        return {{"codes", extent(0, width)}, {"scales", extent(align(multiply(rows, width), 256), 2)}};
    if (layout == "row_split_k128_v1") {
        const Size padded = align(width, 128);
        if (format == "q8_g32_fp16")
            return {{"codes", extent(0, padded)}, {"scales", extent(align(multiply(rows, padded), 256), padded / 16)}};
        if (format == "q6_g64_fp16") {
            const Size high = align(multiply(rows, padded / 2), 256);
            const Size scales = add(high, align(multiply(rows, padded / 4), 256));
            return {{"low_codes", extent(0, padded / 2)}, {"high_codes", extent(high, padded / 4)},
                    {"scales", extent(scales, padded / 32)}};
        }
    }
    throw std::runtime_error("unsupported reference format or layout");
}

const Json& verify_view(sm120::Qwen4Weights& pack, const std::string& binding_name, const View& view) {
    const auto& binding = pack.binding(binding_name);
    const Json* part = &binding;
    if (!binding.fields.contains("object")) {
        const auto& parts = binding.at("parts");
        if (parts.type != Json::array || parts.list.size() != 1)
            throw std::runtime_error("expected one reference binding part");
        part = &parts.list.front();
    }
    const auto& tensor = pack.tensor(part->at("object").str());
    if (part->at("object").str() != view.object || tensor.at("offset").integer() != view.object_offset ||
        tensor.at("bytes").integer() != view.object_bytes)
        throw std::runtime_error("index object differs from F009 reference");
    Size first = 0, end = 1;
    for (const auto& dimension : tensor.at("shape").list)
        end = multiply(end, dimension.integer());
    if (const auto range = part->fields.find("range"); range != part->fields.end()) {
        const auto& values = range->second.list;
        if (values.size() != 2 || values[1].integer() > end)
            throw std::runtime_error("invalid reference binding range");
        first = values[0].integer();
        end = values[1].integer();
    }
    if (first != view.first || end != view.end)
        throw std::runtime_error("index elements differ from F009 reference");
    const auto expected = reference_planes(tensor, view);
    if (expected.size() != view.planes.size())
        throw std::runtime_error("index planes differ from F009 reference");
    for (const auto& [name, extent] : expected) {
        const auto& plane = view.planes.at(name);
        if (Extent{plane.offset, plane.bytes} != extent)
            throw std::runtime_error("index plane bounds differ from F009 reference");
    }
    return tensor;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 7) {
        std::cerr << "usage: sm120-f011-ninfer-probe PACK INDEX BINDING PLANE [FIRST COUNT]\n";
        return 2;
    }
    try {
        sm120::F011NinferIndex index(argv[2], argv[1]);
        if (std::string_view(argv[3]) == "--profile") {
            sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
            const auto depth = number(argv[4]);
            if (depth != pack.configuration().at("num_hidden_layers").integer())
                throw std::runtime_error("profile depth differs from checkpoint");
            auto ranks = index.f009_placement(depth, pack.vocab_size());
            std::vector<size_t> owner(depth, 2);
            for (size_t rank = 0; rank < ranks.size(); ++rank)
                for (const auto layer : ranks[rank])
                    owner[layer] = rank;
            for (size_t layer = 0; layer < depth; ++layer)
                std::cout << (layer ? "," : "") << owner[layer];
            std::cout << '\n';
            return 0;
        }
        const std::string binding_name = argv[3];
        const auto view = index.find_view(binding_name);
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const auto& reference = verify_view(pack, binding_name, view);
        const std::string plane_name = argv[4];
        std::vector<std::string> planes{plane_name};
        if (plane_name == "projection") {
            if (argc != 5 || reference.at("format").str() != "nvfp4")
                throw std::runtime_error("projection requires an entire NVFP4 view");
            planes = {"codes", "scales", "divisors"};
        }
        std::vector<unsigned char> verified;
        for (const auto& name : planes) {
            const auto& plane = view.planes.at(name);
            const Size first = argc == 7 ? number(argv[5]) : 0;
            const Size count = argc == 7 ? number(argv[6]) : plane.bytes;
            if (count > 8 * 1024 * 1024 - verified.size())
                throw std::runtime_error("probe output exceeds 8 MiB bound");
            auto indexed = index.read_window(plane, first, count);
            if (indexed != pack.tensor_bytes(reference, add(plane.offset, first), count))
                throw std::runtime_error("indexed bytes differ from F009 reference");
            verified.insert(verified.end(), indexed.begin(), indexed.end());
        }
        if (!std::cout.write(reinterpret_cast<const char*>(verified.data()),
                             static_cast<std::streamsize>(verified.size())))
            throw std::runtime_error("probe output write failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "F011 probe: " << error.what() << '\n';
        return 1;
    }
}
