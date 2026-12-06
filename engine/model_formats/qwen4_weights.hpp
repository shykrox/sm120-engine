#pragma once

#include "model.hpp"

#include <array>
#include <bit>
#include <set>
#include <span>
#include <string_view>

namespace sm120 {

class Qwen4Weights {
public:
    enum class Tensor { embedding, router };

private:
    using Size = uint64_t;
    using Header = std::array<unsigned char, 32>;

    struct Part {
        std::ifstream file;
        Size start;
        Size bytes;
    };

    static constexpr Size payload_alignment = 4096;
    static constexpr Size plane_alignment = 256;
    static constexpr Size width_alignment = 128;
    static constexpr Size group_width = 32;
    static constexpr std::string_view entry_magic{"NINFER\0\3", 8};
    static constexpr std::string_view part_magic{"NINPRT\0\3", 8};

    std::vector<Part> parts_;
    Size payload_bytes_ = 0;
    Size embedding_offset_ = 0;
    Size vocab_ = 0;
    Size hidden_ = 0;
    Size code_row_bytes_ = 0;
    Size scale_row_bytes_ = 0;
    Size scale_offset_ = 0;
    Size router_offset_ = 0;
    Size router_rows_ = 0;

    static Size add(Size a, Size b) {
        if (b > std::numeric_limits<Size>::max() - a)
            throw std::runtime_error("NInfer size overflow");
        return a + b;
    }

    static Size multiply(Size a, Size b) {
        if (a && b > std::numeric_limits<Size>::max() / a)
            throw std::runtime_error("NInfer size overflow");
        return a * b;
    }

    static Size aligned(Size n, Size alignment) {
        return add(n, (alignment - n % alignment) % alignment);
    }

    static Size little_u64(const unsigned char* bytes) {
        Size result = 0;
        for (unsigned index = 0; index < 8; ++index)
            result |= Size(bytes[index]) << (8 * index);
        return result;
    }

    static float fp16(const unsigned char* bytes) {
        const unsigned word = unsigned(bytes[0]) | (unsigned(bytes[1]) << 8);
        const int exponent = (word >> 10) & 31;
        const int fraction = word & 1023;
        if (exponent == 31)
            throw std::runtime_error("non-finite embedding scale");
        const float value = exponent ? std::ldexp(float(1024 + fraction), exponent - 25)
                                     : std::ldexp(float(fraction), -24);
        return word & 0x8000 ? -value : value;
    }

    static std::ifstream open(const std::filesystem::path& path) {
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("NInfer path must be a regular file: " + path.string());
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open NInfer file: " + path.string());
        return file;
    }

    static Size file_size(std::ifstream& file) {
        file.seekg(0, std::ios::end);
        const auto end = file.tellg();
        if (end < 0)
            throw std::runtime_error("cannot determine NInfer file size");
        return static_cast<Size>(end);
    }

    static void read(std::ifstream& file, Size offset, std::span<unsigned char> bytes) {
        if (offset > static_cast<Size>(std::numeric_limits<std::streamoff>::max()) ||
            bytes.size() > static_cast<Size>(std::numeric_limits<std::streamsize>::max()) ||
            !file.seekg(static_cast<std::streamoff>(offset)) ||
            !file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
            throw std::runtime_error("cannot read NInfer file range");
    }

    static bool matches(const Header& header, std::string_view magic) {
        return std::equal(magic.begin(), magic.end(), header.begin());
    }

    static const std::vector<detail::Json>& array(const detail::Json& value) {
        if (value.type != detail::Json::array)
            throw std::runtime_error("expected NInfer JSON array");
        return value.list;
    }

    static const detail::Json& find_tensor(const detail::Json& directory, const std::string& id) {
        const detail::Json* descriptor = nullptr;
        for (const auto& object : array(directory.at("objects"))) {
            if (object.at("id").str() != id)
                continue;
            if (descriptor)
                throw std::runtime_error("duplicate NInfer tensor object: " + id);
            descriptor = &object;
        }
        if (!descriptor || descriptor->at("kind").str() != "tensor")
            throw std::runtime_error("missing NInfer tensor object: " + id);
        return *descriptor;
    }

    bool valid_range(Size offset, Size bytes) const {
        return offset % plane_alignment == 0 &&
               offset <= payload_bytes_ && bytes <= payload_bytes_ - offset;
    }

    void register_embedding(const detail::Json& directory, const detail::Json& config) {
        vocab_ = config.at("vocab_size").integer();
        if (!vocab_)
            throw std::runtime_error("invalid Qwen4 vocabulary size");

        const auto id = directory.at("bindings").at("text/token_embedding").at("object").str();
        const auto& descriptor = find_tensor(directory, id);
        if (descriptor.at("format").str() != "q8_g32_fp16" ||
            descriptor.at("layout").str() != "row_split_k128_v1")
            throw std::runtime_error("unsupported embedding format or layout");

        const auto& shape = array(descriptor.at("shape"));
        if (shape.size() != 2 || shape[0].integer() != vocab_ || shape[1].integer() != hidden_)
            throw std::runtime_error("embedding shape differs from vocabulary or hidden size");

        code_row_bytes_ = aligned(hidden_, width_alignment);
        scale_row_bytes_ = code_row_bytes_ / group_width * 2;
        scale_offset_ = aligned(multiply(vocab_, code_row_bytes_), plane_alignment);
        const Size expected_bytes = add(scale_offset_, multiply(vocab_, scale_row_bytes_));
        embedding_offset_ = descriptor.at("offset").integer();
        const Size bytes = descriptor.at("bytes").integer();
        if (bytes != expected_bytes || !valid_range(embedding_offset_, bytes))
            throw std::runtime_error("invalid embedding range");
    }

    void register_router(const detail::Json& directory, const detail::Json& config) {
        router_rows_ = config.at("num_experts").integer();
        if (!router_rows_ || router_rows_ > 256)
            throw std::runtime_error("unsupported Qwen4 router dimensions");

        const auto& binding = directory.at("bindings").at("text/layers/0/moe/router");
        const auto& parts = array(binding.at("parts"));
        if (parts.size() != 1)
            throw std::runtime_error("expected one Qwen4 router slice");
        const auto id = parts.front().at("object").str();
        const auto& descriptor = find_tensor(directory, id);
        if (descriptor.at("format").str() != "bf16" ||
            descriptor.at("layout").str() != "contiguous_le_v1")
            throw std::runtime_error("unsupported Qwen4 router format or layout");

        const auto& shape = array(descriptor.at("shape"));
        if (shape.size() != 2 || shape[0].integer() != router_rows_ + 1 ||
            shape[1].integer() != hidden_)
            throw std::runtime_error("expected Qwen4 router fused with shared expert score");
        const auto& range = array(parts.front().at("range"));
        if (range.size() != 2 || range[0].integer() != 0 ||
            range[1].integer() != router_rows_ * hidden_)
            throw std::runtime_error("invalid Qwen4 router range");

        router_offset_ = descriptor.at("offset").integer();
        const Size bytes = descriptor.at("bytes").integer();
        if (bytes != (router_rows_ + 1) * hidden_ * 2 || !valid_range(router_offset_, bytes))
            throw std::runtime_error("invalid Qwen4 router object range");
    }

    void read_payload(Size offset, std::span<unsigned char> destination) {
        for (auto& part : parts_) {
            if (offset >= part.bytes) {
                offset -= part.bytes;
                continue;
            }
            const auto count = static_cast<size_t>(std::min<Size>(part.bytes - offset, destination.size()));
            read(part.file, part.start + offset, destination.first(count));
            destination = destination.subspan(count);
            if (destination.empty())
                return;
            offset = 0;
        }
        throw std::runtime_error("NInfer read exceeds logical payload");
    }

public:
    Qwen4Weights(const std::filesystem::path& path, Tensor tensor) {
        const auto entry = std::filesystem::canonical(path);
        auto file = open(entry);
        Header header{};
        read(file, 0, header);
        if (!matches(header, entry_magic))
            throw std::runtime_error("expected NInfer v3 entry");

        const Size metadata_bytes = little_u64(header.data() + 8);
        const Size entry_bytes = file_size(file);
        if (entry_bytes < header.size() || !metadata_bytes || metadata_bytes > 100'000'000 ||
            metadata_bytes > entry_bytes - header.size())
            throw std::runtime_error("invalid NInfer directory length");
        const Size start = aligned(header.size() + metadata_bytes, payload_alignment);
        std::string metadata(static_cast<size_t>(metadata_bytes), '\0');
        read(file, header.size(), {reinterpret_cast<unsigned char*>(metadata.data()), metadata.size()});
        const auto directory = detail::parse(metadata);

        const auto& files = array(directory.at("files"));
        if (files.empty() || files.front().at("path").type != detail::Json::null)
            throw std::runtime_error("invalid NInfer entry in file list");
        payload_bytes_ = files.front().at("payload_bytes").integer();
        if (!payload_bytes_ || add(start, payload_bytes_) != entry_bytes)
            throw std::runtime_error("NInfer entry length differs from directory");
        parts_.push_back({std::move(file), start, payload_bytes_});

        std::set<std::filesystem::path> used_paths{entry};
        for (size_t index = 1; index < files.size(); ++index) {
            const auto& record = files[index];
            const auto name = record.at("path").str();
            if (name.find('\\') != std::string::npos || name.find('\0') != std::string::npos)
                throw std::runtime_error("invalid NInfer continuation path");
            const auto continuation = detail::shard_path(entry.parent_path(), name);
            if (!used_paths.insert(continuation).second)
                throw std::runtime_error("duplicate NInfer continuation path");
            auto part = open(continuation);
            Header frame{};
            read(part, 0, frame);
            if (!matches(frame, part_magic) || little_u64(frame.data() + 8) != index ||
                !std::equal(header.begin() + 16, header.end(), frame.begin() + 16))
                throw std::runtime_error("NInfer continuation header does not match entry");
            const Size bytes = record.at("payload_bytes").integer();
            if (!bytes || add(payload_alignment, bytes) != file_size(part))
                throw std::runtime_error("NInfer continuation length differs from directory");
            parts_.push_back({std::move(part), payload_alignment, bytes});
            payload_bytes_ = add(payload_bytes_, bytes);
        }
        const auto& config = directory.at("components").at("text").at("config");
        if (config.at("model_type").str() != "qwen4_exp_text")
            throw std::runtime_error("expected Qwen4Exp text model");
        hidden_ = config.at("hidden_size").integer();
        if (!hidden_ || hidden_ > 2048)
            throw std::runtime_error("unsupported Qwen4 hidden size");
        if (tensor == Tensor::embedding)
            register_embedding(directory, config);
        else
            register_router(directory, config);
    }

    Size vocab_size() const { return vocab_; }
    Size hidden_size() const { return hidden_; }

    std::vector<float> embedding_row(Size token) {
        if (token >= vocab_)
            throw std::runtime_error("token ID outside Qwen4 vocabulary");
        std::vector<unsigned char> codes(hidden_);
        std::vector<unsigned char> scales((hidden_ + group_width - 1) / group_width * 2);
        read_payload(embedding_offset_ + token * code_row_bytes_, codes);
        read_payload(embedding_offset_ + scale_offset_ + token * scale_row_bytes_, scales);

        std::vector<float> values(hidden_);
        for (Size group = 0; group < scales.size() / 2; ++group) {
            const float scale = fp16(scales.data() + group * 2);
            const Size end = std::min(hidden_, (group + 1) * group_width);
            for (Size column = group * group_width; column < end; ++column) {
                const int code = codes[column];
                values[column] = (code < 128 ? code : code - 256) * scale;
            }
        }
        return values;
    }

    // W * e_index is exactly a column of W. Keep the 257th fused row for a separate operation.
    std::vector<float> router_basis_logits(Size index) {
        if (!router_rows_ || index >= hidden_)
            throw std::runtime_error("invalid Qwen4 router basis index");
        std::vector<unsigned char> weights(router_rows_ * hidden_ * 2);
        read_payload(router_offset_, weights);

        std::vector<float> logits(router_rows_);
        for (Size expert = 0; expert < router_rows_; ++expert) {
            const Size offset = (expert * hidden_ + index) * 2;
            const uint32_t bits = (uint32_t(weights[offset]) | (uint32_t(weights[offset + 1]) << 8)) << 16;
            logits[expert] = std::bit_cast<float>(bits);
            if (!std::isfinite(logits[expert]))
                throw std::runtime_error("non-finite Qwen4 router value");
        }
        return logits;
    }
};

}  // namespace sm120
