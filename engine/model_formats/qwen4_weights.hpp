#pragma once

#include "model.hpp"
#include "../profiling/qwen4_profile.hpp"

#include <array>
#include <bit>
#include <set>
#include <span>
#include <string_view>
#include <unordered_map>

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

    std::filesystem::path source_path_;
    std::vector<Part> parts_;
    detail::Json directory_;
    std::unordered_map<std::string, const detail::Json*> objects_;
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
            throw std::runtime_error("non-finite NInfer Q8 scale");
        const float value = exponent ? std::ldexp(float(1024 + fraction), exponent - 25)
                                     : std::ldexp(float(fraction), -24);
        return word & 0x8000 ? -value : value;
    }

    static void decode_q8_row(std::span<const unsigned char> codes, const unsigned char* scales,
                              std::span<float> values) {
        for (Size first = 0; first < codes.size(); first += group_width) {
            const float scale = fp16(scales + first / group_width * 2);
            const Size end = std::min<Size>(codes.size(), first + group_width);
            for (Size column = first; column < end; ++column) {
                const int code = codes[column];
                values[column] = (code < 128 ? code : code - 256) * scale;
            }
        }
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

    const detail::Json& find_object(const std::string& id, const char* kind) const {
        const auto found = objects_.find(id);
        if (found == objects_.end() || found->second->at("kind").str() != kind)
            throw std::runtime_error(std::string("missing NInfer ") + kind + " object: " + id);
        return *found->second;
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
        const auto& descriptor = find_object(id, "tensor");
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
        const auto& descriptor = find_object(id, "tensor");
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
        qwen4_profile::Scope timing("payload_read");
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
    const std::filesystem::path& source_path() const noexcept { return source_path_; }

    Qwen4Weights(const Qwen4Weights&) = delete;
    Qwen4Weights& operator=(const Qwen4Weights&) = delete;

    Qwen4Weights(const std::filesystem::path& path, Tensor tensor) {
        const auto entry = std::filesystem::canonical(path);
        source_path_ = entry;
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
        directory_ = detail::parse(metadata);
        const auto& directory = directory_;
        const auto& objects = array(directory.at("objects"));
        objects_.reserve(objects.size());
        for (const auto& descriptor : objects) {
            const auto id = descriptor.at("id").str();
            if (!objects_.emplace(id, &descriptor).second)
                throw std::runtime_error("duplicate NInfer object: " + id);
        }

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

    std::string text_resource(const std::string& name) {
        const auto id = directory_.at("components").at("text").at("resources").at(name).str();
        const auto& descriptor = find_object(id, "resource");
        const auto offset = descriptor.at("offset").integer();
        const auto size = descriptor.at("bytes").integer();
        if (descriptor.at("encoding").str() != "raw_bytes_v1" || !size ||
            size > 32 * 1024 * 1024 || offset > payload_bytes_ || size > payload_bytes_ - offset)
            throw std::runtime_error("invalid NInfer text resource: " + name);
        std::string data(size, '\0');
        read_payload(offset, {reinterpret_cast<unsigned char*>(data.data()), data.size()});
        return data;
    }

    const detail::Json& configuration() const {
        return directory_.at("components").at("text").at("config");
    }

    const detail::Json& binding(const std::string& name) const {
        const auto& bindings = directory_.at("bindings");
        const auto found = bindings.fields.find(name);
        if (found == bindings.fields.end())
            throw std::runtime_error("missing Qwen4 binding: " + name);
        return found->second;
    }

    const detail::Json& tensor(const std::string& id) const {
        return find_object(id, "tensor");
    }

    std::vector<unsigned char> tensor_bytes(const detail::Json& descriptor, Size relative_offset,
                                            Size length) {
        const Size offset = descriptor.at("offset").integer();
        const Size bytes = descriptor.at("bytes").integer();
        if (!valid_range(offset, bytes) || relative_offset > bytes || length > bytes - relative_offset ||
            length > std::numeric_limits<size_t>::max())
            throw std::runtime_error("invalid NInfer tensor byte range");
        std::vector<unsigned char> result(static_cast<size_t>(length));
        if (!result.empty())
            read_payload(offset + relative_offset, result);
        return result;
    }

    struct Q8Rows {
        size_t rows, columns, code_stride, scale_stride;
        std::vector<unsigned char> codes, scales;
    };

    // Owned, lossless contiguous rows, including their original padding and scales.
    static Q8Rows q8_row_shard(const Q8Rows& source, Size first, Size last) {
        if (!source.rows || !source.columns || first >= last || last > source.rows ||
            source.code_stride != aligned(source.columns, width_alignment) ||
            source.scale_stride != source.code_stride / group_width * 2 ||
            source.codes.size() != multiply(source.rows, source.code_stride) ||
            source.scales.size() != multiply(source.rows, source.scale_stride))
            throw std::invalid_argument("invalid Q8 row shard");
        const Size count = last - first;
        Q8Rows out{static_cast<size_t>(count), source.columns, source.code_stride, source.scale_stride,
                   std::vector<unsigned char>(multiply(count, source.code_stride)),
                   std::vector<unsigned char>(multiply(count, source.scale_stride))};
        std::copy_n(source.codes.data() + multiply(first, source.code_stride), out.codes.size(), out.codes.data());
        std::copy_n(source.scales.data() + multiply(first, source.scale_stride), out.scales.size(), out.scales.data());
        return out;
    }

    // Lossless group-aligned column view prepared in RAM. The caller owns the
    // returned buffers; the checkpoint itself is never rewritten or requantized.
    static Q8Rows q8_column_shard(const Q8Rows& source, Size first, Size last) {
        if (!source.rows || !source.columns || first >= last || last > source.columns ||
            first % group_width || last % group_width ||
            source.code_stride != aligned(source.columns, width_alignment) ||
            source.scale_stride != source.code_stride / group_width * 2 ||
            source.codes.size() != multiply(source.rows, source.code_stride) ||
            source.scales.size() != multiply(source.rows, source.scale_stride))
            throw std::invalid_argument("invalid Q8 column shard");
        const Size columns = last - first;
        const Size stride = aligned(columns, width_alignment);
        const Size scale_stride = stride / group_width * 2;
        Q8Rows result{source.rows, static_cast<size_t>(columns), static_cast<size_t>(stride),
                      static_cast<size_t>(scale_stride),
                      std::vector<unsigned char>(multiply(source.rows, stride), 0),
                      std::vector<unsigned char>(multiply(source.rows, scale_stride), 0)};
        const Size scale_first = first / group_width * 2;
        const Size scale_bytes = columns / group_width * 2;
        for (Size row = 0; row < source.rows; ++row) {
            std::copy_n(source.codes.data() + row * source.code_stride + first, columns,
                        result.codes.data() + row * stride);
            std::copy_n(source.scales.data() + row * source.scale_stride + scale_first, scale_bytes,
                        result.scales.data() + row * scale_stride);
        }
        return result;
    }

    Q8Rows packed_q8_rows(const std::string& name, Size rows, Size columns) {
        const auto& operand = binding(name);
        const auto direct = operand.fields.find("object");
        const detail::Json* slice = nullptr;
        if (direct == operand.fields.end()) {
            const auto& slices = array(operand.at("parts"));
            if (slices.size() != 1)
                throw std::runtime_error("expected one Qwen4 Q8 slice: " + name);
            slice = &slices.front();
        }
        const auto& descriptor = tensor((slice ? slice->at("object") : direct->second).str());
        const auto& shape = array(descriptor.at("shape"));
        if (descriptor.at("format").str() != "q8_g32_fp16" ||
            descriptor.at("layout").str() != "row_split_k128_v1" ||
            shape.size() != 2 || shape[1].integer() != columns || !rows || !columns)
            throw std::runtime_error("unsupported Qwen4 Q8 matrix: " + name);
        const Size parent_rows = shape[0].integer();
        Size first_row = 0;
        if (slice) {
            const auto& range = array(slice->at("range"));
            if (range.size() != 2)
                throw std::runtime_error("invalid Qwen4 Q8 row range: " + name);
            const Size first = range[0].integer();
            const Size last = range[1].integer();
            if (first % columns || last < first || last - first != multiply(rows, columns) ||
                last > multiply(parent_rows, columns))
                throw std::runtime_error("invalid Qwen4 Q8 row range: " + name);
            first_row = first / columns;
        } else if (parent_rows != rows) {
            throw std::runtime_error("invalid Qwen4 Q8 row count: " + name);
        }
        const Size code_stride = aligned(columns, width_alignment);
        const Size scale_stride = code_stride / group_width * 2;
        const Size scale_start = aligned(multiply(parent_rows, code_stride), plane_alignment);
        if (descriptor.at("bytes").integer() != add(scale_start, multiply(parent_rows, scale_stride)))
            throw std::runtime_error("invalid Qwen4 Q8 matrix size: " + name);
        return {static_cast<size_t>(rows), static_cast<size_t>(columns),
                static_cast<size_t>(code_stride), static_cast<size_t>(scale_stride),
                tensor_bytes(descriptor, multiply(first_row, code_stride), multiply(rows, code_stride)),
                tensor_bytes(descriptor, add(scale_start, multiply(first_row, scale_stride)),
                             multiply(rows, scale_stride))};
    }

    std::vector<float> q8_rows(const std::string& name, Size rows, Size columns) {
        const auto weights = packed_q8_rows(name, rows, columns);
        std::vector<float> values(multiply(rows, columns));
        for (Size row = 0; row < rows; ++row)
            decode_q8_row({weights.codes.data() + row * weights.code_stride, static_cast<size_t>(columns)},
                          weights.scales.data() + row * weights.scale_stride,
                          {values.data() + row * columns, static_cast<size_t>(columns)});
        return values;
    }

    std::vector<float> dense(const std::string& name, std::span<const size_t> dimensions,
                             std::string_view format) {
        const auto& descriptor = tensor(binding(name).at("object").str());
        const auto& shape = array(descriptor.at("shape"));
        if (descriptor.at("format").str() != format || (format != "bf16" && format != "fp32") ||
            descriptor.at("layout").str() != "contiguous_le_v1" || shape.size() != dimensions.size())
            throw std::runtime_error("unsupported dense Qwen4 tensor: " + name);
        Size elements = 1;
        for (size_t axis = 0; axis < dimensions.size(); ++axis) {
            if (shape[axis].integer() != dimensions[axis] || !dimensions[axis])
                throw std::runtime_error("invalid Qwen4 tensor shape: " + name);
            elements = multiply(elements, dimensions[axis]);
        }
        const Size stride = format == "bf16" ? 2 : 4;
        const Size length = multiply(elements, stride);
        if (descriptor.at("bytes").integer() != length)
            throw std::runtime_error("invalid dense Qwen4 tensor size: " + name);
        const auto bytes = tensor_bytes(descriptor, 0, length);
        std::vector<float> values(elements);
        for (Size element = 0; element < elements; ++element) {
            const auto* word = bytes.data() + element * stride;
            const uint32_t low = uint32_t(word[0]) | (uint32_t(word[1]) << 8);
            const uint32_t bits = stride == 2 ? low << 16 :
                low | (uint32_t(word[2]) << 16) | (uint32_t(word[3]) << 24);
            values[element] = std::bit_cast<float>(bits);
            if (!std::isfinite(values[element]))
                throw std::runtime_error("non-finite Qwen4 tensor value: " + name);
        }
        return values;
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
        decode_q8_row(codes, scales.data(), values);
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
