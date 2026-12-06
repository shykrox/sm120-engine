#pragma once

#include "model.hpp"

#include <array>
#include <numeric>
#include <span>
#include <string_view>

namespace sm120 {

// The caller must verify the index against the pack before using this reader.
// The reader checks framing and geometry. SHA-256 verification and checkpoint
// provenance are the caller's responsibility.
class F011NinferIndex {
public:
    using Size = uint64_t;
    struct Span { size_t part; Size offset, bytes; };
    struct Plane { Size offset, bytes; std::vector<Span> spans; };
    struct View {
        std::string object;
        Size first, end, object_offset, object_bytes;
        std::map<std::string, Plane> planes;
    };

private:
    struct Part { std::ifstream source; Size start, logical, bytes; };
    static constexpr size_t record_limit = 1024 * 1024;
    static constexpr Size page = 4096;
    static constexpr size_t read_limit = 8 * 1024 * 1024;
    std::ifstream index_;
    std::vector<char> line_ = std::vector<char>(record_limit);
    std::vector<Part> parts_;
    std::map<std::string, std::pair<Size, Size>> objects_;
    Size logical_bytes_ = 0;

    static Size add(Size a, Size b) {
        if (b > std::numeric_limits<Size>::max() - a)
            throw std::runtime_error("F011 range overflow");
        return a + b;
    }

    static Size little_u64(const unsigned char* bytes) {
        Size value = 0;
        for (size_t i = 0; i < 8; ++i)
            value |= Size(bytes[i]) << (8 * i);
        return value;
    }

    static std::string hex(std::span<const unsigned char> bytes) {
        std::string text;
        for (unsigned char byte : bytes) {
            text += "0123456789abcdef"[byte >> 4];
            text += "0123456789abcdef"[byte & 15];
        }
        return text;
    }

    static const std::vector<detail::Json>& array(const detail::Json& value, size_t count) {
        if (value.type != detail::Json::array || value.list.size() != count)
            throw std::runtime_error("invalid F011 array");
        return value.list;
    }

    bool next(detail::Json& record) {
        if (index_.peek() == std::char_traits<char>::eof()) {
            if (index_.bad())
                throw std::runtime_error("F011 index read failed");
            return false;
        }
        if (!index_.getline(line_.data(), static_cast<std::streamsize>(line_.size())) || index_.eof())
            throw std::runtime_error("oversized or unterminated F011 record");
        record = detail::parse(std::string(line_.data(), static_cast<size_t>(index_.gcount() - 1)));
        return true;
    }

    Plane plane(const detail::Json& value, Size start, Size bytes) const {
        const auto& fields = array(value, 4);
        Plane result{fields[0].integer(), fields[1].integer(), {}};
        const auto& spans = fields[3];
        if (!result.bytes || add(result.offset, result.bytes) > bytes || spans.type != detail::Json::array)
            throw std::runtime_error("invalid F011 plane range");
        Size cursor = add(start, result.offset);
        const Size end = add(cursor, result.bytes);
        Size alignment = page;
        for (const auto& descriptor : spans.list) {
            const auto& fields = array(descriptor, 3);
            Span span{fields[0].integer(), fields[1].integer(), fields[2].integer()};
            const auto& part = parts_.at(span.part);
            if (cursor >= end || cursor < part.logical || cursor - part.logical >= part.bytes)
                throw std::runtime_error("F011 span points outside its part");
            const Size local = cursor - part.logical;
            if (span.offset != add(part.start, local) || span.bytes != std::min(end - cursor, part.bytes - local))
                throw std::runtime_error("F011 span differs from the logical source range");
            cursor += span.bytes;
            alignment = std::gcd(alignment, span.offset);
            result.spans.push_back(span);
        }
        if (cursor != end || fields[2].integer() != alignment)
            throw std::runtime_error("incomplete F011 plane or wrong physical alignment");
        return result;
    }

public:
    F011NinferIndex(const std::filesystem::path& index, const std::filesystem::path& pack)
        : index_(index, std::ios::binary) {
        detail::Json record;
        if (!index_ || !next(record) || record.at("type").str() != "native-index" ||
            record.at("version").integer() != 1 || record.at("byte_order").str() != "little")
            throw std::runtime_error("expected F011 native index v1");
        const auto& source = record.at("source");
        if (source.at("format").str() != "NInfer" || source.at("version").integer() != 3)
            throw std::runtime_error("expected NInfer v3 source");
        const auto count = source.at("parts").integer();
        const auto artifact = source.at("artifact_id").str();
        const auto directory_bytes = source.at("directory_bytes").integer();
        const auto payload_bytes = source.at("payload_bytes").integer();
        if (!count || !directory_bytes || directory_bytes > 100'000'000)
            throw std::runtime_error("invalid F011 source geometry");
        const auto entry = std::filesystem::canonical(pack);
        for (size_t ordinal = 0; ordinal < count; ++ordinal) {
            if (!next(record) || record.at("type").str() != "part" || record.at("ordinal").integer() != ordinal)
                throw std::runtime_error("F011 part ordinal mismatch");
            const auto name = record.at("name").str();
            if (name.find_first_of("\\") != std::string::npos || name.find('\0') != std::string::npos ||
                (!ordinal && name != entry.filename().string()))
                throw std::runtime_error("invalid F011 part name");
            const auto path = ordinal ? detail::shard_path(entry.parent_path(), name) : entry;
            const Size start = ordinal ? page : ((32 + directory_bytes + page - 1) / page) * page;
            const Size bytes = record.at("payload_bytes").integer();
            if (!bytes || start != record.at("payload_offset").integer() ||
                logical_bytes_ != record.at("logical_offset").integer() ||
                add(start, bytes) != record.at("file_bytes").integer() ||
                !std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) != start + bytes)
                throw std::runtime_error("F011 part size or payload bounds mismatch");
            std::ifstream file(path, std::ios::binary);
            std::array<unsigned char, 32> header{};
            const std::string_view magic = ordinal ? std::string_view{"NINPRT\0\3", 8}
                                                   : std::string_view{"NINFER\0\3", 8};
            if (!file.read(reinterpret_cast<char*>(header.data()), header.size()) ||
                !std::equal(magic.begin(), magic.end(), header.begin()) ||
                (ordinal ? ordinal : directory_bytes) != little_u64(header.data() + 8) ||
                hex(std::span(header).subspan(16)) != artifact)
                throw std::runtime_error("F011 part header mismatch");
            parts_.push_back({std::move(file), start, logical_bytes_, bytes});
            logical_bytes_ = add(logical_bytes_, bytes);
        }
        if (logical_bytes_ != payload_bytes)
            throw std::runtime_error("F011 multipart payload total mismatch");
    }

    // Only the F009 parity profile is currently executable by Qwen4Graph.  Check
    // it against the graph's hard-coded ownership contract before allocating.
    std::array<std::vector<size_t>, 2> f009_placement(size_t layers, size_t vocab) {
        if (!layers || !vocab || vocab % 2)
            throw std::runtime_error("invalid F009 profile geometry");
        std::array<std::vector<size_t>, 2> result;
        bool found = false;
        detail::Json record;
        while (next(record)) {
            if (record.at("type").str() != "profile" || record.at("name").str() != "f009-layer-parity")
                continue;
            if (found || record.at("status").str() != "reference-placement")
                throw std::runtime_error("duplicate or invalid F009 profile");
            found = true;
            const auto& ranks = array(record.at("ranks"), 2);
            for (size_t rank = 0; rank != 2; ++rank) {
                const auto& item = ranks[rank];
                const auto& rows = array(item.at("q6_head_rows"), 2);
                if (item.at("rank").integer() != rank || rows[0].integer() != rank * (vocab / 2) ||
                    rows[1].integer() != (rank + 1) * (vocab / 2) ||
                    item.at("layers").type != detail::Json::array)
                    throw std::runtime_error("invalid F009 rank or head shard");
                for (const auto& layer : item.at("layers").list) {
                    const auto value = layer.integer();
                    if (value >= layers || value % 2 != rank || value != rank + 2 * result[rank].size())
                        throw std::runtime_error("F009 layer placement is incompatible with runtime");
                    result[rank].push_back(static_cast<size_t>(value));
                }
                if (result[rank].size() != (layers + 1 - rank) / 2)
                    throw std::runtime_error("incomplete F009 layer placement");
            }
        }
        if (!found)
            throw std::runtime_error("missing F009 placement profile");
        return result;
    }

    // Scan the index in order and retain only object bounds and the requested binding.
    View find_view(const std::string& binding) {
        detail::Json record;
        while (next(record)) {
            const auto type = record.at("type").str();
            if (type == "object") {
                const auto id = record.at("id").str();
                const Size start = record.at("payload_offset").integer(), bytes = record.at("bytes").integer();
                if (!bytes || add(start, bytes) > logical_bytes_ || !objects_.emplace(id, std::pair{start, bytes}).second)
                    throw std::runtime_error("invalid F011 object bounds or duplicate identifier");
            }
            if (type != "binding" || record.at("name").str() != binding)
                continue;
            const auto& view = array(record.at("views"), 1)[0];
            const auto object = view.at("object").str();
            const auto& [start, bytes] = objects_.at(object);
            const auto& elements = array(view.at("elements"), 2);
            View result{object, elements[0].integer(), elements[1].integer(), start, bytes, {}};
            if (result.first >= result.end || view.at("planes").type != detail::Json::object)
                throw std::runtime_error("invalid F011 view");
            for (const auto& [name, descriptor] : view.at("planes").fields)
                result.planes.emplace(name, plane(descriptor, start, bytes));
            return result;
        }
        throw std::runtime_error("missing F011 binding: " + binding);
    }

    std::vector<unsigned char> read_window(const Plane& plane, Size first, Size count) {
        if (!count || count > read_limit || add(first, count) > plane.bytes)
            throw std::runtime_error("invalid F011 window or exceeds 8 MiB bound");
        std::vector<unsigned char> result(static_cast<size_t>(count));
        auto destination = std::span(result);
        for (const auto& span : plane.spans) {
            if (first >= span.bytes) {
                first -= span.bytes;
                continue;
            }
            const auto take = static_cast<size_t>(std::min<Size>(span.bytes - first, destination.size()));
            const Size offset = add(span.offset, first);
            auto& source = parts_.at(span.part).source;
            if (offset > Size(std::numeric_limits<std::streamoff>::max()) ||
                !source.seekg(static_cast<std::streamoff>(offset)) ||
                !source.read(reinterpret_cast<char*>(destination.data()), static_cast<std::streamsize>(take)))
                throw std::runtime_error("cannot read F011 physical span");
            destination = destination.subspan(take);
            if (destination.empty())
                return result;
            first = 0;
        }
        throw std::runtime_error("short F011 window");
    }
};

} // namespace sm120
