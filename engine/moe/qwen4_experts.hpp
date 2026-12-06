#pragma once

#include "../model_formats/qwen4_weights.hpp"

#include <numeric>

namespace sm120 {

struct Qwen4MoeResult {
    std::vector<float> logits;
    std::vector<size_t> expert_ids;
    std::vector<float> expert_weights;
    float shared_logit = 0;
    float shared_weight = 0;
    std::vector<float> routed;
    std::vector<float> shared;
    std::vector<float> output;
    uint64_t packed_bytes_read = 0;
    uint64_t routed_nvfp4_bytes_read = 0;
};

struct Qwen4Nvfp4Matrix {
    std::span<const unsigned char> codes;
    std::span<const unsigned char> scales;
    size_t rows;
    size_t columns;
    float divisor;
};

class Qwen4Nvfp4Projection {
public:
    virtual ~Qwen4Nvfp4Projection() = default;
    // Both spans borrow one selected expert matrix for this call. Activations and output are BF16 values.
    virtual std::vector<float> project(const Qwen4Nvfp4Matrix& matrix,
                                       std::span<const float> input) = 0;
};

class Qwen4Experts {
    enum class Format { bf16, q8, nvfp4 };

    struct Matrix {
        const detail::Json& descriptor;
        size_t rows;
        size_t columns;
        size_t parent_rows;
        size_t first_row;
    };

    Qwen4Weights& weights_;
    const std::string prefix_;
    const size_t hidden_;
    const size_t experts_;
    const size_t top_k_;
    const size_t intermediate_;
    const size_t shared_intermediate_;

    static size_t align(size_t size, size_t multiple) {
        return (size + multiple - 1) / multiple * multiple;
    }

    static float bf16(float value) {
        const auto bits = std::bit_cast<uint32_t>(value);
        const auto rounded = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
        if (!std::isfinite(value) || !std::isfinite(rounded))
            throw std::runtime_error("non-finite Qwen4 MoE activation");
        return rounded;
    }

    static float sigmoid(float value) {
        if (value >= 0)
            return 1.0F / (1.0F + std::exp(-value));
        const float exponential = std::exp(value);
        return exponential / (1.0F + exponential);
    }

    static const std::vector<detail::Json>& array(const detail::Json& node, size_t count) {
        if (node.type != detail::Json::array || node.list.size() != count)
            throw std::runtime_error("invalid Qwen4 MoE binding or tensor shape");
        return node.list;
    }

    Matrix matrix(const std::string& name, size_t rows, size_t columns, Format format) const {
        static constexpr std::string_view names[]{"bf16", "q8_g32_fp16", "nvfp4"};
        static constexpr std::string_view layouts[]{
            "contiguous_le_v1", "row_split_k128_v1", "block_scale_k16_m128x4_v1"};
        const auto& binding = weights_.binding(prefix_ + name);
        const auto parts = binding.fields.find("parts");
        const auto& view = parts == binding.fields.end() ? binding : array(parts->second, 1).front();
        const auto& descriptor = weights_.tensor(view.at("object").str());
        const auto& shape = array(descriptor.at("shape"), 2);
        const size_t parent_rows = shape[0].integer();
        const auto format_index = static_cast<size_t>(format);
        if (descriptor.at("format").str() != names[format_index] ||
            descriptor.at("layout").str() != layouts[format_index] ||
            shape[1].integer() != columns || parent_rows < rows ||
            parent_rows > 2 * experts_ * std::max({hidden_, intermediate_, shared_intermediate_}))
            throw std::runtime_error("invalid Qwen4 MoE tensor format or dimensions: " + name);

        size_t first_row = 0;
        if (parts != binding.fields.end()) {
            const auto& range = array(view.at("range"), 2);
            const size_t start = range[0].integer();
            first_row = start / columns;
            if (start % columns || first_row > parent_rows - rows ||
                range[1].integer() != (first_row + rows) * columns)
                throw std::runtime_error("invalid Qwen4 MoE tensor slice: " + name);
        } else if (parent_rows != rows) {
            throw std::runtime_error("invalid Qwen4 MoE tensor rows: " + name);
        }
        return {descriptor, rows, columns, parent_rows, first_row};
    }

    std::vector<unsigned char> read(const Matrix& matrix, size_t offset, size_t count,
                                    uint64_t& bytes_read) {
        auto bytes = weights_.tensor_bytes(matrix.descriptor, offset, count);
        bytes_read += bytes.size();
        return bytes;
    }

    static void validate_bytes(const Matrix& matrix, size_t expected) {
        if (matrix.descriptor.at("bytes").integer() != expected)
            throw std::runtime_error("invalid Qwen4 MoE tensor byte count");
    }

    std::vector<float> bf16_projection(const Matrix& m, std::span<const float> input,
                                       uint64_t& bytes_read) {
        const size_t stride = m.columns * 2;
        validate_bytes(m, m.parent_rows * stride);
        const auto bytes = read(m, m.first_row * stride, m.rows * stride, bytes_read);
        std::vector<float> output(m.rows);
        for (size_t row = 0; row < m.rows; ++row) {
            double acc = 0;
            for (size_t column = 0; column < m.columns; ++column) {
                const size_t offset = row * stride + column * 2;
                const uint32_t bits = (uint32_t(bytes[offset]) | (uint32_t(bytes[offset + 1]) << 8)) << 16;
                acc += double(std::bit_cast<float>(bits)) * input[column];
            }
            output[row] = static_cast<float>(acc);
            if (!std::isfinite(output[row]))
                throw std::runtime_error("non-finite Qwen4 router score");
        }
        return output;
    }

    static float q8_scale(const unsigned char* bytes) {
        const unsigned word = unsigned(bytes[0]) | (unsigned(bytes[1]) << 8);
        const int exponent = (word >> 10) & 31;
        const int fraction = word & 1023;
        if (exponent == 31 || word & 0x8000U)
            throw std::runtime_error("invalid Qwen4 MoE Q8 scale");
        return exponent ? std::ldexp(float(1024 + fraction), exponent - 25)
                        : std::ldexp(float(fraction), -24);
    }

    std::vector<float> q8_projection(const Matrix& m, std::span<const float> input,
                                    uint64_t& bytes_read) {
        const size_t code_stride = align(m.columns, 128);
        const size_t scale_stride = code_stride / 32 * 2;
        const size_t scale_offset = align(m.parent_rows * code_stride, 256);
        validate_bytes(m, scale_offset + m.parent_rows * scale_stride);
        const auto codes = read(m, m.first_row * code_stride, m.rows * code_stride, bytes_read);
        const auto scales = read(m, scale_offset + m.first_row * scale_stride,
                                 m.rows * scale_stride, bytes_read);
        std::vector<float> output(m.rows);
        for (size_t row = 0; row < m.rows; ++row) {
            double acc = 0;
            for (size_t first = 0; first < m.columns; first += 32) {
                const float scale = q8_scale(scales.data() + row * scale_stride + first / 16);
                double group = 0;
                for (size_t column = first; column < std::min(first + 32, m.columns); ++column) {
                    const int code = codes[row * code_stride + column];
                    if (code == 128)
                        throw std::runtime_error("invalid Qwen4 MoE Q8 code");
                    group += double(code < 128 ? code : code - 256) * input[column];
                }
                acc += group * scale;
            }
            output[row] = bf16(static_cast<float>(acc));
        }
        return output;
    }

    static float nvfp4_scale(unsigned char code) {
        if (code > 126)
            throw std::runtime_error("invalid Qwen4 MoE NVFP4 scale");
        const int exponent = code >> 3;
        const int fraction = code & 7;
        return exponent ? std::ldexp(float(8 + fraction), exponent - 10)
                        : std::ldexp(float(fraction), -9);
    }

    std::vector<float> nvfp4_projection(const Matrix& m, std::span<const float> input,
                                       uint64_t& bytes_read, Qwen4Nvfp4Projection* device) {
        static constexpr float e2m1[]{0, .5F, 1, 1.5F, 2, 3, 4, 6, -0.F, -.5F, -1, -1.5F, -2, -3, -4, -6};
        const auto divisor_field = m.descriptor.fields.find("divisors");
        const size_t divisors = divisor_field == m.descriptor.fields.end() ? 1 : divisor_field->second.integer();
        if (m.rows % 128 || m.first_row % m.rows || m.columns % 64 ||
            !divisors || m.parent_rows % divisors || m.parent_rows / divisors != m.rows)
            throw std::runtime_error("invalid Qwen4 MoE NVFP4 matrix slice or divisor count");

        const size_t code_stride = m.columns / 2;
        const size_t groups = m.columns / 16;
        const size_t scale_offset = align(m.parent_rows * code_stride, 256);
        const size_t divisor_offset = scale_offset + m.parent_rows * groups;
        validate_bytes(m, divisor_offset + divisors * 4);
        const auto divisor_bytes = read(m, divisor_offset + (m.first_row / m.rows) * 4, 4, bytes_read);
        uint32_t divisor_word = 0;
        for (unsigned index = 0; index < 4; ++index)
            divisor_word |= uint32_t(divisor_bytes[index]) << (index * 8);
        const float divisor = std::bit_cast<float>(divisor_word);
        if (!(divisor > 0) || !std::isfinite(divisor))
            throw std::runtime_error("invalid Qwen4 MoE NVFP4 divisor");

        const auto codes = read(m, m.first_row * code_stride, m.rows * code_stride, bytes_read);
        const auto scales = read(m, scale_offset + m.first_row * groups, m.rows * groups, bytes_read);
        if (device) {
            auto result = device->project({codes, scales, m.rows, m.columns, divisor}, input);
            if (result.size() != m.rows)
                throw std::runtime_error("Qwen4 NVFP4 backend returned wrong row count");
            return result;
        }
        std::vector<float> output(m.rows);
        for (size_t row = 0; row < m.rows; ++row) {
            double acc = 0;
            // The selected slice starts and ends on 128-row scale tiles.
            const size_t scale_row = (row / 128) * (groups / 4) * 512
                                   + (row % 32) * 16 + (row % 128 / 32) * 4;
            for (size_t group = 0; group < groups; ++group) {
                const float scale = nvfp4_scale(scales[scale_row + group / 4 * 512 + group % 4]);
                double dot = 0;
                for (size_t pair = 0; pair < 8; ++pair) {
                    const auto packed = codes[row * code_stride + group * 8 + pair];
                    const size_t column = group * 16 + pair * 2;
                    dot += double(e2m1[packed & 15]) * input[column];
                    dot += double(e2m1[packed >> 4]) * input[column + 1];
                }
                acc += dot * scale;
            }
            output[row] = bf16(static_cast<float>(acc / divisor));
        }
        return output;
    }

    std::vector<float> ffn(const std::string& name, size_t intermediate, Format format,
                           std::span<const float> input, uint64_t& bytes_read,
                           Qwen4Nvfp4Projection* device = nullptr) {
        const auto project = [&](const std::string& term, size_t rows, std::span<const float> x) {
            const auto slice = matrix(name + term, rows, x.size(), format);
            return format == Format::nvfp4 ? nvfp4_projection(slice, x, bytes_read, device)
                                          : q8_projection(slice, x, bytes_read);
        };
        auto gate = project("/gate", intermediate, input);
        const auto up = project("/up", intermediate, input);
        for (size_t index = 0; index < intermediate; ++index)
            gate[index] = bf16(gate[index] * sigmoid(gate[index]) * up[index]);
        return project("/down", hidden_, gate);
    }

public:
    explicit Qwen4Experts(Qwen4Weights& weights, unsigned layer = 0)
        : weights_(weights), prefix_("text/layers/" + std::to_string(layer) + "/moe/"),
          hidden_(weights.hidden_size()), experts_(weights.configuration().at("num_experts").integer()),
          top_k_(weights.configuration().at("num_experts_per_tok").integer()),
          intermediate_(weights.configuration().at("moe_intermediate_size").integer()),
          shared_intermediate_(weights.configuration().at("shared_expert_intermediate_size").integer()) {
        if (layer >= weights.configuration().at("num_hidden_layers").integer() ||
            !experts_ || experts_ > 256 || !top_k_ || top_k_ > experts_ ||
            !hidden_ || hidden_ % 128 || !intermediate_ || intermediate_ > 4096 ||
            intermediate_ % 128 || !shared_intermediate_ || shared_intermediate_ > 4096)
            throw std::runtime_error("unsupported Qwen4 MoE layer or geometry");
    }

    Qwen4MoeResult forward(std::span<const float> input, Qwen4Nvfp4Projection* device = nullptr) {
        if (input.size() != hidden_)
            throw std::runtime_error("invalid Qwen4 MoE input size");
        std::vector<float> x(hidden_);
        std::transform(input.begin(), input.end(), x.begin(), bf16);

        Qwen4MoeResult result;
        auto& bytes_read = result.packed_bytes_read;
        result.logits = bf16_projection(matrix("router", experts_, hidden_, Format::bf16), x, bytes_read);
        result.shared_logit = bf16_projection(matrix("shared_score", 1, hidden_, Format::bf16),
                                             x, bytes_read).front();
        result.shared_weight = sigmoid(result.shared_logit);
        result.expert_ids.resize(experts_);
        std::iota(result.expert_ids.begin(), result.expert_ids.end(), size_t{0});
        std::partial_sort(result.expert_ids.begin(), result.expert_ids.begin() + top_k_,
                          result.expert_ids.end(), [&](size_t left, size_t right) {
            if (result.logits[left] == result.logits[right])
                return left < right;
            return result.logits[left] > result.logits[right];
        });
        result.expert_ids.resize(top_k_);
        const float max_logit = result.logits[result.expert_ids.front()];
        for (const auto id : result.expert_ids)
            result.expert_weights.push_back(std::exp(result.logits[id] - max_logit));
        const float normalizer = std::accumulate(result.expert_weights.begin(), result.expert_weights.end(), 0.0F);
        for (auto& weight : result.expert_weights)
            weight /= normalizer;

        const auto before_routed = bytes_read;
        result.routed.resize(hidden_);
        for (size_t index = 0; index < top_k_; ++index) {
            const auto expert = ffn("experts/" + std::to_string(result.expert_ids[index]),
                                    intermediate_, Format::nvfp4, x, bytes_read, device);
            for (size_t row = 0; row < hidden_; ++row)
                result.routed[row] = std::fma(result.expert_weights[index], expert[row], result.routed[row]);
        }
        result.routed_nvfp4_bytes_read = bytes_read - before_routed;
        result.shared = ffn("shared", shared_intermediate_, Format::q8, x, bytes_read);
        result.output.resize(hidden_);
        for (size_t row = 0; row < hidden_; ++row)
            result.output[row] = bf16(std::fma(result.shared_weight, result.shared[row], result.routed[row]));
        return result;
    }
};

} // namespace sm120
