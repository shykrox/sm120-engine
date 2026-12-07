#pragma once

#include "../model_formats/qwen4_weights.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include "../backends/qwen4_router_cuda.hpp"
#include "../backends/qwen4_hc_cuda.hpp"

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

enum class Qwen4ExpertTerm : size_t { gate, up, down };

inline float qwen4_moe_sigmoid(float value) {
    if (value >= 0)
        return 1.0F / (1.0F + std::exp(-value));
    const float exponential = std::exp(value);
    return exponential / (1.0F + exponential);
}

struct Qwen4Nvfp4Slice {
    const detail::Json& descriptor;
    size_t rows;
    size_t columns;
    size_t code_offset;
    size_t scale_offset;
    size_t divisor_offset;
    size_t bank_scale_offset;
    size_t bank_divisor_offset;
    size_t bank_bytes;

    static float decode_divisor(std::span<const unsigned char, 4> bytes) {
        uint32_t word = 0;
        for (unsigned index = 0; index < 4; ++index)
            word |= uint32_t(bytes[index]) << (index * 8);
        const float divisor = std::bit_cast<float>(word);
        if (!(divisor > 0) || !std::isfinite(divisor))
            throw std::runtime_error("invalid Qwen4 MoE NVFP4 divisor");
        return divisor;
    }
};

class Qwen4Nvfp4Projection {
public:
    virtual ~Qwen4Nvfp4Projection() = default;
    // Both spans borrow one selected expert matrix for this call. Activations and output are BF16 values.
    virtual std::vector<float> project(const Qwen4Nvfp4Matrix& matrix,
                                       std::span<const float> input) = 0;
    virtual bool uses_resident_weights() const noexcept { return false; }
    virtual std::vector<float> project_device_route(
        size_t, const Qwen4CudaRouter&, const Qwen4CudaShared&, std::span<const float>, bool) {
        throw std::runtime_error("Qwen4 backend has no device dispatch");
    }
    virtual std::vector<float> project_device_activation(size_t, const Qwen4CudaRouter&,
        const Qwen4CudaShared&, Qwen4DeviceActivation, bool) {
        throw std::runtime_error("Qwen4 backend has no device activation path");
    }
    virtual Qwen4DeviceActivation project_device_output(size_t, const Qwen4CudaRouter&,
        const Qwen4CudaShared&, Qwen4DeviceActivation, bool) {
        throw std::runtime_error("Qwen4 backend has no device output path");
    }
#ifdef SM120_F016_GROUPED
    virtual bool supports_device_batch() const noexcept { return false; }
#ifdef SM120_F019B_RESIDENT_MOE
    virtual Qwen4DeviceActivation project_device_batch_output(size_t, const Qwen4CudaRouter&,
        const Qwen4CudaShared&, Qwen4DeviceActivation, size_t) {
        throw std::runtime_error("Qwen4 backend has no resident grouped output");
    }
#endif
    virtual std::vector<std::vector<float>> project_device_batch(
        size_t, const Qwen4CudaRouter&, const Qwen4CudaShared&,
        std::span<const std::vector<float>>) {
        throw std::runtime_error("Qwen4 backend has no grouped device dispatch");
    }
#endif
    virtual void begin_device_token() {}
    virtual void verify_device_token() {}
    virtual void drain_device_token() noexcept {}
    virtual void wait_device_output(Qwen4DeviceActivation) {
        throw std::runtime_error("Qwen4 backend has no device output dependency");
    }
    virtual void release_device_route(size_t, const Qwen4CudaRouter&) noexcept {}
    virtual bool runs_routed_on_device() const noexcept { return false; }
    virtual std::vector<float> project_routed(size_t, std::span<const size_t>,
                                             std::span<const float>, std::span<const float>) {
        throw std::runtime_error("Qwen4 backend has no resident routed FFN");
    }
    virtual std::vector<float> project_resident(size_t, size_t, Qwen4ExpertTerm,
                                                std::span<const float>) {
        throw std::runtime_error("Qwen4 backend has no resident NVFP4 projections");
    }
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
    const size_t layer_;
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

    static Qwen4Nvfp4Slice nvfp4_slice(const Matrix& m) {
        const auto divisor_field = m.descriptor.fields.find("divisors");
        const size_t divisors = divisor_field == m.descriptor.fields.end() ? 1 : divisor_field->second.integer();
        if (m.rows % 128 || m.first_row % m.rows || m.columns % 64 ||
            !divisors || m.parent_rows % divisors || m.parent_rows / divisors != m.rows)
            throw std::runtime_error("invalid Qwen4 MoE NVFP4 matrix slice or divisor count");

        const size_t code_stride = m.columns / 2;
        const size_t groups = m.columns / 16;
        const size_t scale_offset = align(m.parent_rows * code_stride, 256);
        const size_t divisor_offset = scale_offset + m.parent_rows * groups;
        const size_t bank_bytes = divisor_offset + divisors * 4;
        validate_bytes(m, bank_bytes);
        return {m.descriptor, m.rows, m.columns, m.first_row * code_stride,
                scale_offset + m.first_row * groups, divisor_offset + (m.first_row / m.rows) * 4,
                scale_offset, divisor_offset, bank_bytes};
    }

    std::vector<float> nvfp4_projection(const Qwen4Nvfp4Slice& m, std::span<const float> input,
                                       uint64_t& bytes_read, Qwen4Nvfp4Projection* device) {
        static constexpr float e2m1[]{0, .5F, 1, 1.5F, 2, 3, 4, 6, -0.F, -.5F, -1, -1.5F, -2, -3, -4, -6};
        const size_t code_stride = m.columns / 2;
        const size_t groups = m.columns / 16;
        const auto read_plane = [&](size_t offset, size_t size) {
            auto bytes = weights_.tensor_bytes(m.descriptor, offset, size);
            bytes_read += bytes.size();
            return bytes;
        };
        const auto divisor_bytes = read_plane(m.divisor_offset, 4);
        const float divisor = Qwen4Nvfp4Slice::decode_divisor(
            std::span<const unsigned char, 4>(divisor_bytes.data(), 4));
        const auto codes = read_plane(m.code_offset, m.rows * code_stride);
        const auto scales = read_plane(m.scale_offset, m.rows * groups);
        if (device)
            return device->project({codes, scales, m.rows, m.columns, divisor}, input);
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

    static constexpr std::array<std::string_view, 3> terms{"/gate", "/up", "/down"};

    template<class Project>
    static std::vector<float> ffn(size_t intermediate, std::span<const float> input, Project project) {
        auto gate = project(Qwen4ExpertTerm::gate, input);
        const auto up = project(Qwen4ExpertTerm::up, input);
        for (size_t index = 0; index < intermediate; ++index)
            gate[index] = bf16(gate[index] * qwen4_moe_sigmoid(gate[index]) * up[index]);
        return project(Qwen4ExpertTerm::down, gate);
    }

public:
    explicit Qwen4Experts(Qwen4Weights& weights, size_t layer = 0, bool mtp = false)
        : weights_(weights), layer_(layer), prefix_(mtp ? "mtp/layers/0/moe/" : "text/layers/" + std::to_string(layer) + "/moe/"),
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

    Qwen4Nvfp4Slice routed_slice(size_t expert, Qwen4ExpertTerm term) const {
        if (expert >= experts_)
            throw std::runtime_error("invalid Qwen4 MoE expert ID");
        const bool down = term == Qwen4ExpertTerm::down;
        const auto name = "experts/" + std::to_string(expert) + std::string(terms.at(static_cast<size_t>(term)));
        return nvfp4_slice(matrix(name, down ? hidden_ : intermediate_, down ? intermediate_ : hidden_,
                                  Format::nvfp4));
    }

    struct RouterWeights {
        size_t experts, hidden, selected;
        std::vector<unsigned char> weights, shared;
    };

    RouterWeights router_weights() {
        const auto read_router = [&](const Matrix& m) {
            const size_t stride = m.columns * 2;
            validate_bytes(m, m.parent_rows * stride);
            uint64_t bytes_read = 0;
            return read(m, m.first_row * stride, m.rows * stride, bytes_read);
        };
        return {experts_, hidden_, top_k_,
                read_router(matrix("router", experts_, hidden_, Format::bf16)),
                read_router(matrix("shared_score", 1, hidden_, Format::bf16))};
    }

#ifdef SM120_F016_GROUPED
    std::vector<std::vector<float>> forward_device_batch(
        std::span<const std::vector<float>> inputs, Qwen4Nvfp4Projection& device,
        const Qwen4CudaShared& shared, const Qwen4CudaRouter& routing) const {
        std::vector<std::vector<float>> rounded(inputs.begin(), inputs.end());
        for (auto& row : rounded) {
            if (row.size() != hidden_) throw std::invalid_argument("invalid grouped Qwen4 MoE input size");
            std::transform(row.begin(), row.end(), row.begin(), bf16);
        }
        return device.project_device_batch(layer_, routing, shared, rounded);
    }
#endif

    Qwen4MoeResult forward_device_route(std::span<const float> input, Qwen4Nvfp4Projection& device,
                                         const Qwen4CudaShared& shared, const Qwen4CudaRouter& routing,
                                         bool capture) const {
        if (input.size() != hidden_)
            throw std::invalid_argument("invalid Qwen4 MoE input size");
        std::vector<float> x(hidden_);
        std::transform(input.begin(), input.end(), x.begin(), bf16);
        qwen4_profile::Scope phase("moe_device_route");
        Qwen4MoeResult result;
        result.output = device.project_device_route(layer_, routing, shared, x, capture);
        return result;
    }

    Qwen4MoeResult forward(std::span<const float> input, Qwen4Nvfp4Projection* device = nullptr,
                           const Qwen4SharedFfn* shared = nullptr, const Qwen4RouteProjector* routing = nullptr) {
        if (input.size() != hidden_)
            throw std::runtime_error("invalid Qwen4 MoE input size");
        std::vector<float> x(hidden_);
        std::transform(input.begin(), input.end(), x.begin(), bf16);

        Qwen4MoeResult result;
        auto& bytes_read = result.packed_bytes_read;
        {
            qwen4_profile::Scope phase("moe_router");
            if (routing) {
                auto selected = routing->forward(x);
                result.logits = std::move(selected.logits);
                result.expert_ids = std::move(selected.expert_ids);
                result.expert_weights = std::move(selected.expert_weights);
                result.shared_logit = selected.shared_logit;
                result.shared_weight = selected.shared_weight;
            } else {
                result.logits = bf16_projection(matrix("router", experts_, hidden_, Format::bf16), x, bytes_read);
                result.shared_logit = bf16_projection(matrix("shared_score", 1, hidden_, Format::bf16),
                                                     x, bytes_read).front();
                result.shared_weight = qwen4_moe_sigmoid(result.shared_logit);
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
            }
        }

        {
            qwen4_profile::Scope phase("moe_routed");
            const auto before_routed = bytes_read;
            const bool resident = device && device->uses_resident_weights();
            if (device && device->runs_routed_on_device()) {
                result.routed = device->project_routed(layer_, result.expert_ids, result.expert_weights, x);
                if (result.routed.size() != hidden_)
                    throw std::runtime_error("Qwen4 NVFP4 backend returned wrong routed row count");
            } else {
                result.routed.resize(hidden_);
                for (size_t index = 0; index < top_k_; ++index) {
                    const auto id = result.expert_ids[index];
                    const auto expert = ffn(intermediate_, x, [&](Qwen4ExpertTerm term, std::span<const float> input) {
                        auto output = resident ? device->project_resident(layer_, id, term, input)
                                               : nvfp4_projection(routed_slice(id, term), input, bytes_read, device);
                        const auto rows = term == Qwen4ExpertTerm::down ? hidden_ : intermediate_;
                        if (output.size() != rows)
                            throw std::runtime_error("Qwen4 NVFP4 backend returned wrong row count");
                        return output;
                    });
                    for (size_t row = 0; row < hidden_; ++row)
                        result.routed[row] = std::fma(result.expert_weights[index], expert[row], result.routed[row]);
                }
            }
            result.routed_nvfp4_bytes_read = bytes_read - before_routed;
        }
        {
            qwen4_profile::Scope phase("moe_shared");
            result.shared = shared ? shared->forward(x) : ffn(
                shared_intermediate_, x, [&](Qwen4ExpertTerm term, std::span<const float> input) {
                    const auto rows = term == Qwen4ExpertTerm::down ? hidden_ : shared_intermediate_;
                    const auto name = "shared" + std::string(terms[static_cast<size_t>(term)]);
                    return q8_projection(matrix(name, rows, input.size(), Format::q8), input, bytes_read);
                });
        }
        result.output.resize(hidden_);
        for (size_t row = 0; row < hidden_; ++row)
            result.output[row] = bf16(std::fma(result.shared_weight, result.shared[row], result.routed[row]));
        return result;
    }
};

} // namespace sm120
