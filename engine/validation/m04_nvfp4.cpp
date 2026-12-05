#include "../model_formats/model.hpp"
#include "../runtime/qwen.hpp"

#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

#ifdef SM120_CHECK_CUDA_CONVERSIONS
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#endif

namespace {
using sm120::Vector;
constexpr size_t group_width = 16;
constexpr size_t row_tile = 128;
constexpr size_t compact_tile = row_tile * 4;
constexpr std::array<float, 8> magnitudes{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
constexpr std::array<const char*, 6> modes{
    "reference", "weights_only", "activations_only", "w4a4_fp32_output",
    "w4a4_bf16_output", "adaptive_46_bf16_output"
};
constexpr std::array<const char*, 7> local_modes{
    "weights_only", "activations_only", "w4a4_fp32_output", "w4a4_bf16_output",
    "bf16_output_only", "adaptive_46_bf16_output", "interaction"
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

float bf16(uint16_t code) {
    return std::bit_cast<float>(uint32_t(code) << 16);
}

float round_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    bits += 0x7fff + ((bits >> 16) & 1);
    return bf16(uint16_t(bits >> 16));
}

float make_tensor_scale(float maximum) {
    return maximum == 0 ? 1.0f : std::ldexp(1.0f, std::ilogb(double(maximum) / 6) - 7);
}

const auto e4m3_values = [] {
    std::array<float, 127> table{};
    for (unsigned code = 0; code < table.size(); ++code) {
        const int exponent = int(code >> 3);
        const int mantissa = int(code & 7);
        table[code] = exponent == 0 ? std::ldexp(float(mantissa), -9)
                                    : std::ldexp(float(8 + mantissa), exponent - 10);
    }
    return table;
}();

uint8_t e4m3(float positive) {
    if (positive < 0x1p-6f)
        return uint8_t(std::nearbyint(positive * 512));
    const auto bits = std::bit_cast<uint32_t>(positive);
    const auto rounded = bits + 0x7ffff + ((bits >> 20) & 1);
    return uint8_t(std::min(126u, (rounded >> 20) - 960u));
}

uint8_t e2m1(float value) {
    const float a = std::abs(value);
    const unsigned magnitude = unsigned(a > 0.25f) + unsigned(a >= 0.75f) +
                               unsigned(a > 1.25f) + unsigned(a >= 1.75f) +
                               unsigned(a > 2.5f) + unsigned(a >= 3.5f) + unsigned(a > 5.0f);
    return uint8_t(magnitude | (std::signbit(value) ? 8u : 0u));
}

float decode_e2m1(uint8_t code) {
    return code & 8 ? -magnitudes[code & 7] : magnitudes[code & 7];
}

uint8_t pack_pair(uint8_t low, uint8_t high) {
    return uint8_t(low | (unsigned(high) << 4));
}

size_t scale_index(size_t row, size_t group, size_t width) {
    const auto tile = (row / row_tile) * (width / 64) + group / 4;
    return tile * compact_tile + (row % 32) * 16 + (row % row_tile / 32) * 4 + group % 4;
}

struct Error {
    double squared = 0, reference_squared = 0, trial_squared = 0, dot = 0, bias = 0;
    float maximum = 0;
    size_t n = 0;

    void add(float reference, float trial) {
        const double difference = double(trial) - reference;
        squared += difference * difference;
        reference_squared += double(reference) * reference;
        trial_squared += double(trial) * trial;
        dot += double(reference) * trial;
        bias += difference;
        maximum = std::max(maximum, float(std::abs(difference)));
        ++n;
    }

    void write(std::ostream& out) const {
        out << "{\"n\":" << n << ",\"rms\":" << std::sqrt(squared / n)
            << ",\"relative_l2\":" << (reference_squared > 0 ? std::sqrt(squared / reference_squared) : 0)
            << ",\"max_abs\":" << maximum << ",\"mean_signed\":" << bias / n
            << ",\"cosine\":" << (reference_squared > 0 && trial_squared > 0
                                   ? dot / std::sqrt(reference_squared * trial_squared) : 0) << '}';
    }
};

struct Codes {
    uint8_t scale{};
    std::array<uint8_t, group_width / 2> data{};
};

struct QuantizedBlock {
    Codes standard, adaptive;
    bool chose_four = false;
};

QuantizedBlock quantize_block(const float* original, float tensor_scale) {
    std::array<float, group_width> values;
    float maximum = 0;
    for (size_t i = 0; i < group_width; ++i) {
        values[i] = original[i] / tensor_scale;
        maximum = std::max(maximum, std::abs(values[i]));
    }
    auto candidate = [&](float limit, Codes& out) {
        out.scale = e4m3(maximum / limit);
        const float rounded = e4m3_values[out.scale];
        const float inverse = rounded > 0 ? 1.0f / rounded : 0;
        float squared = 0;
        for (size_t i = 0; i < group_width; i += 2) {
            const auto code_a = e2m1(values[i] * inverse);
            const auto code_b = e2m1(values[i + 1] * inverse);
            out.data[i / 2] = pack_pair(code_a, code_b);
            const float a = values[i] - decode_e2m1(code_a) * rounded;
            const float b = values[i + 1] - decode_e2m1(code_b) * rounded;
            squared += a * a + b * b;
        }
        return squared;
    };
    QuantizedBlock result;
    const auto six = candidate(6, result.standard);
    const auto four = candidate(4, result.adaptive);
    result.chose_four = four < six;
    if (!result.chose_four) result.adaptive = result.standard;
    return result;
}

void decode(const Codes& packed, float global, float* row) {
    const float scale = e4m3_values[packed.scale] * global;
    for (size_t i = 0; i < packed.data.size(); ++i) {
        row[2 * i] = scale * decode_e2m1(packed.data[i] & 15u);
        row[2 * i + 1] = scale * decode_e2m1(packed.data[i] >> 4);
    }
}

struct ScaleCounts {
    size_t blocks{}, four{}, zero{}, subnormal{}, max_code{};

    void add(const QuantizedBlock& block) {
        ++blocks;
        four += block.chose_four;
        zero += block.standard.scale == 0;
        subnormal += (block.standard.scale > 0 && block.standard.scale < 8);
        max_code += block.standard.scale == 126;
    }

    void write(std::ostream& out) const {
        out << "{\"blocks\":" << blocks << ",\"chose_four\":" << four
            << ",\"zero_scale\":" << zero << ",\"subnormal_scale\":" << subnormal
            << ",\"max_scale_code\":" << max_code << '}';
    }
};

struct Activation {
    Vector standard, adaptive;
    float global;
    ScaleCounts scales;
};

Activation quantize_activation(const Vector& value) {
    float maximum = 0;
    for (const float v : value) {
        require(std::isfinite(v), "non-finite activation");
        maximum = std::max(maximum, std::abs(v));
    }
    Activation result{Vector(value.size()), Vector(value.size()), make_tensor_scale(maximum), {}};
    for (size_t i = 0; i < value.size(); i += group_width) {
        const auto block = quantize_block(value.data() + i, result.global);
        result.scales.add(block);
        decode(block.standard, result.global, result.standard.data() + i);
        decode(block.adaptive, result.global, result.adaptive.data() + i);
    }
    return result;
}

struct Matrix {
    std::ifstream file;
    size_t offset, rows, width;

    void read(size_t first, size_t count, std::vector<uint16_t>& data) {
        require(first <= rows && count <= rows - first && count <= row_tile, "invalid row block");
        data.resize(count * width);
        file.seekg(std::streamoff(offset + first * width * sizeof(uint16_t)));
        require(bool(file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size() * sizeof(uint16_t)))),
                "truncated tensor data");
    }
};

class Checkpoint {
    std::filesystem::path root;
    sm120::detail::Json index;
    std::map<std::string, std::pair<size_t, sm120::detail::Json>> headers;

public:
    const sm120::Model model;

    explicit Checkpoint(const std::filesystem::path& path)
        : root(std::filesystem::canonical(path)),
          index(sm120::detail::parse(sm120::detail::read_text(root / "model.safetensors.index.json"))),
          model(root) {
        static_assert(std::endian::native == std::endian::little);
        for (const auto& [name, shard] : index.at("weight_map").fields) {
            (void)name;
            const auto filename = shard.str();
            if (headers.contains(filename)) continue;
            const auto path_to_shard = sm120::detail::shard_path(root, filename);
            std::ifstream input(path_to_shard, std::ios::binary);
            uint64_t bytes{};
            require(bool(input.read(reinterpret_cast<char*>(&bytes), sizeof(bytes))) && bytes <= 100000000,
                    "invalid Safetensors header");
            std::string header(size_t(bytes), '\0');
            require(bool(input.read(header.data(), std::streamsize(bytes))), "truncated Safetensors header");
            headers.emplace(filename, std::make_pair(sizeof(bytes) + size_t(bytes), sm120::detail::parse(header)));
        }
    }

    Matrix matrix(const std::string& name, size_t rows, size_t width) const {
        const auto filename = index.at("weight_map").at(name).str();
        const auto& [base, header] = headers.at(filename);
        const auto& tensor = header.at(name);
        const auto& shape = tensor.at("shape").list;
        require(shape.size() == 2 && shape[0].integer() == rows && shape[1].integer() == width &&
                tensor.at("dtype").str() == "BF16" && width % 64 == 0,
                "unexpected projection tensor");
        return {std::ifstream(root / filename, std::ios::binary),
                base + tensor.at("data_offsets").list.at(0).integer(), rows, width};
    }
};

using Tokens = std::vector<Vector>;
using Paths = std::array<Tokens, modes.size()>;

float dot(const float* weight, const Vector& input) {
    double result = 0;
    #pragma omp simd reduction(+:result)
    for (size_t i = 0; i < input.size(); ++i) result += double(weight[i]) * input[i];
    return float(result);
}

struct Projected {
    Paths outputs;
    struct Diagnostic {
        std::array<Error, local_modes.size()> outputs;
        Error standard_input, adaptive_input;
        ScaleCounts activation_scales;
        float global_activation_scale{};
    };
    std::vector<Diagnostic> diagnostics;
    std::vector<ScaleCounts> row_scales;
    float weight_scale;
};

Projected project(Matrix& matrix, const Paths& input, bool diagnostics, bool reference_only) {
    const size_t width = matrix.width, rows = matrix.rows, tokens = input.front().size();
    Projected result;
    const size_t path_count = reference_only ? 1 : modes.size();
    for (size_t path = 0; path < path_count; ++path)
        result.outputs[path].assign(tokens, Vector(rows));

    std::vector<uint16_t> compact;
    float maximum = 0;
    if (!reference_only) {
        for (size_t start = 0; start < rows; start += row_tile) {
            matrix.read(start, std::min(row_tile, rows - start), compact);
            for (const uint16_t code : compact) {
                require((code & 0x7f80u) != 0x7f80u, "non-finite weight");
                maximum = std::max(maximum, bf16(code & 0x7fffu));
            }
        }
        result.row_scales.resize(rows);
    }
    result.weight_scale = make_tensor_scale(maximum);

    std::array<std::vector<Activation>, modes.size()> activations;
    if (!reference_only) {
        for (const auto path : {0, 2, 3, 4, 5}) {
            if (path == 0 && !diagnostics) continue;
            for (const auto& value : input[path]) activations[path].push_back(quantize_activation(value));
        }
    }
    std::array<Tokens, local_modes.size()> sampled;
    if (diagnostics)
        for (auto& trial : sampled) trial.assign(tokens, Vector(rows));

    for (size_t start = 0; start < rows; start += row_tile) {
        const size_t count = std::min(row_tile, rows - start);
        matrix.read(start, count, compact);
        #pragma omp parallel
        {
            Vector raw(width), w4(width), w46(width);
            #pragma omp for
            for (size_t local = 0; local < count; ++local) {
                const size_t row = start + local;
                for (size_t i = 0; i < width; ++i) raw[i] = bf16(compact[local * width + i]);
                if (!reference_only) {
                    for (size_t i = 0; i < width; i += group_width) {
                        const auto block = quantize_block(raw.data() + i, result.weight_scale);
                        result.row_scales[row].add(block);
                        decode(block.standard, result.weight_scale, w4.data() + i);
                        decode(block.adaptive, result.weight_scale, w46.data() + i);
                    }
                }
                for (size_t t = 0; t < tokens; ++t) {
                    const float baseline = dot(raw.data(), input[0][t]);
                    result.outputs[0][t][row] = baseline;
                    if (reference_only) continue;
                    result.outputs[1][t][row] = dot(w4.data(), input[1][t]);
                    result.outputs[2][t][row] = dot(raw.data(), activations[2][t].standard);
                    result.outputs[3][t][row] = dot(w4.data(), activations[3][t].standard);
                    result.outputs[4][t][row] = round_bf16(dot(w4.data(), activations[4][t].standard));
                    result.outputs[5][t][row] = round_bf16(dot(w46.data(), activations[5][t].adaptive));
                    if (!diagnostics) continue;
                    const float w = dot(w4.data(), input[0][t]);
                    const float a = dot(raw.data(), activations[0][t].standard);
                    const float both = dot(w4.data(), activations[0][t].standard);
                    sampled[0][t][row] = w;
                    sampled[1][t][row] = a;
                    sampled[2][t][row] = both;
                    sampled[3][t][row] = round_bf16(both);
                    sampled[4][t][row] = round_bf16(baseline);
                    sampled[5][t][row] = round_bf16(dot(w46.data(), activations[0][t].adaptive));
                    sampled[6][t][row] = float(double(baseline) + (double(both) - w - a + baseline));
                }
            }
        }
    }

    if (diagnostics) {
        result.diagnostics.resize(tokens);
        for (size_t t = 0; t < tokens; ++t) {
            auto& diagnostic = result.diagnostics[t];
            diagnostic.activation_scales = activations[0][t].scales;
            diagnostic.global_activation_scale = activations[0][t].global;
            for (size_t i = 0; i < width; ++i) {
                diagnostic.standard_input.add(input[0][t][i], activations[0][t].standard[i]);
                diagnostic.adaptive_input.add(input[0][t][i], activations[0][t].adaptive[i]);
            }
            for (size_t mode = 0; mode < sampled.size(); ++mode)
                for (size_t r = 0; r < rows; ++r)
                    diagnostic.outputs[mode].add(result.outputs[0][t][r], sampled[mode][t][r]);
        }
    }
    return result;
}

void write_metrics(std::ostream& out, const std::string& name, const Projected& result) {
    ScaleCounts combined;
    for (const auto& row : result.row_scales) {
        combined.blocks += row.blocks;
        combined.four += row.four;
        combined.zero += row.zero;
        combined.subnormal += row.subnormal;
        combined.max_code += row.max_code;
    }
    out << "{\"tensor\":\"" << name << "\",\"global_weight_scale\":" << result.weight_scale
        << ",\"weight_scales\":";
    combined.write(out);
    out << ",\"tokens\":[";
    bool first = true;
    for (const auto& diagnostic : result.diagnostics) {
        if (!first) out << ',';
        first = false;
        out << "{\"global_activation_scale\":" << diagnostic.global_activation_scale
            << ",\"activation_scales\":";
        diagnostic.activation_scales.write(out);
        out << ",\"standard_input\":";
        diagnostic.standard_input.write(out);
        out << ",\"adaptive_input\":";
        diagnostic.adaptive_input.write(out);
        for (size_t mode = 0; mode < local_modes.size(); ++mode) {
            out << ",\"" << local_modes[mode] << "\":";
            diagnostic.outputs[mode].write(out);
        }
        out << '}';
    }
    out << "]}\n";
}

void normalize(Paths& states, const Vector& weights, double eps) {
    for (auto& tokens : states)
        for (auto& token : tokens)
            sm120::norm(token.data(), token.size(), weights, eps);
}

Paths attention(Paths query, Paths key, const Paths& value, const sm120::Config& c,
                const Vector& qnorm, const Vector& knorm) {
    for (size_t path = 0; path < query.size(); ++path) {
        const auto count = query[path].size();
        for (size_t t = 0; t < count; ++t) {
            for (size_t h = 0; h < c.kv_heads; ++h) {
                auto* head = key[path][t].data() + h * c.dim;
                sm120::norm(head, c.dim, knorm, c.epsilon);
                sm120::rope(head, c.dim, t, c.theta);
            }
            Vector scores(t + 1);
            for (size_t h = 0; h < c.heads; ++h) {
                auto* q = query[path][t].data() + h * c.dim;
                sm120::norm(q, c.dim, qnorm, c.epsilon);
                sm120::rope(q, c.dim, t, c.theta);
                const size_t kv = h / (c.heads / c.kv_heads) * c.dim;
                for (size_t i = 0; i <= t; ++i)
                    scores[i] = float(std::inner_product(q, q + c.dim, key[path][i].data() + kv, 0.0) /
                                      std::sqrt(double(c.dim)));
                const float maximum = *std::max_element(scores.begin(), scores.end());
                double total = 0;
                for (auto& score : scores) {
                    score = std::exp(score - maximum);
                    total += score;
                }
                for (size_t k = 0; k < c.dim; ++k) {
                    double sum = 0;
                    for (size_t i = 0; i <= t; ++i)
                        sum += double(scores[i]) * value[path][i][kv + k];
                    q[k] = float(sum / total);
                }
            }
        }
    }
    return query;
}

void add(Paths& destination, const Paths& delta) {
    for (size_t p = 0; p < destination.size(); ++p)
        for (size_t t = 0; t < destination[p].size(); ++t)
            for (size_t i = 0; i < destination[p][t].size(); ++i)
                destination[p][t][i] += delta[p][t][i];
}

void write_paths(std::ostream& out, const Paths& logits) {
    out << '{';
    for (size_t path = 0; path < modes.size(); ++path) {
        if (path) out << ',';
        out << "\"" << modes[path] << "\":[";
        for (size_t t = 0; t < logits[path].size(); ++t) {
            if (t) out << ',';
            out << '[';
            for (size_t i = 0; i < logits[path][t].size(); ++i) {
                if (i) out << ',';
                const float value = logits[path][t][i];
                require(std::isfinite(value), "non-finite logits");
                out << value;
            }
            out << ']';
        }
        out << ']';
    }
    out << "}\n";
}

struct ReplayOptions {
    bool reference_only = false;
    bool all_layers = false;
    std::vector<size_t> ids{155, 284, 220, 17, 15, 15, 15};
};

ReplayOptions replay_options(int argc, char** argv) {
    ReplayOptions result;
    for (int i = 4; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--reference-only") {
            result.reference_only = true;
        } else if (flag == "--all-layers") {
            result.all_layers = true;
        } else if (flag == "--ids" && i + 1 < argc) {
            result.ids.clear();
            std::string_view value(argv[++i]);
            for (;;) {
                const auto comma = value.find(',');
                const auto part = value.substr(0, comma);
                size_t id{};
                const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), id);
                require(!part.empty() && error == std::errc{} && end == part.data() + part.size(),
                        "invalid replay ID");
                result.ids.push_back(id);
                if (comma == value.npos) break;
                value.remove_prefix(comma + 1);
            }
        } else {
            throw std::runtime_error("unknown or incomplete replay option");
        }
    }
    require(result.ids.size() >= 4, "replay needs at least four IDs");
    return result;
}

void replay(const std::filesystem::path& model, std::ostream& metrics, std::ostream& logits,
            const ReplayOptions& options) {
    const bool reference_only = options.reference_only;
    Checkpoint checkpoint(model);
    const auto c = sm120::Config::read(checkpoint.model);
    auto embedding = checkpoint.matrix("model.embed_tokens.weight", c.vocab, c.hidden);
    Tokens embedded;
    std::vector<uint16_t> row;
    for (const size_t id : options.ids) {
        embedding.read(id, 1, row);
        auto& token = embedded.emplace_back(c.hidden);
        std::transform(row.begin(), row.end(), token.begin(), bf16);
    }
    Paths states;
    for (size_t i = 0; i < (reference_only ? 1 : modes.size()); ++i) states[i] = embedded;

    const size_t q = c.heads * c.dim, kv = c.kv_heads * c.dim;
    auto run = [&](const std::string& name, size_t height, size_t width, const Paths& input, bool sample) {
        auto tensor = checkpoint.matrix(name, height, width);
        auto projected = project(tensor, input, sample && !reference_only, reference_only);
        if (sample && !reference_only) write_metrics(metrics, name, projected);
        return std::move(projected.outputs);
    };
    for (size_t layer = 0; layer < c.layers; ++layer) {
        const bool sample = options.all_layers || layer == 0 || layer == 1 || layer == c.layers / 2 || layer + 1 == c.layers;
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        auto norm = [&](const std::string& name, size_t dim) {
            return checkpoint.model.tensor(prefix + name + ".weight", {dim});
        };
        auto projection = [&](const std::string& name, size_t height, size_t width, const Paths& input) {
            return run(prefix + name + ".weight", height, width, input, sample);
        };

        auto input = states;
        normalize(input, norm("input_layernorm", c.hidden), c.epsilon);
        auto queries = projection("self_attn.q_proj", q, c.hidden, input);
        auto keys = projection("self_attn.k_proj", kv, c.hidden, input);
        auto values = projection("self_attn.v_proj", kv, c.hidden, input);
        auto context = attention(std::move(queries), std::move(keys), values, c,
                                 norm("self_attn.q_norm", c.dim), norm("self_attn.k_norm", c.dim));
        add(states, projection("self_attn.o_proj", c.hidden, q, context));

        input = states;
        normalize(input, norm("post_attention_layernorm", c.hidden), c.epsilon);
        auto gate = projection("mlp.gate_proj", c.intermediate, c.hidden, input);
        const auto up = projection("mlp.up_proj", c.intermediate, c.hidden, input);
        for (size_t p = 0; p < gate.size(); ++p)
            for (size_t t = 0; t < gate[p].size(); ++t)
                for (size_t i = 0; i < c.intermediate; ++i) {
                    auto& g = gate[p][t][i];
                    g = (g / (1 + std::exp(-g))) * up[p][t][i];
                }
        add(states, projection("mlp.down_proj", c.hidden, c.intermediate, gate));
        if (sample) std::cerr << "completed layer " << layer << '\n';
    }

    for (auto& path : states)
        if (!path.empty()) path.erase(path.begin(), path.begin() + 3);
    normalize(states, checkpoint.model.tensor("model.norm.weight", {c.hidden}), c.epsilon);
    const auto tied = checkpoint.model.number("tie_word_embeddings", 0);
    write_paths(logits, run(tied ? "model.embed_tokens.weight" : "lm_head.weight",
                            c.vocab, c.hidden, states, true));
}

void verify_codec() {
    constexpr std::array<float, 7> ties{.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    constexpr std::array<uint8_t, 7> even{0, 2, 2, 4, 4, 6, 6};
    for (size_t i = 0; i < ties.size(); ++i) {
        require(e2m1(ties[i]) == even[i], "E2M1 tie");
        require(e2m1(std::nextafter(ties[i], 0.f)) == i, "E2M1 lower neighbor");
        require(e2m1(std::nextafter(ties[i], 9.f)) == i + 1, "E2M1 upper neighbor");
        require(e2m1(-ties[i]) == (even[i] | 8), "E2M1 sign");
    }
    for (unsigned i = 0; i + 1 < e4m3_values.size(); ++i) {
        const float midpoint = (e4m3_values[i] + e4m3_values[i + 1]) / 2;
        require(e4m3(midpoint) == i + (i & 1), "E4M3 tie");
        require(e4m3(std::nextafter(midpoint, 0.f)) == i, "E4M3 lower neighbor");
        require(e4m3(std::nextafter(midpoint, 1000.f)) == i + 1, "E4M3 upper neighbor");
    }
    require(e4m3(1000) == 126 && e4m3_values[126] == 448, "E4M3 finite saturation");
    require(pack_pair(e2m1(0.5f), e2m1(-6)) == 0xf1, "FP4 nibble order");
    require(scale_index(0, 7, 128) == 515 && scale_index(31, 3, 128) == 499 &&
            scale_index(32, 0, 128) == 4 && scale_index(127, 3, 128) == 511 &&
            scale_index(128, 0, 128) == 1024, "tile boundary offsets");

    std::array<bool, 2048> occupied{};
    for (size_t row = 0; row < 129; ++row) {
        for (size_t group = 0; group < 8; ++group) {
            const auto address = scale_index(row, group, 128);
            require(address < occupied.size() && !occupied[address], "scale offset collision");
            occupied[address] = true;
            const auto within = address % compact_tile;
            const auto outer = ((within % 16) / 4) * 32 + within / 16;
            require(outer == row % row_tile && within % 4 == group % 4, "scale inverse");
            require(address / compact_tile == (row / row_tile) * 2 + group / 4, "tile order");
        }
    }
    require(std::count(occupied.begin(), occupied.end(), true) == 129 * 8, "scale padding");
    require(make_tensor_scale(6.0f) == 0x1p-7f && make_tensor_scale(0.f) == 1.f, "tensor scale");

#ifdef SM120_CHECK_CUDA_CONVERSIONS
    size_t checked = 0;
    auto check_nvidia = [&](float a, float b) {
        const __nv_fp4x2_e2m1 ref(make_float2(a, b));
        require(ref.__x == pack_pair(e2m1(a), e2m1(b)), "FP4 CUDA host conversion disagreement");
        const __nv_fp8_e4m3 scale(std::abs(a));
        require(scale.__x == e4m3(std::abs(a)) && float(scale) == e4m3_values[scale.__x],
                "FP8 CUDA host conversion disagreement");
        ++checked;
    };
    for (const float tie : ties)
        for (const float value : {std::nextafter(tie, 0.f), tie, std::nextafter(tie, 9.f)})
            check_nvidia(value, -value);
    for (unsigned i = 0; i < 65536; ++i) {
        const float value = bf16(uint16_t(i));
        if (std::isfinite(value)) check_nvidia(value, -value);
    }
    std::cout << "CUDA host conversion pairs checked " << checked << '\n';
#endif
    std::cout << "codec, nibble order and scale layout passed\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
        verify_codec();
        return 0;
    }
    require(argc >= 4,
            "usage: m04_nvfp4 MODEL projection-metrics.jsonl logits.json [--reference-only] [--all-layers] [--ids LIST]");
    const auto options = replay_options(argc, argv);
    std::ofstream metrics(argv[2]), logits(argv[3]);
    require(bool(metrics) && bool(logits), "cannot open output files");
    metrics << std::setprecision(10);
    logits << std::setprecision(std::numeric_limits<float>::max_digits10);
    replay(argv[1], metrics, logits, options);
    metrics.flush();
    logits.flush();
    require(bool(metrics) && bool(logits), "cannot finish output files");
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        std::cerr << "peak RSS KiB " << usage.ru_maxrss << '\n';
} catch (const std::exception& error) {
    std::cerr << "m04_nvfp4: " << error.what() << '\n';
    return 1;
}
