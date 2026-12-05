#include "../model_formats/model.hpp"
#include "../model_formats/packed_v1.hpp"
#include "../runtime/qwen.hpp"

#include <array>
#include <iostream>

namespace {
using sm120::Vector;
namespace format = sm120::packed_v1;

std::array<float, 127> scale_table() {
    std::array<float, 127> values{};
    for (unsigned i = 0; i < values.size(); ++i) {
        const int exponent = (i >> 3) & 15;
        const int mantissa = i & 7;
        values[i] = exponent ? std::ldexp(1.0f + mantissa / 8.0f, exponent - 7)
                             : std::ldexp(float(mantissa), -9);
    }
    return values;
}

template<std::size_t N> unsigned nearest(const std::array<float, N>& table, float value) {
    auto upper = std::lower_bound(table.begin(), table.end(), value);
    if (upper == table.end()) return N - 1;
    const unsigned i = upper - table.begin();
    if (!i) return i;
    const float lower_error = value - table[i-1], upper_error = table[i] - value;
    return lower_error < upper_error || (lower_error == upper_error && i % 2) ? i-1 : i;
}

std::uint8_t code(float value) {
    constexpr std::array levels{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return static_cast<std::uint8_t>(nearest(levels, std::fabs(value)) | (std::signbit(value) ? 8 : 0));
}

void prepack(const sm120::Model& model, const std::filesystem::path& destination,
             const std::string& name, std::size_t rows, std::size_t width) {
    format::validate_shape(rows, width);
    const auto w = model.tensor(name, {rows, width});
    float maximum = 0;
    for (float sample : w) {
        if (!std::isfinite(sample)) throw std::runtime_error("Non-finite source weight: " + name);
        maximum = std::max(maximum, std::abs(sample));
    }
    const float global = maximum == 0 ? 1 :
        std::ldexp(1.0f, std::ilogb(double(maximum) / 6.0) - 7);
    if (!(global > 0) || !std::isfinite(global)) throw std::runtime_error("Invalid tensor scale");
    const auto levels = scale_table();
    std::vector<std::uint8_t> payload(w.size() / 2), scales(format::scale_bytes(rows, width));
    #pragma omp parallel for
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t group = 0; group < width / 16; ++group) {
            const std::size_t start = row * width + group * 16;
            float peak = 0;
            for (std::size_t i = 0; i < 16; ++i)
                peak = std::max(peak, std::abs(w[start+i] / global));
            const auto idx = nearest(levels, peak / 6.0f);
            const auto tile = (row / 128) * (width / 64) + group / 4;
            const auto offset = (row % 32) * 16 + (row % 128 / 32) * 4 + group % 4;
            scales[tile * 512 + offset] = static_cast<std::uint8_t>(idx);
            const float inverse = idx ? 1.0f / levels[idx] : 0.0f;
            for (std::size_t i = 0; i < 16; i += 2) {
                const auto lo = code((w[start+i] / global) * inverse);
                const auto hi = code((w[start+i+1] / global) * inverse);
                payload[(start+i) / 2] = lo | (hi << 4);
            }
        }
    }
    std::ofstream out(format::file(destination, name), std::ios::binary);
    format::write_header(out, rows, width, global);
    out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    out.write(reinterpret_cast<const char*>(scales.data()), scales.size());
    out.close();
    if (!out) throw std::runtime_error("Could not write " + name);
    std::cout << name << ' ' << rows << ' ' << width << '\n';
}
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("Usage: sm120-pack MODEL NEW_OUTPUT_DIRECTORY");
    sm120::Model model{std::filesystem::path(argv[1])};
    const auto c = sm120::Config::read(model);
    if (model.number("tie_word_embeddings", 0))
        throw std::runtime_error("Prepack v1 supports an untied head");
    const std::filesystem::path dest(argv[2]);
    if (!std::filesystem::create_directory(dest))
        throw std::runtime_error("Output directory must be new");
    for (std::size_t layer = 0; layer < c.layers; ++layer) {
        const std::string base = "model.layers." + std::to_string(layer) + ".";
        auto emit = [&](const char* name, std::size_t n, std::size_t k) {
            prepack(model, dest, base + name + ".weight", n, k);
        };
        emit("self_attn.q_proj", c.heads*c.dim, c.hidden);
        emit("self_attn.k_proj", c.kv_heads*c.dim, c.hidden);
        emit("self_attn.v_proj", c.kv_heads*c.dim, c.hidden);
        emit("self_attn.o_proj", c.hidden, c.heads*c.dim);
        emit("mlp.gate_proj", c.intermediate, c.hidden);
        emit("mlp.up_proj", c.intermediate, c.hidden);
        emit("mlp.down_proj", c.hidden, c.intermediate);
    }
    prepack(model, dest, "lm_head.weight", c.vocab, c.hidden);
} catch (const std::exception& e) {
    std::cerr << "sm120-pack: " << e.what() << '\n';
    return 1;
}
