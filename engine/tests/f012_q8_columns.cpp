#include "../model_formats/qwen4_weights.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    using W = sm120::Qwen4Weights;
    W::Q8Rows src{3, 384, 384, 24, {}, {}};
    src.codes.resize(src.rows * src.code_stride);
    src.scales.resize(src.rows * src.scale_stride);
    for (size_t i = 0; i < src.codes.size(); ++i) src.codes[i] = (i * 13 + 19) & 255;
    for (size_t i = 0; i < src.scales.size(); ++i) src.scales[i] = (i * 7 + 37) & 255;
    const auto left = W::q8_column_shard(src, 0, 128);
    const auto right = W::q8_column_shard(src, 128, 384);
    assert(left.rows == 3 && left.columns == 128 && left.code_stride == 128 && left.scale_stride == 8);
    assert(right.rows == 3 && right.columns == 256 && right.code_stride == 256 && right.scale_stride == 16);
    for (size_t row = 0; row < src.rows; ++row) {
        for (size_t c = 0; c < src.columns; ++c) {
            const auto& shard = c < 128 ? left : right;
            const size_t local = c < 128 ? c : c - 128;
            assert(shard.codes[row * shard.code_stride + local] == src.codes[row * src.code_stride + c]);
        }
        for (size_t c = 0; c < src.scale_stride; ++c) {
            const auto& shard = c < 8 ? left : right;
            const size_t local = c < 8 ? c : c - 8;
            assert(shard.scales[row * shard.scale_stride + local] == src.scales[row * src.scale_stride + c]);
        }
    }
    const auto narrow = W::q8_column_shard(src, 32, 96);
    assert(narrow.columns == 64 && narrow.code_stride == 128 && narrow.scale_stride == 8);
    for (size_t row = 0; row < src.rows; ++row) {
        for (size_t c = 0; c < 64; ++c)
            assert(narrow.codes[row * narrow.code_stride + c] == src.codes[row * src.code_stride + 32 + c]);
        for (size_t c = 64; c < 128; ++c) assert(narrow.codes[row * narrow.code_stride + c] == 0);
        for (size_t c = 0; c < 4; ++c)
            assert(narrow.scales[row * narrow.scale_stride + c] == src.scales[row * src.scale_stride + 2 + c]);
        for (size_t c = 4; c < 8; ++c) assert(narrow.scales[row * narrow.scale_stride + c] == 0);
    }
    bool invalid = false;
    try { (void)W::q8_column_shard(src, 1, 129); } catch (const std::exception&) { invalid = true; }
    assert(invalid);
    invalid = false;
    try { (void)W::q8_column_shard(src, 128, 416); } catch (const std::exception&) { invalid = true; }
    assert(invalid);
    auto broken = src; broken.scales.pop_back(); invalid = false;
    try { (void)W::q8_column_shard(broken, 0, 128); } catch (const std::exception&) { invalid = true; }
    assert(invalid);
    if (argc > 1) {
        W pack(argv[1], W::Tensor::embedding);
        for (size_t layer = 3; layer < 40; layer += 4) {
        const auto matrix = pack.packed_q8_rows("text/layers/" + std::to_string(layer) + "/attention/output", 2048, 4096);
        const auto a = W::q8_column_shard(matrix, 0, 2048);
        const auto b = W::q8_column_shard(matrix, 2048, 4096);
        for (size_t row = 0; row < matrix.rows; ++row) {
            for (size_t c = 0; c < 4096; ++c) {
                const auto& shard = c < 2048 ? a : b;
                assert(shard.codes[row * shard.code_stride + (c % 2048)] == matrix.codes[row * matrix.code_stride + c]);
            }
            for (size_t c = 0; c < matrix.scale_stride; ++c) {
                const auto& shard = c < 128 ? a : b;
                assert(shard.scales[row * shard.scale_stride + (c % 128)] == matrix.scales[row * matrix.scale_stride + c]);
            }
        }
        }
        std::cout << "Feyd89 QSA outputs, 10 layers: codes/scales reconstructed bit-for-bit\n";
    }
    std::cout << "Q8 column shard tests PASS\n";
}
