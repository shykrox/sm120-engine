#pragma once

#include "tp2_slice.hpp"
#include "../model_formats/packed_v1.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace sm120::resident {

struct ModelOptShard {
    size_t rows, width;
    packed_v1::ModelOptScales globals;
    std::vector<uint8_t> payload, scales;
};

inline ModelOptShard read_modelopt_shard(std::istream& source, size_t rows, size_t width,
                                         int rank, MatrixAxis axis) {
    packed_v1::validate_shape(rows, width);
    if (rank != 0 && rank != 1) throw std::invalid_argument("Invalid ModelOpt TP2 rank");
    const bool row_shard = axis == MatrixAxis::rows;
    const size_t local_rows = row_shard ? rows / 2 : rows;
    const size_t local_width = row_shard ? width : width / 2;
    packed_v1::validate_shape(local_rows, local_width);
    const auto globals = packed_v1::read_modelopt_header(source, rows, width);
    const size_t payload_bytes = rows * (width / 2);
    const size_t scale_bytes = packed_v1::scale_bytes(rows, width);
    source.seekg(0, std::ios::end);
    if (source.tellg() != std::streamoff(packed_v1::modelopt_header_bytes + payload_bytes + scale_bytes) ||
        !source.seekg(packed_v1::modelopt_header_bytes))
        throw std::runtime_error("Invalid ModelOpt projection length");
    std::vector<uint8_t> payload(payload_bytes), scales(scale_bytes);
    if (!source.read(reinterpret_cast<char*>(payload.data()), payload.size()) ||
        !source.read(reinterpret_cast<char*>(scales.data()), scales.size()))
        throw std::runtime_error("Incomplete ModelOpt projection");
    ModelOptShard shard{local_rows, local_width, globals,
                        std::vector<uint8_t>(local_rows * (local_width / 2)),
                        std::vector<uint8_t>(packed_v1::scale_bytes(local_rows, local_width))};
    const size_t row_start = row_shard ? rank * local_rows : 0;
    const size_t column_start = row_shard ? 0 : rank * local_width;
    for (size_t row = 0; row < local_rows; ++row) {
        const size_t from = (row_start + row) * (width / 2) + column_start / 2;
        std::copy_n(payload.data() + from, local_width / 2, shard.payload.data() + row * (local_width / 2));
        for (size_t tile = 0; tile < local_width / 64; ++tile) {
            // A K64 tile contains four K16 scales per row in 32-row subtiles.
            const size_t from_row = row_start + row;
            const size_t from_tile = from_row / 128 * (width / 64) + column_start / 64 + tile;
            const size_t to_tile = row / 128 * (local_width / 64) + tile;
            const size_t from_scale = from_tile * 512 + (from_row % 32) * 16 + (from_row % 128 / 32) * 4;
            const size_t to_scale = to_tile * 512 + (row % 32) * 16 + (row % 128 / 32) * 4;
            std::copy_n(scales.data() + from_scale, 4, shard.scales.data() + to_scale);
        }
    }
    return shard;
}

}
