#include "tp2_modelopt.hpp"

#include <cassert>
#include <iostream>
#include <sstream>

using namespace sm120::resident;

int main() {
    constexpr size_t rows = 128, width = 128;
    std::ostringstream data(std::ios::binary);
    const uint64_t shape[]{rows, width};
    const float scalars[]{0.125f, 4.0f};
    data.write("SM120P42", 8);
    data.write(reinterpret_cast<const char*>(shape), sizeof(shape));
    data.write(reinterpret_cast<const char*>(scalars), sizeof(scalars));
    for (size_t r = 0; r < rows; ++r)
        for (size_t k = 0; k < width / 2; ++k)
            data.put(static_cast<char>(r * 3 + k));
    // The tags distinguish both K64 tiles and all four 32-row subtiles.
    for (size_t tile = 0; tile < 2; ++tile)
        for (size_t inner_row = 0; inner_row < 32; ++inner_row)
            for (size_t subtile = 0; subtile < 4; ++subtile)
                for (size_t group = 0; group < 4; ++group)
                    data.put(static_cast<char>(1 + tile * 64 + subtile * 9 + group));
    for (int rank = 0; rank < 2; ++rank) {
        std::istringstream row_source(data.str(), std::ios::binary);
        const auto row = read_modelopt_shard(row_source, rows, width, rank, MatrixAxis::rows);
        assert(row.rows == 64 && row.width == 128);
        assert(row.globals.weight == 0.125f && row.globals.activation == 4.0f);
        assert(row.payload.size() == 4096 && row.scales.size() == 1024);
        assert(row.payload[0] == uint8_t(rank * 192));
        assert(row.payload[4095] == uint8_t((rank * 64 + 63) * 3 + 63));
        assert(row.scales[0] == 1 + rank * 18);
        assert(row.scales[7] == 13 + rank * 18);
        assert(row.scales[8] == 0 && row.scales[15] == 0);
        assert(row.scales[512] == 65 + rank * 18);
        assert(row.scales[1023] == 0);

        std::istringstream column_source(data.str(), std::ios::binary);
        const auto column = read_modelopt_shard(column_source, rows, width, rank, MatrixAxis::columns);
        assert(column.rows == 128 && column.width == 64);
        assert(column.globals.weight == row.globals.weight && column.globals.activation == row.globals.activation);
        assert(column.payload.size() == 4096 && column.scales.size() == 512);
        assert(column.payload[0] == rank * 32);
        assert(column.payload[32] == rank * 32 + 3);
        assert(column.scales[0] == 1 + rank * 64);
        assert(column.scales[511] == 31 + rank * 64);
    }
    for (const auto& malformed : {data.str().substr(1), data.str().substr(0, data.str().size() - 1), data.str() + "!"}) {
        std::istringstream source(malformed, std::ios::binary);
        bool rejected = false;
        try { (void)read_modelopt_shard(source, rows, width, 0, MatrixAxis::columns); }
        catch (const std::runtime_error&) { rejected = true; }
        assert(rejected);
    }
    std::istringstream unaligned(data.str(), std::ios::binary);
    bool rejected = false;
    try { (void)read_modelopt_shard(unaligned, rows, 64, 0, MatrixAxis::columns); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "TP2 ModelOpt payload, tiled local scales and global scales PASS\n";
}
