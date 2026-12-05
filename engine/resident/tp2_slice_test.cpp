#include "tp2_slice.hpp"

#include <iostream>
#include <vector>

using namespace sm120::resident;

int main() {
    std::vector<unsigned char> matrix(48);
    for (size_t i = 0; i < matrix.size(); ++i) matrix[i] = static_cast<unsigned char>(i);
    for (const auto axis : {MatrixAxis::rows, MatrixAxis::columns}) {
        for (size_t rank : {0, 1}) {
            std::vector<unsigned char> expected;
            for (size_t i = 0; i < matrix.size(); ++i) {
                const size_t owner = axis == MatrixAxis::rows ? (i / 12) / 2 : (i % 12) / 6;
                if (owner == rank) expected.push_back(matrix[i]);
            }
            MatrixHalf shard(4, 6, rank, axis);
            for (const size_t chunk_size : {2, 8, 14, 48}) {
                std::vector<unsigned char> actual;
                for (size_t offset = 0; offset < matrix.size(); offset += chunk_size) {
                    auto start = matrix.begin() + offset;
                    std::vector<unsigned char> chunk(start, start + std::min(chunk_size, matrix.size() - offset));
                    const auto packed = shard.compact(offset, chunk);
                    actual.insert(actual.end(), chunk.begin(), chunk.begin() + packed);
                }
                if (actual != expected || actual.size() != shard.bytes()) return 1;
            }
        }
    }
    std::cout << "TP2 row and column BF16 slicing across chunk boundaries PASS\n";
}
