#pragma once

#include <algorithm>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

namespace sm120::resident {

enum class MatrixAxis { rows, columns };

class MatrixHalf {
    size_t total_bytes;
    size_t period;
    size_t start;

public:
    MatrixHalf(size_t rows, size_t columns, size_t rank, MatrixAxis axis) {
        const size_t split = axis == MatrixAxis::rows ? rows : columns;
        if (!rows || !columns || split % 2 || rank > 1 ||
            columns > std::numeric_limits<size_t>::max() / 2 / rows)
            throw std::invalid_argument("Invalid TP2 BF16 matrix shape or rank");
        total_bytes = rows * columns * 2;
        period = axis == MatrixAxis::rows ? total_bytes : columns * 2;
        start = rank * (period / 2);
    }

    size_t bytes() const { return total_bytes / 2; }

    // Keep this rank's ranges from each row, or its single contiguous range of rows.
    size_t compact(size_t offset, std::span<unsigned char> chunk) const {
        if (offset > total_bytes || chunk.size() > total_bytes - offset || offset % 2 || chunk.size() % 2)
            throw std::invalid_argument("Invalid TP2 BF16 tensor chunk");
        const size_t end = offset + chunk.size();
        size_t packed = 0;
        for (size_t cursor = offset; cursor < end;) {
            const size_t base = cursor - cursor % period;
            const size_t from = std::max(cursor, base + start);
            const size_t to = std::min(end, base + start + period / 2);
            if (from < to) {
                const size_t count = to - from;
                std::memmove(chunk.data() + packed, chunk.data() + from - offset, count);
                packed += count;
            }
            cursor = base + period;
        }
        return packed;
    }
};

}
