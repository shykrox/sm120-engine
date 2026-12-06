#pragma once

#include <cstddef>
#include <vector>

namespace sm120 {

struct Qwen4QsaTrace {
    size_t position = 0;
    std::vector<float> query, key, value, index_query, index_key, pooled_key, block_scores;
    std::vector<size_t> selected;
    std::vector<float> attended, gated, output;
#ifdef SM120_F007_QSA_TRACE
    std::vector<float> gate;
#endif
};

} // namespace sm120
