#include "m06_greedy_block.hpp"

#include <array>
#include <cassert>
#include <vector>

using sm120::speculative::m06::decide_greedy_block;

int main() {
    {
        const std::array proposals{4, 9, 2};
        const std::array after{9, 2, 7};
        const auto result = decide_greedy_block(proposals, after, 4);
        assert(result.accepted == 3);
        assert(result.next_token == 7);
        assert((result.emitted == std::vector<int>{4, 9, 2, 7}));
    }
    {
        const std::array proposals{5, 9, 2};
        const std::array after{8, 2, 7};
        const auto result = decide_greedy_block(proposals, after, 4);
        assert(result.accepted == 0);
        assert(result.next_token == 4);
        assert((result.emitted == std::vector<int>{4}));
    }
    {
        const std::array proposals{4, 9, 3};
        const std::array after{9, 2, 7};
        const auto result = decide_greedy_block(proposals, after, 4);
        assert(result.accepted == 2);
        assert(result.committed == 2);
        assert(result.next_token == 2);
        assert((result.emitted == std::vector<int>{4, 9, 2}));
    }
    {
        const std::array proposals{4, 9, 2, 99};
        const std::array after{9, 2, 151645, 17};
        const auto result = decide_greedy_block(proposals, after, 4, 151645);
        assert(result.accepted == 3);
        assert(result.committed == 3);
        assert(result.stopped_on_eos);
        assert((result.emitted == std::vector<int>{4, 9, 2, 151645}));
    }
    {
        const std::array proposals{4, 8};
        const std::array after{151645, 17};
        const auto result = decide_greedy_block(proposals, after, 4, 151645);
        assert(result.accepted == 1);
        assert(result.committed == 1);
        assert(result.stopped_on_eos);
        assert((result.emitted == std::vector<int>{4, 151645}));
    }
    {
        const std::array proposals{7};
        const std::array after{5};
        const auto result = decide_greedy_block(proposals, after, 151645, 151645);
        assert(result.accepted == 0);
        assert(result.committed == 0);
        assert(result.stopped_on_eos);
        assert((result.emitted == std::vector<int>{151645}));
    }
}
