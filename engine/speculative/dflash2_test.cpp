#include "dflash2_config.hpp"

#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    assert(argc == 2);
    const auto json = sm120::detail::parse(sm120::detail::read_text(argv[1]));
    const auto config = sm120::speculative::DFlash2Config::read(json, 4096, 151936, 36);
    assert((config.boundaries == std::vector<std::size_t>{2, 10, 18, 26, 34}));
    assert(config.prefix_start(36) == 0);
    assert(config.prefix_start(2048) == 1);
    assert(config.prefix_start(2055) == 8);
    assert(config.window_start(32, 7) == 0);
    assert(config.window_start(2048, 7) == 8);
    assert(!config.causal && config.conditioning_batch == 64);
    assert(config.block_size == 8);
    assert(config.mask_token == 151669);
    bool incompatible = false;
    try {
        sm120::speculative::DFlash2Config::read(json, 4096, 151936, 32);
    } catch (const std::runtime_error&) {
        incompatible = true;
    }
    assert(incompatible);
    std::cout << "DFlash2 checkpoint boundaries and sliding attention window PASS\n";
}
