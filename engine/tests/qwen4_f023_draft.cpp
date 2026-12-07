#include "../speculative/dflash2_config.hpp"
#include <cassert>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    auto config = sm120::detail::parse(sm120::detail::read_text(argv[2]));
    const auto parsed = sm120::speculative::DFlash2Config::read_qwen4(config, 2048, 248320, 40);
    assert(parsed.causal && parsed.conditioning_batch == 1);
    assert(parsed.layers == 5 && parsed.hidden == 2048 && parsed.vocab == 248320);
    assert(parsed.block_size == 8 && parsed.rank == 256 && parsed.top_k == 16 && parsed.window == 2048);
    assert((parsed.boundaries == std::vector<std::size_t>{20,24,28,32,36}));
    sm120::Model weights(argv[1], 45359300608ULL, 790326352ULL, config);
    auto norm = weights.tensor("hidden_norm.weight", {2048});
    assert(norm.size() == 2048 && std::all_of(norm.begin(), norm.end(), [](float v){return std::isfinite(v);}));
    bool rejected = false;
    try { sm120::Model short_file(argv[1], 45359300608ULL, 1024, config); }
    catch (const std::exception&) { rejected = true; }
    assert(rejected);
    std::cout << "Qwen4 DFlash2 original configuration and bounded BF16 section PASS\n";
}
