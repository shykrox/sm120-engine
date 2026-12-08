#pragma once
#include "qwen4_hc_cuda.hpp"
#include <memory>
#include <span>
#include <cstdint>
#include <vector>
namespace sm120 {
struct Qwen4Dflash2Traffic {
    uint64_t weights_h2d=0, embedding_h2d=0, head_hidden_d2h=0, head_logits_h2d=0, captures=0;
    uint64_t draft_head_batches=0;
};
struct Qwen4Dflash2Candidate { int token; double log_probability; };
struct Qwen4Dflash2Trace {
    std::vector<int> tokens, candidates;
    std::vector<float> unary;
    std::vector<uint16_t> selector_hidden, conditioning_input, conditioned, full_logits, head_input, layer_norms, first_layer_stages;
    std::vector<float> selector_hidden_f32;
    std::vector<uint16_t> all_layer_stages;
    std::vector<uint16_t> conditioning_history;
    std::vector<uint16_t> diagnostic_kv;
};
class Qwen4Weights;
class Qwen4CudaHead;
class Model;
namespace speculative { struct DFlash2Config; }
// Experimental synchronous bridge; weights remain BF16 from the source section.
class Qwen4CudaDflash2 {
    struct Storage;
    std::unique_ptr<Storage> storage_;
public:
    Qwen4CudaDflash2(Qwen4Weights&, const Model&, const speculative::DFlash2Config&,
                     Qwen4CudaHead&, Qwen4CudaHead&, size_t capacity, int device);
    ~Qwen4CudaDflash2();
    void capture(size_t boundary, size_t position, Qwen4DeviceActivation);
    void capture_host(size_t boundary, size_t position, std::span<const float> input);
    std::vector<int> propose(int anchor, size_t position);
    // Discard later taps and rebuild draft KV from the retained sliding window.
    void rewind(size_t position);
    // Publish a verified prefix, invalidating captures after it.
    void commit_prefix(size_t position);
    // Establish a prefetched prefix before the first speculative cycle.
    void synchronize_prefix(size_t position);
    void discard_uncommitted(size_t position);
    Qwen4Dflash2Trace propose_trace(int anchor, size_t position);
    std::vector<Qwen4Dflash2Candidate> conditional_candidates(size_t slot, int predecessor);
    Qwen4Dflash2Traffic traffic() const;
    std::vector<uint16_t> prefix_cache(size_t position) const;
};
}
