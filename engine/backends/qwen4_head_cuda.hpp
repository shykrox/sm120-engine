#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace sm120 {

class Qwen4Head;
struct Qwen4DeviceActivation;

struct Qwen4CudaHeadBest {
    size_t id;
    float logit;
};

struct Qwen4CudaHeadResult {
    std::optional<Qwen4CudaHeadBest> best;
    std::vector<float> logits;
};

// GPU vocabulary shard. The source must outlive the session.
class Qwen4CudaHead {
    struct Storage;
    const Qwen4Head& head_;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaHead(const Qwen4Head& head, int device);
    Qwen4CudaHead(const Qwen4Head& head, int device, size_t first_row, size_t rows);
    ~Qwen4CudaHead();

    std::vector<float> project(std::span<const float> collapsed);
    std::vector<float> forward(std::span<const float> residual);

    void set_public_ids(const std::vector<bool>& global_mask);
    // Returns a global token ID, or nullopt if this shard has no public token.
    std::optional<Qwen4CudaHeadBest> greedy(std::span<const float> collapsed);

    // Call on the shard beside the final residual. Both shards must cover the vocabulary.
    void enable_resident(Qwen4CudaHead& peer);
    // The returned view and event remain valid until this head is used again.
    Qwen4DeviceActivation collapse_device(Qwen4DeviceActivation residual);
    // Full logits are returned on request or when the greedy ID is a stop token.
    Qwen4CudaHeadResult evaluate_resident(Qwen4DeviceActivation residual, Qwen4CudaHead& peer,
                                         bool greedy, std::span<const uint64_t> stop_ids = {});
    // One to eight contiguous token-major residuals. The view size is count * 4 * hidden.
    // Returns one result per token. Greedy returns only best; full mode returns global logits.
    std::vector<Qwen4CudaHeadResult> evaluate_resident_batch(Qwen4DeviceActivation residuals,
                                                            size_t count, Qwen4CudaHead& peer,
                                                            bool greedy);
    // BF16 input and optional BF16 diagnostic logits are token-major on GPU0;
    // ids and unary are GPU0 arrays of count * 16. The stream is a GPU0 CUDA
    // stream. This call waits for that stream and drains both head streams
    // before returning, so all buffers may be reused after return.
    void project_draft_top16(const void* input, size_t count, size_t vocab, size_t width,
                             void* stream, Qwen4CudaHead& peer, int* ids, float* unary,
                             void* diagnostic_logits = nullptr);
};

} // namespace sm120
