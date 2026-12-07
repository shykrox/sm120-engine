#include "../runtime/qwen4_mtp_generation.hpp"
#include <cassert>
#include <stdexcept>

struct Target {
    size_t cursor = 0;
    bool fail_verify = false, fail_correction = false;
    struct Checkpoint { size_t cursor; };
    size_t position() const { return cursor; }
    size_t max_positions() const { return 64; }
    Checkpoint checkpoint() const { return {cursor}; }
    void restore(const Checkpoint& cp) { cursor = cp.cursor; }
    std::vector<float> step(uint64_t id) { if (fail_correction && id == 2) throw std::runtime_error("injected correction failure"); ++cursor; return {float(id)}; }
    std::vector<std::vector<float>> step_chunk(std::span<const uint64_t> ids) {
        if (fail_verify) throw std::runtime_error("injected target failure");
        std::vector<std::vector<float>> result;
        for (auto id : ids) result.push_back(step(id));
        return result;
    }
};
struct Draft {
    size_t cursor = 0;
    bool mismatch = false, fail_append = false;
    struct Checkpoint { size_t cursor; };
    size_t position() const { return cursor; }
    Checkpoint checkpoint() const { return {cursor}; }
    void restore(Checkpoint cp) { cursor = cp.cursor; }
    void append(std::span<const float>, uint64_t) {
        if (fail_append) throw std::runtime_error("injected draft failure");
        ++cursor;
    }
    std::pair<std::vector<float>,std::vector<float>> forward(std::span<const float>, uint64_t id) {
        ++cursor;
        return {{float(id)}, {float(mismatch ? 99 : id+1)}};
    }
};
int main() {
    const auto project_wide = [](const std::vector<float>& x) { return std::vector<float>{x[0]+1}; };
    const auto project_draft = [](const std::vector<float>& x) { return x; };
    const auto greedy = [](const std::vector<float>& x) { return uint64_t(x.at(0)); };
    for (bool mismatch : {false,true}) for (bool eos : {false,true}) {
        Target target; Draft draft; draft.mismatch = mismatch;
        const auto stop = [eos](uint64_t id) { return eos && id == 2; };
        const std::vector<uint64_t> prompt{0};
        const auto out = sm120::qwen4_generate_mtp_one(target,draft,prompt,6,project_wide,project_draft,greedy,stop);
        const std::vector<uint64_t> expected = eos ? std::vector<uint64_t>{1,2} : std::vector<uint64_t>{1,2,3,4,5,6};
        assert(out.ids == expected && target.position() == expected.size()+1 && draft.position()+1 == target.position());
        if (!eos) assert(out.accepted == (mismatch ? 0 : 3));
    }
    {
        Target target; Draft draft;
        const auto broken = [](const std::vector<float>&) -> std::vector<float> { throw std::runtime_error("injected MTP head failure"); };
        try {
            sm120::qwen4_generate_mtp_one(target,draft,std::vector<uint64_t>{0},2,project_wide,broken,greedy,[](auto){return false;});
            assert(false);
        } catch (const std::runtime_error&) {
            assert(target.position() == 1 && draft.position() == 0);
        }
    }
    {
        Target target; target.fail_correction = true; Draft draft; draft.mismatch = true;
        try {
            sm120::qwen4_generate_mtp_one(target,draft,std::vector<uint64_t>{0},2,project_wide,project_draft,greedy,[](auto){return false;});
            assert(false);
        } catch (const std::runtime_error&) {
            assert(target.position() == 1 && draft.position() == 0);
        }
    }
    Target target; target.fail_verify = true; Draft draft;
    try {
        sm120::qwen4_generate_mtp_one(target,draft,std::vector<uint64_t>{0},2,project_wide,project_draft,greedy,[](auto){return false;});
        assert(false);
    } catch (const std::runtime_error&) {
        assert(target.position() == 1 && draft.position() == 0);
    }
}
