#pragma once
#include "qwen4_ddtree.hpp"
#include "../backends/qwen4_hc_cuda.hpp"
#include <array>
#include <chrono>
#include <span>
#include <vector>

namespace sm120 {
struct Qwen4TreeGeneration {
    std::vector<uint64_t> ids;
    std::vector<std::vector<float>> emitted_logits;
    size_t cycles=0, proposed=0, accepted=0, emitted_in_cycles=0, nonlinear_cycles=0;
    double draft_ms=0, tree_ms=0, forward_ms=0, commit_ms=0, maintenance_ms=0, decode_ms=0;
};

template<class Graph, class Draft, class Head, class Greedy, class Stop>
Qwen4TreeGeneration qwen4_generate_ddtree(Graph& target, Draft& draft, std::span<const uint64_t> input,
                                         size_t count, Head& head, Greedy greedy, Stop stop, bool capture_logits=false) {
    using Clock=std::chrono::steady_clock;
    auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    if(input.empty() || target.position()) throw std::invalid_argument("DDTree needs an empty target and prompt");
    if(input.size()>target.max_positions() || count>target.max_positions()-input.size())
        throw std::out_of_range("DDTree context exceeded");
    Qwen4TreeGeneration out; out.ids.reserve(count); if(capture_logits) out.emitted_logits.reserve(count);
    std::vector<float> wide;
    for(auto id:input) {
        auto saved=target.checkpoint(); const size_t p=target.position();
        try { wide=target.step(id); } catch(...) { target.restore(saved); draft.discard_uncommitted(p); throw; }
    }
    draft.synchronize_prefix(target.position());
    auto project_current=[&](const std::vector<float>& residual) {
        if constexpr (requires { head.resident_tree_enabled(); head.resident_single(target.last_resident_output()); }) {
            if (head.resident_tree_enabled() && !capture_logits) return head.resident_single(target.last_resident_output());
        }
        return head.forward(residual);
    };
    auto logits=project_current(wide);
    const auto decode_start=Clock::now();
    constexpr std::array<size_t,5> boundaries{20,24,28,32,36};
    while(out.ids.size()<count) {
        const uint64_t anchor=greedy(logits); const size_t p=target.position();
        auto root=target.checkpoint();
        try {
            if(stop(anchor) || count-out.ids.size()<8) {
                auto next=target.step(anchor); auto next_logits=project_current(next);
                draft.commit_prefix(target.position());
                if(capture_logits) out.emitted_logits.push_back(logits);
                out.ids.push_back(anchor); logits=std::move(next_logits);
                if(stop(anchor)) break;
                continue;
            }
            struct TimedDraft {
                Draft& draft; double proposal_ms=0;
                auto propose(int anchor, size_t position) {
                    const auto start=Clock::now(); auto result=draft.propose(anchor,position);
                    proposal_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                    return result;
                }
                auto conditional_candidates(size_t slot,int predecessor) {
                    return draft.conditional_candidates(slot,predecessor);
                }
            } timed{draft};
            auto at=Clock::now();
            auto tree=qwen4_build_dflash2_tree(timed,anchor,p,stop);
            const double build_ms=ms(at,Clock::now());
            out.draft_ms+=timed.proposal_ms; out.tree_ms+=build_ms-timed.proposal_ms;
            if(tree.nodes.empty() || tree.nodes.size()>8) throw std::logic_error("invalid DDTree budget");
            std::vector<int> parents; std::vector<uint64_t> tokens;
            for(size_t i=0;i<tree.nodes.size();++i) {
                parents.push_back(i ? int(tree.nodes[i].parent) : -1);
                tokens.push_back(tree.nodes[i].token);
            }
            at=Clock::now(); auto tx=target.begin_tree_transaction(parents,tokens,head,capture_logits);
            out.forward_ms+=ms(at,Clock::now());
            std::vector<uint64_t> predictions;
            if (!tx.result().predictions.empty()) predictions=tx.result().predictions;
            else for(const auto& row:tx.result().logits) {
                if constexpr (requires { greedy(row); }) predictions.push_back(greedy(row));
                else if constexpr (requires { head.greedy_full(row); }) predictions.push_back(head.greedy_full(row));
                else predictions.push_back(greedy(head.from_full(row)));
            }
            auto selected=speculative::select_tree_greedy(tree.nodes,anchor,predictions,stop);
            if(selected.path.empty()) throw std::logic_error("target rejected its own anchor");
            at=Clock::now(); auto committed=target.commit_tree_preserving_ancestor(tx,selected.path,root);
            out.commit_ms+=ms(at,Clock::now());
            at=Clock::now();
            for(size_t i=0;i<committed.taps.size();++i)
                for(size_t j=0;j<boundaries.size();++j) {
#ifdef SM120_F019B_RESIDENT_MOE
                    if constexpr (requires { committed.device_taps[i][j].snapshot; }) {
                        const auto& tap = committed.device_taps[i][j];
                        if (tap.snapshot) {
                            auto view = Qwen4CudaHc::snapshot_attention_row(tap.snapshot, tap.row, tap.width);
                            if constexpr (requires { draft.capture(boundaries[j],p+i,view); })
                                draft.capture(boundaries[j],p+i,view);
                            else {
                                auto host = qwen4_download_activation(view);
                                draft.capture_host(boundaries[j],p+i,host);
                            }
                            continue;
                        }
                    }
#endif
                    draft.capture_host(boundaries[j],p+i,committed.taps[i][j]);
                }
            draft.commit_prefix(target.position());
            out.maintenance_ms+=ms(at,Clock::now());
            auto next_logits=[&]() -> decltype(logits) {
                if (!tx.result().predictions.empty()) {
                    if constexpr (requires { head.from_prediction(uint64_t{}); })
                        return head.from_prediction(tx.result().predictions[selected.path.back()]);
                    else throw std::logic_error("head cannot consume compact tree prediction");
                }
                if constexpr (requires { head.from_full(tx.result().logits[selected.path.back()]); })
                    return head.from_full(tx.result().logits[selected.path.back()]);
                else return tx.result().logits[selected.path.back()];
            }();
            auto publish=std::move(committed.tokens);
            std::vector<std::vector<float>> published_logits;
            if(capture_logits) {
                published_logits.push_back(logits);
                for(size_t i=1;i<selected.path.size();++i)
                    published_logits.push_back(tx.result().logits[selected.path[i-1]]);
            }
            if(!selected.stopped && selected.correction) {
                auto corrected=target.step(*selected.correction);
                next_logits=project_current(corrected);
                at=Clock::now(); draft.commit_prefix(target.position()); out.maintenance_ms+=ms(at,Clock::now());
                if(capture_logits) published_logits.push_back(tx.result().logits[selected.path.back()]);
                publish.push_back(*selected.correction);
            }
            if(publish.size()>8 || publish.size()>count-out.ids.size())
                throw std::logic_error("DDTree cycle emitted too many tokens");
            for(size_t i=0;i<selected.path.size();++i) if(selected.path[i]!=i) { ++out.nonlinear_cycles; break; }
            ++out.cycles; out.proposed+=tree.nodes.size()-1; out.accepted+=selected.path.size()-1;
            out.emitted_in_cycles+=publish.size();
            out.ids.insert(out.ids.end(),publish.begin(),publish.end());
            if(capture_logits) for(auto& row:published_logits) out.emitted_logits.push_back(std::move(row));
            logits=std::move(next_logits);
            if(selected.stopped || (!publish.empty() && stop(publish.back()))) break;
        } catch(...) {
            auto error=std::current_exception();
            try { target.restore_tree_ancestor_checked(root); draft.rewind(p); }
            catch(...) { throw std::runtime_error("DDTree cycle failed and target/draft rollback failed"); }
            std::rethrow_exception(error);
        }
    }
    out.decode_ms=ms(decode_start,Clock::now());
    return out;
}
}
