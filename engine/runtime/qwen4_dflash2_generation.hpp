#pragma once
#include "qwen4_verify.hpp"
#include <array>
#include <chrono>
#include <span>
#include <vector>
namespace sm120 {
struct Qwen4Dflash2Generation {
    std::vector<uint64_t> ids;
    std::vector<std::vector<float>> emitted_logits;
    size_t proposed=0, accepted=0, direct_restores=0, replay_rollbacks=0, cycles=0;
    double prefill_ms=0, draft_ms=0, verification_ms=0, transaction_ms=0, maintenance_ms=0, decode_ms=0;
};
// One target anchor + seven genuine draft proposals. The caller must attach
// the draft tap observer to the target before entering this function.
template<class Graph,class Draft,class Project,class Greedy,class Stop>
Qwen4Dflash2Generation qwen4_generate_dflash2(Graph& target,Draft& draft,
    std::span<const uint64_t> input,size_t count,Project project,Greedy greedy,Stop stop,bool capture_logits=false) {
    using Clock=std::chrono::steady_clock;
    auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    if(input.empty() || target.position()) throw std::invalid_argument("DFlash2 requires an empty target and nonempty prompt");
    if(input.size()>target.max_positions() || count>target.max_positions()-input.size()) throw std::out_of_range("DFlash2 context exceeded");
    Qwen4Dflash2Generation out; out.ids.reserve(count); if(capture_logits) out.emitted_logits.reserve(count);
    const auto prefill_start=Clock::now(); std::vector<float> wide;
    for(auto id:input) {
        auto saved=target.checkpoint(); const size_t position=target.position();
        try { wide=target.step(id); }
        catch(...) { target.restore(saved); draft.discard_uncommitted(position); throw; }
    }
    draft.synchronize_prefix(target.position());
    auto logits=project(wide); const auto decode_start=Clock::now(); out.prefill_ms=ms(prefill_start,decode_start);
    while(out.ids.size()<count) {
        const uint64_t anchor=greedy(logits); const size_t p=target.position();
        if(stop(anchor) || count-out.ids.size()<8) {
            auto saved=target.checkpoint();
            try {
                auto next=target.step(anchor);
                auto next_logits=project(next);
                draft.commit_prefix(target.position());
                if(capture_logits) out.emitted_logits.push_back(logits);
                out.ids.push_back(anchor); logits=std::move(next_logits);
            } catch(...) { target.restore(saved); draft.rewind(p); throw; }
            if(stop(anchor)) break;
            continue;
        }
        auto transaction_start=Clock::now(); auto saved=target.checkpoint();
        out.transaction_ms+=ms(transaction_start,Clock::now());
        try {
            auto start=Clock::now(); auto proposed=draft.propose(int(anchor),p);
            out.draft_ms+=ms(start,Clock::now());
            if(proposed.size()!=7) throw std::runtime_error("DFlash2 must return seven proposals");
            std::array<uint64_t,8> block{}; block[0]=anchor;
            for(size_t i=0;i<7;++i) {
                if(proposed[i]<0) throw std::runtime_error("invalid DFlash2 proposed token");
                block[i+1]=uint64_t(proposed[i]);
            }
            auto checked=qwen4_verify_greedy(target,logits,block,project,greedy,stop,&saved);
            out.verification_ms+=checked.verification_ms;
            out.transaction_ms+=checked.checkpoint_ms+checked.rollback_ms;
            if(!checked.accepted) throw std::logic_error("target rejected its own greedy anchor");
            auto maintenance=Clock::now(); draft.commit_prefix(target.position());
            out.maintenance_ms+=ms(maintenance,Clock::now());
            ++out.cycles; out.proposed+=7; out.accepted+=checked.accepted-1;
            if(checked.accepted<8) { if(checked.used_prefix_snapshot) ++out.direct_restores; else ++out.replay_rollbacks; }
            std::vector<uint64_t> publish(block.begin(),block.begin()+checked.accepted);
            std::vector<std::vector<float>> publish_logits;
            if(capture_logits) publish_logits.assign(checked.logits.begin(),checked.logits.begin()+checked.accepted);
            if(!checked.stopped && checked.accepted<8) {
                if(!checked.correction) throw std::logic_error("missing DFlash2 correction");
                const auto correction=*checked.correction;
                auto corrected=target.step(correction);
                auto next_logits=project(corrected);
                maintenance=Clock::now(); draft.commit_prefix(target.position());
                out.maintenance_ms+=ms(maintenance,Clock::now());
                if(capture_logits) publish_logits.push_back(checked.next_logits);
                publish.push_back(correction); logits=std::move(next_logits);
            } else logits=std::move(checked.next_logits);
            out.ids.insert(out.ids.end(),publish.begin(),publish.end());
            if(capture_logits) for(auto& x:publish_logits) out.emitted_logits.push_back(std::move(x));
            if(checked.stopped || (!publish.empty() && stop(publish.back()))) break;
        } catch(...) {
            target.restore(saved); draft.rewind(p); throw;
        }
    }
    out.decode_ms=ms(decode_start,Clock::now()); return out;
}
}
