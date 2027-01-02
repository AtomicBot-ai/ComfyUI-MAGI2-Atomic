#pragma once
#include "storage.hpp"

// The sampler calls this after its final video projection at each flow step.
// A single matrix can be reused for all tokens. No adapter touches the routed bank.
class StepLoRA {
    std::vector<std::pair<T,T>> factors;
    double strength = 1.;
public:
    int count() const { return static_cast<int>(factors.size()); }
    static T schedule(int steps) {
        // The six-step study skipped two extra teacher states in each middle interval.
        if(steps==6)return at::linspace(1.,0.,17,F32).index_select(0,at::tensor({0,2,4,8,12,14,16},at::kLong));
        return at::linspace(1.,0.,steps+1,F32);
    }
    void load(int steps,const fs::path& path,at::Device dev,double scale) {
        require(steps==6 || steps==8,"expected an Atomic six- or eight-step LoRA");
        require(std::isfinite(scale) && scale>=0 && scale<=2,"invalid step LoRA strength");
        require(factors.empty(),"step LoRA already loaded");
        Mapping weights(path);
        auto md=weights.meta.at("__metadata__");
        // Adapters saved before the Hub rename still carry the original ID.
        const auto& base_model=md.at("base_model");
        const bool mini=base_model=="AtomicChat/MAGI-2-Mini" || base_model=="AtomicChat/MAGI-2-W3A8-38E";
        require(md.at("format")=="atomic-magi2-38e-velocity-v1" &&
                md.at("shift")=="7,3" && md.at("steps")==std::to_string(steps) &&
                md.at("sampler")=="euler" && md.at("components")=="video" &&
                mini && md.at("scale")=="1",
                "step LoRA does not match the model or sampler");
        if(steps==6)require(md.at("mesh")=="0,2,4,8,12,14,16","invalid six-step schedule");
        require(weights.meta.size()==size_t(steps*2+1),"unexpected step LoRA tensors");
        strength=scale;
        for(int j=0;j<steps;++j){
            auto key="step."+std::to_string(j)+".post_adapter.final_linear_video.";
            auto a=weights.tensor(key+"lora_A"),b=weights.tensor(key+"lora_B");
            require(a.sizes()==at::IntArrayRef({32,24576}) && b.sizes()==at::IntArrayRef({48,32}) &&
                    a.scalar_type()==F32 && b.scalar_type()==F32 && md.at("rank")=="32",
                    "unexpected step LoRA factors");
            require(at::isfinite(a).all().item<bool>()&&at::isfinite(b).all().item<bool>(),"nonfinite factors");
            factors.emplace_back(a.to(dev,F32,false,true),b.to(dev,F32,false,true));
        }
    }
    void apply(int step,const T& x,T output) const {
        if(factors.empty() || strength==0)return;
        const auto& [a,b]=factors.at(step);
        output.addmm_(at::mm(x,a.t()),b.t(),1,strength);
    }
};
