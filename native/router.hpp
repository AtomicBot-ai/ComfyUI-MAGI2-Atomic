#pragma once
#include "storage.hpp"
#include <array>

// For select38, the order in route.safetensors is the physical storage order.
// Full score computation remains available to compare near-ties at the top-k boundary.
class Select38 {
    struct Weights { T gate,bias; };
    std::array<Weights,36> cache;
    T active,map,mask;
    at::Device device;
    bool compact;

public:
    Select38(const fs::path& dir,const JSON& cfg,at::Device d,bool narrow):device(d),compact(narrow) {
        const auto& moe=cfg.at("moe_config");
        require(cfg.at("num_layers")==40 && cfg.at("hidden_size")==6144 &&
                cfg.at("mhc_config").at("num_stream")==4 && cfg.at("atomic_packed_experts")==38 &&
                moe.at("num_heads")==16 && moe.at("num_experts")==256 && moe.at("top_k")==8 &&
                moe.at("route_scale")==5.16 && moe.at("expert_intermediate_size")==2048 &&
                moe.at("split_merge_intermediate_size")==8192 && moe.at("moe_layers").size()==36,
                "Expected MAGI-2 W3A8-38E geometry");
        for(int l=0;l<36;++l)
            require(moe.at("moe_layers").at(l)==l+2,"Unexpected Mini layer order");

        auto path=dir/"route.safetensors";
        require(fs::file_size(path)<=2*1024*1024,"Invalid Mini routing file size");
        Mapping route(path);
        std::array<unsigned char,SHA256_DIGEST_LENGTH> digest{};
        require(SHA256(static_cast<const unsigned char*>(route.base),route.size,digest.data()),
                "Cannot hash route.safetensors");
        string hex;
        for(auto byte:digest) {
            constexpr char digits[]="0123456789abcdef";
            hex+=digits[byte>>4];
            hex+=digits[byte&15];
        }
        require(cfg.at("atomic_packed_route_sha256")==hex,"Mini route checksum mismatch");
        auto field=[&](string key,at::ScalarType dtype) {
            auto t=route.tensor(key);
            require(t.scalar_type()==dtype && t.sizes()==at::IntArrayRef({36,16,1,256}),
                    "Invalid Mini route field: "+key);
            return t;
        };
        auto flags=field("keep",at::kByte), slots=field("map",at::kByte), penalty=field("bias",F32);
        auto keep=flags.data_ptr<uint8_t>(), ids=slots.data_ptr<uint8_t>();
        auto bias=penalty.data_ptr<float>();
        active=at::empty({36,16,38},at::kLong);
        auto logical=active.data_ptr<int64_t>();
        for(int bank=0;bank<36*16;++bank) {
            std::array<bool,38> seen{};
            int live=0;
            for(int e=0;e<256;++e) {
                int i=bank*256+e, p=ids[i];
                require(keep[i]<=1 && p<38 && bias[i]==(keep[i]?0.f:-1000000.f),
                        "Invalid Mini mask or physical expert ID");
                if(!keep[i])continue;
                require(!seen[p],"Duplicate Mini physical expert ID");
                logical[bank*38+p]=e;
                seen[p]=true;
                ++live;
            }
            require(live==38,"Incomplete Mini expert bank");
        }
        // Views into the mmap must not outlive this constructor.
        if(!compact) {
            map=slots.view({36,16,256}).to(d,at::kLong,false,true);
            mask=penalty.to(d,F32,false,true);
        }
    }
    void prepare(int l,T gate,T bias) {
        require(l>=0 && l<36,"unexpected packed layer");
        auto& w=cache.at(l);
        if (w.gate.defined()) return;
        require(gate.numel()==16*256*512 && bias.numel()==16*256 && gate.is_cpu() && bias.is_cpu(),
                "invalid router weights");
        gate=gate.view({16,256,512});
        bias=bias.view({16,1,256});
        if(compact) {
            gate=gate.gather(1,active[l].unsqueeze(2).expand({16,38,512}));
            bias=bias.gather(2,active[l].unsqueeze(1));
        }
        w.gate=gate.to(device,F32,false,true);
        w.bias=bias.to(device,F32,false,true);
    }
    bool ready(int l) const {return cache.at(l).gate.defined();}
    std::pair<T,T> route(int l,int a,const T& input) const {
        const auto& w=cache.at(l);
        auto p=at::sigmoid(at::mm(input.to(F32),w.gate[a].t()));
        auto scores=p+w.bias[a];
        if(!compact)scores.add_(mask[l][a]);
        auto indices=std::get<1>(scores.topk(8,1,true,true)).contiguous();
        auto chosen=p.gather(1,indices);
        auto norm=(chosen/chosen.sum(1,true).clamp_min(1.e-12)*5.16).contiguous();
        if(!compact)indices=map[l][a].index_select(0,indices.flatten()).view({-1,8});
        return {indices,norm};
    }
};
