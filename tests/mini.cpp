#include "../native/router.hpp"
#include "../native/step_lora.hpp"
#include "../native/workspace.hpp"
#include <iostream>
#include <stdexcept>
static void check_workspace() {
    auto check=[](bool ok){ if (!ok) throw std::runtime_error("invalid workspace size"); };
    for(int n=1;n<=125000;++n)for(int e:{38,256}){
        magi2::Workspace w(n,e,128,true,true);
        const size_t m=w.m, rows=n;
        check(m>=rows*8 && w.tiles==(n*8+127)/128+e-1);
        check(w.phase_a>=w.before_rot+rows*768+256*m+2*(m+rows) && w.phase_a>=1026*m);
        check(w.phase_b>=2048*m && w.phase_b>=w.before_output+512*m);
        check((w.phase_a+w.phase_b)%8==0);
        const size_t index_bytes=3*w.tiles*sizeof(void*)+(257+w.tiles+m+8*rows)*sizeof(int);
        check(w.bytes>=2*(w.phase_a+w.phase_b)+index_bytes);
        // Place one routed row on each of e-1 experts, then all remaining rows on the last.
        int singles=std::min(e-1,n*8);
        check(singles+(n*8-singles+127)/128<=w.tiles);
    }
    magi2::Workspace a(15239,38,128,true,true);
    check(a.bytes==780097836);
    std::cout << "250000 INT8 workspace layouts passed\n";
}

int main(int argc,char** argv) try {
    require(argc==2||argc==3||argc==4,"usage: magi-mini-check MODEL_DIR [LORA8 [LORA6]]");
    c10::InferenceMode mode;
    at::manual_seed(8731);
    at::set_num_threads(3);
    check_workspace();
    const fs::path model(argv[1]);
    auto cfg=read_json(model/"config.json");
    Mapping routes(model/"route.safetensors");
    auto flags=routes.tensor("keep").to(at::kBool);
    auto slots=routes.tensor("map").to(at::kLong);
    Select38 wide(model,cfg,at::kCPU,false),narrow(model,cfg,at::kCPU,true);
    auto gates=at::randn({16,256,512},F32)*0.02;
    // Large margins give a deterministic ID test. Near-ties can change order on hardware.
    auto bias=at::arange(256,F32).reshape({1,1,256}).repeat({16,1,1})*1.25;
    auto input=at::randn({17,512},F32);
    double max_err=0;
    for(int l=0;l<36;l++){
        wide.prepare(l,gates,bias); narrow.prepare(l,gates,bias);
        for(int a=0;a<16;a++){
            // Independently enumerate the eight highest retained logical IDs.
            auto live=at::nonzero(flags[l][a].flatten()).flatten();
            auto best=live.flip({0}).narrow(0,0,8);
            auto expected=slots[l][a].flatten().index_select(0,best);
            auto [i,p]=wide.route(l,a,input);
            require(at::equal(i,expected.expand_as(i)),"Incorrect physical slot order");
            auto [j,q]=narrow.route(l,a,input);
            require(at::equal(i,j) && i.min().item<int>()>=0 && i.max().item<int>()<38,"ID mismatch");
            max_err=std::max(max_err,at::max(at::abs(p-q)).item<double>());
            require(at::allclose(q.sum(1),at::full({17},5.16,F32),1e-5,1e-6),"bad normalization");
        }
    }
    require(max_err<1.e-5,"routing scale mismatch");
    std::cout<<"576 masked banks matched, maximum scale error "<<max_err<<'\n';
    require(at::equal(StepLoRA::schedule(6)*16,at::tensor({16,14,12,8,4,2,0},F32)),"bad six-step mesh");
    require(at::equal(StepLoRA::schedule(8),at::linspace(1.,0.,9,F32)),"bad eight-step schedule");
    for(int f=2;f<argc;f++){
        StepLoRA adapter;
        int n=(f==2)?8:6;
        adapter.load(n,argv[f],at::kCPU,1);
        auto times=StepLoRA::schedule(n);
        require(times.size(0)==n+1 && times[0].item<float>()==1 && times[n].item<float>()==0,"bad schedule");
        auto x=at::randn({13,24576},F32);
        auto y=at::zeros({13,48},F32);
        auto ref=at::zeros_like(y);
        Mapping w(argv[f]);
        for(int step=0;step<n;step++){
            adapter.apply(step,x,y);
            auto key="step."+std::to_string(step)+".post_adapter.final_linear_video.";
            auto delta=at::mm(w.tensor(key+"lora_B"),w.tensor(key+"lora_A"));
            ref.addmm_(x,delta.t());
        }
        require(at::norm(ref).item<float>()>0 && at::allclose(y,ref,1e-4,2e-5),"factorized LoRA mismatch");
        std::cout<<n<<"-step LoRA matches dense updates\n";
    }
    return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<'\n';return 1; }
