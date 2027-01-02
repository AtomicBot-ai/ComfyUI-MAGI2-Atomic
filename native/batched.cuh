// Uniform subproblems grouped on the GPU. Each expert gets its own span of
// aligned rows. The last unused tiles read expert 0 and zero inputs.
#include <cublas_v2.h>
#include "workspace.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
namespace batched {
#ifndef ATOMIC_TILE_SIZE
#define ATOMIC_TILE_SIZE 128
#endif
constexpr int T=ATOMIC_TILE_SIZE;
static_assert(T==128||T==256||T==512);
inline bool use_mma(){
    const char* mode=std::getenv("ATOMIC_GEMM");
    return mode && !std::strcmp(mode,"mma") && T==128;
}
inline bool use_int8(int bits){
    auto flag=std::getenv("ATOMIC_INT8_EXPERTS");
    return (bits==3||bits==4) && use_mma() && flag && !std::strcmp(flag,"1");
}
struct Layout : magi2::Workspace {
    Layout(int n, bool i8, int experts)
        : Workspace(n, experts, T, use_mma(), i8) {}
};
__global__ void pointers(const int* table,int tiles,const B* x,const B* w,B* y,B** a,B** b,B** c,int k,int n){
    int tile=blockIdx.x*blockDim.x+threadIdx.x;
    if(tile<tiles){
        a[tile]=(B*)w+size_t(table[tile])*n*k;
        b[tile]=(B*)x+size_t(tile)*T*k;
        c[tile]=y+size_t(tile)*T*n;
    }
}
struct Handle {
    cublasHandle_t h=nullptr;
    Handle(){
        if(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS)
            cublasSetMathMode(h,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
    }
    ~Handle(){if(h)cublasDestroy(h);}
};
static bool gemm(const int* table,int tiles,const B* x,const B* w,B* y,B** addr,int k,int n,cudaStream_t stream){
    static thread_local Handle handle;
    if(!handle.h || cublasSetStream(handle.h,stream)!=CUBLAS_STATUS_SUCCESS)return false;
    auto a=addr,b=addr+tiles,c=addr+2*tiles;
    pointers<<<(tiles+255)/256,256,0,stream>>>(table,tiles,x,w,y,a,b,c,k,n);
    float one=1,zero=0;
    return cublasGemmBatchedEx(handle.h,CUBLAS_OP_T,CUBLAS_OP_N,n,T,k,&one,
        (const void*const*)a,CUDA_R_16BF,k,(const void*const*)b,CUDA_R_16BF,k,&zero,
        (void*const*)c,CUDA_R_16BF,n,tiles,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS;
}
}  // namespace batched
