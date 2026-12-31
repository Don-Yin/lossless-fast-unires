#pragma once
#include <cmath>
#include <cstdint>

struct Shape { int x,y,z; int count() const { return x*y*z; } };
struct P { float x,y,z; };
static_assert(sizeof(P)==12);

template<bool fused> inline float mac(float a,float b,float c) {
    if constexpr(fused) return std::fma(b,c,a);
    return a+b*c;
}
template<bool fused> struct Line {
    const float *m;
    float xy[3];
    Line(const float *mat,int i,int j):m(mat) {
        for(int d=0;d<3;++d) xy[d]=mac<fused>(mac<fused>(0,m[4*d],i),m[4*d+1],j);
    }
    float dot(int d,int k) const { return mac<fused>(xy[d],m[4*d+2],k)+m[4*d+3]; }
    P operator()(int k) const { return {dot(0,k),dot(1,k),dot(2,k)}; }
};
inline bool valid(float g,int n) { return (g > -1e-5f) & (g < float(n-1+1e-5)); }
