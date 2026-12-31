#if !defined(__AVX512F__) || !defined(_OPENMP)
#error "Requires AVX-512 and OpenMP"
#endif

// Finite float32 inputs; round-to-nearest, contraction off except explicit fma.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

template<class T> inline T clip(T a,T lo,T hi) { return !(a>=lo) ? lo : (a>hi ? hi : a); }

#include "affine.hpp"
#include "push_plan.hpp"
struct Image { const float *u, *mat; Shape s; float lo,hi; };

inline bool inside(P p,Shape s) {
    return (p.x>=0)&(p.x<s.x)&(p.y>=0)&(p.y<s.y)&(p.z>=0)&(p.z<s.z);
}
struct Axis {
    int idx[2]; float w[2]; bool ok[2];
    Axis(float p,int n) {
        float f=std::floor(p);
        w[1]=p-f; w[0]=1-w[1];
        // Floors below -1 must leave BOTH corner signs zero.
        int a=int(clip(f,-2.f,float(n)));
        for(int d=0;d<2;d++) {
            idx[d]=clip(a+d,0,n-1);
            ok[d]=unsigned(a+d)<unsigned(n);
        }
    }
};
inline float pull(P p,Shape s,const float *u) {
    Axis x(p.x,s.x),y(p.y,s.y),z(p.z,s.z);
    float a=0;
    #pragma GCC unroll 8
    for(int c=0;c<8;++c) {
        int i=c/4,j=c/2%2,k=c%2;
        int t=(x.idx[i]*s.y+y.idx[j])*s.z+z.idx[k];
        float v=(u[t]*float(x.ok[i]&y.ok[j]&z.ok[k]))*((x.w[i]*y.w[j])*z.w[k]);
        a=c ? a+v : v;
    }
    return a*float(valid(p.x,s.x)&valid(p.y,s.y)&valid(p.z,s.z));
}

// A single observation: the initialization divisor is always one.
extern "C" void gridop(int op,Shape out,const Image *im,float *dst,int nt) {
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int r=0;r<out.x*out.y;r++) {
        Line<false> line(im->mat,r/out.y,r%out.y);
        for(int k=0;k<out.z;k++) {
            int t=r*out.z+k;
            P p=line(k);
            if(op==2) dst[t]=inside(p,im->s) ? im->u[t] : 0.f;
            else dst[t]=0.f+clip(pull(p,im->s,im->u),im->lo,im->hi);
        }
    }
}

extern "C" cached::Plan* make_plan(Shape in,Shape out,const float *m,int nt) {
    if(int64_t(out.x+1)*(out.y+1)>16000000) return nullptr;
    try { return cached::build<false>(in,out,m,nt); }
    catch(const std::bad_alloc&) { return nullptr; }
}
extern "C" size_t plan_bytes(const cached::Plan *p) {
    return sizeof(*p)+sizeof(int)*p->begin.capacity()+sizeof(cached::Point)*p->begin.back();
}
extern "C" void drop_plan(cached::Plan *p) { delete p; }
extern "C" void apply_plan(const cached::Plan *p,const float *src,float *dst,int nt) {
    int plane=p->out.y*p->out.z;
    int slabs=std::min(nt*3,p->out.x);
    #pragma omp parallel for num_threads(nt) schedule(dynamic,1)
    for(int s=0;s<slabs;s++) {
        int lo=int(int64_t(s)*p->out.x/slabs),hi=int(int64_t(s+1)*p->out.x/slabs);
        std::fill(dst+lo*plane,dst+hi*plane,0.f);
        cached::strip<true,false>(*p,hi-1,src,dst);
        for(int x=hi-2;x>=lo;x--) cached::strip<true,true>(*p,x,src,dst);
        cached::strip<false,true>(*p,lo-1,src,dst);
    }
}
