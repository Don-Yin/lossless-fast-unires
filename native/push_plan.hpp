
#pragma once
#include "affine.hpp"
#include <algorithm>
#include <memory>
#include <vector>

namespace cached {
struct Point {
    int source;
    int z0;
    float x,y,z;
};
static_assert(sizeof(Point)==20);
struct Plan {
    Shape out;
    std::vector<int> begin;
    std::unique_ptr<Point[]> points;
    explicit Plan(Shape s):out(s),begin((s.x+1)*(s.y+1)+1) {}
};

// Each thread partition is a contiguous interval of source rows. Prefix-scan each
// bucket in partition order; second pass populates disjoint slices, without atomics.
template<bool fused> Plan* build(Shape in,Shape out,const float *mat,int nt) {
    auto plan=std::make_unique<Plan>(out);
    int buckets=(out.x+1)*(out.y+1), rows=in.x*in.y;
    std::vector<int> hist(size_t(nt)*buckets);
    for(int phase=0;phase<2;++phase) {
        #pragma omp parallel for num_threads(nt) schedule(static)
        for(int part=0;part<nt;++part) {
            int *offset=hist.data()+size_t(part)*buckets;
            for(int r=int(int64_t(rows)*part/nt);r<int64_t(rows)*(part+1)/nt;r++) {
                Line<fused> line(mat,r/in.y,r%in.y);
                for(int k=0;k<in.z;k++) {
                    P p=line(k);
                    if(!(valid(p.x,out.x)&valid(p.y,out.y)&valid(p.z,out.z))) continue;
                    int x=int(std::floor(p.x)),y=int(std::floor(p.y));
                    int i=offset[(x+1)*(out.y+1)+y+1]++;
                    if(!phase) continue;
                    int z=int(std::floor(p.z));
                    plan->points[i]={r*in.z+k,z,p.x-x,p.y-y,p.z-z};
                }
            }
        }
        if(!phase) {
            int total=0;
            for(int b=0;b<buckets;b++) {
                plan->begin[b]=total;
                for(int t=0;t<nt;t++) {
                    int &h=hist[size_t(t)*buckets+b];
                    int count=h; h=total; total+=count;
                }
            }
            plan->begin.back()=total;
            plan->points.reset(new Point[total]);
        }
    }
    return plan.release();
}

// For one output (x,y), descending base coordinates visit (x,y), (x,y-1),
// (x-1,y), (x-1,y-1): exactly the four TS xy corners. Two stable z passes
// complete the order. The four writes in each iteration are to distinct rows.
template<bool X0,bool X1,bool Y0,bool Y1> inline void replay(const Plan &p,int x,int y,
        const float *__restrict src,float *__restrict dst) {
    int bucket=(x+1)*(p.out.y+1)+y+1,end=p.begin[bucket+1];
    int nz=p.out.z,plane=p.out.y*nz,base=x*plane+y*nz;
    #pragma GCC unroll 2
    for(int dz=0;dz<2;dz++) for(int i=p.begin[bucket];i<end;++i) {
        const Point &a=p.points[i];
        int z=a.z0+dz;
        if(unsigned(z)>=unsigned(nz)) continue;
        int j=base+z;
        float v=src[a.source],w=dz?a.z:1-a.z;
        if constexpr(X0 && Y0) dst[j]+=v*(((1-a.x)*(1-a.y))*w);
        if constexpr(X0 && Y1) dst[j+nz]+=v*(((1-a.x)*a.y)*w);
        if constexpr(X1 && Y0) dst[j+plane]+=v*((a.x*(1-a.y))*w);
        if constexpr(X1 && Y1) dst[j+plane+nz]+=v*((a.x*a.y)*w);
    }
}
template<bool X0,bool X1> inline void strip(const Plan &p,int x,const float *src,float *dst) {
    replay<X0,X1,true,false>(p,x,p.out.y-1,src,dst);
    for(int y=p.out.y-2;y>=0;y--) replay<X0,X1,true,true>(p,x,y,src,dst);
    replay<X0,X1,false,true>(p,x,-1,src,dst);
}
}

extern "C" cached::Plan* make_plan(Shape in,Shape out,const float *m,int nt,int fused) {
    if(int64_t(out.x+1)*(out.y+1)>16000000) return nullptr;
    try { return fused ? cached::build<true>(in,out,m,nt) : cached::build<false>(in,out,m,nt); }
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
