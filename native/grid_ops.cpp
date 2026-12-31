
// Finite float32 inputs; round-to-nearest, contraction off except explicit fma.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

template<class T> inline T clip(T a,T lo,T hi) { return a<lo ? lo : (a>hi ? hi : a); }

#include "affine.hpp"
#include "push_plan.hpp" // IWYU pragma: keep -- exports the cached C ABI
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

// op=0 grid, 1 pull, 2 mask, 3 initialize. Maskup uses its OWN transforms.
template<bool fused> void transform(int op,Shape out,const Image *im,int n,float *dst,int nt) {
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int r=0;r<out.x*out.y;r++) {
        int base=r*out.z;
        std::vector<float> count(op==3 ? out.z : 0,0.f);
        for(int b=0;b<n;++b) {
            auto &v=im[b];
            Line<fused> line(v.mat,r/out.y,r%out.y);
            if(op==0) {
                #pragma omp simd simdlen(16)
                for(int k=0;k<out.z;k++) {
                    P p=line(k); int t=3*(base+k);
                    dst[t]=p.x; dst[t+1]=p.y; dst[t+2]=p.z;
                }
            } else if(op==2) {
                #pragma omp simd simdlen(16)
                for(int k=0;k<out.z;k++) {
                    int t=base+k;
                    float val=b ? dst[t] : v.u[t];
                    dst[t]=inside(line(k),v.s) ? val : 0.f;
                }
            } else {
                for(int k=0;k<out.z;k++) {
                    float a=pull(line(k),v.s,v.u);
                    int t=base+k;
                    if(op==3) {
                        a=clip(a,v.lo,v.hi);
                        count[k]+=float(a>0);
                        a=(b ? dst[t] : 0.f)+a;
                        if(b==n-1) a/=count[k] ? count[k] : 1.f;
                    }
                    dst[t]=a;
                }
            }
        }
    }
}
extern "C" void gridop(int op,Shape out,const Image *im,int n,float *dst,int nt,int fused) {
    if(fused) transform<true>(op,out,im,n,dst,nt);
    else transform<false>(op,out,im,n,dst,nt);
}

// For each source block, route to every slab in its touched x range. Each
// owner visits blocks and points in source order WITHIN each corner.
struct Event { int index; float value; };
struct Range { int lo,hi; };
template<bool fused> void scatter(Shape out,Image src,float *dst,int nt) {
    constexpr int B=32;
    int perRow=(src.s.z+B-1)/B, nb=src.s.x*src.s.y*perRow;
    std::vector<Range> routes(nb);
    // Each rounded row is monotone in k (either direction). Bound both corners
    // with the two actual endpoint evaluations, including clamped edge indices.
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int r=0;r<src.s.x*src.s.y;r++) {
        Line<fused> line(src.mat,r/src.s.y,r%src.s.y);
        for(int j=0;j<perRow;j++) {
            Axis a(line.dot(0,j*B),out.x), b(line.dot(0,std::min((j+1)*B,src.s.z)-1),out.x);
            routes[r*perRow+j]={std::min(a.idx[0],b.idx[0]),std::max(a.idx[1],b.idx[1])};
        }
    }
    int slabs=std::min(out.x,nt*4);
    #pragma omp parallel num_threads(nt)
    {
        std::vector<Event> streams[8];
        for(auto &s:streams) s.reserve(src.s.count()/slabs);
        #pragma omp for schedule(dynamic,1)
        for(int h=0;h<slabs;++h) {
            int lo=int(int64_t(out.x)*h/slabs),hi=int(int64_t(out.x)*(h+1)/slabs);
            std::fill(dst+lo*out.y*out.z,dst+hi*out.y*out.z,0.f);
            for(auto &s:streams) s.clear();
            for(int b=0;b<nb;++b) {
                if(routes[b].lo>=hi || routes[b].hi<lo) continue;
                int row=b/perRow,k0=b%perRow*B;
                Line<fused> line(src.mat,row/src.s.y,row%src.s.y);
                for(int k=k0;k<std::min(k0+B,src.s.z);++k) {
                    P p=line(k);
                    Axis x(p.x,out.x);
                    if(x.idx[0]>=hi || x.idx[1]<lo) continue;
                    Axis y(p.y,out.y),z(p.z,out.z);
                    float mask=float(valid(p.x,out.x)&valid(p.y,out.y)&valid(p.z,out.z));
                    float v=src.u[row*src.s.z+k];
                    #pragma GCC unroll 2
                    for(int dx=0;dx<2;dx++) {
                        if(x.idx[dx]<lo || x.idx[dx]>=hi) continue;
                        #pragma GCC unroll 4
                        for(int c=0;c<4;c++) {
                            int dy=c/2,dz=c%2;
                            int idx=(x.idx[dx]*out.y+y.idx[dy])*out.z+z.idx[dz];
                            float w=(x.w[dx]*y.w[dy])*z.w[dz];
                            float sign=float(x.ok[dx]&y.ok[dy]&z.ok[dz]);
                            streams[4*dx+c].push_back({idx,((v*sign)*mask)*w});
                        }
                    }
                }
            }
            for(auto &s:streams) for(auto e:s) dst[e.index]+=e.value;
        }
    }
}
extern "C" void push(Shape out,const Image *src,float *dst,int nt,int fused) {
    if(fused) scatter<true>(out,*src,dst,nt);
    else scatter<false>(out,*src,dst,nt);
}

inline float diff(float center,float next,float v) { return (-center+next)/v; }
inline float axis(const float *u,int i,int stride,bool back,bool fwd,float v) {
    float left=back ? diff(u[i-stride],u[i],v) : 0.f;
    float right=diff(u[i],fwd ? u[i+stride] : 0.f,v);
    return (left-right)/v;
}
extern "C" void stencil(Shape s,const float *__restrict u,float *__restrict dst,P v,int nt) {
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int r=0;r<s.x*s.y;r++) {
        int x=r/s.y,y=r%s.y;
        #pragma omp simd simdlen(16)
        for(int z=0;z<s.z;z++) {
            int i=r*s.z+z;
            float a=axis(u,i,s.y*s.z,x>0,x+1<s.x,v.x);
            float b=axis(u,i,s.z,y>0,y+1<s.y,v.y);
            float c=axis(u,i,1,z>0,z+1<s.z,v.z);
            dst[i]=(a+b)+c;
        }
    }
}

inline float backward(const float *g,int i,int stride,bool back,float v) {
    return ((back ? g[i-stride] : 0.f)-g[i])/v;
}
extern "C" void derivatives(Shape s,const float *__restrict u,float *__restrict dst,P v,int nt,int grad) {
    const int plane=s.y*s.z,n=s.count();
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int r=0;r<s.x*s.y;r++) {
        int x=r/s.y,y=r%s.y;
        #pragma omp simd simdlen(16)
        for(int z=0;z<s.z;z++) {
            int i=r*s.z+z;
            if(grad) {
                dst[i]=diff(u[i],x+1<s.x ? u[i+plane] : 0.f,v.x);
                dst[n+i]=diff(u[i],y+1<s.y ? u[i+s.z] : 0.f,v.y);
                dst[2*n+i]=diff(u[i],z+1<s.z ? u[i+1] : 0.f,v.z);
            } else {
                float a=backward(u,i,plane,x>0,v.x);
                float b=backward(u+n,i,s.z,y>0,v.y);
                float c=backward(u+2*n,i,1,z>0,v.z);
                dst[i]=(a+b)+c;
            }
        }
    }
}
