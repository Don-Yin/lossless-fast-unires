// Cascade Lake only. Round-to-nearest, -ffp-contract=off except explicit FMA.
#if defined(__AVX512F__) && defined(_OPENMP)
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <immintrin.h>
#include "push_plan.hpp"

// Preserve the on-disk Fortran layout. The affine and scaled image
// metadata remain the responsibility of the NiTorch reader.
extern "C" void expand16(const char* bytes,float* out,int size,float scale,int nt){
    #pragma omp parallel for simd num_threads(nt) schedule(static)
    for(int i=0;i<size;i++){
        int16_t pixel;
        __builtin_memcpy(&pixel,bytes+352+2*i,2);
        out[i]=float(pixel)*scale;
    }
}
struct Projection {
    const cached::Plan *plan;
    const float *mat,*w;
    float *high;
    void apply(const float*,float*,int) const;
};

// SumKernel.cpp v2.1.2: four levels, four independent SIMD accumulators,
// then level, stream, lane and finally thread folds. Whole 256x150 planes.
template<class V,class T=float> struct Tree {
    V a[4][4]{};
    T tail[4*sizeof(V)/sizeof(T)]{};
    int rem=0;
    int power, done=0;
    static constexpr int width=sizeof(V)/sizeof(T);
    explicit Tree(int n):power(std::max(4,(32-__builtin_clz(std::max(1,n/(4*width)-1)))/4)) {}
    // Non-final tiles must be a multiple of four vectors.
    void feed(const T* p,int n) {
        int step=1<<power;
        rem=n%(4*width); n-=rem;
        if(rem)std::copy_n(p+n,rem,tail);
        for(int i=0;i<n;){
            int count=std::min((n-i)/(4*width),step-(done&(step-1)));
            for(int j=0;j<count;j++,i+=4*width) {
                #pragma GCC unroll 4
                for(int k=0;k<4;k++) {
                    V x; __builtin_memcpy(&x,p+i+k*width,sizeof x); a[0][k]+=x;
                }
            }
            done+=count;
            for(int d=1;d<4 && !(done&((1<<(d*power))-1));d++) {
                for(int k=0;k<4;k++){a[d][k]+=a[d-1][k];a[d-1][k]=V{};}
            }
        }
    }
    T finish(){
        for(int d=1;d<4;d++)for(int k=0;k<4;k++)a[0][k]+=a[d][k];
        for(int i=0;i<rem/width;i++){
            V x; __builtin_memcpy(&x,tail+i*width,sizeof x); a[0][0]+=x;
        }
        V v=a[0][0]+a[0][1]+a[0][2]+a[0][3];
        T s=0;
        for(int i=rem/width*width;i<rem;i++)s+=tail[i];
        for(int k=0;k<width;k++)s+=v[k];return s;
    }
};
float merge(const float *part,int nt,int width){
    if(nt==1)return part[0];
    float s=0;
    if(width==16){for(int k=0;k<4;k++)s+=part[k]+part[k+4];}
    else for(int k=0;k<8;k++)s+=part[k];
    return s;
}
template<class V> float test(const float* p,int n,int nt){
    float part[8];
    for(int t=0;t<nt;t++){Tree<V> tree(n/nt);tree.feed(p+t*(n/nt),n/nt);part[t]=tree.finish();}
    return merge(part,nt,sizeof(V)/4);
}
extern "C" float probe(const float* p,int n,int nt,int width){
    return width==16?test<__m512>(p,n,nt):test<__m256>(p,n,nt);
}
// Match the float32 difference and square, then widen before accumulating.
extern "C" double objective(const float *values,const float *obs,const int *idx,int n,int nt){
    double sums[8]{};
    #pragma omp parallel num_threads(nt)
    {
        int id=omp_get_thread_num(),chunk=(n+nt-1)/nt,begin=id*chunk,end=std::min(begin+chunk,n);
        Tree<__m256d,double> tree(end-begin);
        alignas(64) double tile[2048];
        for(int b=begin;b<end;b+=2048){
            int m=std::min(end-b,2048);
            if(idx){
                #pragma omp simd
                for(int i=0;i<m;i++){
                    float d=obs[b+i]-values[idx[b+i]];tile[i]=double(d*d);
                }
            }else{
                #pragma omp simd
                for(int i=0;i<m;i++)tile[i]=values[b+i];
            }
            tree.feed(tile,m);
        }
        sums[id]=tree.finish();
    }
    if(nt==1)return sums[0];
    double total=0;for(int i=0;i<4;i++)total+=sums[i]+sums[i+4];return total;
}
constexpr int row=150, slab=256*row, N=256*slab;
// Retain the previous plane/row of already rounded gradients. A thread
// reconstructs its first plane's halo from the same two source values.
struct Gradient {
    alignas(64) float dx[slab],dy[row];
    template<bool initial> inline void apply(const float* src,float* r,float* p,float* ap,
            const float* sizes,float tau,float penalty,int first,int u,int j,float* block){
        __m512 vx=_mm512_set1_ps(sizes[0]),vy=_mm512_set1_ps(sizes[1]),vz=_mm512_set1_ps(sizes[2]);
        __m512 zero=_mm512_setzero_ps(),last=zero;
        for(int k=0;k<row;k+=16){
            int ix=j*row+k,t=u*slab+ix;
            __mmask16 mask=k==144?63:65535;
            __m512 a=_mm512_maskz_loadu_ps(mask,src+t);
            __m512 nx=u==255?zero:_mm512_maskz_loadu_ps(mask,src+t+slab);
            __m512 ny=j==255?zero:_mm512_maskz_loadu_ps(mask,src+t+row);
            __m512 nz=_mm512_maskz_loadu_ps(k==144?31:65535,src+t+1);
            __m512 gx=(nx-a)/vx,gy=(ny-a)/vy,gz=(nz-a)/vz;
            __m512 px=u==first?(u?(a-_mm512_maskz_loadu_ps(mask,src+t-slab))/vx:zero):_mm512_maskz_loadu_ps(mask,dx+ix);
            __m512 py=j?_mm512_maskz_loadu_ps(mask,dy+k):zero;
            __m512 pz=_mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(gz),_mm512_castps_si512(last),15));
            last=gz;
            _mm512_mask_storeu_ps(dx+ix,mask,gx);_mm512_mask_storeu_ps(dy+k,mask,gy);
            __m512 val=_mm512_set1_ps(tau)*a+_mm512_set1_ps(penalty)*(((px-gx)/vx+(py-gy)/vy)+(pz-gz)/vz);
            if constexpr(initial){
                __m512 d=_mm512_maskz_loadu_ps(mask,r+t)-val;
                _mm512_mask_storeu_ps(p+t,mask,d);_mm512_mask_storeu_ps(r+t,mask,d);
                _mm512_mask_storeu_ps(block+k,mask,d*d);
            }else{
                _mm512_mask_storeu_ps(ap+t,mask,val);_mm512_mask_storeu_ps(block+k,mask,a*val);
            }
        }
    }
};

template<class V> int run(float * __restrict x,float * __restrict r,float * __restrict p,float * __restrict ap,
    const float *sizes,float tau,float penalty,float tol,int limit,int nt,const Projection* sr){
    const int chunk=(sr?sr->plan->out.count():N)/nt;
    float part[8]{},rz=0,alpha=0,beta=0,prev=INFINITY,lo=INFINITY,hi=-INFINITY,pap=0;
    int count=0;
    bool stop=false;
    #pragma omp parallel num_threads(nt)
    {
        int id=omp_get_thread_num(), first=id*(256/nt),end=first+256/nt;
        alignas(64) float block[4800];
        Gradient g;
        auto update=[&](int plane){
            #pragma omp simd
            for(int j=plane*slab;j<(plane+1)*slab;j++)p[j]=p[j]*beta+r[j];
        };
        for(int it=0;it<=limit;it++){
            Tree<V> dot(chunk);
            const float *src=it?p:x;
            if(sr){
                if(it>1){
                    #pragma omp simd
                    for(int j=id*chunk;j<(id+1)*chunk;j++)p[j]=p[j]*beta+r[j];
                }
                #pragma omp barrier
                sr->apply(src,ap,nt);
                Shape out=sr->plan->out;
                int stride=out.y*out.z;
                for(int b=id*chunk;b<(id+1)*chunk;b+=4800){
                    int m=std::min(4800,(id+1)*chunk-b);
                    for(int off=0;off<m;){
                        int t=b+off,u=t/stride,j=(t/out.z)%out.y,z=t%out.z;
                        int len=std::min(m-off,out.z-z);
                        #pragma omp simd
                        for(int k=0;k<len;k++){
                            int a=t+k;float c=src[a];
                            // Unit voxels only; preserve the two differences per axis.
                            float dx=(u?c-src[a-stride]:0.f)-((u+1==out.x?0.f:src[a+stride])-c);
                            float dy=(j?c-src[a-out.z]:0.f)-((j+1==out.y?0.f:src[a+out.z])-c);
                            float dz=(z+k?c-src[a-1]:0.f)-((z+k+1==out.z?0.f:src[a+1])-c);
                            float v=tau*ap[a]+penalty*((dx+dy)+dz);
                            if(it){ap[a]=v;block[off+k]=v*c;}
                            else{float d=r[a]-v;p[a]=r[a]=d;block[off+k]=d*d;}
                        }
                        off+=len;
                    }
                    dot.feed(block,m);
                }
            }else{
            // Publish the two halo planes before peers need them. Interior
            // planes are advanced just in time, one ahead of the stencil.
            if(it>1){update(first);update(end-1);}
            #pragma omp barrier
            for(int u=first;u<end;u++){
                if(it>1 && u+1<end-1)update(u+1);
                for(int j=0;j<256;j++){
                    float* b=block+(j%32)*row;
                    if(it)g.apply<false>(src,r,p,ap,sizes,tau,penalty,first,u,j,b);
                    else g.apply<true>(src,r,p,ap,sizes,tau,penalty,first,u,j,b);
                    if(j%32==31)dot.feed(block,4800);
                }
            }
            }
            part[id]=dot.finish();
            #pragma omp barrier
            #pragma omp single
            {
                float s=merge(part,nt,sizeof(V)/4);
                if(it){pap=s;alpha=(1.f/std::max(pap,1.e-12f))*rz;}else rz=s;
            }
            if(!it)continue;
            Tree<V> norm(chunk);
            for(int b=id*chunk;b<(id+1)*chunk;b+=4800){
                int m=std::min(4800,(id+1)*chunk-b);
                // The pinned ATen add-with-alpha contracts even scalar tails.
                #pragma omp simd
                for(int i=0;i<m;i++){
                    int t=b+i;
                    x[t]=std::fma(alpha,p[t],x[t]);
                    float d=std::fma(-alpha,ap[t],r[t]);r[t]=d;block[i]=d*d;
                }
                norm.feed(block,m);
            }
            part[id]=norm.finish();
            #pragma omp barrier
            #pragma omp single
            {
                float s=merge(part,nt,sizeof(V)/4);
                beta=s/std::max(rz,1.e-12f);rz=s;
                float f=alpha*(alpha*pap+2*rz);
                lo=std::min(lo,f);hi=std::max(hi,f);
                stop=std::abs((prev-f)/std::max(hi-lo,1.e-12f))<tol;
                prev=f;count=it;
            }
            if(stop)break;
        }
    }
    return count;
}
extern "C" int persistent(float *x,float *r,float *p,float *ap,const float *sizes,float tau,float penalty,float tol,int limit,int nt,const Projection* sr){
    if(omp_get_dynamic()||omp_get_thread_limit()<nt||omp_in_parallel())return -1;
    if((nt!=1&&nt!=8)||(sr&&sr->plan->out.count()%nt))return -1;
    return run<__m256>(x,r,p,ap,sizes,tau,penalty,tol,limit,nt,sr);
}

// Zero padding, no extrapolation. Outside points map to zero before the
// first +0-seeded FMA. Lanes advance in z; corners never reorder.
inline void pull16(const Line<false>& line, int k,Shape s,const float* src,float* dst){
    __m512 z=_mm512_setr_ps(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)+_mm512_set1_ps(k);
    int dims[]={s.x,s.y,s.z};
    __mmask16 active=0xffff;
    __m512i base[3]; __m512 w[3][2]; __mmask16 ok[3][2];
    #pragma GCC unroll 3
    for(int d=0;d<3;d++){
        __m512 a=(_mm512_set1_ps(line.xy[d])+_mm512_set1_ps(line.m[4*d+2])*z)+_mm512_set1_ps(line.m[4*d+3]);
        active&=_mm512_cmp_ps_mask(a,_mm512_set1_ps(-1.e-5f),_CMP_GT_OQ)&_mm512_cmp_ps_mask(a,_mm512_set1_ps(float(dims[d]-1+1.e-5)),_CMP_LT_OQ);
        __m512 f=_mm512_floor_ps(a);
        base[d]=_mm512_cvttps_epi32(f);w[d][1]=a-f;w[d][0]=_mm512_set1_ps(1)-w[d][1];
        ok[d][0]=_mm512_cmpge_epi32_mask(base[d],_mm512_setzero_si512());
        ok[d][1]=_mm512_cmplt_epi32_mask(base[d],_mm512_set1_epi32(dims[d]-1));
    }
    auto xy=_mm512_add_epi32(_mm512_mullo_epi32(base[0],_mm512_set1_epi32(s.y)),base[1]);
    auto off=_mm512_add_epi32(_mm512_mullo_epi32(xy,_mm512_set1_epi32(s.z)),base[2]);
    __m512 total=_mm512_setzero_ps();
    if(active){
        #pragma GCC unroll 8
        for(int c=0;c<8;c++){
            int i=c/4,j=c/2%2,h=c%2;
            auto idx=_mm512_add_epi32(off,_mm512_set1_epi32((i*s.y+j)*s.z+h));
            auto v=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),active&ok[0][i]&ok[1][j]&ok[2][h],idx,src,4);
            total+=v*((w[0][i]*w[1][j])*w[2][h]);
        }
    }
    _mm512_store_ps(dst,total);
}

void lines(Shape s,const float* src,const float* mat,const float* w,float* dst,int back){
    #pragma omp for schedule(static)
    for(int r=0;r<256*256;r++){
        alignas(64) float line[304],low[150];
        Line<false> xyz(mat,r/256,r%256);
        for(int k=0;k<303;k+=16)pull16(xyz,k,s,src,line+k);
        float* out=back?low:dst+r*150;
        #pragma omp simd
        for(int k=0;k<150;k++){
            float a=0;
            #pragma GCC unroll 5
            for(int i=0;i<5;i++)a=std::fma(w[i],line[k*2+i],a);
            out[k]=a;
        }
        if(back){
            float* rowout=dst+r*303;
            std::fill_n(rowout,303,0.f);
            for(int i=0;i<5;i++){
                #pragma omp simd
                for(int k=0;k<150;k++)rowout[k*2+i]=std::fma(w[i],low[k],rowout[k*2+i]);
            }
        }
    }
}
extern "C" void stream(Shape s,const float* src,const float* mat,const float* w,float* dst,int back,int nt){
    #pragma omp parallel num_threads(nt)
    { lines(s,src,mat,w,dst,back); }
}
void Projection::apply(const float *src,float *dst,int nt)const{
    lines(plan->out,src,mat,w,high,1);
    const int plane=plan->out.y*plan->out.z,slabs=nt*3;
    #pragma omp for schedule(dynamic,1)
    for(int s=0;s<slabs;s++){
        int lo=s*plan->out.x/slabs,hi=(s+1)*plan->out.x/slabs;
        std::fill(dst+lo*plane,dst+hi*plane,0.f);
        cached::strip<true,false>(*plan,hi-1,high,dst);
        for(int u=hi-2;u>=lo;u--)cached::strip<true,true>(*plan,u,high,dst);
        cached::strip<false,true>(*plan,lo-1,high,dst);
    }
}
#endif
