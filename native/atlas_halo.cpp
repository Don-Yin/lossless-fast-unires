// Round 3: a periodic high halo, exact affine tile bounds and narrow integer counts.
#if defined(__AVX512F__) && defined(_OPENMP)
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {
using V = __m512;
using I = __m512i;
constexpr int bins = 1<<20, tile = 512;
struct Span { I lo, hi; V l, h; };
struct Carry { int used, index[256]; };

// A jittered grid has no affine-corner guarantee. Bound the actual coordinate
// extrema of the chunk, then choose opposite corners per row by coefficient sign.
inline bool inside(const float* box, const float* a, const int* size) {
    for (int d=0;d<3;d++,a+=4) {
        float lo=0, hi=0;
        for (int j=0;j<3;++j) {
            bool neg=a[j]<0;
            lo += a[j]*box[j+3*neg];
            hi += a[j]*box[j+3*!neg];
        }
        if (!(lo+a[3]>=0 && hi+a[3]<size[d]-1)) return false;
    }
    return true;
}

template<bool interior,int shift,int inner>
inline Span span(V p, int n, int stride, int& bad) {
    V f = _mm512_floor_ps(p), w=p-f;
    I a = _mm512_cvttps_epi32(f);
    if constexpr (!interior) {
        I limit=_mm512_set1_epi32(n);
        a=_mm512_mask_add_epi32(a,_mm512_cmplt_epi32_mask(a,_mm512_setzero_si512()),a,limit);
        a=_mm512_mask_sub_epi32(a,_mm512_cmpge_epi32_mask(a,limit),a,limit);
        if (_mm512_cmpge_epu32_mask(a,limit)) {
            if (_mm512_cmp_ps_mask(_mm512_abs_ps(p),_mm512_set1_ps(1e9f),_CMP_NLT_UQ)) bad=1;
            alignas(64) int tmp[16];
            _mm512_store_si512(tmp,a);
            for (int& x:tmp) x=(x%n+n)%n;
            a=_mm512_load_si512(tmp);
        }
    }
    auto map=[&](I v) {
        I low=_mm512_and_si512(v,_mm512_set1_epi32((1<<shift)-1));
        I high=_mm512_srli_epi32(v,shift);
        return _mm512_add_epi32(_mm512_mullo_epi32(high,_mm512_set1_epi32(stride)),
                                _mm512_mullo_epi32(low,_mm512_set1_epi32(inner)));
    };
    return {map(a), map(_mm512_add_epi32(a,_mm512_set1_epi32(1))),_mm512_set1_ps(1)-w,w};
}

// Eight 64-bit lanes per gather: two instructions for sixteen adjacent pairs.
inline void paired(I base,const float* src,V& lo,V& hi) {
    I a=_mm512_i32gather_epi64(_mm512_castsi512_si256(base),src,4);
    I b=_mm512_i32gather_epi64(_mm512_extracti64x4_epi64(base,1),src,4);
    I even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    lo=_mm512_castsi512_ps(_mm512_permutex2var_epi32(a,even,b));
    hi=_mm512_castsi512_ps(_mm512_permutex2var_epi32(a,_mm512_add_epi32(even,_mm512_set1_epi32(1)),b));
}

template<int layout,bool interior,class Count>
inline void block(const float* src,const float* grid,const int* fixed,const float* m,
                  const int* size,int start,int count,Count* hist,Carry& carry,int& bad) {
    constexpr bool brick=layout==2;
    const int nx=size[0], ny=size[1], nz=size[2];
    const int sz=brick ? ((nz+4)&~3) : nz+1, sy=brick ? ((ny+2)&~1) : ny+1;
    for (int i=start;i<std::min(count,start+tile);i+=16) {
        int len=std::min(16,count-i);
        __mmask16 mask=(1u<<len)-1;
        V x0=_mm512_maskz_loadu_ps(mask,grid+i);
        V y0=_mm512_maskz_loadu_ps(mask,grid+i+count);
        V z0=_mm512_maskz_loadu_ps(mask,grid+i+2*count);
        auto row=[&](const float* a) {
            V p=_mm512_setzero_ps()+x0*_mm512_set1_ps(a[0]);
            p=p+y0*_mm512_set1_ps(a[1]);
            p=p+z0*_mm512_set1_ps(a[2]);
            return p+_mm512_set1_ps(a[3]);
        };
        Span x=span<interior,brick?1:0,8>(row(m),nx,brick?2*sy*sz:sy*sz,bad);
        Span y=span<interior,brick?1:0,4>(row(m+4),ny,brick?4*sz:sz,bad);
        Span z=span<interior,brick?2:0,1>(row(m+8),nz,brick?16:1,bad);
        auto gather=[&](I a,I b,V xy,V& u,V& v) {
            I base=_mm512_add_epi32(a,b);
            if constexpr(layout==1) paired(_mm512_add_epi32(base,z.lo),src,u,v);
            else {
                u=_mm512_i32gather_ps(_mm512_add_epi32(base,z.lo),src,4);
                v=_mm512_i32gather_ps(_mm512_add_epi32(base,z.hi),src,4);
            }
            u=u*(xy*z.l); v=v*(xy*z.h);
        };
        V a,b;
        gather(x.lo,y.lo,x.l*y.l,a,b); V out=a+b;
        gather(x.lo,y.hi,x.l*y.h,a,b); out=(out+a)+b;
        gather(x.hi,y.lo,x.h*y.l,a,b); out=(out+a)+b;
        gather(x.hi,y.hi,x.h*y.h,a,b); out=(out+a)+b;
        I mv=_mm512_cvttps_epi32(_mm512_floor_ps(out));
        if (mask & _mm512_cmpge_epu32_mask(mv,_mm512_set1_epi32(1024))) {bad=1;continue;}
        // Fixed indices prevalidated and pre-encoded as four contiguous 256-column bands.
        I fx=_mm512_maskz_loadu_epi32(mask,fixed+i);
        I indices=_mm512_add_epi32(fx,_mm512_slli_epi32(mv,8));
        alignas(64) int ids[16];
        _mm512_store_si512(ids,indices);
        auto hit=[&](int j) {
            int k=ids[j];
            if (++hist[k]==0) carry.index[carry.used++]=k;
        };
        if (len==16) {
            #pragma GCC unroll 16
            for (int j=0;j<16;++j) hit(j);
        } else for (int j=0;j<len;++j) hit(j);
    }
}

template<int layout,class Count>
int run(const float* src,const float* grid,const int* fixed,const float* m,const float* boxes,
        int nx,int ny,int nz,int count,int threads,void* scratch,float* out,double* phases) {
    const int size[3]={nx,ny,nz};
    int bad=0, hits=0;
    // At most 2^24 / 65536 = 256 carries per worker.
    Carry over[8];
    double start=omp_get_wtime();
    auto tmp=static_cast<Count*>(scratch);
    #pragma omp parallel num_threads(threads) reduction(|:bad) reduction(+:hits)
    {
        int tid=omp_get_thread_num();
        Count* local=tmp+tid*bins;
        auto& carry=over[tid];
        carry.used=0;
        std::memset(local,0,bins*sizeof(Count));
        #pragma omp barrier
        #pragma omp master
        phases[0]=omp_get_wtime()-start;
        #pragma omp for schedule(static)
        for (int i=0;i<count;i+=tile) {
            // A partial last vector uses dummy lanes, so always wrap it safely.
            if (i+tile<=count && inside(boxes+(i/tile)*6,m,size)) {
                hits++;
                block<layout,true>(src,grid,fixed,m,size,i,count,local,carry,bad);
            } else block<layout,false>(src,grid,fixed,m,size,i,count,local,carry,bad);
        }
        #pragma omp master
        phases[1]=omp_get_wtime()-start-phases[0];
        #pragma omp for schedule(static)
        for (int i=0;i<bins;i+=16) {
            I v=_mm512_setzero_si512();
            for(int t=0;t<omp_get_num_threads();++t) {
                Count* p=tmp+t*bins+i;
                I x;
                if constexpr(sizeof(Count)==2) x=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p));
                else x=_mm512_loadu_si512(p);
                v=_mm512_add_epi32(v,x);
            }
            // Return to moving-major order.
            int flat=((i>>18)<<8)+(((i>>8)&1023)<<10)+(i&255);
            _mm512_storeu_ps(out+flat,_mm512_cvtepi32_ps(v));
        }
        #pragma omp master
        for(int t=0;t<omp_get_num_threads();++t) for(int j=0;j<over[t].used;++j) {
            int i=over[t].index[j];
            out[((i>>18)<<8)+(((i>>8)&1023)<<10)+(i&255)] += 65536.f;
        }
    }
    phases[2]=omp_get_wtime()-start-phases[0]-phases[1];
    phases[3]=hits;
    return bad;
}
}

extern "C" int scan3(const float* src,const float* grid,const int* fixed,const float* m,const float* boxes,
                     int nx,int ny,int nz,int count,int threads,void* scratch,float* out,double* phases,int config) {
    if (threads<1 || threads>8 || count<1 || count>(1<<24) || config<0 || config>3) return 1;
    for(int d=0;d<12;++d) if(!std::isfinite(m[d])) return 1;
    auto fn=config==0 ? run<0,uint16_t> : config==1 ? run<1,uint16_t> :
            config==2 ? run<2,uint16_t> : run<2,uint32_t>;
    return fn(src,grid,fixed,m,boxes,nx,ny,nz,count,threads,scratch,out,phases);
}

// Keep the reduction graph in ATen. Fuse the independent vector passes in L1 chunks.
using Log = void(*)(int,const float*,float*,long long);
extern "C" void entropy3(float* p,float* terms,const float* total,Log log2,int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i=0;i<bins;i+=2048) {
        V denom=_mm512_set1_ps(*total);
        for(int j=i;j<i+2048;j+=16) _mm512_storeu_ps(p+j,_mm512_loadu_ps(p+j)/denom);
        log2(2048,p+i,terms+i,2);
        for(int j=i;j<i+2048;j+=16) _mm512_storeu_ps(terms+j,_mm512_loadu_ps(p+j)*_mm512_loadu_ps(terms+j));
    }
}
#endif
