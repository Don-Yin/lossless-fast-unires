#if !defined(__AVX512F__) || !defined(_OPENMP)
#error "Requires AVX-512 and OpenMP"
#endif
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
struct Span { I lo; V h; };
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

template<bool interior>
inline Span span(V p, int n, int& bad) {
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
    return {a,w};
}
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
