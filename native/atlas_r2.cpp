// TorchScript iso1.pull3d, DFT, extrapolate=True, single contiguous channel.
// g++ -std=c++17 -O3 -march=cascadelake -ffp-contract=off -fopenmp -shared -fPIC
#if !defined(__AVX512F__) || !defined(_OPENMP)
#error "Requires AVX-512 and OpenMP"
#endif
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {
constexpr int bins = 1024*1024;
using V = __m512;
using I = __m512i;
struct Axis { I lo, hi; V w0, w1; };
inline Axis axis(V p, int size, int stride) {
    V f = _mm512_floor_ps(p);
    V w = p - f;
    I n = _mm512_set1_epi32(size), s = _mm512_set1_epi32(stride);
    I a = _mm512_cvttps_epi32(f);
    a = _mm512_mask_add_epi32(a, _mm512_cmplt_epi32_mask(a, _mm512_setzero_si512()), a, n);
    a = _mm512_mask_sub_epi32(a, _mm512_cmpge_epi32_mask(a, n), a, n);
    if (_mm512_cmpge_epu32_mask(a, n)) {
        alignas(64) int tmp[16];
        _mm512_store_si512(tmp, a);
        for (int &x : tmp) x = (x % size + size) % size;
        a = _mm512_load_si512(tmp);
    }
    I b = _mm512_add_epi32(a, _mm512_set1_epi32(1));
    b = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(b,n), b);
    return {_mm512_mullo_epi32(a,s), _mm512_mullo_epi32(b,s), _mm512_set1_ps(1)-w, w};
}
}

extern "C" int fused_v2(const float* data, const float* grid, const int* fixed,
                     int nx, int ny, int nz, int count, int threads,
                     int* scratch, float* hist, const float* mat) {
    int bad = 0;
    // Private integer histograms, one visit per sample.
    #pragma omp parallel num_threads(threads) reduction(|:bad)
    {
        int* local = scratch + bins*omp_get_thread_num();
        std::memset(local, 0, bins*sizeof(int));
        #pragma omp for schedule(static)
        for (int i = 0; i < count; i += 16) {
            int len = std::min(16, count-i);
            __mmask16 mask = (1u << len)-1;
            V gx={}, gy={}, gz={};
            gx=_mm512_maskz_loadu_ps(mask,grid+i);
            gy=_mm512_maskz_loadu_ps(mask,grid+i+count);
            gz=_mm512_maskz_loadu_ps(mask,grid+i+2*count);
            auto read = [&](int d) {
                V v;
                const float* a = mat+4*d;
                // PyTorch 2.1.2 CPU tiny bmm: +0 then three products; translation last.
                v = _mm512_setzero_ps() + gx*_mm512_set1_ps(a[0]);
                v = v + gy*_mm512_set1_ps(a[1]);
                v = v + gz*_mm512_set1_ps(a[2]);
                v = v + _mm512_set1_ps(a[3]);
                if (_mm512_cmp_ps_mask(_mm512_abs_ps(v), _mm512_set1_ps(1e9f), _CMP_NLT_UQ)) bad=1;
                return v;
            };
            Axis x=axis(read(0),nx,ny*nz), y=axis(read(1),ny,nz), z=axis(read(2),nz,1);
            auto pair = [&](I a, I b, V u, V v, V& lo, V& hi) {
                I base = _mm512_add_epi32(a,b);
                V xy = u*v;
                lo = _mm512_i32gather_ps(_mm512_add_epi32(base,z.lo),data,4)*(xy*z.w0);
                hi = _mm512_i32gather_ps(_mm512_add_epi32(base,z.hi),data,4)*(xy*z.w1);
            };
            V a,b;
            pair(x.lo,y.lo,x.w0,y.w0,a,b); V out=a+b;
            pair(x.lo,y.hi,x.w0,y.w1,a,b); out=(out+a)+b;
            pair(x.hi,y.lo,x.w1,y.w0,a,b); out=(out+a)+b;
            pair(x.hi,y.hi,x.w1,y.w1,a,b); out=(out+a)+b;
            alignas(64) int val[16];
            _mm512_store_si512(val, _mm512_cvttps_epi32(_mm512_floor_ps(out)));
            for (int j=0;j<len;++j) {
                if (unsigned(val[j])>=1024 || unsigned(fixed[i+j])>=1024) bad=1;
                else ++local[1024*val[j]+fixed[i+j]];
            }
        }
        #pragma omp for schedule(static)
        for (int i=0;i<bins;i+=16) {
            I sums = _mm512_loadu_si512(scratch+i);
            for (int t=1;t<omp_get_num_threads();++t)
                sums = _mm512_add_epi32(sums, _mm512_loadu_si512(scratch+bins*t+i));
            _mm512_storeu_ps(hist+i,_mm512_cvtepi32_ps(sums));
        }
    }
    return bad;
}
