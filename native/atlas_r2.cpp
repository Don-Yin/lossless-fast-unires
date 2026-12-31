// TorchScript iso1.pull3d, DFT, extrapolate=True, single contiguous channel.
// g++ -std=c++17 -O3 -march=cascadelake -ffp-contract=off -fopenmp -shared -fPIC
#if defined(__AVX512F__) && defined(_OPENMP)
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

// Null raw selects production mode. Testing can also compare *every* pre-floor intensity.
extern "C" int fused_v2(const float* data, const float* grid, const int* fixed,
                     int nx, int ny, int nz, int count, int threads,
                     int* scratch, float* hist, float* raw, const float* mat
#ifdef ATLAS_R2
                     , double* phases
#ifdef ATLAS_CELLS
                     , const int* lookup
#endif
#endif
                     ) {
    int bad = 0;
#ifdef ATLAS_R2
    double start = omp_get_wtime();
#endif
    // Private integer histograms, one visit per sample.
    #pragma omp parallel num_threads(threads) reduction(|:bad)
    {
        int* local = scratch + bins*omp_get_thread_num();
        std::memset(local, 0, bins*sizeof(int));
#ifdef ATLAS_R2
        #pragma omp barrier
        #pragma omp master
        phases[0] = omp_get_wtime()-start;
#endif
        #pragma omp for schedule(static)
        for (int i = 0; i < count; i += 16) {
            int len = std::min(16, count-i);
            __mmask16 mask = (1u << len)-1;
            I idx = _mm512_setr_epi32(0,3,6,9,12,15,18,21,24,27,30,33,36,39,42,45);
            V gx={}, gy={}, gz={};
            if (mat) {
                gx=_mm512_maskz_loadu_ps(mask,grid+i);
                gy=_mm512_maskz_loadu_ps(mask,grid+i+count);
                gz=_mm512_maskz_loadu_ps(mask,grid+i+2*count);
            }
            auto read = [&](int d) {
                V v;
                if (mat) {
                    const float* a = mat+4*d;
                    // PyTorch 2.1.2 CPU tiny bmm: +0 then three products; translation last.
                    v = _mm512_setzero_ps() + gx*_mm512_set1_ps(a[0]);
                    v = v + gy*_mm512_set1_ps(a[1]);
                    v = v + gz*_mm512_set1_ps(a[2]);
                    v = v + _mm512_set1_ps(a[3]);
                } else {
                    v = _mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,idx,grid+3*i+d,4);
                }
                if (_mm512_cmp_ps_mask(_mm512_abs_ps(v), _mm512_set1_ps(1e9f), _CMP_NLT_UQ)) bad=1;
                return v;
            };
#ifdef ATLAS_TILE
            // One 2x2x4 brick per 64-byte cache line. Wrap before mapping indices.
            Axis x=axis(read(0),nx,1), y=axis(read(1),ny,1), z=axis(read(2),nz,1);
            auto brick = [](Axis& a, int mask, int outer, int inner) {
                auto index = [&](I q) {
                    I low=_mm512_and_si512(q,_mm512_set1_epi32(mask));
                    I high=_mm512_sub_epi32(q,low);
                    return _mm512_add_epi32(_mm512_mullo_epi32(high,_mm512_set1_epi32(outer)),
                                            _mm512_mullo_epi32(low,_mm512_set1_epi32(inner)));
                };
                a.lo=index(a.lo); a.hi=index(a.hi);
            };
            brick(x,1,((ny+1)&~1)*((nz+3)&~3),8);
            brick(y,1,2*((nz+3)&~3),4);
            brick(z,3,4,1);
#else
            Axis x=axis(read(0),nx,ny*nz), y=axis(read(1),ny,nz), z=axis(read(2),nz,1);
#endif
#ifdef ATLAS_CELLS
            I cell = _mm512_add_epi32(x.lo,_mm512_add_epi32(y.lo,z.lo));
            I offsets = _mm512_i32gather_epi32(cell,lookup,4);
            V out = _mm512_setzero_ps();
            if (_mm512_test_epi32_mask(offsets,offsets)) {
                auto gather = [&](int d, V w) {
                    return _mm512_i32gather_ps(offsets,data+d,4)*w;
                };
                V xy=x.w0*y.w0;
                out=gather(0,xy*z.w0)+gather(1,xy*z.w1);
                xy=x.w0*y.w1;
                out=(out+gather(2,xy*z.w0))+gather(3,xy*z.w1);
                xy=x.w1*y.w0;
                out=(out+gather(4,xy*z.w0))+gather(5,xy*z.w1);
                xy=x.w1*y.w1;
                out=(out+gather(6,xy*z.w0))+gather(7,xy*z.w1);
            }
#else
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
#endif
            if (raw) _mm512_mask_storeu_ps(raw+i, mask, out);
            alignas(64) int val[16];
#ifdef ATLAS_TILE
            I mv=_mm512_cvttps_epi32(_mm512_floor_ps(out));
            I fx=_mm512_maskz_loadu_epi32(mask,fixed+i);
            I index=_mm512_add_epi32(_mm512_slli_epi32(mv,10),fx);
            if (mask & _mm512_cmpge_epu32_mask(_mm512_or_si512(mv,fx),_mm512_set1_epi32(1024))) {
                bad=1;
                continue;
            }
            _mm512_store_si512(val,index);
            if (len==16) {
                #pragma GCC unroll 16
                for (int j=0;j<16;++j) ++local[val[j]];
            } else for (int j=0;j<len;++j) ++local[val[j]];
#else
            _mm512_store_si512(val, _mm512_cvttps_epi32(_mm512_floor_ps(out)));
            for (int j=0;j<len;++j) {
                if (unsigned(val[j])>=1024 || unsigned(fixed[i+j])>=1024) bad=1;
                else ++local[1024*val[j]+fixed[i+j]];
            }
#endif
        }
#ifdef ATLAS_R2
        #pragma omp master
        phases[1] = omp_get_wtime()-start-phases[0];
#endif
        #pragma omp for schedule(static)
        for (int i=0;i<bins;i+=16) {
            I sums = _mm512_loadu_si512(scratch+i);
            for (int t=1;t<omp_get_num_threads();++t)
                sums = _mm512_add_epi32(sums, _mm512_loadu_si512(scratch+bins*t+i));
            _mm512_storeu_ps(hist+i,_mm512_cvtepi32_ps(sums));
        }
    }
#ifdef ATLAS_R2
    phases[2] = omp_get_wtime()-start-phases[0]-phases[1];
#endif
    return bad;
}
#ifdef ATLAS_CELLS
// Pool entries are contiguous in corner order. Slot 0 represents the zero *bin*.
extern "C" int prepare_cells(const float* src, int nx, int ny, int nz, int* lookup, float* pool) {
    if (int64_t(nx)*ny*nz >= (1<<28)-1) return -1;
    int next = 8;
    std::fill_n(pool, 8, 0.f);
    for (int x=0;x<nx;++x) for (int y=0;y<ny;++y) {
        const int u=x*ny, v=((x+1)%nx)*ny, w=(y+1)%ny;
        const float* a=src+(u+y)*nz;
        const float* b=src+(u+w)*nz;
        const float* c=src+(v+y)*nz;
        const float* d=src+(v+w)*nz;
        for (int z=0;z<nz;++z) {
            int j=(z+1==nz) ? 0 : z+1;
            __m256 vec=_mm256_setr_ps(a[z],a[j],b[z],b[j],c[z],c[j],d[z],d[j]);
            // Each weight <= 1; the kth partial sum is <= k/16 (exact dyadic bound).
            // This shortcut is for floor bins only, never raw interpolation values.
            if (_mm256_movemask_ps(_mm256_cmp_ps(vec,_mm256_set1_ps(1.f/16),_CMP_LE_OQ))==255 &&
                _mm256_movemask_ps(_mm256_cmp_ps(vec,_mm256_setzero_ps(),_CMP_GE_OQ))==255) {
                lookup[(u+y)*nz+z]=0;
            } else {
                lookup[(u+y)*nz+z]=next;
                _mm256_storeu_ps(pool+next,vec);
                next += 8;
            }
        }
    }
    return next/8-1;
}
#endif
#else
// Unsupported builds have no fused symbol; the loader must use reference UniRes instead.
extern "C" int atlas_unsupported() { return 1; }
#endif
