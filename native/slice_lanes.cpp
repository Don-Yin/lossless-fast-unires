// Specialization for 48^3 -> 103x103x99 and its reverse. All offsets
// below are in floats. Each output sees the same ascending x,y,z FMAs.
#if defined(__AVX512F__)
#include <immintrin.h>
#include <algorithm>

namespace {
using V = __m512;
inline V mac(V sum, V v, float k) { return _mm512_fmadd_ps(v,_mm512_set1_ps(k),sum); }
template<int N> inline V shift(V a,V b) {
    return _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(b),_mm512_castps_si512(a),N));
}
}

extern "C" void forward48(const float *__restrict src, const float *__restrict w, float *__restrict dst) {
    const auto even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    const auto odd=_mm512_add_epi32(even,_mm512_set1_epi32(1));
    #pragma omp parallel for schedule(static)
    for(int r=0;r<48*48;++r) {
        V acc[3]={};
        for(int a=0;a<9;++a) for(int b=0;b<9;++b) {
            auto p=src+((2*(r/48)+a)*103+2*(r%48)+b)*99;
            auto k=w+(a*9+b)*5;
            V e[4],o[4];
            for(int t=0;t<3;++t) {
                V lo=_mm512_loadu_ps(p+t*32),hi=_mm512_loadu_ps(p+t*32+16);
                e[t]=_mm512_permutex2var_ps(lo,even,hi);
                o[t]=_mm512_permutex2var_ps(lo,odd,hi);
            }
            V tail=_mm512_maskz_loadu_ps(7,p+96);
            e[3]=_mm512_permutexvar_ps(even,tail);
            o[3]=_mm512_permutexvar_ps(odd,tail);
            for(int t=0;t<3;++t) {
                V s=mac(acc[t],e[t],k[0]);
                s=mac(s,o[t],k[1]);
                s=mac(s,shift<1>(e[t],e[t+1]),k[2]);
                s=mac(s,shift<1>(o[t],o[t+1]),k[3]);
                acc[t]=mac(s,shift<2>(e[t],e[t+1]),k[4]);
            }
        }
        for(int t=0;t<3;++t) _mm512_storeu_ps(dst+r*48+t*16,acc[t]);
    }
}

extern "C" void transpose48(const float *__restrict src, const float *__restrict w, float *__restrict dst) {
    const auto lo=_mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    const auto hi=_mm512_add_epi32(lo,_mm512_set1_epi32(8));
    #pragma omp parallel for schedule(static)
    for(int r=0;r<103*103;++r) {
        int x=r/103,y=r%103;
        V e[4]={},o[4]={};
        for(int a=std::max(x%2,x-94); a<=std::min(x,8); a+=2)
        for(int b=std::max(y%2,y-94); b<=std::min(y,8); b+=2) {
            auto p=src+((x-a)/2*48+(y-b)/2)*48;
            auto k=w+(a*9+b)*5;
            V prev=_mm512_setzero_ps();
            for(int t=0;t<3;++t) {
                V v=_mm512_loadu_ps(p+t*16);
                V q=shift<15>(prev,v);
                e[t]=mac(mac(mac(e[t],v,k[0]),q,k[2]),shift<14>(prev,v),k[4]);
                o[t]=mac(mac(o[t],v,k[1]),q,k[3]);
                prev=v;
            }
            V q=shift<15>(prev,_mm512_setzero_ps());
            e[3]=mac(mac(e[3],q,k[2]),shift<14>(prev,_mm512_setzero_ps()),k[4]);
            o[3]=mac(o[3],q,k[3]);
        }
        auto out=dst+r*99;
        for(int t=0;t<3;++t) {
            _mm512_storeu_ps(out+32*t,_mm512_permutex2var_ps(e[t],lo,o[t]));
            _mm512_storeu_ps(out+32*t+16,_mm512_permutex2var_ps(e[t],hi,o[t]));
        }
        _mm512_mask_storeu_ps(out+96,7,_mm512_permutex2var_ps(e[3],lo,o[3]));
    }
}
#endif
