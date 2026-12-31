// Check reference UniRes convolution reduction on each supported Torch build and thread count.
#if defined(__AVX512F__) && defined(_OPENMP)
#include <immintrin.h>
#include <omp.h>
#include <algorithm>

template<bool fused, bool reverse>
static void conv(const float* x, const float* k, float* y, int rows, int cols, int width, int step, int nk, int nt, int block=0) {
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int r=0; r<rows; ++r) {
        for (int c=0;c<cols;c+=64) {
            __m512 a={},b={},d={},e={};
            const int skip = block ? (r/block)*(nk-1) : 0;
            const float* p=x+width*(r+skip)+c;
            const int tail=cols-c;
            if (tail>=64) {
                for (int j=0;j<nk;++j) {
                    int i=reverse ? nk-1-j : j;
                    auto w=_mm512_set1_ps(k[i]);
                    auto mac=[&](int q,__m512 acc) {
                        auto v=_mm512_loadu_ps(p+step*i+q);
                        return fused ? _mm512_fmadd_ps(v,w,acc) : v*w+acc;
                    };
                    a=mac(0,a); b=mac(16,b); d=mac(32,d); e=mac(48,e);
                }
                float* t=y+cols*r+c;
                _mm512_storeu_ps(t,a); _mm512_storeu_ps(t+16,b);
                _mm512_storeu_ps(t+32,d); _mm512_storeu_ps(t+48,e);
            } else {
                for (int q=0;q<tail;q+=16) {
                    __mmask16 mask=(1u<<std::min(16,tail-q))-1;
                    __m512 acc={};
                    for (int j=0;j<nk;++j) {
                        int i=reverse ? nk-1-j : j;
                        auto w=_mm512_set1_ps(k[i]);
                        auto v=_mm512_maskz_loadu_ps(mask,p+step*i+q);
                        acc=fused ? _mm512_fmadd_ps(v,w,acc) : v*w+acc;
                    }
                    _mm512_mask_storeu_ps(y+r*cols+c+q,mask,acc);
                }
            }
        }
    }
}
extern "C" void smooth(const float* x, const float* k, float* y, int rows, int cols, int width, int step, int nk, int nt, int method) {
    auto fn=method==0 ? conv<false,false> : method==1 ? conv<true,false> : conv<true,true>;
    fn(x,k,y,rows,cols,width,step,nk,nt,0);
}
extern "C" void volume(const float* x, const float* k, float* y, int nx, int ny, int nz, int axis, int nk, int nt) {
    if (axis==0) conv<true,false>(x,k,y,nx-nk+1,ny*nz,ny*nz,ny*nz,nk,nt);
    if (axis==1) conv<true,false>(x,k,y,nx*(ny-nk+1),nz,nz,nz,nk,nt,ny-nk+1);
    if (axis==2) conv<true,false>(x,k,y,nx*ny,nz-nk+1,nz,1,nk,nt);
}
#endif
