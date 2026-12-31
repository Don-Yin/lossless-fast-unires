// Direct single-channel convolution. No im2col or channel padding.
// Each destination accumulates exactly one FMA per contributing tap.
#include <algorithm>
#include <cmath>

namespace {
template<int S, bool Back>
void apply(const float *__restrict src, const float *__restrict w,
           float *__restrict dst, const int *shape, int reverse) {
    int nx=shape[0], ny=shape[1], nz=shape[2];
    int kx=shape[3], ky=shape[4], kz=shape[5];
    int sx=shape[6], sy=shape[7];
    int hx=(nx-1)*sx+kx, hy=(ny-1)*sy+ky, hz=(nz-1)*S+kz;
    int rows=Back ? hx*hy : nx*ny;
    #pragma omp parallel for schedule(static)
    for(int row=0; row<rows; ++row) {
        int x=row/(Back?hy:ny), y=row%(Back?hy:ny);
        auto d=dst+row*(Back?hz:nz);
        std::fill_n(d,Back?hz:nz,0.f);
        int x0=Back?std::max(x%sx,x-(nx-1)*sx):0;
        int y0=Back?std::max(y%sy,y-(ny-1)*sy):0;
        int x1=Back?x%sx+((std::min(x,kx-1)-x%sx)/sx)*sx:kx-1;
        int y1=Back?y%sy+((std::min(y,ky-1)-y%sy)/sy)*sy:ky-1;
        for(int ix=x0; ix<=x1; ix+=Back?sx:1) {
            int a=(reverse&4)?x0+x1-ix:ix;
            int u=Back?(x-a)/sx:x*sx+a;
            for(int iy=y0; iy<=y1; iy+=Back?sy:1) {
                int b=(reverse&2)?y0+y1-iy:iy;
                int v=Back?(y-b)/sy:y*sy+b;
                const float *p=src+(u*(Back?ny:hy)+v)*(Back?nz:hz);
                for(int iz=0; iz<kz; ++iz) {
                    int c=(reverse%2)?kz-1-iz:iz;
                    float coef=w[(a*ky+b)*kz+c];
                    #pragma omp simd
                    for(int z=0;z<nz;++z) {
                        int target=Back?z*S+c:z;
                        d[target]=std::fma(coef,p[Back?z:z*S+c],d[target]);
                    }
                }
            }
        }
    }
}
}
extern "C" void conv(const float *src, const float *w, float *dst,
                     const int *shape, int back, int reverse) {
    switch(shape[8]) {
#define CASE(S) case S: if(back) apply<S,true>(src,w,dst,shape,reverse); else apply<S,false>(src,w,dst,shape,reverse); break
        CASE(1); CASE(2); CASE(3);
#undef CASE
    }
}
