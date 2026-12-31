// Transpose of the five-tap slice profile, preserving ascending FMA order.
#if !defined(__AVX512F__)
#error "Requires AVX-512"
#endif
#include <algorithm>
#include <cmath>

extern "C" void conv(const float *src, const float *weight, float *dst) {
    #pragma omp parallel for schedule(static)
    for (int row=0; row<256*256; ++row) {
        auto out=dst+303*row;
        std::fill_n(out,303,0.f);
        for (int j=0; j<5; ++j) {
            #pragma omp simd
            for (int z=0; z<150; ++z)
                out[2*z+j]=std::fma(weight[j],src[150*row+z],out[2*z+j]);
        }
    }
}
