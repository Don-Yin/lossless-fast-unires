#if !defined(__AVX512F__) || !defined(_OPENMP)
#error "Requires AVX-512 and OpenMP"
#endif
// Finite float32, contiguous [X,Y,Z], constant-zero boundary, forward differences.
// Compile with -ffp-contract=off. Only the CG add-with-alpha may contract.
namespace {
struct Volume {
    int x, y, z;
    float vx, vy, vz;
};
inline float sq(float x) { return x*x; }
}

// Reconstruct the difference of (w-rho*z) at the previous and current
// locations before either division. The ghost value is positive zero.
extern "C" void rhs(const Volume *v, const float *__restrict data,
                    const float *__restrict z, const float *__restrict w,
                    float *__restrict tmp, float rho, float lam) {
    int row=v->z, slab=v->y*row, n=v->x*slab;
    #pragma omp parallel for schedule(static)
    for(int j=0;j<v->x*v->y;++j) {
        bool xl=j<v->y, yl=j%v->y==0;
        #pragma omp simd
        for(int k=0;k<row;++k) {
            int t=j*row+k;
            float a=xl?0.f:w[t-slab]-rho*z[t-slab];
            float b=yl?0.f:w[n+t-row]-rho*z[n+t-row];
            float c=k==0?0.f:w[2*n+t-1]-rho*z[2*n+t-1];
            float dx=(a-(w[t]-rho*z[t]))/v->vx;
            float dy=(b-(w[n+t]-rho*z[n+t]))/v->vy;
            float dz=(c-(w[2*n+t]-rho*z[2*n+t]))/v->vz;
            tmp[t]=data[t]-lam*((dx+dy)+dz);
        }
    }
}

// Cache-sized rows keep relaxed gradients
// and shifted values private until the exact MKL vector square root returns.
using Vml = void (*)(int,const float*,float*,long long);
extern "C" void tiled(const Volume *v, const float *__restrict image,
                      float *__restrict z, float *__restrict w,
                      float *__restrict factor, float *__restrict prior,
                      float lam, float rho, float alpha, Vml root) {
    const int row=v->z, slab=v->y*row, n=v->x*slab;
    constexpr int tile=4096;
    if(row<=0 || row>tile) return;
    int rows=tile/row;
    #pragma omp parallel for schedule(static)
    for(int j0=0;j0<v->x*v->y;j0+=rows) {
        alignas(64) float dx[tile],dy[tile],dz[tile],ux[tile],uy[tile],uz[tile];
        int offset=j0*row;
        int end=j0+rows<v->x*v->y ? j0+rows : v->x*v->y;
        int count=(end-j0)*row;
        for(int j=j0; j<end; ++j) {
          bool xh=j/v->y+1==v->x, yh=j%v->y+1==v->y;
          #pragma omp simd
          for(int col=0;col<row;++col) {
            int k=(j-j0)*row+col;
            int t=offset+k;
            float a=image[t];
            float x=lam*((-a+(xh?0.f:image[t+slab]))/v->vx);
            float y=lam*((-a+(yh?0.f:image[t+row]))/v->vy);
            float g=lam*((-a+(col+1==row?0.f:image[t+1]))/v->vz);
            prior[t]=(sq(x)+sq(y))+sq(g);
            dx[k]=alpha==1.f?x:alpha*x+(1.f-alpha)*z[t];
            dy[k]=alpha==1.f?y:alpha*y+(1.f-alpha)*z[n+t];
            dz[k]=alpha==1.f?g:alpha*g+(1.f-alpha)*z[2*n+t];
            ux[k]=w[t]/rho+dx[k]; uy[k]=w[n+t]/rho+dy[k]; uz[k]=w[2*n+t]/rho+dz[k];
            factor[t]=(sq(ux[k])+sq(uy[k]))+sq(uz[k]);
        }
        }
        root(count,prior+offset,prior+offset,0x140102);
        root(count,factor+offset,factor+offset,0x140102);
        #pragma omp simd
        for(int k=0;k<count;++k) {
            int t=offset+k;
            float norm=factor[t], r=norm-1.f/rho;
            float f=(r<0.f?0.f:r)/(norm+1.e-7f);
            factor[t]=f;
            z[t]=f*ux[k]; z[n+t]=f*uy[k]; z[2*n+t]=f*uz[k];
            w[t]+=rho*(dx[k]-z[t]); w[n+t]+=rho*(dy[k]-z[n+t]); w[2*n+t]+=rho*(dz[k]-z[2*n+t]);
        }
    }
}
