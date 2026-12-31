// Finite float32, contiguous [X,Y,Z], constant-zero boundary, forward differences.
// Compile with -ffp-contract=off. Only the CG add-with-alpha may contract.
#include <cmath>

extern "C" void hardware(const float *__restrict a, float *__restrict b, int n) {
    #pragma omp simd
    for (int i=0;i<n;++i) b[i]=std::sqrt(a[i]);
}


namespace {
struct Volume {
    int x, y, z;
    float vx, vy, vz;
};
inline float sq(float x) { return x*x; }
inline float axis(float lo, float mid, float hi, float h, bool first) {
    float prev = first ? 0.f : (-lo + mid)/h;
    return (prev - (-mid + hi)/h)/h;
}
}

// Reproduce im_divergence(im_gradient(image)); the lower ghost gradient is
// zero rather than the gradient of a padded image. data already includes tau.
extern "C" void lhs(const Volume *v, const float *__restrict image,
                    float *__restrict data, float penalty, float tau,
                    float *__restrict products) {
    const int row=v->z, slab=v->y*row;
    #pragma omp parallel for schedule(static)
    for (int j=0; j<v->x*v->y; ++j) {
        int i=j*row;
        bool xl=j<v->y, xh=j/v->y+1==v->x, yl=j%v->y==0, yh=j%v->y+1==v->y;
        #pragma omp simd
        for (int k=0; k<row; ++k) {
            int t=i+k;
            float a=image[t];
            float x=axis(xl?0.f:image[t-slab], a, xh?0.f:image[t+slab], v->vx,xl);
            float y=axis(yl?0.f:image[t-row], a, yh?0.f:image[t+row], v->vy,yl);
            float z=axis(k?image[t-1]:0.f, a, k+1==row?0.f:image[t+1], v->vz,k==0);
            float base=products?tau*a:data[t];
            data[t]=base+penalty*((x+y)+z);
            if(products) products[t]=a*data[t];
        }
    }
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

extern "C" void prox(const Volume *v, const float *__restrict image,
                     float *__restrict z, float *__restrict w,
                     float *__restrict factor, float *__restrict prior,
                     float lam, float rho, float alpha) {
    const int row=v->z, slab=v->y*row, n=v->x*slab;
    #pragma omp parallel for schedule(static)
    for (int j=0; j<v->x*v->y; ++j) {
        bool xh=j/v->y+1==v->x, yh=j%v->y+1==v->y;
        #pragma omp simd
        for (int k=0; k<row; ++k) {
            int t=j*row+k;
            float a=image[t];
            float dx=lam*((-a+(xh?0.f:image[t+slab]))/v->vx);
            float dy=lam*((-a+(yh?0.f:image[t+row]))/v->vy);
            float dz=lam*((-a+(k+1==row?0.f:image[t+1]))/v->vz);
            prior[t]=(sq(dx)+sq(dy))+sq(dz);
            if (alpha!=1.f) {
                dx=alpha*dx+(1.f-alpha)*z[t];
                dy=alpha*dy+(1.f-alpha)*z[n+t];
                dz=alpha*dz+(1.f-alpha)*z[2*n+t];
            }
            float ux=w[t]/rho+dx, uy=w[n+t]/rho+dy, uz=w[2*n+t]/rho+dz;
            factor[t]=(sq(ux)+sq(uy))+sq(uz);
            // Reuse z for h; no clone, even with over-relaxation. ATen sqrt_
            // forms the barrier between these two streaming passes.
            z[t]=dx; z[n+t]=dy; z[2*n+t]=dz;
        }
    }
}

extern "C" void finish(int n, float *__restrict z, float *__restrict w,
                       float *__restrict factor, float rho) {
    #pragma omp parallel for simd schedule(static)
    for (int t=0; t<n; ++t) {
            float dx=z[t], dy=z[n+t], dz=z[2*n+t];
            float ux=w[t]/rho+dx, uy=w[n+t]/rho+dy, uz=w[2*n+t]/rho+dz;
            float norm=factor[t];
            float r=norm-1.f/rho;
            float f=(r<0.f?0.f:r)/(norm+1.e-7f);
            factor[t]=f;
            z[t]=f*ux; z[n+t]=f*uy; z[2*n+t]=f*uz;
            w[t]+=rho*(dx-z[t]); w[n+t]+=rho*(dy-z[n+t]); w[2*n+t]+=rho*(dz-z[2*n+t]);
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

// Recycle Ap for squares; ATen still reduces.
extern "C" void step(int n, float *__restrict x, float *__restrict r,
                     const float *__restrict p, float *__restrict ap, float a) {
    #pragma omp parallel for simd schedule(static)
    for(int i=0;i<n;++i) {
        x[i]=std::fma(a,p[i],x[i]);
        r[i]=std::fma(-a,ap[i],r[i]);
        ap[i]=sq(r[i]);
    }
}
extern "C" void direction(int n, float *__restrict p, const float *__restrict r, float b) {
    #pragma omp parallel for simd schedule(static)
    for(int i=0;i<n;++i) p[i]=p[i]*b+r[i];
}
