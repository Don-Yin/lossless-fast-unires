// Host CSO affine, using a 4x4 Taylor recurrence (NiTorch _linalg_expm).
static void product(const double *a,const double *b,double *out) {
    for(int i=0;i<16;i++) {
        double sum=0;
        for(int j=0;j<4;j++) sum=std::fma(a[(i/4)*4+j],b[j*4+(i%4)],sum);
        out[i]=sum;
    }
}
extern "C" int affine(const double *q,const double *basis,int n,const double *moving,const double *fixed,float *out) {
    double x[16]={},power[16],e[16],tmp[16],a[16];
    for(int i=0;i<16;i++) {
        for(int j=0;j<n;j++) x[i]+=basis[j*16+i]*q[j];
        power[i]=x[i]; e[i]=x[i]+double(i%5==0); a[i]=moving[i];
    }
    for(int k=2;k<=10000;k++) {
        product(power,x,tmp);
        double norm=0;
        for(int i=0;i<16;i++) {
            power[i]=tmp[i]/k; e[i]+=power[i]; norm+=power[i]*power[i];
        }
        if(norm<=16.e-32) break;
        if(k==10000) return 1;
    }
    product(e,fixed,tmp);
    // Left divide using partial pivoting. Validate the cast against ATen.
    for(int k=0;k<4;k++) {
        int p=k;
        for(int j=k+1;j<4;j++) if(fabs(a[4*j+k])>fabs(a[4*p+k])) p=j;
        if(!a[p*4+k]) return 1;
        for(int c=0;c<4;c++) {
            double v=a[4*k+c]; a[4*k+c]=a[4*p+c]; a[4*p+c]=v;
            v=tmp[4*k+c]; tmp[4*k+c]=tmp[4*p+c]; tmp[4*p+c]=v;
        }
        for(int j=k+1;j<4;j++) {
            double f=a[j*4+k]/a[k*4+k];
            for(int c=0;c<4;c++) {
                a[4*j+c]=std::fma(-f,a[4*k+c],a[4*j+c]);
                tmp[4*j+c]=std::fma(-f,tmp[4*k+c],tmp[4*j+c]);
            }
        }
    }
    for(int j=3;j>=0;j--) for(int c=0;c<4;c++) {
        double v=tmp[4*j+c];
        for(int k=3;k>j;k--) v=std::fma(-a[4*j+k],tmp[4*k+c],v);
        tmp[4*j+c]=v/a[4*j+j]; out[4*j+c]=float(tmp[4*j+c]);
    }
    // Cancellation near zero exposes last-bit differences between this solve
    // and MKL. Defer those uncommon early Powell probes to reference UniRes arithmetic.
    for(int i=0;i<12;i++) if(fabs(out[i])<1.e-6f) return 2;
    return 0;
}
// Torch 2.1.2 SumKernel.cpp specialization for a 1024-square histogram.
// Four interleaved AVX2 vectors. Reductions preserve the CPU's operand order.
__device__ float entropy_term(float p,const int2 *excepts,unsigned mask) {
    if(!(p>=0x1p-50f && p<=1.f)) asm("trap;");
    float val=__double2float_rn(log2(double(p)));
    unsigned key=__float_as_uint(p);
    unsigned i=(key*2654435761u)&mask;
    for(size_t probe=0;probe<=mask;++probe) {
        int2 ex=excepts[i];
        if(!ex.x) break;
        if(ex.x==key) { val=__int_as_float(ex.y); break; }
        i=(i+1)&mask;
    }
    return p*val;
}
__device__ float inner(float v) {
    // Reduce four interleaves per lane, then eight SIMD lanes sequentially.
    float r=v;
    #pragma unroll
    for(int j=1;j<=3;j++) r+=__shfl_down_sync(~0u,v,j*8);
    float out=0;
    #pragma unroll
    for(int j=0;j<8;j++) out+=__shfl_sync(~0u,r,j);
    return out;
}
template<int stride> __device__ float sum16(const float *x) {
    float r=0;
    #pragma unroll
    for(int j=0;j<16;j++) r+=x[j*stride];
    return r;
}
__global__ void chunks(const float *src,float *dst) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    dst[t]=sum16<32>(src+(t/32)*512+t%32);
}
__global__ void final_chunks(const float *src,float *dst,int partitions) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    float h=inner(sum16<32>(src+warp*512+lane));
    __shared__ float a[8];
    if(!lane) a[warp]=h;
    __syncthreads();
    if(partitions==1 && warp==0) {
        float q=0;
        for(int i=0;i<8;i++) q+=sum16<32>(src+i*512+lane);
        float b=inner(q);
        if(!lane) *dst=b;
    } else if(partitions==8 && !threadIdx.x) {
        float q=0;
        for(int i=0;i<8;i++) q+=a[i];
        *dst=q;
    }
}
static int hist_sum(const float *src,float *tmp,float *dst,int nt) {
    chunks<<<256,256>>>(src,tmp);
    CUDA_CHECK(cudaGetLastError());
    chunks<<<16,256>>>(tmp,tmp+65536);
    CUDA_CHECK(cudaGetLastError());
    final_chunks<<<1,256>>>(tmp+65536,dst,nt);
    return cudaGetLastError();
}
__global__ void prob(float *hist,const float *total,float *terms,const int2 *ex,unsigned mask) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    float p=__fdiv_rn(hist[t],*total);
    hist[t]=p;
    terms[t]=entropy_term(p,ex,mask);
}
__global__ void col_partial(const float *p,float *q) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    q[t]=sum16<1024>(p+(t/1024)*16384+t%1024);
}
__global__ void col_final(const float *q,float *terms,const int2 *ex,unsigned mask) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    float r=0;
    for(int i=0;i<4;i++) r+=sum16<1024>(q+t+i*16384);
    terms[t]=entropy_term(r,ex,mask);
}
__device__ float row1024(const float *p) {
    return inner(sum16<32>(p)+sum16<32>(p+512));
}
__global__ void rows(const float *p,float *terms,const int2 *ex,unsigned mask) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    float r=row1024(p+t/32*1024+t%32);
    if(t%32==0) terms[t/32]=entropy_term(r,ex,mask);
}
__global__ void score(const float *terms,float *dest) {
    float a=row1024(terms+threadIdx.x),b=row1024(terms+1024+threadIdx.x);
    if(!threadIdx.x) { dest[2]=a; dest[3]=b; dest[4]=-__fdiv_rn(a+b,dest[1]); }
}
extern "C" int nmi(float *hist,float *tmp,float *terms,float *dest,const int2 *ex,unsigned mask,int nt) {
    CUDA_CHECK(hist_sum(hist,tmp,dest,nt));
    prob<<<4096,256>>>(hist,dest,terms,ex,mask);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(hist_sum(terms,tmp,dest+1,nt));
    col_partial<<<256,256>>>(hist,tmp);
    CUDA_CHECK(cudaGetLastError());
    col_final<<<4,256>>>(tmp,terms,ex,mask);
    CUDA_CHECK(cudaGetLastError());
    rows<<<128,256>>>(hist,terms+1024,ex,mask);
    CUDA_CHECK(cudaGetLastError());
    score<<<1,32>>>(terms,dest);
    return cudaGetLastError();
}

// Separable zero-padded volume smoothing. One output per lane.
__global__ void volume_pass(const float *src,float *dst,int n,int step,int size,const float *k,int taps) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    int x=t/step%size;
    float a=0;
    for(int j=0;j<taps;j++) {
        int d=j-taps/2;
        float v=unsigned(x+d)<size ? src[t+d*step] : 0.f;
        a=__fmaf_rn(v,k[j],a);
    }
    dst[t]=a;
}
extern "C" int volume(const float *src,float *dst,int n,int step,int size,const float *k,int taps) {
    volume_pass<<<(size_t(n)+255)/256,256>>>(src,dst,n,step,size,k,taps);
    return cudaGetLastError();
}
