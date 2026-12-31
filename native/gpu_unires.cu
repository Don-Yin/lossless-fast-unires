// Pinned TS float32 schedule. No fast math, FTZ, or implicit contractions.
#include <cuda_runtime.h>
#include <cmath>
#define CUDA_CHECK(call) do { int status=(call); if(status) return status; } while(0)
#include "entropy_lut.inc"
struct Shape { int x,y,z; __device__ __host__ size_t n() const { return size_t(x)*y*z; } };
struct Matrix {float a[12];};
__device__ float row(const float *m,float x,float y,float z) {
    return (((0.f+m[0]*x)+m[1]*y)+m[2]*z)+m[3];
}
struct Axis {
    int idx[2]; float w[2]; bool ok[2];
    __device__ Axis(float p,int n,bool periodic) {
        float f=floorf(p); int a=fabsf(f)<2.e9f ? int(f) : 0;
        w[1]=p-f; w[0]=1.f-w[1];
        for(int i=0;i<2;i++) {
            int b=a+i;
            ok[i]=periodic || unsigned(b)<unsigned(n);
            if(periodic) {
                if(b<0) b+=n; else if(b>=n) b-=n;
                if(unsigned(b)>=unsigned(n)) b=(b%n+n)%n;
            }
            idx[i]=max(0,min(n-1,b));
        }
    }
};
__device__ bool valid(float g,int n) { return g > -1e-5f && g < float(n-1+1e-5); }

template<bool periodic> __device__ float sample(const float *data, Shape s,float u,float v,float w) {
    Axis x(u,s.x,periodic), y(v,s.y,periodic), z(w,s.z,periodic);
    float sum=0;
    #pragma unroll
    for(int c=0;c<8;c++) {
        int i=c/4,j=c/2%2,k=c%2;
        int id=(x.idx[i]*s.y+y.idx[j])*s.z+z.idx[k];
        float weight=__fmul_rn(__fmul_rn(x.w[i],y.w[j]),z.w[k]);
        float term=__fmul_rn(data[id]*float(x.ok[i]&&y.ok[j]&&z.ok[k]),weight);
        sum=c ? __fadd_rn(sum,term) : term;
    }
    return periodic ? sum : sum*float(valid(u,s.x)&&valid(v,s.y)&&valid(w,s.z));
}

__global__ void count(const float *data,Shape s,const float3 *grid,const int *fixed,int n,Matrix m,unsigned *h) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    float3 p=grid[t];
    float u=row(m.a,p.x,p.y,p.z),v=row(m.a+4,p.x,p.y,p.z),w=row(m.a+8,p.x,p.y,p.z);
    int a=__float2int_rd(sample<true>(data,s,u,v,w));
    if(unsigned(a)>=1024 || unsigned(fixed[t])>=1024) { asm("trap;"); return; }
    atomicAdd(h+a*1024+fixed[t],1u);
}
template<bool first> __global__ void smooth(const unsigned *h,const float *mid,float *out,const float *k,int nk) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    float acc=0;
    for(int i=0;i<nk;i++) {
        int u=(first?t/1024:t%1024)+i-nk/2;
        int j=first ? u*1024+t%1024 : (t/1024)*1024+u;
        float a=unsigned(u)<1024 ? (first ? float(h[j]) : mid[j]) : 0.f;
        acc=__fmaf_rn(a,k[i],acc);
    }
    out[t]=acc;
}
extern "C" int atlas(const float *data,Shape s,const float3 *grid,const int *fixed,int n,const Matrix *m,
                      unsigned *h,float *mid,float *out,const float *v,const float *w,int nk) {
    CUDA_CHECK(cudaMemsetAsync(h,0,4194304));
    count<<<(size_t(n)+255)/256,256>>>(data,s,grid,fixed,n,*m,h);
    CUDA_CHECK(cudaGetLastError());
    smooth<true><<<4096,256>>>(h,nullptr,mid,v,nk);
    CUDA_CHECK(cudaGetLastError());
    smooth<false><<<4096,256>>>(nullptr,mid,out,w,nk);
    return cudaGetLastError();
}
__global__ void transform(const float *in,Shape s,Shape dst,Matrix m,float *out,int mask) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=dst.n()) return;
    float x=t/(dst.y*dst.z),y=t/dst.z%dst.y,z=t%dst.z;
    float u=row(m.a,x,y,z),v=row(m.a+4,x,y,z),w=row(m.a+8,x,y,z);
    if(mask) out[t]=u>=0&&u<s.x&&v>=0&&v<s.y&&w>=0&&w<s.z ? in[t] : 0.f;
    else out[t]=sample<false>(in,s,u,v,w);
}
extern "C" int grid(const float *in,Shape s,Shape dst,const Matrix *m,float *out,int mask) {
    transform<<<(dst.n()+255)/256,256>>>(in,s,dst,*m,out,mask);
    return cudaGetLastError();
}

// Source order within each of eight corner streams. Invalid visits go to sentinel n.
__global__ void visits(Shape s,Shape dst,Matrix m,int *key,float *weight) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=s.n()) return;
    float a=t/(s.y*s.z),b=t/s.z%s.y,c=t%s.z;
    float u=row(m.a,a,b,c),v=row(m.a+4,a,b,c),w=row(m.a+8,a,b,c);
    Axis x(u,dst.x,false),y(v,dst.y,false),z(w,dst.z,false);
    bool ok=valid(u,dst.x)&&valid(v,dst.y)&&valid(w,dst.z);
    #pragma unroll
    for(int r=0;r<8;r++) {
        int i=r/4,j=r/2%2,k=r%2; size_t idx=r*s.n()+t;
        int target=(x.idx[i]*dst.y+y.idx[j])*dst.z+z.idx[k];
        key[idx]=ok&&x.ok[i]&&y.ok[j]&&z.ok[k] ? target : dst.n();
        weight[idx]=(x.w[i]*y.w[j])*z.w[k];
    }
}
extern "C" int plan(Shape s,Shape dst,const Matrix *m,int *key,float *weight) {
    visits<<<(s.n()+255)/256,256>>>(s,dst,*m,key,weight);
    return cudaGetLastError();
}

__global__ void replay(int n,const int *offset,const int *index,const float *weights,const float *data,float *out) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    float a=0;
    for(int j=offset[t];j<offset[t+1];j++) a=__fadd_rn(a,__fmul_rn(data[index[j]],weights[j]));
    out[t]=a;
}
extern "C" int push(int n,const int *offset,const int *index,const float *weights,const float *data,float *out) {
    replay<<<(size_t(n)+255)/256,256>>>(n,offset,index,weights,data,out);
    return cudaGetLastError();
}
__global__ void taps(int n,const float *in,const float *k,float *out,bool back) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    float a=0;
    #pragma unroll
    for(int j=0;j<5;j++) {
        int z=t%303-j;
        if(!back) a=__fmaf_rn(k[j],in[(t/150)*303+t%150*2+j],a);
        else if(unsigned(z)<300 && z%2==0) a=__fmaf_rn(k[j],in[(t/303)*150+z/2],a);
    }
    out[t]=a;
}
extern "C" int conv(int n,const float *in,const float *k,float *out,int back) {
    taps<<<(size_t(n)+255)/256,256>>>(n,in,k,out,back);
    return cudaGetLastError();
}
struct Voxel { float x,y,z; };
__device__ float axis(const float *x,int t,int stride,int dim,float h) {
    int p=t/stride%dim;
    float lo=p==0 ? 0.f : (-x[t-stride]+x[t])/h;
    float hi=(-x[t]+(p+1==dim ? 0.f : x[t+stride]))/h;
    return (lo-hi)/h;
}
__global__ void lhs(Shape s,Voxel v,const float *x,float *out,float tau,float penalty) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=s.n()) return;
    float a=axis(x,t,s.z*s.y,s.x,v.x),b=axis(x,t,s.z,s.y,v.y),c=axis(x,t,1,s.z,v.z);
    out[t]=tau*out[t]+penalty*((a+b)+c);
}
extern "C" int dtd(Shape s,Voxel v,const float *x,float *out,float tau,float penalty) {
    lhs<<<(s.n()+255)/256,256>>>(s,v,x,out,tau,penalty);
    return cudaGetLastError();
}

// ATen v2.1.2 cpu/SumKernel.cpp: four interleaved
// SIMD vectors, four levels. Each partial block belongs to the tail, not the
// next level. Only the fourth level accepts arbitrarily many complete blocks.
__global__ void groups(const float *src,float *out,int rows,int width,int step,int groups) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=groups*width) return;
    int lane=t%width,start=t/width*step;
    float a=0;
    for(int i=start;i<min(rows,start+step);i++) a+=src[i*width+lane];
    out[t]=a;
}
__global__ void finish(float *out,int width,int n,const float *a,const float *b,const float *c,const float *d,const float *src) {
    int t=threadIdx.x;
    __shared__ float sums[64];
    float v=a[t];
    v+=b[t]; v+=c[t]; v+=d[t];
    // Extra whole SIMD vectors are added to register zero before combining
    // the four registers. A scalar tail precedes the final horizontal sum.
    int vec=width/4, whole=(n/vec)*vec;
    if(t<vec) for(int i=(n/width)*width;i<whole;i+=vec) v+=src[i+t];
    sums[t]=v;
    __syncthreads();
    if(t==0) {
        float r=0;
        for(int i=whole;i<n;i++) r+=src[i];
        for(int j=0;j<width/4;j++) {
            float q=sums[j];
            for(int k=1;k<4;k++) q+=sums[j+k*width/4];
            r+=q;
        }
        *out=r;
    }
}
extern "C" int reduce(const float *x,int n,int width,int step,float *tmp,float *out) {
    const float *tails[4], *src=x;
    int rows=n/width;
    for(int j=0;j<4;j++) {
        int q=j==3 ? 0 : rows/step;
        groups<<<(size_t(q+1)*width+255)/256,256>>>(x,tmp,rows,width,j==3 ? rows+1 : step,q+1);
        CUDA_CHECK(cudaGetLastError());
        tails[j]=tmp+q*width;
        x=tmp; tmp+=(q+1)*width; rows=q;
    }
    finish<<<1,width>>>(out,width,n,tails[0],tails[1],tails[2],tails[3],src);
    return cudaGetLastError();
}
