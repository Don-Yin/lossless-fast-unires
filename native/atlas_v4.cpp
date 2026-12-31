// Cascade Lake only; reuse R3's exact wrap, bounds, and entropy code.
#include "atlas_halo.cpp"
#if defined(__AVX512F__) && defined(_OPENMP)
namespace {
// A 2x2x2 brick owns the 3x3x3 closure, including the periodic seam.
// Negative lookup = certified bin; otherwise offset into the compact source.
constexpr int step=32;
inline I plus(I a,I b) { return _mm512_add_epi32(a,b); }
inline I times(I a,int b) { return _mm512_mullo_epi32(a,_mm512_set1_epi32(b)); }
inline I low(I a) { return _mm512_and_si512(a,_mm512_set1_epi32(1)); }
inline I high(I a) { return _mm512_srli_epi32(a,1); }
struct Packet { I brick, offset, fixed; V wx,wy,wz; };

template<bool interior, int mode>
inline void coords(Packet* p,const float* grid,const int* fixed,int n,int i,const float* m,const int* size,int& bad) {
    __mmask16 mask=(1u<<std::min(16,n-i))-1;
    V x=_mm512_maskz_loadu_ps(mask,grid+i), y=_mm512_maskz_loadu_ps(mask,grid+i+n), z=_mm512_maskz_loadu_ps(mask,grid+i+2*n);
    auto row=[&](const float* a,int dim) {
        V t=_mm512_setzero_ps()+x*_mm512_set1_ps(a[0]);
        t=t+y*_mm512_set1_ps(a[1]); t=t+z*_mm512_set1_ps(a[2]);
        return span<interior,0,1>(t+_mm512_set1_ps(a[3]),size[dim],1,bad);
    };
    auto a=row(m,0), b=row(m+4,1), c=row(m+8,2);
    int nz=(size[2]+1)/2;
    p->brick=plus(plus(times(high(a.lo),((size[1]+1)/2)*nz),times(high(b.lo),nz)),high(c.lo));
    if constexpr(mode==6 || mode==7 || mode==9)
        p->offset=plus(plus(times(low(a.lo),32),times(low(b.lo),16)),times(low(c.lo),8));
    else p->offset=plus(plus(times(low(a.lo),9),times(low(b.lo),3)),low(c.lo));
    p->wx=a.h; p->wy=b.h; p->wz=c.h;
    p->fixed=_mm512_maskz_loadu_epi32(mask,fixed+i);
}

// Eight 32-byte cell loads per half, transposed to corner-major order.
inline void columns(const float* data, I indices, V* out) {
    alignas(64) int offsets[16];
    _mm512_store_si512(offsets,indices);
    V half[8];
    for(int j=0;j<2;j++) {
        auto pair=[&](int i) {
            return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(data+offsets[8*j+i])),
                                      _mm256_loadu_ps(data+offsets[8*j+i+4]),1);
        };
        V a=pair(0),b=pair(1),c=pair(2),d=pair(3);
        V u=_mm512_unpacklo_ps(a,b),v=_mm512_unpacklo_ps(c,d);
        V x=_mm512_unpackhi_ps(a,b),y=_mm512_unpackhi_ps(c,d);
        half[4*j]=_mm512_shuffle_ps(u,v,0x44);
        half[4*j+1]=_mm512_shuffle_ps(u,v,0xee);
        half[4*j+2]=_mm512_shuffle_ps(x,y,0x44);
        half[4*j+3]=_mm512_shuffle_ps(x,y,0xee);
    }
    for(int k=0;k<4;k++) {
        out[k]=_mm512_shuffle_f32x4(half[k],half[k+4],0x88);
        out[k+4]=_mm512_shuffle_f32x4(half[k],half[k+4],0xdd);
    }
}

template<int mode>
inline I interp(const Packet& p,const float* data,int& bad) {
    I code=p.brick;
    auto active=_mm512_cmpge_epi32_mask(code,_mm512_setzero_si512());
    I bins0=_mm512_xor_si512(code,_mm512_set1_epi32(-1));
    if constexpr(mode==2) return _mm512_mask_set1_epi32(bins0,active,0);
    if (!active) return bins0;
    I idx=plus(code,p.offset);
    V one=_mm512_set1_ps(1),x=one-p.wx,y=one-p.wy,z=one-p.wz;
    V col[8];
    if constexpr(mode==9) columns(data,_mm512_maskz_mov_epi32(active,idx),col);
    auto load=[&](int j,V xy,V w) {
        if constexpr(mode==6 || mode==7 || mode==9) j=(j/9)*4+((j%9)/3)*2+j%3;
        if constexpr(mode==9) return col[j]*(xy*w);
        V v=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),active,idx,data+j,4);
        return v*(xy*w);
    };
    V out=load(0,x*y,z)+load(1,x*y,p.wz);
    out=(out+load(3,x*p.wy,z))+load(4,x*p.wy,p.wz);
    out=(out+load(9,p.wx*y,z))+load(10,p.wx*y,p.wz);
    out=(out+load(12,p.wx*p.wy,z))+load(13,p.wx*p.wy,p.wz);
    I v=_mm512_mask_cvttps_epi32(bins0,active,out);
    if (_mm512_cmpge_epu32_mask(v,_mm512_set1_epi32(1024))) { bad=1; return _mm512_setzero_si512(); }
    return v;
}

template<int mode>
int scan(const float* data,const float* grid,const int* fixed,const float* m,const float* boxes,
         int nx,int ny,int nz,int count,int threads,uint16_t* scratch,float* out,double* phases,const int* tags) {
    const int size[3]={nx,ny,nz};
    int bad=0;
    Carry over[8];
    double start=omp_get_wtime();
    #pragma omp parallel num_threads(threads) reduction(|:bad)
    {
        int tid=omp_get_thread_num();
        uint16_t* local=scratch+tid*bins;
        Carry& carry=over[tid]; carry.used=0;
        // Mode 9 starts with zero scratch and clears each loaded half-line in merge.
        if constexpr(mode!=9) std::memset(local,0,bins*sizeof(uint16_t));
        #pragma omp barrier
        #pragma omp master
        phases[0]=omp_get_wtime()-start;
        #pragma omp for schedule(static)
        for(int i=0;i<count;i+=tile) {
            Packet buf[tile/16];
            int len=std::min(tile,count-i), packets=(len+15)/16;
            if (len==tile && inside(boxes+(i/tile)*6,m,size)) {
                for(int j=0;j<packets;j++) coords<true,mode>(buf+j,grid,fixed,count,i+j*16,m,size,bad);
            } else {
                for(int j=0;j<packets;j++) coords<false,mode>(buf+j,grid,fixed,count,i+j*16,m,size,bad);
            }
            alignas(64) int ids[tile];
            for(int j=0;j<packets;++j) {
                I code=_mm512_i32gather_epi32(buf[j].brick,tags,4);
                buf[j].brick=code;
                if constexpr(mode==6 || mode==8 || mode==9) {
                    alignas(64) int temp[16];
                    I off=mode!=8 ? plus(code,buf[j].offset) : code;
                    _mm512_store_si512(temp,_mm512_max_epi32(off,_mm512_setzero_si512()));
                    for(int q:temp) {
                        _mm_prefetch(data+q,_MM_HINT_T0);
                        if constexpr(mode==8) _mm_prefetch(data+q+16,_MM_HINT_T0);
                    }
                }
                if constexpr(mode==1 || mode==4) {
                    alignas(64) int temp[16];
                    _mm512_store_si512(temp,code);
                    for(int q:temp) if(q>=0) {
                        _mm_prefetch(data+q,_MM_HINT_T0);
                        _mm_prefetch(data+q+16,_MM_HINT_T0);
                    }
                }
            }
            for(int j=0;j<packets;++j) {
                I mv=interp<mode>(buf[j],data,bad);
                I ix=plus(buf[j].fixed,_mm512_slli_epi32(mv,8));
                _mm512_store_si512(ids+j*16,ix);
                if constexpr(mode==4 || mode==5) {
                    for(int k=0;k<16;++k) _mm_prefetch(local+ids[j*16+k],_MM_HINT_T0);
                }
            }
            if constexpr(mode==3) {
                // Consume all outputs for the no-count ablation.
                for(int j=0;j<len;j++) bad |= (ids[j]>=bins);
            } else {
                #pragma GCC unroll 8
                for(int j=0;j<len;j++) {
                    int k=ids[j];
                    if (++local[k]==0) carry.index[carry.used++]=k;
                }
            }
        }
        #pragma omp master
        phases[1]=omp_get_wtime()-start-phases[0];
        #pragma omp for schedule(static)
        for(int i=0;i<bins;i+=16) {
            I v=_mm512_setzero_si512();
            for(int t=0;t<omp_get_num_threads();++t) {
                auto p=reinterpret_cast<__m256i*>(scratch+t*bins+i);
                v=plus(v,_mm512_cvtepu16_epi32(_mm256_loadu_si256(p)));
                if constexpr(mode==9) _mm256_storeu_si256(p,_mm256_setzero_si256());
            }
            int flat=((i>>18)<<8)+(((i>>8)&1023)<<10)+(i&255);
            _mm512_storeu_ps(out+flat,_mm512_cvtepi32_ps(v));
        }
        #pragma omp master
        for(int t=0;t<omp_get_num_threads();++t) for(int j=0;j<over[t].used;++j) {
            int i=over[t].index[j];
            out[((i>>18)<<8)+(((i>>8)&1023)<<10)+(i&255)] += 65536.f;
        }
    }
    phases[2]=omp_get_wtime()-start-phases[0]-phases[1];
    return bad;
}
}

// A zero support window
// contributes +0 before epsilon. Keep all subsequent reduction positions.
extern "C" void smooth4(const float* hist,const float* v,const float* h,float* out,int n,int nt) {
    unsigned mask[1024];
    const int radius=n/2;
    #pragma omp parallel num_threads(nt)
    {
        alignas(64) float row[1024+128]={};
        float* mid=row+64;
        #pragma omp for schedule(static)
        for(int r=0;r<1024;r++) {
            unsigned active=0;
            for(int c=0;c<1024;c+=64) {
                const float* p=hist+1024*r+c;
                V x=_mm512_max_ps(_mm512_loadu_ps(p),_mm512_loadu_ps(p+16));
                V y=_mm512_max_ps(_mm512_loadu_ps(p+32),_mm512_loadu_ps(p+48));
                if (_mm512_cmp_ps_mask(_mm512_max_ps(x,y),_mm512_setzero_ps(),_CMP_GT_OQ)) active|=1u<<(c/64);
            }
            mask[r]=active;
        }
        #pragma omp for schedule(static)
        for(int r=0;r<1024;r++) {
            unsigned active=0;
            int lo=std::max(0,r-radius),hi=std::min(1024,r+radius+1);
            for(int i=lo;i<hi;i++) active|=mask[i];
            for(int c=0;c<1024;c+=64) {
                V a={},b={},d={},e={};
                if(active & (1u<<(c/64))) for(int i=lo;i<hi;i++) {
                    V w=_mm512_set1_ps(v[i-r+radius]);
                    const float* p=hist+1024*i+c;
                    a=_mm512_fmadd_ps(_mm512_loadu_ps(p),w,a);
                    b=_mm512_fmadd_ps(_mm512_loadu_ps(p+16),w,b);
                    d=_mm512_fmadd_ps(_mm512_loadu_ps(p+32),w,d);
                    e=_mm512_fmadd_ps(_mm512_loadu_ps(p+48),w,e);
                }
                _mm512_store_ps(mid+c,a); _mm512_store_ps(mid+c+16,b);
                _mm512_store_ps(mid+c+32,d); _mm512_store_ps(mid+c+48,e);
            }
            active|=(active<<1)|(active>>1);
            for(int c=0;c<1024;c+=64) {
                V a={},b={},d={},e={};
                if(active & (1u<<(c/64))) for(int i=0;i<n;i++) {
                    V w=_mm512_set1_ps(h[i]);
                    const float* p=mid+c+i-radius;
                    a=_mm512_fmadd_ps(_mm512_loadu_ps(p),w,a);
                    b=_mm512_fmadd_ps(_mm512_loadu_ps(p+16),w,b);
                    d=_mm512_fmadd_ps(_mm512_loadu_ps(p+32),w,d);
                    e=_mm512_fmadd_ps(_mm512_loadu_ps(p+48),w,e);
                }
                float* p=out+1024*r+c;
                V eps=_mm512_set1_ps(1.e-7f);
                _mm512_storeu_ps(p,a+eps); _mm512_storeu_ps(p+16,b+eps);
                _mm512_storeu_ps(p+32,d+eps); _mm512_storeu_ps(p+48,e+eps);
            }
        }
    }
}

// NiTorch core._linalg_expm Taylor loop. Do not reassociate the 4-term bmm.
// Near the norm threshold defer to Torch for its exact reduction order.
extern "C" int taylor4(const double* x,double* result) {
    double a[16], b[16];
    for(int i=0;i<16;i++) { a[i]=x[i]; result[i]=x[i]+double(i%5==0); }
    for(int n=2;n<=256;++n) {
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) {
            double y=0;
            for(int k=0;k<4;k++) y+=a[4*i+k]*x[4*k+j];
            b[4*i+j]=y/n;
        }
        double norm=0;
        for(int i=0;i<16;i++) {
            a[i]=b[i]; result[i]+=a[i]; norm+=a[i]*a[i];
        }
        if(norm<15.99999999999e-32) return 0;
        if(!(norm>16.00000000001e-32)) return 1;
    }
    return 1;
}

// _data_loader has already replaced non-finite intensities with zero.
extern "C" void mask4(float* p,int n,float lo,float hi,int threads) {
    #pragma omp parallel for simd num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) p[i]=(p[i]==lo || p[i]==hi) ? 0.f : p[i];
}

extern "C" int pack4(const float* src,int nx,int ny,int nz,int* tags,float* pool,int wide) {
    int n=0;
    for(int x=0;x<nx;x+=2) for(int y=0;y<ny;y+=2) for(int z=0;z<nz;z+=2) {
        float lo=1024,hi=0;
        for(int a=0;a<3;a++) for(int b=0;b<3;b++) {
            auto p=src+(((x+a)%nx)*ny+(y+b)%ny)*nz;
            for(int c=0;c<3;c++) {
                float v=p[(z+c)%nz];
                if (!(v>=0 && v<1024)) return -1;
                pool[n+9*a+3*b+c]=v;
                lo=std::min(lo,v); hi=std::max(hi,v);
            }
        }
        int k=int(lo);
        // Dyadic guard on both sides except at zero.
        if((k==0 || lo>=k+1.f/128) && hi<=k+1-1.f/128) *tags++=~k;
        else {
            *tags++=n;
            if (wide) {
                float temp[27]; std::copy_n(pool+n,27,temp);
                for(int j=0;j<8;j++) for(int k=0;k<8;k++) {
                    auto at=[](int q) {return (q/4)*9+((q/2)%2)*3+q%2;};
                    pool[n+8*j+k]=temp[at(j)+at(k)];
                }
            }
            n+=wide ? 64 : step;
        }
    }
    return n;
}
extern "C" int scan4(const float* data,const float* grid,const int* fixed,const float* m,const float* boxes,
         int nx,int ny,int nz,int count,int threads,uint16_t* scratch,float* out,double* phases,const int* tags,int mode) {
    if(threads<1 || threads>8 || count<1 || count>(1<<24)) return 1;
    for(int d=0;d<12;++d) if(!std::isfinite(m[d])) return 1;
    auto fn=mode==1 ? scan<1> : mode==2 ? scan<2> : mode==3 ? scan<3> : mode==4 ? scan<4> : mode==5 ? scan<5> :
            mode==6 ? scan<6> : mode==7 ? scan<7> : mode==8 ? scan<8> : mode==9 ? scan<9> : scan<0>;
    return fn(data,grid,fixed,m,boxes,nx,ny,nz,count,threads,scratch,out,phases,tags);
}
#endif
