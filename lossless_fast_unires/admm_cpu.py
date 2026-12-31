from ._loader import load
"""Specialize the CPU engine for the three IXI fixtures."""
import ctypes as ct
from importlib import import_module
from time import perf_counter

import torch


class Projection(ct.Structure):
    _fields_ = [(name,ct.c_void_p) for name in ('plan','mat','weight','high')]


def solver_for(base):
    native = load('admm_cg')
    ptr, real, num = ct.c_void_p, ct.c_float, ct.c_int
    native.persistent.argtypes = [ptr]*5+[real]*3+[num]*2+[ptr]
    native.objective.argtypes = [ptr]*3+[num]*2
    native.objective.restype = ct.c_double
    solver = import_module('lossless_fast_unires.solver')
    nt = torch.get_num_threads()
    if nt not in (1,8) or torch.__version__ != '2.1.2+cu121':
        raise RuntimeError('requires pinned Torch with one or eight threads')
    ops = import_module('lossless_fast_unires.grid_cpu')
    native.stream.argtypes = [ops.Shape]+[ptr]*4+[num]*2
    native.stream.restype = None

    class Turbo(base):
        def prepare(self,obs,rec,tmp,s):
            self.vx = solver.up.voxel_size(rec.mat).float().contiguous()
            self.volume = solver.Volume(*rec.dim,*self.vx.tolist())
            self.sr = None
            data = obs.dat
            if s.do_proj:
                po = obs.po
                if (s.method!='super-resolution' or po.scl!=0 or tuple(po.dim_yx)!=(256,256,303)
                        or tuple(po.ratio)!=(1,1,2) or po.smo_ker.shape!=(1,1,1,1,5)
                        or self.vx.tolist()!=[1.,1.,1.] or tuple(rec.dim) not in ((180,241,242),(192,256,192))):
                    raise ValueError('unsupported projection')
                data = self.apply('At',data[None,None],po,method=s.method,bound=s.bound,
                                  interpolation=s.interpolation)[0,0]
                self.weights = po.smo_ker.contiguous()
                self.high = tmp.new_empty((256,256,303))
                self.sr = Projection(self.plan._handle,ops.check(self.grid),ops.check(self.weights),ops.check(self.high))
            elif tuple(rec.dim)!=(256,256,150):
                raise ValueError('unsupported denoising geometry')
            self.rhs = torch.zeros_like(tmp)
            self.rhs += obs.tau*data
            self.p,self.ap,self.prior = (torch.empty_like(tmp) for _ in range(3))
            flat = obs.dat.reshape(-1)
            self.index = (flat!=0).nonzero().flatten().int().contiguous()
            self.observed = flat.index_select(0,self.index)
            self.low = torch.empty_like(obs.dat.contiguous())

        def objective(self,obs,rec,obj,i):
            ay = rec.dat
            if self.sr is not None:
                native.stream(ops.shape(ay.shape),ops.check(ay),self.sr.mat,self.sr.weight,ops.check(self.low),0,nt)
                ay = self.low
            loss = native.objective(ops.check(ay),ops.check(self.observed),self.index.data_ptr(),self.index.numel(),nt)
            prior = native.objective(ops.check(self.prior),None,None,self.prior.numel(),nt)
            likelihood = torch.zeros((),dtype=torch.float64)
            likelihood += 0.5*obs.tau*torch.tensor(loss,dtype=torch.float64)
            obj[i,0],obj[i,1],obj[i,2] = likelihood+prior,likelihood,prior

        def __call__(self,x,y,z,w,rho,tmp,obj,i,s):
            obs,rec = x[0][0],y[0]
            if (not self.vml or s.diff!='forward' or s.cgs_verbose or s.cgs_max_iter<=0
                    or any(t.shape!=tmp.shape for t in (rec.dat,))
                    or z.numel()!=3*tmp.numel() or z.shape!=w.shape):
                raise ValueError('unsupported ADMM layout')
            if self.rhs is None:
                self.prepare(obs,rec,tmp,s)
            v = ct.byref(self.volume)
            self.lib.rhs(v,ops.check(self.rhs),ops.check(z),ops.check(w),ops.check(tmp),float(rho),float(rec.lam))
            start = perf_counter()
            count = native.persistent(ops.check(rec.dat),ops.check(tmp),ops.check(self.p),ops.check(self.ap),
                                      ops.check(self.vx),float(obs.tau),float(rho*rec.lam**2),s.cgs_tol,
                                      s.cgs_max_iter,nt,ct.byref(self.sr) if self.sr is not None else None)
            if count<1:
                raise RuntimeError('unsupported persistent solver')
            self.timer.times['persistent'] += perf_counter()-start
            self.timer.calls['cg_iterations'] += count
            self.lib.tiled(v,ops.check(rec.dat),ops.check(z),ops.check(w),ops.check(tmp),ops.check(self.prior),
                           float(rec.lam),float(rho),s.alpha,self.vml)
            if s.tolerance>0:
                start = perf_counter()
                self.objective(obs,rec,obj,i)
                self.timer.times['objective'] += perf_counter()-start
            return y,z,w,tmp,obj

    return Turbo
