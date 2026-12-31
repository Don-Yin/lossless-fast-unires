"""Single-observation CPU UniRes. Each call owns its adapters and geometry."""
import ctypes as ct
from collections import defaultdict
from importlib import import_module
from time import perf_counter as now

import torch

from .grid_cpu import Ops
from .fast import specialize
from .solver import Solver

run = import_module('unires.run')
core = import_module('unires._core')


class SpatialSolver(Solver):
    def __init__(self, ops):
        super().__init__()
        self.ops = ops
        self.plan = None
        ns = self.apply.__globals__
        ns['grid_pull'] = self.timer.wrap('grid_pull',self.pull)
        ns['grid_push'] = self.timer.wrap('grid_push',self.push)
        ns['F'].conv3d = self.forward
        ns['F'].conv_transpose3d = self.backward

    def slice_profile(self, data, weight, stride, back):
        if (stride!=(1,1,2) or weight.shape!=(1,1,1,1,5)
                or data.shape!=(1,1,256,256,150 if back else 303)):
            f = self.transpose if back else torch.conv3d
            return f(data,weight,stride=stride)
        nx,ny,nz = data.shape[2:]
        low = nz if back else (nz-5)//2+1
        high = 2*(low-1)+5
        data,weight = data.contiguous(),weight.contiguous()
        out = data.new_empty((1,1,nx,ny,high if back else low))
        shape = (ct.c_int*9)(nx,ny,low,1,1,5,1,1,2)
        self.lib.conv(data.data_ptr(),weight.data_ptr(),out.data_ptr(),shape,int(back),0)
        return out

    def backward(self, data, weight, stride):
        return self.slice_profile(data, weight, stride, True)

    def forward(self, data, weight, stride):
        return self.slice_profile(data, weight, stride, False)

    def cached_grid(self, mat, dim, jitter):
        # _proj_apply prepends one batch axis. Return the matrix rather than
        # materializing the full sampling grid; both consumers are specialized.
        if self.grid is None:
            self.grid = mat.contiguous()
            self.dim = dim
        if jitter or dim != self.dim or not torch.equal(self.grid,mat):
            raise ValueError('projection geometry changed during fit')
        return self.grid

    def pull(self, data, grid, **kwargs):
        return self.ops.pull(data[0,0].contiguous(), grid[0], self.dim)[None,None]

    def push(self, data, grid, shape, **kwargs):
        if self.plan is None:
            start = now()
            self.plan = self.ops.push_plan(self.dim,grid[0],shape)
            self.timer.times['plan_build'] = now()-start
        return self.plan.push(data[0,0].contiguous())[None,None]


class Engine:
    def __init__(self, fast, atlas='atlas_cpu'):
        self.fast = fast
        self.begin = 0.
        self.times = defaultdict(float)
        self.state = {}
        self.steps = []
        self.ops = Ops(torch.get_num_threads()) if fast else None
        self.io = core
        if fast:
            from .admm_cpu import solver_for
            self.solver = solver_for(SpatialSolver)(self.ops)
        else:
            self.solver = None
        self.align = import_module('.'+atlas,__package__).matrices_only if fast else core.atlas_align

    def timed(self,key,fn):
        def call(*a,**kw):
            t = now()
            out = fn(*a,**kw)
            self.times[key] += now()-t
            return out
        return call

    def init_y(self,x,y,sett):
        assert self.ops is not None
        obs = x[0][0]
        matrix = torch.linalg.solve(obs.mat,y[0].mat).float().contiguous()
        y[0].dat = self.ops.init([(obs.dat.contiguous(),matrix)],y[0].dim)
        return y

    def update(self,*args):
        t = now()
        out = (self.solver or run._update_admm)(*args)
        self.steps.append(now()-t)
        y,z,w,_,obj = out
        self.state.update(y=y[0].dat,z=z,w=w,obj=obj[:len(self.steps)])
        return out

    def fit(self,x,y,sett):
        # UniRes has a single switch for zeroing outside the projected FOV.
        fov_key, = (key for key in vars(sett) if key.endswith('_fov'))
        if (len(x)!=1 or len(x[0])!=1 or not getattr(sett, fov_key) or sett.interpolation!='linear'
                or sett.bound!='zero' or sett.unified_rigid or sett.scaling):
            raise ValueError('expected a single fixed linear CPU observation')
        def snapshot():
            if self.steps:
                t = now()
                self.state['y'] = y[0].dat.clone()
                self.times['snapshot'] += now()-t
        def reference_grid(*a,**kw):
            snapshot()
            self.begin = now()
            return run.affine_grid(*a,**kw)
        def before_rigid(*a,**kw):
            # reference UniRes fit invokes _expm once after the FOV block and before
            # clipping/writing. Use the same pre-clip boundary for both paths.
            if self.ops is not None:
                snapshot()
                self.begin = now()
                obs = x[0][0]
                mat = torch.linalg.solve(y[0].mat,obs.po.rigid.mm(obs.mat)).inverse()
                y[0].dat = self.ops.mask(y[0].dat,[(mat.float().contiguous(),obs.dim)])
            self.times['mask_fov'] += now()-self.begin
            return run._expm(*a,**kw)
        write = specialize(run._write_data,_write_image=self.timed('write',self.io._write_image))
        fit = specialize(run.fit,_update_admm=self.update,affine_grid=reference_grid,
                         _expm=before_rigid,_write_data=write)
        setattr(sett, fov_key, not self.fast)
        try:
            return fit(x,y,sett)
        finally:
            setattr(sett, fov_key, True)

    def preproc(self,data,settings):
        read = specialize(run._read_data,_read_image=self.timed('read',self.io._read_image))
        reg = specialize(run._init_reg,atlas_align=self.timed('atlas',self.align))
        init = specialize(run.init,_read_data=read,_init_reg=reg,
                          _estimate_hyperpar=self.timed('hyper',run._estimate_hyperpar),
                          _init_y_dat=self.timed('init_y', self.init_y if self.fast else run._init_y_dat))
        call = specialize(run.preproc,init=self.timed('init',init),fit=self.timed('fit',self.fit))
        result = call(data,settings)
        self.times['fit'] -= self.times['snapshot']
        self.times['admm'] = sum(self.steps)
        return result
