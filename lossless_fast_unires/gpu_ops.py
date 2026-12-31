from ._loader import load
"""Custom V100 operators; retain CPU generation of atlas inputs and CPU NMI tree."""
import ctypes as ct
import os
from importlib import import_module

base = import_module('lossless_fast_unires.cpu_engine')
r3 = import_module('lossless_fast_unires.r3')
torch = import_module('torch')
Shape = import_module('lossless_fast_unires.grid_cpu').Shape
lib = load('gpu_unires')
P, Int = ct.c_void_p, ct.c_int
lib.atlas.argtypes = [P, Shape, P, P, Int]+[P]*6+[Int]
lib.atlas.restype = None
lib.grid.argtypes = [P, Shape, Shape, P, P, Int]
lib.grid.restype = None


def grid(data, mat, dst, shape, mask=False):
    src = data.cuda().contiguous()
    out = src.new_empty(tuple(dst))
    lib.grid(src.data_ptr(), Shape(*shape), Shape(*dst), mat.data_ptr(), out.data_ptr(), int(mask))
    return out


class Ops:
    @staticmethod
    def init(observations, dims):
        (x, mat), = observations
        u = x.cuda()
        return (0. + grid(u, mat, dims, x.shape).clamp_(u.min(), u.max())).cpu()

    @staticmethod
    def mask(y, fields):
        (mat, shape), = fields
        return grid(y, mat, y.shape, shape, True).cpu()


class Engine(base.Engine):
    def __init__(self):
        super().__init__(False)
        self.fast = True
        self.ops = Ops()
        self.solver = Reconstruction()
        self.solver.times = self.times


solver = import_module('lossless_fast_unires.solver')
Voxel = import_module('lossless_fast_unires.grid_cpu').Voxel
lib.plan.argtypes = [Shape, Shape, P, P, P]
lib.push.argtypes = [Int]+[P]*5
lib.conv.argtypes = [Int, P, P, P, Int]
lib.dtd.argtypes = [Shape, Voxel, P, P, ct.c_float, ct.c_float]
lib.reduce.argtypes = [P, Int, Int, Int, P, P]
for func in (lib.plan, lib.push, lib.conv, lib.dtd, lib.reduce):
    func.restype = None


class Reconstruction:
    def __init__(self):
        self.times = {}
        self.width = 0
        self.threads = torch.get_num_threads()

    def prepare(self, obs, rec):
        po = obs.po
        self.hi, self.lo, self.dims = tuple(po.dim_yx), tuple(po.dim_x), tuple(rec.dim)
        if (self.hi != (256, 256, 303) or self.lo != (256, 256, 150) or po.smo_ker.numel() != 5
                or tuple(po.ratio) != (1, 1, 2) or po.scl != 0):
            raise ValueError('unsupported profile')
        self.kernel = po.smo_ker.cuda().contiguous()
        self.mat = torch.linalg.solve(po.mat_y, po.rigid.mm(po.mat_yx)).float().contiguous()
        self.vx = solver.up.voxel_size(rec.mat).float()
        self.voxel = Voxel(*self.vx.tolist())
        self.shape = Shape(*self.dims)
        self.n = rec.dat.numel()

        count = 256*256*303
        keys = torch.empty(8*count, device='cuda', dtype=torch.int32)
        weights = torch.empty_like(keys, dtype=torch.float32)
        lib.plan(Shape(*self.hi), self.shape, self.mat.data_ptr(), keys.data_ptr(), weights.data_ptr())
        values, order = keys.sort(stable=True)
        self.offsets = torch.searchsorted(values, torch.arange(self.n+1, device='cuda', dtype=torch.int32), out_int32=True)
        order = order[:int(self.offsets[-1])]
        self.indices = order.int().remainder_(count)
        self.weights = weights[order]
        self.scratch = torch.empty(self.n//8+1024, device='cuda')
        self.obs = obs.dat.cuda().contiguous()
        self.index = (obs.dat.reshape(-1) != 0).nonzero().flatten().cuda()
        self.observed = self.obs.flatten()[self.index]
        self.tau = float(obs.tau)
        self.rhs = self.transpose(self.obs)*self.tau + 0.

    def forward(self, x):
        data = grid(x, self.mat, self.hi, self.dims)
        low = x.new_empty(self.lo)
        lib.conv(low.numel(), data.data_ptr(), self.kernel.data_ptr(), low.data_ptr(), 0)
        return low

    def transpose(self, low):
        data = low.new_empty(self.hi)
        lib.conv(data.numel(), low.data_ptr(), self.kernel.data_ptr(), data.data_ptr(), 1)
        high = low.new_empty(self.dims)
        lib.push(self.n, self.offsets.data_ptr(), self.indices.data_ptr(), self.weights.data_ptr(),
                 data.data_ptr(), high.data_ptr())
        return high

    def tree(self, x, width):
        n = self.n//self.threads
        if self.n != n*self.threads:
            return None
        parts = x.new_empty((self.threads,))
        step = 1 << max(4, (n//width-1).bit_length()//4)
        for j in range(self.threads):
            lib.reduce(x.data_ptr()+4*n*j, n, width, step, self.scratch.data_ptr(), parts.data_ptr()+4*j)
        return parts.cpu().sum()

    def dot(self, a, b):
        x = a*b
        if not self.width:
            ref = x.cpu().sum()
            candidates = [(w, self.tree(x, w)) for w in (32, 64)]
            ok = [w for w, v in candidates if v is not None and torch.equal(ref, v)]

            if len(ok) == 1:
                self.width = ok[0]
            elif not ok:
                self.width = -1
            return ref
        result = self.tree(x, self.width) if self.width > 0 else None
        return x.cpu().sum() if result is None else result

    def solve(self, x, rhs, penalty, s):
        def lhs(u):
            v = self.transpose(self.forward(u))
            lib.dtd(self.shape, self.voxel, u.data_ptr(), v.data_ptr(), self.tau, penalty)
            return v
        r = rhs-lhs(x)
        rz = self.dot(r, r)
        p = r.clone()
        history = torch.zeros(s.cgs_max_iter+1)
        history[0] = float('inf')
        for j in range(1, s.cgs_max_iter+1):
            ap = lhs(p)
            pap = self.dot(p, ap)
            a = pap.clamp_min(1.e-12).reciprocal_().mul_(rz)
            x.add_(p, alpha=float(a))
            r.sub_(ap, alpha=float(a))
            old, rz = rz, self.dot(r, r)
            b = rz / old.clamp_min_(1.e-12)
            if s.cgs_tol:
                history[j] = a*(a*pap+2*rz)
                if abs(solver.get_gain(history[:j+1], monotonicity='<', type='max_gain')) < s.cgs_tol:
                    break
            p.mul_(float(b)).add_(r)

    def __call__(self, x, y, z, w, rho, tmp, obj, i, s):
        obs, rec = x[0][0], y[0]
        if not i:
            start = base.now()
            self.prepare(obs, rec)
            torch.cuda.synchronize()
            self.times['plan_and_rhs'] = base.now()-start
            self.image, self.zz, self.ww = rec.dat.cuda(), z.cuda(), w.cuda()
        rho_f, lam = float(rho), float(rec.lam)
        div = solver.up.im_divergence(self.ww[0]-rho_f*self.zz[0], vx=self.vx.cuda(), bound=s.bound, which=s.diff)
        self.solve(self.image, self.rhs-lam*div, float(rho*rec.lam**2), s)
        grad = solver.up.im_gradient(self.image, vx=self.vx.cuda(), bound=s.bound, which=s.diff)*lam
        def norm(u):
            sq = u.square()
            return (sq[0]+sq[1]+sq[2]).cpu().sqrt_()
        prior = norm(grad)
        if s.alpha != 1:
            grad = s.alpha*grad+(1.-s.alpha)*self.zz[0]
        # CUDA division by a host scalar multiplies by a rounded reciprocal.
        # Keep rho on the GPU so ATen performs a binary division instead.
        shifted = self.ww[0]/rho.cuda()+grad
        mag = norm(shifted).cuda()
        factor = (mag-float(torch.tensor(1.)/rho_f)).clamp_min_(0.)/(mag+1.e-7)
        self.zz[0].copy_(factor*shifted)
        self.ww[0].add_(rho_f*(grad-self.zz[0]))
        delta = self.observed - self.forward(self.image).flatten()[self.index]
        likelihood = 0.5*obs.tau*delta.square().cpu().sum(dtype=torch.float64)
        tv = prior.sum(dtype=torch.float64)
        obj[i, 0], obj[i, 1], obj[i, 2] = likelihood+tv, likelihood, tv
        if s.max_iter != 10 or s.scaling or s.unified_rigid or s.show_jtv:
            raise ValueError('expected ten fixed updates without visualization')
        if i+1 == s.max_iter:
            rec.dat.copy_(self.image)
            z.copy_(self.zz)
            w.copy_(self.ww)
        return y, z, w, tmp, obj
