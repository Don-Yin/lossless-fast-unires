"""Fixed-geometry CPU reconstruction and denoising."""

import ctypes as ct
from pathlib import Path
import torch
from ._loader import check, load, shape
from .registration import up, projection
from .grid_cpu import PushPlan

native = load("admm_cg")
lib = load("admm_base")
vml = ct.CDLL(str(Path(torch.__file__).parent / "lib/libtorch_cpu.so")).vmsSqrt


class Volume(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in "xyz"] + [("v" + k, ct.c_float) for k in "xyz"]


class Projection(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("plan", "mat", "weight", "high")]


class Solver:
    def __init__(self):
        self.nt = torch.get_num_threads()
        self.rhs = None

    def prepare(self, obs, rec, tmp, s):
        self.vx = up.voxel_size(rec.mat).float().contiguous()
        self.volume = Volume(*rec.dim, *self.vx.tolist())
        self.sr = None
        data = obs.dat
        if s.do_proj:
            if s.method != "super-resolution" or self.vx.tolist() != [1.0, 1.0, 1.0]:
                raise ValueError("unsupported projection")
            self.grid = projection(obs, rec)
            self.weights = obs.po.smo_ker.contiguous()
            self.high = tmp.new_empty((256, 256, 303))
            self.plan = PushPlan(self.high.shape, self.grid, rec.dim)
            self.sr = Projection(self.plan.handle, check(self.grid), check(self.weights), check(self.high))
            src = data.contiguous()
            lib.conv(check(src), self.sr.weight, self.sr.high)
            data = torch.empty_like(tmp)
            self.plan.push(self.high, data)
        elif tuple(rec.dim) != (256, 256, 150) or data.shape != tmp.shape:
            raise ValueError("unsupported denoising geometry")
        self.rhs = torch.zeros_like(tmp)
        self.rhs += obs.tau * data
        self.p, self.ap, self.prior = (torch.empty_like(tmp) for _ in range(3))
        flat = obs.dat.reshape(-1)
        self.index = (flat != 0).nonzero().flatten().int().contiguous()
        self.observed = flat.index_select(0, self.index)
        self.low = torch.empty_like(obs.dat.contiguous())

    def objective(self, obs, rec, obj, i):
        ay = rec.dat
        if self.sr is not None:
            native.stream(
                shape(ay.shape), check(ay), self.sr.mat, self.sr.weight, check(self.low), 0, self.nt
            )
            ay = self.low
        loss = native.objective(
            check(ay), check(self.observed), self.index.data_ptr(), self.index.numel(), self.nt
        )
        prior = native.objective(check(self.prior), None, None, self.prior.numel(), self.nt)
        likelihood = torch.zeros((), device="cpu", dtype=torch.float64)
        likelihood += 0.5 * obs.tau * torch.tensor(loss, device="cpu", dtype=torch.float64)
        obj[i, 0], obj[i, 1], obj[i, 2] = likelihood + prior, likelihood, prior

    def __call__(self, x, y, z, w, rho, tmp, obj, i, s):
        obs, rec = x[0][0], y[0]
        if (
            not vml
            or s.diff != "forward"
            or s.cgs_verbose
            or s.cgs_max_iter <= 0
            or rec.dat.shape != tmp.shape
            or tuple(tmp.shape) != tuple(rec.dim)
            or z.numel() != 3 * tmp.numel()
            or z.shape != w.shape
        ):
            raise ValueError("unsupported ADMM layout")
        if self.rhs is None:
            self.prepare(obs, rec, tmp, s)
        v = ct.byref(self.volume)
        lib.rhs(v, check(self.rhs), check(z), check(w), check(tmp), float(rho), float(rec.lam))
        count = native.persistent(
            check(rec.dat),
            check(tmp),
            check(self.p),
            check(self.ap),
            check(self.vx),
            float(obs.tau),
            float(rho * rec.lam**2),
            s.cgs_tol,
            s.cgs_max_iter,
            self.nt,
            ct.byref(self.sr) if self.sr is not None else None,
        )
        if count < 1:
            raise RuntimeError("unsupported persistent solver")
        lib.tiled(
            v,
            check(rec.dat),
            check(z),
            check(w),
            check(tmp),
            check(self.prior),
            float(rec.lam),
            float(rho),
            s.alpha,
            vml,
        )
        if s.tolerance > 0:
            self.objective(obs, rec, obj, i)
        return y, z, w, tmp, obj
