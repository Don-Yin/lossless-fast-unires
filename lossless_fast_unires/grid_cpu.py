"""Single-observation field-of-view and stable projection primitives."""

import ctypes as ct
import weakref
import torch
from ._loader import F, P, Shape, check, load, shape

lib = load("grid_ops")


class Image(ct.Structure):
    _fields_ = [("u", P), ("mat", P), ("s", Shape), ("lo", F), ("hi", F)]


class Ops:
    @staticmethod
    def apply(op, data, mat, domain, dims, lo=0.0, hi=0.0):
        if mat.shape != (4, 4) or not mat.isfinite().all():
            raise ValueError("expected finite affine")
        image = Image(check(data), check(mat), shape(domain), lo, hi)
        out = shape(dims)
        y = torch.empty(tuple(dims), dtype=torch.float32, device="cpu")
        lib.gridop(op, out, ct.byref(image), check(y), torch.get_num_threads())
        return y

    def mask(self, y, mat, domain):
        return self.apply(2, y, mat, domain, y.shape)

    def init(self, x, mat, dims):
        return self.apply(3, x, mat, x.shape, dims, x.min().item(), x.max().item())


class PushPlan:
    def __init__(self, src, mat, out):
        if mat.shape != (4, 4) or not mat.isfinite().all():
            raise ValueError("expected finite affine")
        self.nt = torch.get_num_threads()
        self.handle = lib.make_plan(shape(src), shape(out), check(mat), self.nt)
        if not self.handle:
            raise MemoryError("unsupported plane or insufficient memory")
        weakref.finalize(self, lib.drop_plan, self.handle)

    def push(self, src, dst):
        lib.apply_plan(self.handle, check(src), check(dst), self.nt)
