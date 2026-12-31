from ._loader import load
"""Exact transform caching and overlap-brick histogram tests for pinned CPU/TS."""
import ctypes as ct
from collections import defaultdict
from importlib import import_module
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter as clock
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

r3: Any = import_module('lossless_fast_unires.r3')
lib = load('atlas_v4')
lib.pack4.argtypes = [ct.c_void_p]+[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_int]
lib.scan4.argtypes = r3.native.scan3.argtypes[:-1]+[ct.c_void_p, ct.c_int]


lib.taylor4.argtypes = [ct.c_void_p]*2
lib.mask4.argtypes = [ct.c_void_p,ct.c_int,ct.c_float,ct.c_float,ct.c_int]
lib.mask4.restype = None
lib.smooth4.argtypes = [ct.c_void_p]*4+[ct.c_int]*2
lib.smooth4.restype = None


def rescale(dat, mn_out=0, mx_out=511):
    # Under _data_loader the mask for nonfinite inputs is already applied.
    linear = dat.permute(*sorted(range(dat.ndim), key=dat.stride, reverse=True))
    if not linear.is_contiguous() or dat.dtype != torch.float32 or dat.numel() >= 2**31:
        return r3.core._rescale(dat, mn_out, mx_out)
    lib.mask4(dat.data_ptr(), dat.numel(), linear.min().item(), linear.max().item(), torch.get_num_threads())
    a = dat.new_tensor([[linear.min(),1], [linear.max(),1]])
    b = dat.new_tensor([[mn_out],[mx_out]])
    sf = r3.costs.lmdiv(a,b).squeeze(-1)
    return dat.mul_(sf[0]).add_(sf[1]).clamp_(mn_out,mx_out)


def exponential(param, basis):
    x = (basis*param[...,None,None]).sum(dim=-3,keepdim=True).contiguous()
    if x.dtype == torch.float64 and x.shape == (1,4,4):
        out = torch.empty_like(x)
        if not lib.taylor4(x.data_ptr(), out.data_ptr()):
            return out[0]
    return r3.costs.expm(param,basis)


class Turbo(r3.Halo):
    def __init__(self, t, variant=9):
        super().__init__(t, 'brick')
        self.variant = variant
        self.results = {}
        self.scratch.zero_()
        self.filtered = torch.empty_like(self.hist)

    def counts(self, image, grid, fixed, raw=None, transform=None):
        if self.variant == -1:
            return super().counts(image, grid, fixed, raw, transform)
        if self.pool is None:
            start = clock()
            size = prod((d+1)//2 for d in image.shape)
            wide = self.variant in (6,7,9)
            step = 64 if wide else 32
            if size*step >= 1<<31:
                raise ValueError('brick offset overflow')
            self.tags = torch.empty(size, dtype=torch.int32)
            self.pool = torch.empty(size*step, dtype=torch.float32)
            src = image.contiguous()
            used = lib.pack4(src.data_ptr(), *image.shape, self.tags.data_ptr(), self.pool.data_ptr(), wide)
            if used < 0:
                raise ValueError('invalid moving source')
            self.t['pack'] = clock()-start
            self.t['eligible'] = 1-used/(step*size)
        return super().counts(image, grid, fixed, raw, transform)

    def native(self, *args):
        if self.variant == -1:
            return super().native(*args)
        if not args[11] or args[10]:
            raise ValueError('only affine histogram mode supported')
        ret = lib.scan4(self.pool.data_ptr(), args[1], self.code.data_ptr(), args[11], self.box.data_ptr(),
                        *args[3:10], self.phases, self.tags.data_ptr(), self.variant)
        if not self.checked and self.variant not in (2,3):
            expected = self.hist.clone()
            tmp = torch.empty(self.scratch.shape, dtype=torch.int32)
            if r3.r2.lib.fused_v2(*args[:8], tmp.data_ptr(), *args[9:], (ct.c_double*3)()) or not torch.equal(
                    expected, self.hist):
                raise ValueError('v4 histogram mismatch')
        for key, dt in zip(('zero','pull','merge'), self.phases, strict=False):
            self.t[key] += dt
        return ret

    def evaluate(self, hist):
        if self.variant != 9:
            return self.dense(hist)
        start = clock()
        v, h = self.smo
        if not self.checked and (v.numel()!=h.numel() or v.numel()%2!=1 or v.numel()>129 or
                                 not all(k.is_contiguous() and k.dtype == torch.float32 and
                                         (k>=0).all() and k.isfinite().all() for k in (v,h))):
            raise ValueError('unsupported separable filter')
        p = self.filtered
        lib.smooth4(hist.data_ptr(),v.data_ptr(),h.data_ptr(),p.data_ptr(),v.numel(),torch.get_num_threads())
        if not self.checked:
            r = v.numel()//2
            padded = r3.costs.pad(hist, (r,r), side='both')
            x = r3.costs.F.conv2d(padded[None,None], v)
            ref = r3.costs.F.conv2d(x,h)[0,0].clamp_min_(0).add_(1e-7)
            if not torch.equal(p.view(torch.int32),ref.view(torch.int32)):
                raise ValueError('sparse convolution mismatch')
            self.checked = True
        self.t['conv'] += clock()-start
        start = clock()
        total = p.sum()
        ref = p/total if self.check_vml else None
        if r3.vml is None:
            raise ValueError('missing VML symbol')
        r3.native.entropy3(p.data_ptr(),self.terms.data_ptr(),total.data_ptr(),r3.vml,torch.get_num_threads())
        if ref is not None:
            if not torch.equal(ref.view(torch.int32),p.view(torch.int32)) or not torch.equal(
                    (ref*ref.log2()).view(torch.int32),self.terms.view(torch.int32)):
                raise ValueError('normalization mismatch')
            self.check_vml = False
        px,py = p.sum(0,keepdim=True),p.sum(1,keepdim=True)
        nmi = (torch.sum(px*px.log2())+torch.sum(py*py.log2()))/torch.sum(self.terms)
        self.t['nmi'] += clock()-start
        return (-nmi).numpy()

    def dense(self, hist):
        v, h = self.smo
        a, b = v.numel()//2, h.numel()//2
        start = clock()
        if not self.checked:
            self.padded = hist.new_zeros(1024+2*a, 1024+2*b)
        self.padded[a:a+1024,b:b+1024].copy_(hist)
        if not self.checked:
            ref = r3.costs.pad(hist, (a,b), side='both')
            if not torch.equal(self.padded, ref):
                raise ValueError('expected constant zero padding')
        t1 = clock()
        mid = r3.r2.convolve(self.padded, v, 1)
        t2 = clock()
        y = r3.r2.convolve(mid, h, 1)
        if not self.checked:
            x = r3.costs.F.conv2d(self.padded[None,None], v)
            ref = r3.costs.F.conv2d(x,h)[0,0]
            if not torch.equal(y.view(torch.int32),ref.view(torch.int32)):
                raise ValueError('convolution mismatch')
            self.checked = True
        self.t['pad'] += t1-start
        self.t['conv_v'] += t2-t1
        self.t['conv_h'] += clock()-t2
        return self.entropy(y)

    def cost(self, q, grid0, fixed, mat_fix, dat, mat, mov, metric, basis, mx, fwhm):
        start = clock()
        if mov != [0] or metric != 'nmi' or mx != 1023 or fwhm != 7.0:
            raise ValueError('unexpected atlas parameters')
        if self.source is not fixed:
            self.results.clear()
        param = torch.from_numpy(q.flatten())[torch.arange(basis.shape[0])]
        affine = exponential(param, basis)
        if not self.checked:
            ref = r3.costs.expm(param,basis)
            if not torch.equal(affine.view(torch.int64), ref.view(torch.int64)):
                raise ValueError('Taylor mismatch')
        transform = r3.costs.lmdiv(mat[0], affine.mm(mat_fix)).to(grid0.dtype)
        key = transform.numpy().tobytes()
        self.t['transform'] += clock()-start
        if key in self.results:
            self.t['hits'] += 1
            return self.results[key].copy()
        fixed, grid0 = self.reorder(fixed, grid0)
        hist = self.counts(dat[0], grid0, fixed, transform=transform)
        if hist is None:
            raise ValueError('unsupported grid')
        self.t[f'n{fixed.shape[0]}'] += 1
        result = self.evaluate(hist)
        self.results[key] = result.copy()
        self.t['cost'] += clock()-start
        return result


def instrument(stats, name='brick', *, verbose=True):
    core = SimpleNamespace(**{**vars(r3.core), '_rescale': rescale})
    call = r3.r2.specialize(r3.r2.instrument, core=core)
    return call(stats, 'packed', worker=lambda t, _: Turbo(t), verbose=verbose)


def matrices_only(img, rigid=False, device='cpu'):
    """UniRes matrix callback, same unused reslice slots as R3. Requires Cascade Lake."""
    if (torch.device(device).type != 'cpu' or torch.__version__ != '2.1.2+cu121' or
            torch.get_num_threads() not in (1,8) or import_module('nitorch._C').COMPILED_BACKEND != 'TS'):
        return r3.preproc.atlas_align(img,rigid=rigid,device=device)
    return instrument({},verbose=False)(img,rigid=rigid,device=device)
