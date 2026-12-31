from ._loader import load
"""Round two: registration-local timing, removal of im2col, exact CPU reductions."""

import ctypes as ct
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from time import perf_counter as clock

import torch

from .fast import Histogram, align, core, costs, preproc, specialize

lib = load('atlas_r2')
lib.smooth.argtypes = [ct.c_void_p]*3 + [ct.c_int]*7
lib.smooth.restype = None
lib.fused_v2.argtypes = [ct.c_void_p]*3 + [ct.c_int]*5 + [ct.c_void_p]*5
lib.fused_v2.restype = ct.c_int


def convolve(x, k, method):
    if x.ndim != 2 or k.ndim != 4 or not all(t.device.type == 'cpu' and t.dtype == torch.float32 and
                                              t.is_contiguous() for t in (x, k)):
        raise ValueError('expected contiguous 2D CPU source and 4D kernel')
    if k.shape[:2] != (1, 1) or min(k.shape[2:]) != 1:
        raise ValueError('expected separable single-channel filter')
    height, width = x.shape
    y = x.new_empty((height-k.shape[2]+1, width-k.shape[3]+1))
    lib.smooth(x.data_ptr(), k.data_ptr(), y.data_ptr(), *y.shape, width,
               width if k.shape[2] > 1 else 1, k.numel(), torch.get_num_threads(), method)
    return y


def kernel():
    return costs.smooth(('gauss',)*2, fwhm=(7.,)*2, device='cpu', dtype=torch.float32, sep=True)


class Timed(Histogram):
    def __init__(self, totals, mode):
        super().__init__(torch.get_num_threads(), gridless=True, kernel=self.native)
        self.t = totals
        self.mode = mode
        self.phases = (ct.c_double*3)()
        self.smo = kernel()
        self.fast = mode in ('opt', 'optpassive', 'verify', 'packed', 'audit', 'cells', 'tile')
        self.pool = None
        self.source = None
        self.checked = False

    def reorder(self, fixed, grid0):
        # any paired permutation before integer counting.
        if self.source is not fixed:
            x, y, z = fixed.shape
            ix = torch.arange(fixed.numel()).reshape(x, y, z)
            ix = costs.F.pad(ix, (0, -z % 16, 0, -y % 8, 0, -x % 4), value=-1)
            ix = ix.reshape(ix.shape[0]//4, 4, ix.shape[1]//8, 8, ix.shape[2]//16, 16)
            ix = ix.permute(0, 2, 4, 1, 3, 5).flatten()
            ix = ix[ix >= 0]
            self.tiles = fixed.flatten()[ix].view_as(fixed), grid0.reshape(-1, 3)[ix].view_as(grid0)
            self.source = fixed
            self.checked = False
        return self.tiles


def instrument(stats, mode, *, verbose=True, worker: Callable = Timed):
    t = defaultdict(float)
    stats['profile'] = t
    stats['wait'] = os.getenv('OMP_WAIT_POLICY', 'default')
    stats['spin'] = os.getenv('GOMP_SPINCOUNT', 'default')
    calls = Counter()

    def timed(key, fn, split=False):
        def wrapper(*args, **kwargs):
            start = clock()
            result = fn(*args, **kwargs)
            t[key+str(calls[key]) if split else key] += clock()-start
            calls[key] += 1
            return result
        return wrapper

    def entry(img, rigid=False, device='cpu'):
        work = worker(t, mode)
        opt = specialize(core._do_optimisation, _compute_cost=work.cost)
        fit = specialize(core._fit_q, _do_optimisation=opt)
        smooth, grid = core._smooth_for_reg, core._get_dat_grid
        if mode in ('packed', 'audit', 'cells', 'tile'):
            from .pack import grids, smooth3
            smooth, grid = smooth3(mode == 'audit'), grids(mode == 'audit')
        loader = specialize(core._data_loader, _rescale=timed('scale', core._rescale, True),
                            _smooth_for_reg=timed('smooth', smooth, True))
        affine = specialize(align._affine_align, _fit_q=fit, _data_loader=loader,
                            _get_dat_grid=timed('grid', grid, True))
        atlas = specialize(align._atlas_align, _affine_align=affine, fetch_data=timed('fetch', align.fetch_data),
                           _format_input=timed('load', align._format_input))
        dat, mat, _ = preproc._format_input(img, device=device, rand=True, cutoff=(0.0005, 0.9995))
        a, _, _, cso = atlas(dat, mat, rigid)
        if verbose:
            print('profile', t)
        return None, a[0], None, cso[0]
    return entry
