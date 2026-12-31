"""Local NiTorch bindings shared by CPU and CUDA. Never mutate upstream globals."""

from importlib import import_module
from types import FunctionType
import torch

costs = import_module("nitorch.tools.affine_reg._costs")
core = import_module("nitorch.tools.affine_reg._core")
align = import_module("nitorch.tools.affine_reg._align")
up = import_module("unires._update")


def specialize(fn, **bindings):
    return FunctionType(
        fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__, fn.__closure__
    )


def kernel():
    return costs.smooth(("gauss",) * 2, fwhm=(7.0,) * 2, device="cpu", dtype=torch.float32, sep=True)


def register(img, rigid, device, cost, loader, sampled, template=None):
    opt = specialize(core._do_optimisation, _compute_cost=cost)
    fit = specialize(core._fit_q, _do_optimisation=opt)
    affine = specialize(align._affine_align, _fit_q=fit, _data_loader=loader, _get_dat_grid=sampled)
    atlas = specialize(
        align._atlas_align, _affine_align=affine, _format_input=template or align._format_input
    )
    dat, mat, _ = align._format_input(img, device=device, rand=True, cutoff=(0.0005, 0.9995))
    a, _, _, cso = atlas(dat, mat, rigid, pth_atlas="cached" if template else None)
    return None, a[0], None, cso[0]


def projection(obs, rec):
    po = obs.po
    if (
        tuple(po.dim_yx) != (256, 256, 303)
        or tuple(po.dim_x) != (256, 256, 150)
        or tuple(obs.dat.shape) != tuple(po.dim_x)
        or tuple(rec.dat.shape) != tuple(rec.dim)
        or tuple(rec.dim) not in ((180, 241, 242), (192, 256, 192))
        or tuple(po.dim_y) != tuple(rec.dim)
        or tuple(po.ratio) != (1, 1, 2)
        or po.scl != 0
        or po.smo_ker.shape != (1, 1, 1, 1, 5)
        or po.smo_ker.dtype != torch.float32
        or obs.dat.dtype != torch.float32
        or rec.dat.dtype != torch.float32
    ):
        raise ValueError("unsupported projection")
    return torch.linalg.solve(po.mat_y, po.rigid.mm(po.mat_yx)).float().contiguous()
