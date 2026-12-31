"""Overlap-brick atlas histogram with per-level reference checks."""

import ctypes as ct
from math import prod
from pathlib import Path
import torch
from ._loader import load, check
from .registration import core, costs, kernel, register, specialize

lib = load("atlas_v4")
reference = load("atlas_r2")
vml = ct.CDLL(str(Path(torch.__file__).parent / "lib/libtorch_cpu.so")).vmsLog2


def grids():
    random = None
    final = torch.get_rng_state()

    def sampled(dat, vx, samp, jitter=True, device="cpu"):
        nonlocal random, final
        if dat.device.type != "cpu" or dat.ndim != 3 or not jitter:
            return core._get_dat_grid(dat, vx, samp, jitter, device)
        delta = torch.clamp(torch.tensor((samp,) * 3).float() / vx, 1)
        strides = delta.round().int().tolist()
        sl = tuple(slice(None, None, s) for s in strides)
        # Both calls use seed 0, same shape and generator. Replay the final state too.
        torch.manual_seed(0)
        if random is None or random.shape != (*dat.shape, 3):
            random = torch.rand((*dat.shape, 3), dtype=torch.float32, device="cpu")
            final = torch.get_rng_state()
        else:
            torch.set_rng_state(final)
        axes = [torch.arange(0, n, s, dtype=torch.float32) for n, s in zip(dat.shape, strides, strict=True)]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        grid += random[sl] * delta
        return dat[sl], grid

    return sampled


def smooth3():
    class Native:
        @staticmethod
        def conv3d(src, kernel):
            if kernel.numel() == 1:
                return core.F.conv3d(src, kernel)
            if not (
                src.shape[:2] == kernel.shape[:2] == (1, 1)
                and src.ndim == kernel.ndim == 5
                and src.numel() < 2**31
                and max(kernel.shape) == kernel.numel()
                and all(t.device.type == "cpu" and t.dtype == torch.float32 for t in (src, kernel))
            ):
                raise ValueError("unsupported 3-D shape or dtype")
            axis = list(kernel.shape[2:]).index(kernel.numel())
            src, kernel = src.contiguous(), kernel.contiguous()
            shape = list(src.shape)
            shape[2 + axis] -= kernel.numel() - 1
            y = src.new_empty(shape)
            reference.volume(
                src.data_ptr(),
                kernel.data_ptr(),
                y.data_ptr(),
                *src.shape[2:],
                axis,
                kernel.numel(),
                torch.get_num_threads(),
            )
            return y

    return specialize(core._smooth_for_reg, F=Native)


def rescale(dat, mn_out=0, mx_out=511):
    # Under _data_loader the mask for nonfinite inputs is already applied.
    linear = dat.permute(*sorted(range(dat.ndim), key=dat.stride, reverse=True))
    if (
        dat.device.type != "cpu"
        or not linear.is_contiguous()
        or dat.dtype != torch.float32
        or dat.numel() >= 2**31
    ):
        return core._rescale(dat, mn_out, mx_out)
    lib.mask4(dat.data_ptr(), dat.numel(), linear.min().item(), linear.max().item(), torch.get_num_threads())
    a = dat.new_tensor([[linear.min(), 1], [linear.max(), 1]])
    b = dat.new_tensor([[mn_out], [mx_out]])
    sf = costs.lmdiv(a, b).squeeze(-1)
    return dat.mul_(sf[0]).add_(sf[1]).clamp_(mn_out, mx_out)


def exponential(param, basis):
    x = (basis * param[..., None, None]).sum(dim=-3, keepdim=True).contiguous()
    if x.device.type == "cpu" and x.dtype == torch.float64 and x.shape == (1, 4, 4):
        out = torch.empty_like(x)
        if not lib.taylor4(x.data_ptr(), out.data_ptr()):
            return out[0]
    return costs.expm(param, basis)


class Histogram:
    def __init__(self):
        self.smo = kernel()
        self.results = {}
        self.source = self.pool = None
        self.checked = False
        self.hist = torch.empty((1024, 1024), dtype=torch.float32, device="cpu")
        self.filtered = torch.empty_like(self.hist)
        self.terms = torch.empty_like(self.hist)
        self.scratch = torch.zeros((torch.get_num_threads(), 1024, 1024), dtype=torch.int16, device="cpu")

    def reorder(self, fixed, grid0):
        # any paired permutation before integer counting.
        if self.source is not fixed:
            x, y, z = fixed.shape
            ix = torch.arange(fixed.numel(), device="cpu").reshape(x, y, z)
            ix = costs.F.pad(ix, (0, -z % 16, 0, -y % 8, 0, -x % 4), value=-1)
            ix = ix.reshape(ix.shape[0] // 4, 4, ix.shape[1] // 8, 8, ix.shape[2] // 16, 16)
            ix = ix.permute(0, 2, 4, 1, 3, 5).flatten()
            ix = ix[ix >= 0]
            f, g = fixed.flatten()[ix].view_as(fixed), grid0.reshape(-1, 3)[ix].view_as(grid0)
            self.source = fixed
            self.checked = False

            self.fixed = f.floor().int().contiguous()
            if self.fixed.min() < 0 or self.fixed.max() > 1023 or not g.isfinite().all():
                raise ValueError("invalid bins or grid")
            self.code = ((self.fixed & 255) + ((self.fixed >> 8) << 18)).contiguous()
            blocks = costs.F.pad(g.reshape(-1, 3), (0, 0, 0, -f.numel() % 512)).view(-1, 512, 3)
            self.box = torch.cat((blocks.amin(1), blocks.amax(1)), dim=1).contiguous()
            self.planes = g.movedim(-1, 0).contiguous()

    def counts(self, image, grid, fixed, transform):
        if not (
            image.ndim == fixed.ndim == 3
            and 0 < image.numel() < 2**31
            and grid.shape == (*fixed.shape, 3)
            and 0 < fixed.numel() <= 2**24
            and transform.shape == (4, 4)
            and all(
                t.device.type == "cpu" and t.dtype == torch.float32 for t in (image, grid, fixed, transform)
            )
        ):
            raise ValueError("unsupported atlas inputs")
        self.reorder(fixed, grid)
        if self.pool is None:
            size = prod((d + 1) // 2 for d in image.shape)
            if size * 64 >= 1 << 31:
                raise ValueError("brick offset overflow")
            self.tags = torch.empty(size, dtype=torch.int32, device="cpu")
            self.pool = torch.empty(size * 64, dtype=torch.float32, device="cpu")
            src = image.contiguous()
            if lib.pack4(check(src), *image.shape, self.tags.data_ptr(), check(self.pool)) < 0:
                raise ValueError("invalid moving source")
        transform = transform.contiguous()
        dims = (*image.shape, fixed.numel(), len(self.scratch))
        if lib.scan4(
            self.pool.data_ptr(),
            self.planes.data_ptr(),
            self.code.data_ptr(),
            transform.data_ptr(),
            self.box.data_ptr(),
            *dims,
            self.scratch.data_ptr(),
            self.hist.data_ptr(),
            self.tags.data_ptr(),
        ):
            raise ValueError("invalid histogram")
        if not self.checked:
            tmp = torch.empty_like(self.scratch, dtype=torch.int32)
            ref = torch.empty_like(self.hist)
            src = image.contiguous()
            if reference.fused_v2(
                check(src),
                self.planes.data_ptr(),
                self.fixed.data_ptr(),
                *dims,
                tmp.data_ptr(),
                check(ref),
                transform.data_ptr(),
            ) or not torch.equal(ref, self.hist):
                raise ValueError("histogram mismatch")
        return self.hist

    def evaluate(self, hist):
        v, h = self.smo
        if not self.checked and (
            v.numel() != h.numel()
            or v.numel() % 2 != 1
            or v.numel() > 129
            or not all(
                k.is_contiguous() and k.dtype == torch.float32 and (k >= 0).all() and k.isfinite().all()
                for k in (v, h)
            )
        ):
            raise ValueError("unsupported separable filter")
        p = self.filtered
        lib.smooth4(
            hist.data_ptr(), v.data_ptr(), h.data_ptr(), p.data_ptr(), v.numel(), torch.get_num_threads()
        )
        first = not self.checked
        if first:
            r = v.numel() // 2
            padded = costs.pad(hist, (r, r), side="both")
            x = costs.F.conv2d(padded[None, None], v)
            ref = costs.F.conv2d(x, h)[0, 0].clamp_min_(0).add_(1e-7)
            if not torch.equal(p.view(torch.int32), ref.view(torch.int32)):
                raise ValueError("sparse convolution mismatch")
            self.checked = True
        total = p.sum()
        ref = p / total if first else None
        lib.entropy3(p.data_ptr(), self.terms.data_ptr(), total.data_ptr(), vml, torch.get_num_threads())
        if ref is not None:
            if not torch.equal(ref.view(torch.int32), p.view(torch.int32)) or not torch.equal(
                (ref * ref.log2()).view(torch.int32), self.terms.view(torch.int32)
            ):
                raise ValueError("normalization mismatch")
        px, py = p.sum(0, keepdim=True), p.sum(1, keepdim=True)
        nmi = (torch.sum(px * px.log2()) + torch.sum(py * py.log2())) / torch.sum(self.terms)
        return (-nmi).numpy()

    def cost(self, q, grid0, fixed, mat_fix, dat, mat, mov, metric, basis, mx, fwhm):
        if mov != [0] or metric != "nmi" or mx != 1023 or fwhm != 7.0:
            raise ValueError("unexpected atlas parameters")
        if self.source is not fixed:
            self.results.clear()
            self.checked = False
        param = torch.from_numpy(q.flatten())[torch.arange(basis.shape[0])]
        affine = exponential(param, basis)
        if not self.checked:
            ref = costs.expm(param, basis)
            if not torch.equal(affine.view(torch.int64), ref.view(torch.int64)):
                raise ValueError("Taylor mismatch")
        transform = costs.lmdiv(mat[0], affine.mm(mat_fix)).to(grid0.dtype)
        key = transform.numpy().tobytes()
        if key in self.results:
            return self.results[key].copy()
        hist = self.counts(dat[0], grid0, fixed, transform=transform)
        result = self.evaluate(hist)
        self.results[key] = result.copy()
        return result


def matrices_only(img, rigid=False, device="cpu"):
    loader = specialize(core._data_loader, _rescale=rescale, _smooth_for_reg=smooth3())
    return register(img, rigid, device, Histogram().cost, loader, grids())
