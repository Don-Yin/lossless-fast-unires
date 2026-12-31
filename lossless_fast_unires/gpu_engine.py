"""Device-resident atlas; only subject-independent resources are cached."""

from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
from importlib import import_module
import numpy as np
import torch
from . import cpu_engine, template_cache
from ._files import atomic_write
from ._loader import check, shape
from .gpu_ops import lib, Ops, Reconstruction
from .registration import core, align, costs, kernel, register, specialize


def prepare(data, mat):
    shape(data.shape)
    if data.dtype != torch.float32 or data.device.type != "cpu" or mat.shape != (4, 4):
        raise ValueError("invalid atlas volume")
    x = data.cuda().contiguous()
    x.masked_fill_(~x.isfinite(), 0.0)
    x.masked_fill_((x == x.min()) | (x == x.max()), 0.0)
    bounds = torch.tensor([[float(x.min()), 1], [float(x.max()), 1]], dtype=torch.float32, device="cpu")
    sf = core.linalg.lmdiv(bounds, torch.tensor([[0.0], [1023.0]], device="cpu", dtype=torch.float32))
    x.mul_(float(sf[0])).add_(float(sf[1])).clamp_(0.0, 1023.0)
    vx = core.voxel_size(mat).float()
    fwhm = (2.25 - vx.square()).clamp_min(0.0).sqrt() / vx
    kernels = core.smooth(("gauss",) * 3, fwhm=fwhm, device="cpu", dtype=torch.float32, sep=True)
    for axis, k in enumerate(kernels):
        taps = k.cuda().contiguous()
        y = torch.empty_like(x)
        lib.volume(
            x.data_ptr(),
            y.data_ptr(),
            x.numel(),
            x.stride(axis),
            x.shape[axis],
            check(taps, "cuda"),
            taps.numel(),
        )
        x = y
    return x


def compile_template():
    # Only the default MNI template, deterministic grid noise and math table.
    path = align.fetch_data("atlas_t1")
    data, mats, _ = align._format_input(path, device="cpu", rand=True, cutoff=(0.0005, 0.9995))
    template = prepare(data[0], mats[0])
    vx = core.voxel_size(mats[0])
    torch.manual_seed(0)
    noise = torch.rand((*template.shape, 3), device="cpu", dtype=torch.float32).cuda()
    final = torch.get_rng_state()
    levels = {}
    for sample in [3, 1.5]:
        delta = torch.clamp(torch.tensor((sample,) * 3).float() / vx, 1)
        steps = delta.round().int().tolist()
        sl = tuple(slice(None, None, s) for s in steps)
        axes = [
            torch.arange(0, n, s, dtype=torch.float32, device="cuda")
            for n, s in zip(template.shape, steps, strict=True)
        ]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        grid += noise[sl] * delta.cuda()
        code = template[sl].floor().int().contiguous()
        if code.numel() > 2**24 or code.min() < 0 or code.max() > 1023:
            raise ValueError("invalid atlas bins")
        levels[sample] = code, grid.contiguous()
    exceptions = np.load(Path(__file__).parent / "_native/log-corrections.npy")
    mask = (1 << (len(exceptions) * 4).bit_length()) - 1
    table = np.zeros((mask + 1, 2), dtype=np.int32)
    for key, val in exceptions.tolist():
        i = (key * 2654435761) & mask
        while table[i, 0]:
            i = (i + 1) & mask
        table[i] = key, val
    return template, mats[0], levels, final, torch.from_numpy(table).cuda()


def save_template(directory, threads):
    """Build reusable template data offline, without reading any subject."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for nt in threads:
        torch.set_num_threads(nt)
        torch.manual_seed(0)
        template, mat, levels, final, table = compile_template()
        arrays = {
            "mat": mat.numpy(),
            "shape": list(template.shape),
            "final": final.numpy(),
            "table": table.cpu().numpy(),
            "version": torch.__version__,
        }
        for sample, (code, grid) in levels.items():
            arrays[f"code{sample}"] = code.cpu().numpy()
            arrays[f"grid{sample}"] = grid.cpu().numpy()
        with atomic_write(directory / f"template-{nt}.npz") as stream:
            np.savez(stream, **arrays)
        fixed_resources.cache_clear()


@lru_cache(maxsize=2)
def fixed_resources(nt, device, directory, mtime_ns):
    if directory is None:
        return compile_template()
    data = template_cache.read(directory / f"template-{nt}.npz")
    template = torch.zeros(1, dtype=torch.float32, device="cpu").expand(tuple(data["shape"]))
    levels = {
        s: (torch.from_numpy(data[f"code{s}"]).cuda(), torch.from_numpy(data[f"grid{s}"]).cuda())
        for s in template_cache.LEVELS
    }
    return (
        template,
        torch.from_numpy(data["mat"]),
        levels,
        torch.from_numpy(data["final"]),
        torch.from_numpy(data["table"]).cuda(),
    )


def estimate(x, sett):
    """TS estimate_noise for one non-CT observation. Keep the CPU histogram and RMM."""
    obs = x[0][0]
    if obs.ct or sett.show_hyperpar:
        raise ValueError("expected non-CT data without plotting")
    data = obs.dat.cuda().contiguous()
    data = data[data.isfinite() & (data > 0)]
    lo, hi = data.min(), data.max()
    # Input is FP32. Exact widening before CPU histc preserves every edge decision.
    inside = data[(data != lo) & (data != hi)].double().cpu()
    lower, upper = float(lo.double().round()), float(hi.double().round())
    weights = torch.histc(inside, bins=1024, min=lower, max=upper)
    axis = torch.linspace(lower, upper, steps=1024, dtype=torch.double)
    model = import_module("nitorch.tools.img_statistics").RMM(num_class=2)
    model.fit(axis, W=weights, verbose=0, max_iter=10000, show_fit=False, fig_num=100)
    means = model.get_means_variances()[0].squeeze()
    sd = model.sig.squeeze()
    idx = int(sd.argmin())
    obs.sd = sd[idx].float()
    obs.tau = 1 / obs.sd**2
    obs.mu = (means[1 - idx].float() - means[idx].float()).abs()
    return x


class Engine(cpu_engine.Engine):
    estimate = staticmethod(estimate)

    def __init__(self, directory):
        self.io = cpu_engine.core
        self.ops = Ops()
        self.solver = Reconstruction()
        self.align = Atlas(directory)
        # UniRes also asks for the atlas header when choosing the output crop.
        self.format_y = specialize(cpu_engine.run._format_y, _bb_atlas=self.align.bounds)

    def init_y(self, x, y, sett):
        obs = x[0][0]
        # Reuse one contiguous layout for projection and the four output extrema scans.
        obs.dat = obs.dat.cuda().contiguous().cpu()
        return super().init_y(x, y, sett)


class Atlas:
    def __init__(self, directory):
        self.directory = directory
        self.nt = torch.get_num_threads()
        self.level = None
        self.matrix = torch.empty(4, 4, dtype=torch.float32, device="cpu")

    def load(self, dat, mat, opt):
        return [prepare(dat[0], mat[0]), self.template]

    def bounds(self, name, fov, dtype, device):
        if name != "atlas_t1":
            raise ValueError("expected T1 atlas")
        bounds = specialize(
            cpu_engine.core._bb_atlas, fetch_data=lambda _: self.header, map=lambda header: header
        )
        return bounds(name, fov, dtype, device)

    def sampled(self, dat, vx, samp, **kwargs):
        torch.manual_seed(0)
        torch.set_rng_state(self.final)
        return self.levels[samp]

    def cost(self, q, grid, fixed, mat_fix, dat, mat, mov, metric, basis, mx, fwhm):
        if self.level is not fixed:
            if (
                basis.shape[1:] != (4, 4)
                or mat[0].shape != (4, 4)
                or mat_fix.shape != (4, 4)
                or any(t.device.type != "cpu" for t in (basis, mat[0], mat_fix))
                or fixed.dtype != torch.int32
                or grid.shape != (*fixed.shape, 3)
                or fixed.numel() > 2**24
            ):
                raise ValueError("unsupported atlas inputs")
            self.level = fixed
            self.args = (
                check(dat[0], "cuda"),
                shape(dat[0].shape),
                check(grid, "cuda"),
                fixed.data_ptr(),
                fixed.numel(),
            )
            self.inputs = (
                basis.double().contiguous(),
                mat[0].double().contiguous(),
                mat_fix.double().contiguous(),
            )
            self.affine = (
                self.inputs[0].data_ptr(),
                len(basis),
                self.inputs[1].data_ptr(),
                self.inputs[2].data_ptr(),
                self.matrix.data_ptr(),
            )
        if q.dtype != np.float64 or not q.flags.c_contiguous or q.size != len(basis):
            raise ValueError("expected contiguous float64 Powell parameters")
        fallback = lib.affine(q.ctypes.data, *self.affine)
        if fallback:
            ref = costs.lmdiv(mat[0], costs.expm(torch.from_numpy(q.flatten()), basis).mm(mat_fix)).float()
            self.matrix.copy_(ref)
        lib.atlas(*self.args, self.matrix.data_ptr(), *self.smooth)
        self.hist.add_(1.0e-7)
        lib.nmi(*self.nmi)
        value = self.scalar.cpu().numpy()
        return value

    def __call__(self, img, rigid=False, device="cpu"):
        stamp = (
            None
            if self.directory is None
            else (self.directory / f"template-{self.nt}.npz").stat().st_mtime_ns
        )
        self.template, mat, self.levels, self.final, table = fixed_resources(
            self.nt, torch.cuda.current_device(), self.directory, stamp
        )

        self.header = SimpleNamespace(shape=self.template.shape, affine=mat)

        def template(*args, **kwargs):
            return [self.template], [mat], None

        self.hist = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)
        tmp, terms = torch.empty_like(self.hist), torch.empty_like(self.hist)
        self.dest = self.hist.new_empty((5,))
        self.scalar = self.dest[4]
        kernels = [k.cuda().contiguous() for k in kernel()]
        if len(kernels) != 2 or kernels[0].numel() != kernels[1].numel() or not 0 < kernels[0].numel() <= 129:
            raise ValueError("invalid smoothing kernels")
        self.smooth = (*(check(v, "cuda") for v in (tmp, terms, self.hist, *kernels)), kernels[0].numel())
        self.nmi = (
            *(v.data_ptr() for v in (self.hist, tmp, terms, self.dest, table)),
            len(table) - 1,
            self.nt,
        )
        torch.cuda.synchronize()
        return register(img, rigid, device, self.cost, self.load, self.sampled, template)
