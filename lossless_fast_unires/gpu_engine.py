from ._loader import load
"""Device-resident atlas: fixed resources shared across scans, no subject output cache."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from importlib import import_module
from time import perf_counter

import numpy as np

backend = import_module('lossless_fast_unires.gpu_ops')
lib, torch, Shape = backend.lib, backend.torch, backend.Shape
ptr, integer = backend.P, backend.Int
r2 = backend.r3.r2
core, align, costs, specialize = r2.core, r2.align, r2.costs, r2.specialize
lib.volume.argtypes = [ptr, ptr, integer, integer, integer, ptr, integer]
lib.volume.restype = None
lib.nmi.argtypes = [ptr]*5+[integer, integer]
lib.nmi.restype = None
lib.affine.argtypes = [ptr, ptr, integer, ptr, ptr, ptr]
lib.affine.restype = integer


def equal(label, a, b):
    u, v = a.cpu().view(torch.int32), b.cpu().view(torch.int32)
    if not torch.equal(u, v):
        print('MISMATCH', label, int((u != v).sum()), a.shape, b.shape, u.flatten()[:16], v.flatten()[:16])
        raise ValueError(label)


def prepare(data, mat, verify):
    x = data.cuda().contiguous()
    x.masked_fill_(~x.isfinite(), 0.)
    x.masked_fill_((x == x.min()) | (x == x.max()), 0.)
    bounds = torch.tensor([[float(x.min()), 1], [float(x.max()), 1]], dtype=torch.float32)
    sf = core.linalg.lmdiv(bounds, torch.tensor([[0.], [1023.]]))
    x.mul_(float(sf[0])).add_(float(sf[1])).clamp_(0., 1023.)
    if verify:
        ref = core._rescale(data.clone(), 0, 1023)
        equal('rescale', x, ref)
    vx = core.voxel_size(mat).float()
    fwhm = (2.25-vx.square()).clamp_min(0.).sqrt()/vx
    kernels = core.smooth(('gauss',)*3, fwhm=fwhm, device='cpu', dtype=torch.float32, sep=True)
    for axis, k in enumerate(kernels):
        taps = k.cuda().contiguous()
        y = torch.empty_like(x)
        lib.volume(x.data_ptr(), y.data_ptr(), x.numel(), x.stride(axis), x.shape[axis], taps.data_ptr(), taps.numel())
        x = y
    if verify:
        equal('volume', x, import_module('lossless_fast_unires.pack').smooth3()(core._rescale(data.clone(), 0, 1023), mat, 1.5))
    return x


def compile_template(nt, verify):
    # Only the default MNI template, deterministic grid noise and math table.
    path = align.fetch_data('atlas_t1')
    data, mats, _ = align._format_input(path, device='cpu', rand=True, cutoff=(0.0005, 0.9995))
    template = prepare(data[0], mats[0], verify)
    vx = core.voxel_size(mats[0])
    torch.manual_seed(0)
    noise = torch.rand((*template.shape, 3)).cuda()
    final = torch.get_rng_state()
    levels = {}
    for sample in [3, 1.5]:
        delta = torch.clamp(torch.tensor((sample,)*3).float()/vx, 1)
        steps = delta.round().int().tolist()
        sl = tuple(slice(None, None, s) for s in steps)
        axes = [torch.arange(0, n, s, dtype=torch.float32, device='cuda')
                for n, s in zip(template.shape, steps, strict=True)]
        grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1)
        grid += noise[sl]*delta.cuda()
        if verify:
            _, ref = core._get_dat_grid(template.cpu(), vx, sample)
            equal('jitter', grid, ref)
        code = template[sl].floor().int().contiguous()
        if code.numel() > 2**24 or code.min() < 0 or code.max() > 1023:
            raise ValueError('invalid atlas bins')
        levels[sample] = code, grid.contiguous()
    exceptions = np.load(Path(__file__).parent / '_native/log-corrections.npy')
    mask = (1 << (len(exceptions)*4).bit_length())-1
    table = np.zeros((mask+1, 2), dtype=np.int32)
    for key, val in exceptions.tolist():
        i = (key*2654435761) & mask
        while table[i, 0]:
            i = (i+1) & mask
        table[i] = key, val
    return template, mats[0], levels, final, torch.from_numpy(table).cuda()


def save_template(directory, threads):
    """Build reusable template data offline, without reading any subject."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for nt in threads:
        torch.set_num_threads(nt)
        torch.manual_seed(0)
        template, mat, levels, final, table = compile_template(nt, False)
        arrays = {'mat': mat.numpy(), 'shape': list(template.shape), 'final': final.numpy(),
                  'table': table.cpu().numpy(), 'version': torch.__version__}
        for sample, (code, grid) in levels.items():
            arrays[f'code{sample}'] = code.cpu().numpy()
            arrays[f'grid{sample}'] = grid.cpu().numpy()
        np.savez(directory / f'template-{nt}.npz', **arrays)


@lru_cache(maxsize=2)
def fixed_resources(nt, verify, directory):
    if verify or directory is None:
        return compile_template(nt, verify)
    with np.load(directory / f'template-{nt}.npz') as data:
        if str(data['version']) != torch.__version__:
            raise ValueError('recompile template')
        shape = tuple(data['shape'].tolist())
        # The fixed image is never sampled again: only its shape and the two
        # already-sampled levels are needed by _affine_align.
        template = torch.zeros(1).expand(shape)
        levels = {s: (torch.from_numpy(data[f'code{s}']).cuda(), torch.from_numpy(data[f'grid{s}']).cuda())
                  for s in (3, 1.5)}
        return template, torch.from_numpy(data['mat']), levels, torch.from_numpy(data['final']), torch.from_numpy(data['table']).cuda()


def estimate(x, sett):
    """TS estimate_noise for one non-CT observation. Keep the CPU histogram and RMM."""
    obs = x[0][0]
    if obs.ct or sett.show_hyperpar:
        raise ValueError('expected non-CT data without plotting')
    data = obs.dat.cuda().contiguous()
    data = data[data.isfinite() & (data > 0)]
    lo, hi = data.min(), data.max()
    # Input is FP32. Exact widening before CPU histc preserves every edge decision.
    inside = data[(data != lo) & (data != hi)].double().cpu()
    lower, upper = float(lo.double().round()), float(hi.double().round())
    weights = torch.histc(inside, bins=1024, min=lower, max=upper)
    axis = torch.linspace(lower, upper, steps=1024, dtype=torch.double)
    model = import_module('nitorch.tools.img_statistics').RMM(num_class=2)
    model.fit(axis, W=weights, verbose=0, max_iter=10000, show_fit=False, fig_num=100)
    means = model.get_means_variances()[0].squeeze()
    sd = model.sig.squeeze()
    idx = int(sd.argmin())
    obs.sd = sd[idx].float()
    obs.tau = 1/obs.sd**2
    obs.mu = (means[1-idx].float()-means[idx].float()).abs()
    return x


class Engine(backend.Engine):
    def init_y(self, x, y, sett):
        obs = x[0][0]
        # Reuse one contiguous layout for projection and the four output extrema scans.
        obs.dat = obs.dat.cuda().contiguous().cpu()
        return super().init_y(x, y, sett)

    def preproc(self, data, settings):
        from types import SimpleNamespace
        run = SimpleNamespace(**vars(backend.base.run))
        run._estimate_hyperpar = estimate
        return specialize(backend.base.Engine.preproc, run=run)(self, data, settings)


class Atlas:
    def __init__(self, verify, directory=None):
        self.directory = directory
        self.verify = verify
        self.nt = torch.get_num_threads()
        self.t = defaultdict(float)
        self.level = None
        self.matrix = torch.empty(4, 4)

    def load(self, dat, mat, opt):
        start = perf_counter()
        x = prepare(dat[0], mat[0], self.verify)
        torch.cuda.synchronize()
        self.t['moving'] += perf_counter()-start
        return [x, self.template]

    def sampled(self, dat, vx, samp, **kwargs):
        torch.manual_seed(0)
        torch.set_rng_state(self.final)
        return self.levels[samp]

    def cost(self, q, grid, fixed, mat_fix, dat, mat, mov, metric, basis, mx, fwhm):
        start = perf_counter()
        if self.level is not fixed:
            self.level = fixed
            self.args = dat[0].data_ptr(), Shape(*dat[0].shape), grid.data_ptr(), fixed.data_ptr(), fixed.numel()
            self.inputs = basis.double().contiguous(), mat[0].double().contiguous(), mat_fix.double().contiguous()
            self.affine = (self.inputs[0].data_ptr(), len(basis), self.inputs[1].data_ptr(), self.inputs[2].data_ptr(),
                           self.matrix.data_ptr())
        if q.dtype != np.float64 or not q.flags.c_contiguous or q.size != len(basis):
            raise ValueError('expected contiguous float64 Powell parameters')
        fallback = lib.affine(q.ctypes.data, *self.affine)
        if fallback or self.verify:
            ref = costs.lmdiv(mat[0], costs.expm(torch.from_numpy(q.flatten()), basis).mm(mat_fix)).float()
            if fallback:
                self.matrix.copy_(ref)
                self.t['fallback'] += 1
            elif self.verify:
                equal('affine', self.matrix[:3], ref[:3])
        self.t['transform'] += perf_counter()-start
        lib.atlas(*self.args, self.matrix.data_ptr(), *self.smooth)
        self.hist.add_(1.e-7)
        lib.nmi(*self.nmi)
        value = self.scalar.cpu().numpy()
        if self.verify:
            self.check_score(value)
        self.t['calls'] += 1
        self.t['cost'] += perf_counter()-start
        return value

    def check_score(self, value):
        # Audit only. Unmeasured reference path explicitly downloads histogram.
        lib.atlas(*self.args, self.matrix.data_ptr(), *self.smooth)
        h = self.hist.cpu().clamp_min_(0.).add_(1.e-7)
        p = h/h.sum()
        a, b = p.sum(0), p.sum(1)
        ref = torch.stack([h.sum(), (p*p.log2()).sum(), (a*a.log2()).sum(), (b*b.log2()).sum()])
        equal('NMI', self.dest[:4], ref)
        if value != -float((ref[2]+ref[3])/ref[1]):
            raise ValueError('score')

    def __call__(self, img, rigid=False, device='cpu'):
        start = perf_counter()
        self.template, mat, self.levels, self.final, table = fixed_resources(self.nt, self.verify, self.directory)
        def template(*args, **kwargs):
            return [self.template], [mat], None
        self.hist = torch.empty((1024, 1024), device='cuda')
        tmp, terms = torch.empty_like(self.hist), torch.empty_like(self.hist)
        self.dest = self.hist.new_empty((5,))
        self.scalar = self.dest[4]
        kernels = [k.cuda().contiguous() for k in r2.kernel()]
        self.smooth = (*(v.data_ptr() for v in (tmp, terms, self.hist, *kernels)), kernels[0].numel())
        self.nmi = (*(v.data_ptr() for v in (self.hist, tmp, terms, self.dest, table)), len(table)-1, self.nt)
        torch.cuda.synchronize()
        self.t['fixed'] += perf_counter()-start
        opt = specialize(core._do_optimisation, _compute_cost=self.cost)
        fit = specialize(core._fit_q, _do_optimisation=opt)
        affine = specialize(align._affine_align, _fit_q=fit, _data_loader=self.load, _get_dat_grid=self.sampled)
        atlas = specialize(align._atlas_align, _affine_align=affine, _format_input=template)
        dat, mats, _ = align._format_input(img, device=device, rand=True, cutoff=(0.0005, 0.9995))
        a, _, _, cso = atlas(dat, mats, rigid)
        return None, a[0], None, cso[0]
