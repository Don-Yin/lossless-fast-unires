"""Single-observation UniRes pipeline with per-scan adapters and geometry."""

from importlib import import_module
import torch
from .registration import specialize

run = import_module("unires.run")
core = import_module("unires._core")


class Engine:
    def __init__(self):
        from .admm_cpu import Solver
        from .atlas_cpu import matrices_only
        from .grid_cpu import Ops

        self.ops = Ops()
        self.solver = Solver()
        self.align = matrices_only
        self.io = core

    def init_y(self, x, y, sett):
        obs = x[0][0]
        matrix = torch.linalg.solve(obs.mat, y[0].mat).float().contiguous()
        y[0].dat = self.ops.init(obs.dat.contiguous(), matrix, y[0].dim)
        return y

    def fit(self, x, y, sett):
        (fov_key,) = (key for key in vars(sett) if key.endswith("_fov"))
        if (
            len(x) != 1
            or len(x[0]) != 1
            or not getattr(sett, fov_key)
            or sett.interpolation != "linear"
            or sett.bound != "zero"
            or sett.unified_rigid
            or sett.scaling
        ):
            raise ValueError("expected a single fixed linear observation")

        def before_rigid(*a, **kw):
            # UniRes invokes _expm once after the FOV block and before clipping.
            obs = x[0][0]
            mat = torch.linalg.solve(y[0].mat, obs.po.rigid.mm(obs.mat)).inverse()
            y[0].dat = self.ops.mask(y[0].dat, mat.float().contiguous(), obs.dim)
            return run._expm(*a, **kw)

        write = specialize(run._write_data, _write_image=self.io._write_image)
        fit = specialize(run.fit, _update_admm=self.solver, _expm=before_rigid, _write_data=write)
        setattr(sett, fov_key, False)
        try:
            return fit(x, y, sett)
        finally:
            setattr(sett, fov_key, True)

    estimate = staticmethod(run._estimate_hyperpar)
    format_y = staticmethod(run._format_y)

    def preproc(self, data, settings):
        read = specialize(run._read_data, _read_image=self.io._read_image)
        reg = specialize(run._init_reg, atlas_align=self.align)
        init = specialize(
            run.init,
            _read_data=read,
            _init_reg=reg,
            _format_y=self.format_y,
            _estimate_hyperpar=self.estimate,
            _init_y_dat=self.init_y,
        )
        return specialize(run.preproc, init=init, fit=self.fit)(data, settings)
