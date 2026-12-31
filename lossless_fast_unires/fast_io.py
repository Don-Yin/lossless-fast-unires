from ._loader import load
"""Little-endian, single-member IXI int16 NIfTI-1 only."""
import ctypes as ct
import io
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def bindings(core, threads):
    codec = import_module('isal.igzip_lib')
    expand = load('admm_cg').expand16
    expand.argtypes = [ct.c_char_p,ct.c_void_p,ct.c_int,ct.c_float,ct.c_int]
    expand.restype = None
    babel = import_module('nitorch.io.volumes.babel.array')
    upstream = core._read_image

    def read(data, device='cpu', is_ct=False):
        if not isinstance(data,str) or not data.endswith('.nii.gz') or str(device)!='cpu':
            return upstream(data,device,is_ct)
        file = upstream.__globals__['map'](data)
        proxy = file._image.dataobj
        if (proxy.dtype!=np.dtype('<i2') or proxy.offset!=352 or len(proxy.shape)!=3
                or not (0 < proxy.slope < 100 and proxy.inter==0)):
            return upstream(data,device,is_ct)
        path = Path(data).absolute()
        size = int(np.prod(proxy.shape))*2+352
        raw = codec.decompress(path.read_bytes(),codec.DECOMP_GZIP,bufsize=size+1)
        if len(raw)!=size:
            raise ValueError('not a single IXI NIfTI member')
        dat = torch.empty(tuple(reversed(proxy.shape)),dtype=torch.float32).permute(2,1,0)
        expand(raw,dat.data_ptr(),dat.numel(),float(file.slope),threads)
        return dat,tuple(dat.shape),file.affine.double(),str(path),str(path.parent),path.name,file,bool(is_ct)

    def write(dat,fname,bids=False,mat=None,file=None,dtype='float32',do_print=False):
        if bids or file is None or not fname.endswith('.nii.gz') or mat is None:
            return core._write_image(dat,fname,bids,mat,file,dtype,do_print)
        proxy = file._image.dataobj
        if proxy.dtype!=np.dtype('<i2') or proxy.inter!=0:
            return core._write_image(dat,fname,bids,mat,file,dtype,do_print)
        header = file._image.header.copy()
        metadata = file.metadata()
        metadata['affine'] = mat
        header.set_data_shape(tuple(dat.shape))
        header = babel.metadata_to_header(header,metadata,shape=tuple(dat.shape))
        header.set_data_dtype(np.int16)
        slope, inter = header.get_slope_inter()
        header.set_slope_inter(slope or 1.,inter or 0.)
        hdr = io.BytesIO()
        header.write_to(hdr)
        # gzip readers concatenate the
        # members in emission order. Each stripe is Fortran-order int16.
        def member(k):
            lo,hi = k*dat.shape[2]//threads,(k+1)*dat.shape[2]//threads
            values = dat[:,:,lo:hi].numpy()
            if inter:
                values = values-inter
            if slope not in (1,None):
                values = values/slope
            stripe = values.astype('<i2',order='F')
            return codec.compress(stripe.T,level=0,flag=codec.COMP_GZIP)
        try:
            with ThreadPoolExecutor(threads) as pool, Path(fname).open('wb') as fh:
                fh.write(codec.compress(hdr.getvalue(),level=0,flag=codec.COMP_GZIP))
                for chunk in pool.map(member,range(threads)):
                    fh.write(chunk)
        except OSError as exc:
            raise OSError(f'failed to write IXI stripes: {fname}') from exc
        if do_print:
            print(f'Output saved to: {fname}')

    return SimpleNamespace(_read_image=read, _write_image=write)
