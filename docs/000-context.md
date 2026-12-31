# Build and numerical contract

This accelerator specializes original UniRes functions at runtime for one T1-weighted NIfTI-1 scan per call. See [validation](001-validation.md) for the tested data and hardware.

## Build from source

Follow the [installation recipe in README.md](../README.md#build-and-run). Use the pinned source checkouts with `--no-deps`, not an unrelated PyPI package. Both paths require the CPU math library in PyTorch 2.1.2+cu121, an AVX-512 host and NiTorch's TorchScript backend (`TS`). CPU execution does not require a GPU or CUDA toolkit.

`make` builds the CPU libraries and adds CUDA only if `nvcc --list-gpu-code` lists `CUDA_ARCH` (default `sm_70`). `make cpu` or `make CUDA=0` skips CUDA. `make cuda` builds just the device library. `make -j2 CUDA=1 NVCC=/usr/local/cuda/bin/nvcc` requests both explicitly. Use a toolkit supporting the target architecture. `scripts/build.sh` accepts the same arguments from any directory. Libraries live in `lossless_fast_unires/_native/`. Run `make purge` before changing compiler flags. The tested CPU target is `ARCH=cascadelake`. Recheck parity after hardware or compiler changes.

## Profiles and geometry

- Registration uses `--max-iter 0 --common-output`. Registration plus super-resolution (SR) uses `--max-iter 10 --common-output`. For SR only, use `--max-iter 10 --no-common-output`. Registration and SR default to 1 mm voxels.
- SR requires a `(256, 256, 150)` observation, a `(256, 256, 303)` projected grid, five taps, stride `(1, 1, 2)` and reconstruction dimensions `(180, 241, 242)` or `(192, 256, 192)`.
- CPU denoising uses `--max-iter 512 --no-common-output` at native resolution `(256, 256, 150)`. Omit `--vx` or specify `--vx 0`.
- CPU1 and CPU8 mean one and eight PyTorch threads. They select different floating-point reduction orders. Compare CUDA registration against CPU1 and CUDA SR against CPU8.

## Python API and offline use

```python
from lossless_fast_unires import Engine, prepare_gpu_cache, preproc, verify_nifti_parity

dat_y, mat_y, pth_y = preproc('scan.nii.gz', 'cpu', backend='cpu', threads=8, max_iter=0)
prepare_gpu_cache('templates')
engine = Engine(backend='cuda', template_cache='templates')
engine.preproc('scan.nii.gz', 'gpu')
print(verify_nifti_parity('cpu1-reference.nii.gz', 'gpu/u_scan.nii.gz'))
```

NiTorch fetches `mb_avg218T1.nii.gz` on first use. For offline CPU registration or template preparation, populate `$XDG_CACHE_HOME/nitorch/` beforehand. `prepare-gpu-cache` builds both profiles unless you select `--threads 1` or `--threads 8`. It stores deterministic atlas levels, jitter grids, generator state and math data, never subject data. Cached CUDA registration bypasses the atlas fetch entirely. Use only your own caches. The process keys resident resources by profile, CUDA device, directory and file modification time in nanoseconds. Rewriting a cache invalidates its resident data. Regenerate incompatible files before use.

Use separate processes for concurrent scans: RNG seeds, OpenMP settings and PyTorch thread count are process-wide. Keep CPU and float32 as PyTorch defaults and use the default CUDA stream.

## How the kernels preserve arithmetic

1. **CPU registration.** If all interpolated values in a brick must land in the same intensity bin, the kernel counts that bin directly. Otherwise it transposes 32-byte cells into vector lanes. Workers accumulate private integer counts. Sparse convolution skips windows with zero support. At the first evaluation of each level, the CPU path checks the transform, histogram, smoothing and MKL `vmsLog2` arithmetic against reference calculations.
2. **CPU reconstruction.** Affine scan lines replace materialized grids. A scan-specific `PushPlan` groups contributions by destination while preserving order within each voxel. Each conjugate-gradient solve uses one persistent OpenMP region and follows the PyTorch ATen reduction tree. The alternating direction method of multipliers uses MKL `vmsSqrt` for gradient norms.
3. **CUDA.** The device path validates cache arrays and checks launch status rather than repeating CPU histogram checks. `--fmad=false` prevents implicit contraction; explicit `__fmaf_rn` preserves fused rounding in convolution taps. A 13,203-entry correction table resolves specific binary32 `log2` differences. Stable grouping and ordered reductions target the selected CPU profile.
4. **I/O.** ISA-L handles eligible little-endian 3D int16 images with non-singleton axes, a 352-byte header, zero intercept and slope strictly between 0 and 100. It validates consecutive gzip members and writes stripes in NIfTI order before replacing the destination. Omit `--fast-io` for auto-detection or use `--no-fast-io` for original I/O. Compare decompressed bytes, not gzip containers.
