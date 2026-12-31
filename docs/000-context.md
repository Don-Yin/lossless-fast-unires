# Build and numerical contract

This accelerator specializes original UniRes functions at runtime. It supports one T1-weighted NIfTI-1 scan per call. The validated reconstruction kernels assume the IXI slice profile (256 × 256 × 150 samples, a five-tap kernel and stride two through the slices). They reject unsupported projection geometries. See [validation](001-validation.md) for the exact profiles and hardware.

## Install from source

Use Linux x86-64, CPython 3.11, an AVX-512 host, GCC with OpenMP, GNU Make and Git. Both backends require the PyTorch 2.1.2 CUDA 12.1 build, including its CPU math library. For the V100 build, add a CUDA toolkit that still supports `sm_70` (tested with 12.9). The CPU path does not require a GPU or CUDA toolkit.

Start in this repository's root in a new virtual environment. Install the dependencies explicitly: original UniRes requests NiTorch extras with different dependency constraints. Using `--no-deps` for the two upstream installs and the accelerator preserves the tested versions.

```bash
python -m pip install setuptools==79.0.1 wheel versioneer
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.0 scipy==1.10.1 nibabel==4.0.2 torch-interpol==0.3.0 appdirs wget tifffile matplotlib
python -m pip install isal==1.7.2  # optional
export NI_COMPILED_BACKEND=TS
python -m pip install --no-deps --no-build-isolation \
  'git+https://github.com/balbasty/nitorch.git@8067d60542642a39ab6c6eb5e1157373a9d3dcc3' \
  'git+https://github.com/brudfors/UniRes.git@a3c1f8122006ca01a25c15844533dd23b53a23ce'
make -j4
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -v
```

`make` builds the CPU libraries and detects `nvcc` on `PATH`. Use `make CUDA=0` to skip CUDA or `make -j2 CUDA=1 NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_70` to select it explicitly. `scripts/build.sh` accepts the same arguments from any directory. All libraries live in `lossless_fast_unires/_native/`. After changing compiler flags run `make purge` before rebuilding. `ARCH=cascadelake` is the tested default. `ARCH=x86-64-v4` is an alternative for compilers supporting that target; recheck parity after any hardware or compiler change.

NiTorch fetches the default MNI T1 atlas (`mb_avg218T1.nii.gz`) on first use. On an offline host, populate `$XDG_CACHE_HOME/nitorch/` in advance. The accelerator includes a numerical correction table, but no atlas or subject data.

## Run and compare

Set `SCAN` to an input path and `REF` to the matching original UniRes output. These commands use the eight-thread CPU target for registration:

```bash
lossless-fast-unires run --in "$SCAN" --out cpu-a --threads 8 --max-iter 0 --common-output --fast-io
lossless-fast-unires verify "$REF" "cpu-a/u_$(basename "$SCAN")"
```

For registration plus reconstruction use `--max-iter 10`. For reconstruction alone also pass `--no-common-output`. For CPU denoising use `--max-iter 512 --no-common-output` (native resolution). The default voxel size for registration and super-resolution is 1 mm. Omit `--fast-io` to detect ISA-L or use `--no-fast-io` for the original reader and writer.

```bash
lossless-fast-unires prepare-gpu-cache --out templates
lossless-fast-unires run --in "$SCAN" --out gpu-a --backend cuda --template-cache templates --max-iter 0 --common-output --fast-io
lossless-fast-unires run --in "$SCAN" --out gpu-ab --backend cuda --template-cache templates --max-iter 10 --common-output --fast-io
```

The cache holds only deterministic atlas levels, jitter grids, random generator state and math data. Use only caches you generated yourself. The default preparation builds both profiles; `--threads 1` or `--threads 8` selects one. Compare GPU registration with a one-thread CPU reference and GPU reconstruction with an eight-thread CPU reference. These thread counts select arithmetic order, not the number of physical host cores required for CUDA.

The Python API mirrors the CLI: `preproc(scan, out, backend='cpu', threads=8, max_iter=0)` returns the original UniRes tuple. `Engine(backend='cuda', template_cache='templates').preproc(scan, out)` reuses the fixed GPU resources within a process. Run concurrent scans in separate processes: the RNG seeds, OpenMP settings and PyTorch thread count are process-wide.

## How the kernels preserve arithmetic

1. **Registration.** A guard checks whether interpolation anywhere in a brick must land in the same integer intensity bin. Ambiguous cases use 32-byte cells and a register transpose to populate vector lanes. Each worker accumulates private integer counts. Sparse separable convolution skips windows with zero support. The pipeline checks the first histogram, smoothing and MKL `vmsLog2` results against reference arithmetic.
2. **Projection.** Affine scan lines replace materialized grids. A cached `PushPlan` groups interpolation contributions by destination in reverse buckets, preserving the original contribution order within each voxel. The plan belongs to one scan and geometry.
3. **Reconstruction.** Each conjugate-gradient solve enters a persistent OpenMP region once. Its partial sums follow the PyTorch ATen reduction tree. The alternating direction method of multipliers uses MKL `vmsSqrt` for the gradient norms. AVX-512 lanes handle even and odd slice positions separately to respect the convolution tap order.
4. **CUDA.** Non-contracted operations (`--fmad=false`) preserve intermediate rounding. A 13,203-entry lookup table corrects specific binary32 `log2` discrepancies between the V100 and the CPU math library. Stable grouping and ordered reductions reproduce the selected CPU profile.
5. **I/O.** ISA-L expands eligible single-member, little-endian int16 inputs. Workers encode output stripes in NIfTI storage order and write consecutive gzip members. Use a reader that supports concatenated gzip members. Compare decompressed bytes rather than compressed container bytes.
