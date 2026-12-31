# Numerical validation

On 16 IXI T1-weighted scans, all **54 runs** matched their original UniRes CPU targets. Across 234 fields, the XOR bit count and maximum distance in units of last place (ULP) were both zero. In all 54 outputs the decompressed NIfTI-1 header (352 bytes including the extension flag) and voxel payload matched byte for byte. Gzip containers can differ.

## What the comparison covers

The benchmark used Intel Xeon Cascade Lake CPUs, an NVIDIA Tesla V100-SXM2 (32 GB), PyTorch 2.1.2+cu121 and the NiTorch TS backend. Each run started with the same random seeds. CPU1 and CPU8 mean one and eight PyTorch threads, respectively. These two reference outputs can differ because floating-point reductions depend on partition order.

- Mode A: registration to a common 1 mm grid with zero reconstruction updates. We compared the image, both affine matrices and the normalized 160 × 224 × 160 crop. The 16 scans ran on CPU8, in a batch of eight CPU1 workers, and on the V100 (48 runs).
- Mode A+B: registration plus ten reconstruction updates for IXI002 on CPU1, CPU8 and V100. The comparison also included the image before field-of-view masking, auxiliary variables `z` and `w`, and the objective history.
- Reconstruction without registration: ten super-resolution updates for IXI012 on CPU8 and V100. Native-resolution denoising of IXI002 ran on CPU8 and converged after 27 of at most 512 updates. These cases omit the atlas and crop fields.

The V100 used two host CPUs. It targeted CPU1 for Mode A and CPU8 for both reconstruction cases. The original GPU timings below are speed comparisons only.

## Timings in seconds

| Profile | Original CPU | Accelerated CPU | Speedup |
| --- | ---: | ---: | ---: |
| Mode A, CPU8, mean of 16 | 210.229 | 6.826 | 30.80× |
| Mode A+B, CPU1 | 1793.811 | 70.250 | 25.53× |
| Mode A+B, CPU8 | 645.783 | 12.341 | 52.33× |
| Denoising, CPU8 | 126.703 | 2.677 | 47.33× |
| Super-resolution, CPU8 | 462.673 | 8.351 | 55.40× |

| Profile | Original V100 | Accelerated V100 | Speedup vs original V100 | CPU target |
| --- | ---: | ---: | ---: | --- |
| Mode A, mean of 16 | 11.693 | 1.598 | 7.32× | CPU1 |
| Mode A+B | 26.423 | 5.077 | 5.20× | CPU8 |
| Super-resolution | 11.976 | 4.527 | 2.65× | CPU8 |

Eight independent CPU1 workers finished the 16 scans in 87.094 seconds versus 1232.945 seconds for original UniRes (14.16×). This batch window includes cropping. Per-scan timings cover preprocessing and file I/O, excluding imports, verification, diagnostic CPU state copies and CUDA context creation. GPU measurements include synchronization and the first template load for each profile. Each case ran once; cohort ratios compare summed times.

## Release CLI checks

Separately from the 54-run benchmark, we built version 1.0.0 from source in isolated directories and ran IXI002 through the installed CLI. All five comparisons yielded zero differing bits, zero maximum ULP and identical 352-byte headers and voxel bytes. CLI wall time includes process startup and imports. The V100 cache command took 15.565 seconds for both profiles, outside the run times below.

| Backend | Mode | Target | I/O | Preprocessing (s) | CLI wall (s) |
| --- | --- | --- | --- | ---: | ---: |
| Cascade Lake | A | CPU8 | ISA-L | 6.798 | 11.865 |
| Cascade Lake | A+B | CPU8 | ISA-L | 12.504 | 17.061 |
| V100 | A | CPU1 | ISA-L | 2.300 | 7.885 |
| V100 | A+B | CPU8 | ISA-L | 5.763 | 11.780 |
| Cascade Lake | A | CPU8 | Original | 7.095 | 11.059 |

## Rechecking an output

Use `lossless-fast-unires verify REF.nii.gz CAND.nii.gz`. This checks the output file only. It cannot inspect intermediate tensors or recover pre-quantization differences from integer voxels. The CLI counts all differing decompressed bits, including header bits. Its ULP value compares raw voxel encodings (integer steps for integer images). It returns success only for identical streams. These observations apply to the listed profiles, not arbitrary scans or software versions.
