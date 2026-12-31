# Third-party software and data

This distribution contains the accelerator, not the upstream source trees, anatomical atlas, or raw subject volumes. Its MIT license does not replace any third-party terms.

- [UniRes](https://github.com/brudfors/UniRes/blob/a3c1f8122006ca01a25c15844533dd23b53a23ce/LICENSE), MIT, copyright © 2021 Mikael Brudfors. The pipeline specializes the original UniRes Python functions at runtime.
- [NiTorch](https://github.com/balbasty/nitorch/blob/8067d60542642a39ab6c6eb5e1157373a9d3dcc3/LICENSE), MIT, copyright © 2020 Yaël Balbastre, Mikael Brudfors. See its license for the separate notice on SPM-derived code.
- [python-isal](https://github.com/pycompression/python-isal), optional gzip acceleration. The bindings use [PSF-2.0](https://github.com/pycompression/python-isal/blob/develop/LICENSE); Intel [ISA-L](https://github.com/intel/isa-l/blob/master/LICENSE) uses BSD-3-Clause.
- [IXI Dataset](https://brain-development.org/ixi-dataset/), Information eXtraction from Images, Imperial College London, Guy’s Hospital, Hammersmith Hospital and the Institute of Psychiatry. Validation used T1-weighted scans under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Images were transformed for numerical comparison. Respect attribution and share-alike requirements when redistributing adapted data.

The figure [bit-exact-parity.png](docs/assets/bit-exact-parity.png) derives from the IXI scan `IXI002-Guys-0828-T1.nii.gz`. It displays registered slices and their differences. This adapted figure is distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), separately from the MIT software license.

## UniRes papers

- Mikael Brudfors, Yaël Balbastre, Parashkev Nachev and John Ashburner (2018). *MRI super-resolution using multi-channel total variation*. Medical Image Understanding and Analysis, pp. 217–228.
- Mikael Brudfors, Yaël Balbastre, Parashkev Nachev and John Ashburner (2019). *A Tool for Super-Resolving Multimodal Clinical MRI*. [arXiv:1909.01140](https://arxiv.org/abs/1909.01140).

The MIT permission and warranty text in [LICENSE](LICENSE) also applies under the respective copyright notices above to MIT-licensed portions.
