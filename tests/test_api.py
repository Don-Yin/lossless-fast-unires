import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from lossless_fast_unires import Engine, prepare_gpu_cache, template_cache
from lossless_fast_unires.cli import main


class TestAPI(unittest.TestCase):
    def test_threads(self):
        for bad in (0, 2, 9, True, 1.0, "8"):
            with self.assertRaises(ValueError):
                prepare_gpu_cache("unused", bad)
            with self.assertRaises(ValueError):
                Engine(threads=bad)

    def test_missing_scan_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as root, patch("lossless_fast_unires.api._runtime") as runtime:
            engine = Engine()
            engine.seconds = 1
            out = Path(root) / "out"
            with self.assertRaises(FileNotFoundError):
                engine.preproc(out / "absent", out)
            self.assertIsNone(engine.seconds)
            self.assertFalse(out.exists())
            runtime.assert_not_called()

    def test_cli_invalid(self):
        for flags in (
            ["--threads", "3"],
            ["--fast-io", "--no-fast-io"],
            ["--vx", "0"],
            ["--vx", "1", "--max-iter", "512", "--no-common-output"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                main(["run", "--in", __file__, "--out", "unused", *flags])
            self.assertEqual(err.exception.code, 2)

    def test_cli_defaults(self):
        with patch("lossless_fast_unires.cli.Engine") as engine:
            engine.return_value.seconds = 0
            self.assertEqual(
                main(
                    [
                        "run",
                        "--in",
                        "scan",
                        "--out",
                        "out",
                        "--no-common-output",
                        "--max-iter",
                        "512",
                        "--no-fast-io",
                    ]
                ),
                0,
            )
            engine.assert_called_once_with("cpu", None, False, None)
            engine.return_value.preproc.assert_called_once_with(
                "scan", "out", max_iter=512, vx=None, common_output=False
            )

    def test_default_dtype(self):
        with (
            patch.object(torch, "__version__", "2.1.2+cu121"),
            patch.object(torch.backends.cpu, "get_cpu_capability", return_value="AVX512"),
            patch("torch.get_default_dtype", return_value=torch.float64),
            self.assertRaisesRegex(RuntimeError, "defaults"),
        ):
            Engine().preproc(__file__, "unused")

    def test_default_device(self):
        with (
            patch.object(torch, "__version__", "2.1.2+cu121"),
            patch.object(torch.backends.cpu, "get_cpu_capability", return_value="AVX512"),
            torch.device("meta"),
            self.assertRaisesRegex(RuntimeError, "defaults"),
        ):
            Engine().preproc(__file__, "unused")

    def test_nondefault_cuda_stream(self):
        with (
            patch.object(torch, "__version__", "2.1.2+cu121"),
            patch.object(torch.backends.cpu, "get_cpu_capability", return_value="AVX512"),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_stream"),
            patch("torch.cuda.default_stream"),
            self.assertRaisesRegex(RuntimeError, "stream"),
        ):
            prepare_gpu_cache("unused")

    def test_symlink_basename(self):
        with tempfile.TemporaryDirectory() as root:
            link = Path(root) / "alias.nii.gz"
            link.symlink_to(Path(__file__).absolute())
            fake_cpu = types.ModuleType("lossless_fast_unires.cpu_engine")
            fake_cpu.Engine = MagicMock()
            fake_cpu.run = MagicMock()
            with (
                patch("lossless_fast_unires.api._runtime"),
                patch.dict(sys.modules, {"lossless_fast_unires.cpu_engine": fake_cpu}),
            ):
                Engine(fast_io=False).preproc(link, root)
                self.assertEqual(fake_cpu.Engine.return_value.preproc.call_args.args[0], [[str(link)]])

    def test_archive_errors(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "template.npz"
            for invalid in (b"PK\x03\x04bad", b"bad"):
                path.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "template.npz"):
                    template_cache.read(path)
            np.savez(path, mat=np.eye(4))
            with self.assertRaisesRegex(ValueError, "fields"):
                template_cache.read(path)

    def test_template_schema(self):
        arrays = dict(
            shape=np.array([197, 314, 325]),
            mat=np.eye(4),
            final=torch.get_rng_state().numpy(),
            version=np.array(torch.__version__),
            table=np.zeros((4, 2), np.int32),
        )
        for level, dims in template_cache.LEVELS.items():
            arrays[f"code{level}"] = np.zeros(dims, np.int32)
            arrays[f"grid{level}"] = np.zeros((*dims, 3), np.float32)
        template_cache.validate(arrays)
        for key, bad in [
            ("version", np.array("wrong")),
            ("table", np.ones((4, 2), np.int32)),
            ("table", np.zeros((3, 2), np.int32)),
            ("mat", np.eye(4, dtype=np.float32)),
            ("code3", np.zeros((3,), np.int32)),
            ("grid3", np.zeros((3, 1), np.float32)),
        ]:
            with self.assertRaises(ValueError):
                template_cache.validate({**arrays, key: bad})
        for val in (-1, 1024):
            arrays["code3"].flat[0] = val
            with self.assertRaises(ValueError):
                template_cache.validate(arrays)
