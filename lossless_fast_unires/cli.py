"""Preprocess a T1 image, build GPU template data, or compare NIfTI streams."""

import argparse
import json
from .api import Engine, prepare_gpu_cache
from .parity import verify_nifti_parity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--in", dest="scan", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--threads", type=int, choices=(1, 8))
    run.add_argument("--max-iter", type=int, choices=(0, 10, 512), default=0)
    run.add_argument("--vx", type=float)
    run.add_argument("--template-cache")
    for name, default in [("common-output", True), ("fast-io", None)]:
        group = run.add_mutually_exclusive_group()
        group.add_argument("--" + name, action="store_true", default=default)
        group.add_argument("--no-" + name, dest=name.replace("-", "_"), action="store_false")
    cache = commands.add_parser("prepare-gpu-cache")
    cache.add_argument("--out", required=True)
    cache.add_argument("--threads", type=int, choices=(1, 8), help="Default: build both profiles")
    verify = commands.add_parser("verify")
    verify.add_argument("reference")
    verify.add_argument("candidate")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            report = verify_nifti_parity(args.reference, args.candidate)
            print(json.dumps(report))
            return int(report["differing_bits"] != 0)
        if args.command == "prepare-gpu-cache":
            prepare_gpu_cache(args.out, args.threads)
        else:
            engine = Engine(args.backend, args.threads, args.fast_io, args.template_cache)
            engine.preproc(
                args.scan, args.out, max_iter=args.max_iter, vx=args.vx, common_output=args.common_output
            )
            print(json.dumps({"preproc_seconds": engine.seconds, "out": args.out}))
    except (ImportError, ValueError, RuntimeError, OSError, MemoryError) as exc:
        parser.error(str(exc))
    return 0
