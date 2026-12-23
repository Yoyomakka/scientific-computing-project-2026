"""Rebuild the seven-page report figures and tables (default) or run fresh experiments."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def run(*args):
    subprocess.run([str(x) for x in args], check=True)


def environment(folder, lock, pdf=False):
    venv.EnvBuilder(with_pip=True).create(folder)
    py = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    packages = ["-r", ROOT / lock]
    if pdf:
        packages.extend(["-r", ROOT / "v3/requirements-paper.txt"])
    run(py, "-m", "pip", "--disable-pip-version-check", "install", "-q", *packages)
    return py


def archived(args):
    out = args.output
    if out.exists():
        raise SystemExit(
            "Use a new --output folder. Downloaded archives will be reused."
        )
    check = [PYTHON, ROOT / "reproduce_v3.py", "--artifacts", args.cache]
    if args.pdf:
        check.append("--pdf")
    if args.mode != "raw":
        if args.mode == "ode":
            check.append("--ode-only")
        run(*check, "--output", out)
        return
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="time-grids-") as tmp:
        scalar = environment(Path(tmp) / "scalar", "requirements.txt", args.pdf)
        report = environment(Path(tmp) / "analysis", "requirements-report.lock")
        raw = out / "raw"
        tex = shutil.which("tectonic") if args.pdf else None
        run(
            PYTHON,
            ROOT / "archive_v2.py",
            "--scalar-python",
            scalar,
            "--analysis-python",
            report,
            "--artifacts",
            args.cache,
            "--workspace",
            out / "workspace",
            "--output",
            raw,
            *(["--tex-engine", tex] if tex else []),
        )
        run(
            *check,
            "--raw-output",
            raw,
            "--python",
            scalar,
            "--output",
            out / "paper_check",
        )
        print("Passed raw and seven-page checks.", out)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Examples: python3.12 RUNME.py full --smoke, python3.12 RUNME.py full, python3.12 RUNME.py quick --pdf",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="quick",
        choices=["quick", "ode", "raw", "full", "cluster"],
        help="quick (default) rebuilds ten figures and both tables, ode solves scalar problems, raw checks archived images, full runs new local inference, cluster submits jobs only with --submit",
    )
    parser.add_argument(
        "--output", type=Path, help="Output directory, default runs/MODE"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("downloads"), help="Shared download cache"
    )
    parser.add_argument(
        "--pdf", action="store_true", help="Compile the published paper on macOS"
    )
    parser.add_argument(
        "--models-dir", type=Path, help="Verified model cache, default CACHE/models"
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Show requirements without downloading or running",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check five steps, replay, decoding and LPIPS on a technical input per model",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue the same local full run"
    )
    cluster = parser.add_argument_group("Optional cluster submission")
    cluster.add_argument("--account")
    cluster.add_argument("--gpu-partition")
    cluster.add_argument("--cpu-partition")
    cluster.add_argument("--gres", default="3080ti")
    cluster.add_argument(
        "--gpu-python",
        help="Path to Linux Python 3.11.17 for the optional GPU environment",
    )
    cluster.add_argument(
        "--submit",
        action="store_true",
        help="Explicitly submit the optional Slurm workflow",
    )
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or not __debug__:
        parser.error("Use Python 3.12 with assertions enabled.")
    for key in (
        "PYTHONOPTIMIZE",
        "PYTHONHOME",
        "PYTHONPATH",
        "PAPER_OUTPUT",
        "MPLCONFIGDIR",
    ):
        os.environ.pop(key, None)
    os.environ.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    args.output = (
        args.output or Path("runs") / ("smoke" if args.smoke else args.mode)
    ).resolve()
    args.cache = args.cache.resolve()
    args.models_dir = (args.models_dir or args.cache / "models").resolve()
    if args.mode != "cluster" and (
        args.account
        or args.gpu_partition
        or args.cpu_partition
        or args.gpu_python
        or args.submit
    ):
        parser.error("Slurm flags require the explicit cluster mode.")
    if args.mode != "full" and (args.smoke or args.resume or args.device != "auto"):
        parser.error("Device, smoke test and resume options require full mode.")
    if args.pdf and args.mode not in ("quick", "raw"):
        parser.error(
            "Use --pdf with quick or raw to typeset the published measurements."
        )
    if args.mode in ("quick", "raw", "ode"):
        if args.plan:
            print(
                {
                    "ode": "Two scalar ODE phases. No experiment downloads.",
                    "quick": "Seven-page study: ODE, published case statistics, saved reuse endpoints, 10 figures and 2 tables. About 269 MB.",
                    "raw": "Recheck archived images and latents plus quick. About 20 GB of ZIPs.",
                }[args.mode]
            )
        else:
            archived(args)
    else:
        from v3.generate import start

        start(args)


if __name__ == "__main__":
    main()
