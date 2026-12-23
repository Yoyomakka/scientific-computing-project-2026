"""Verify the seven-page paper from published measurements using Python 3.12.

Run without arguments for ODE, grid reuse, and statistical checks. Add --pdf
on a Mac with the original fonts to compile all four editions. No inference
jobs are launched. Use RUNME.py raw for the separate raw-image verification.
"""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import venv
import zipfile

ROOT = Path(__file__).resolve().parent
BASE = "https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/"
SUMS = {name: digest for digest, name in
        (line.split() for line in (ROOT / "v3/SHA256SUMS.txt").read_text().splitlines())}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if not target.exists():
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / name
            with urllib.request.urlopen(BASE + name, timeout=180) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(part) != SUMS[name]:
                raise ValueError(f"Downloaded archive failed SHA-256 verification: {name}")
            part.replace(target)
    if sha(target) != SUMS[name]:
        raise ValueError(f"Cached archive failed SHA-256 verification: {target}")
    print("Verified", name, flush=True)
    return target


def extract(archive, prefix, dest):
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir() or not item.filename.startswith(prefix + "/"):
                continue
            relative = PurePosixPath(item.filename).relative_to(prefix)
            if not relative.parts or ".." in relative.parts or "\\" in str(relative) or ":" in str(relative):
                raise ValueError(item.filename)
            path = dest / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as inp, path.open("xb") as out:
                shutil.copyfileobj(inp, out)


def check_csv(new, published):
    """Allow small CPU roundoff while preserving row order and all text fields."""
    if new.read_bytes() == published.read_bytes():
        return "byte-identical"
    with new.open(newline="", encoding="utf-8-sig") as a, published.open(newline="", encoding="utf-8-sig") as b:
        for line, (lrow, rrow) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            for left, right in zip(lrow, rrow, strict=True):
                if left != right and not math.isclose(float(left), float(right), rel_tol=5e-11, abs_tol=3e-12):
                    raise ValueError(f"{new} differs from {published} on row {line}")
    return "within numeric tolerance"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced_v3"), help="New output directory")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "v3_downloads", help="Release ZIP cache")
    parser.add_argument("--ode-only", action="store_true", help="Skip paper and image-study downloads")
    parser.add_argument("--pdf", action="store_true", help="Also typeset all four PDF editions")
    parser.add_argument("--python", type=Path, help="Prepared Python 3.12 environment instead of temporary venv")
    parser.add_argument("--raw-output", type=Path, help="Use checked paired.csv from RUNME.py raw")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or not __debug__:
        parser.error("Use Python 3.12 with assertions enabled.")
    if args.ode_only and (args.pdf or args.raw_output):
        parser.error("--ode-only does not use the paper or raw image records.")
    root = args.output.resolve()
    if root.exists():
        parser.error("Choose a new output directory.")
    if not args.ode_only:
        paper_zip = fetch(args.artifacts, "Time_Grids_New_Examples.zip")
        grid_zip = fetch(args.artifacts, "RET_Grid_Reuse_Data.zip")
    env = os.environ.copy()
    for key in ("PYTHONOPTIMIZE", "PYTHONHOME", "PYTHONPATH", "PAPER_OUTPUT", "MPLCONFIGDIR"):
        env.pop(key, None)
    env.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    with tempfile.TemporaryDirectory(prefix="time-grids-") as tmp:
        if args.python:
            python = args.python.absolute()
        else:
            venv.EnvBuilder(with_pip=True).create(tmp)
            python = Path(tmp) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            req = ["-r", ROOT / ("requirements-scalar.lock" if args.ode_only else "requirements.txt")]
            if args.pdf:
                req += ["-r", ROOT / "v3/requirements-paper.txt"]
            subprocess.run([python, "-m", "pip", "--disable-pip-version-check", "install", "-q", *req],
                           check=True, env=env)
        root.mkdir(parents=True)
        def run(script, *params):
            print("Running", script.name, flush=True)
            subprocess.run([python, script, *params], cwd=root, check=True, env=env)
        ode = root / "ode"
        run(ROOT / "scalar_replay.py", "--output", ode)
        if args.ode_only:
            print("ODE checks passed.", ode)
            return
        src = root / "paper/src"
        grid = root / "grid_reuse"
        extract(paper_zip, "src", src)
        extract(grid_zip, "RET_Grid_Reuse_Data", grid)
        data = src / "data"
        report = {}
        def use(source, name):
            report[name] = check_csv(source, data / name)
            shutil.copyfile(source, data / name)
        for stage, names in [
            ("phase1", ["fixed_steps", "local_estimator", "local_orders"]),
            ("phase2", ["adaptive_reference", "equal_budget", "fixed_steps", "pilot_diagnostics",
                        "transfer_batches", "transfer_cases"])
        ]:
            for name in names:
                dest = "uniform" if (stage, name) == ("phase1", "fixed_steps") else name
                use(ode / stage / (name + ".csv"), dest + ".csv")
        if args.raw_output:
            raw = args.raw_output.resolve()
            cert = json.loads((raw / "REPRODUCTION_VERIFIED.json").read_text())
            if not cert["passed"] or not cert["all_960_case_raw_losses_compared_with_accurate_sums"]:
                raise ValueError("Missing verification of the 960 raw cases")
            use(raw / "diffusion_source/results/paired.csv", "paired.csv")
        run(grid / "verify_grids.py")
        run(grid / "analyze.py")
        run(grid / "sensitivity.py", "--tables-only")
        use(grid / "paired.csv", "reuse.csv")
        use(grid / "contrasts.csv", "contrasts.csv")
        run(ROOT / "v3/check_tables.py")
        # Remove pre-rendered charts so only freshly generated figures are counted.
        shutil.rmtree(src / "figures")
        if args.pdf:
            run(src / "RUNME.py")
        else:
            subprocess.run([python, "figures.py"], cwd=src, env=env, check=True)
        if len(list((src / "figures").glob("*.svg"))) != 12:
            raise ValueError("Expected twelve rebuilt English and Chinese SVG files.")
        # Use the same checked records for the grader-facing outputs in quick and raw.
        run(ROOT / "v3/export_figures.py")
        for name in ("primary.csv", "reuse.csv"):
            report["figures/" + name] = check_csv(src / "figures" / name, ROOT / "v3" / name)
        figures = sorted(p.name for p in (root / "figures").glob("*.pdf"))
        tables = sorted(p.name for p in (root / "tables").glob("*.csv"))
        if len(figures) != 10 or len(tables) != 2:
            raise ValueError("Incomplete seven-page report outputs")
        with (root / "typeset-tables.csv").open(newline="") as stream:
            cells = list(csv.DictReader(stream))
        results = dict(passed=True, report_figures=figures, report_tables=tables,
                       matched_table_values=len(cells), tables=report, compiled_pdfs=args.pdf, new_inference=False,
                       paired_source="verified raw run" if args.raw_output else "released case measurements",
                       verified_ode=json.loads((ode / "REFERENCE_COMPARISON.json").read_text()),
                       endpoint_count=json.loads((grid / "verified.json").read_text())["trajectories"])
        (root / "CHECKS.json").write_text(json.dumps(results, indent=2) + "\n")
        print("Seven-page study checks passed.", root)


if __name__ == "__main__":
    main()
