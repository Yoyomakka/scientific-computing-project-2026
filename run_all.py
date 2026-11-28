"""One command for the full CPU reproduction, checks and figures."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib-cache"))
    start = time.perf_counter()
    from run_experiments import run
    from verify_results import verify
    from reproduce_gpu_statistics import reproduce
    run(output)
    verify(output)
    reproduce(output)
    if not args.skip_figures:
        from make_figures import make
        make(output)
    artifacts = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(output).parts):
            if path.name == "artifact_manifest.json":
                continue
            artifacts[str(path.relative_to(output))] = dict(bytes=path.stat().st_size,
                                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result = dict(passed=True, elapsed_seconds=time.perf_counter() - start,
                  output=str(output), new_gpu_hours=0, hpc_jobs_submitted=0, artifacts=artifacts)
    (output / "artifact_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("ALL_EXPERIMENTS_AND_REPRODUCTION_PASSED", json.dumps({k: v for k, v in result.items() if k != "artifacts"}))


if __name__ == "__main__":
    main()
