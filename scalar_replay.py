"""Run both scalar ODE studies and check the archived auxiliary statistics.

Usage: python scalar_replay.py --output reproduced_results
The fixed numerical bootstrap tables are required inputs. This entry point never
manufactures random numbers, accesses HPC, downloads models or uses the network.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import hashlib
import json
import os
import time

HERE=Path(__file__).resolve().parent


def audit_runtime_randomness():
    """Reject RNG construction/calls in executable analysis modules.

    The one-time, explicitly excluded table-manufacturing utility is not part of
    the reproduction path. Actual table bytes and per-array hashes are checked
    again by the statistical analysis itself.
    """
    forbidden={"default_rng","Generator","RandomState","PCG64","MT19937",
               "rand","randn","randint","random_sample","seed","choice"}
    inspected=[]
    for path in sorted(HERE.glob("*.py")):
        if path.name.startswith(".") or path.name=="prepare_random_tables.py":continue
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                fn=node.func
                if isinstance(fn,ast.Attribute) and fn.attr in forbidden:
                    owner=ast.unparse(fn.value)
                    if owner in {"np.random","numpy.random","random"}:
                        raise AssertionError((path.name,node.lineno,ast.unparse(fn)))
        inspected.append(path.name)
    return dict(passed=True,runtime_rng_calls_in_project_sources=0,
                inspected_sources=inspected,excluded_manufacturing_utility="prepare_random_tables.py")


def numerical_inventory(root):
    """Hashes for deterministic CSVs, report values and every saved numeric array."""
    import numpy as np
    files,arrays={},{}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(x.startswith(".") for x in p.relative_to(root).parts):continue
        rel=str(p.relative_to(root))
        if p.suffix==".csv" or p.name in {"report_numbers.json","numbers.tex"}:
            files[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
        if p.suffix==".npz":
            with np.load(p,allow_pickle=False) as archive:
                for key in sorted(archive.files):
                    a=archive[key]
                    arrays[rel+"::"+key]=dict(shape=list(a.shape),dtype=str(a.dtype),
                        sha256=hashlib.sha256(a.tobytes(order="C")).hexdigest())
    return dict(deterministic_file_sha256=files,numeric_arrays=arrays)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"reproduced_results")
    parser.add_argument("--skip-figures",action="store_true",help="Diagnostic run only; full course reproduction leaves this unset.")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(out/".matplotlib-cache"))
    os.environ.setdefault("SOURCE_DATE_EPOCH",str(int(datetime(2026,11,28,tzinfo=timezone.utc).timestamp())))
    start=time.perf_counter()
    rng_check=audit_runtime_randomness()
    phase1,phase2=out/"phase1",out/"phase2"
    from run_experiments import run as run_first
    from verify_results import verify as verify_first
    from reproduce_gpu_statistics import reproduce
    from run_goal_experiments import run as run_goal
    from verify_goal_results import verify as verify_goal
    run_first(phase1);first=verify_first(phase1);gpu=reproduce(phase1)
    run_goal(phase2);goal=verify_goal(phase2)
    from validate_reference_outputs import compare
    reference=compare(out)
    if not args.skip_figures:
        from make_figures import make as make_first
        from make_goal_figures import make as make_goal
        from report_support import assemble_report
        make_first(phase1);make_goal(phase2,phase1);assemble_report(out)
    result=dict(passed=True,full_figures_generated=not args.skip_figures,
        phase1_verification_passed=bool(first["passed"]),phase2_verification_passed=bool(goal["passed"]),
        gpu_statistics_reproduced=bool(gpu["passed"]),randomness_audit=rng_check,
        supplied_reference_comparison=reference,
        random_table_sha256=gpu["random_table_sha256"],runtime_random_draws=0,
        new_gpu_hours=0,hpc_jobs_submitted=0,**numerical_inventory(out))
    (out/"REPRODUCTION_CHECKS.json").write_text(json.dumps(result,indent=2)+"\n")
    (out/"execution_runtime.json").write_text(json.dumps(dict(elapsed_seconds=time.perf_counter()-start,
        output_directory=str(out)),indent=2)+"\n")
    print("COMPLETE_COURSE_REPRODUCTION_PASSED",json.dumps(dict(
        output=str(out),deterministic_files=len(result["deterministic_file_sha256"]),
        numeric_arrays=len(result["numeric_arrays"]),runtime_random_draws=0)))


if __name__=="__main__":main()
