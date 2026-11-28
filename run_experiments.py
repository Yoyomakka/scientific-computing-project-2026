"""Deterministic ODE experiments with exact answers and explicit RHS accounting."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import platform
import sys
import time
import numpy as np
import scipy
from scipy.integrate import solve_ivp

from ode_core import (Problem, CountedRHS, integrate, make_pilot, mesh_from_density,
                      oracle_density, local_errors, scalar_probe)

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol_bytes = (HERE / "protocol.json").read_bytes()
    plan = json.loads(protocol_bytes)
    started = time.perf_counter()
    ledger, trajectories, pilot_arrays = {}, {}, {}
    fixed, budget, probes, pilot_rows, references = [], [], [], [], []
    convergence, estimator_orders = {}, []
    methods = plan["fixed_step_methods"]

    def evaluate(problem, grid, integrator, role, measure=False):
        f = CountedRHS(problem, ledger, role)
        y = integrate(f, grid, integrator)
        err = np.abs(y - problem.exact(grid))
        record = dict(endpoint_error=float(err[-1]), trajectory_max_error=float(err.max()),
                      deployment_rhs_calls=f.calls)
        if measure:
            local, calls = local_errors(problem, grid, integrator, ledger)
            record.update(max_local_error=float(local.max()), measurement_rhs_calls=calls)
        else:
            local = None
        return record, y, local

    for name in plan["problems"]:
        problem = Problem(name)
        pilots = {}
        for m in plan["pilot_sensitivity_steps"]:
            pilot = make_pilot(problem, m, ledger, plan["density_floor_relative"])
            pilots[m] = pilot
            for key in ("edges", "values", "coefficients", "density"):
                pilot_arrays[f"{name}__M{m}__{key}"] = pilot[key]
            pilot_rows.append(dict(problem=name, pilot_steps=m, rhs_calls=pilot["construction_rhs_calls"],
                                   pilot_endpoint_error=abs(float(pilot["values"][-1]) - float(problem.exact(1))),
                                   minimum_density=float(pilot["density"].min()),
                                   maximum_density=float(pilot["density"].max())))
        pilot = pilots[plan["main_pilot_steps"]]
        local_edges, local_rho = oracle_density(problem, plan["oracle_density_cells"])
        term_edges, term_rho = oracle_density(problem, plan["oracle_density_cells"], terminal=True)
        for n in plan["steps"]:
            uniform = np.linspace(0.0, 1.0, n + 1)
            grids = dict(euler_uniform=uniform, heun_uniform=uniform,
                         euler_pilot=mesh_from_density(pilot["edges"], pilot["density"], n),
                         euler_oracle_local=mesh_from_density(local_edges, local_rho, n),
                         euler_oracle_terminal=mesh_from_density(term_edges, term_rho, n))
            for method in methods:
                integrator = "heun" if method == "heun_uniform" else "euler"
                metrics, values, local = evaluate(problem, grids[method], integrator,
                                                   "fixed_step_deployment_rhs", measure=True)
                construction = pilot["construction_rhs_calls"] if method == "euler_pilot" else 0
                oracle = "oracle" in method
                row = dict(problem=name, method=method, steps=n,
                           pilot_steps=plan["main_pilot_steps"] if method == "euler_pilot" else 0,
                           **metrics, construction_rhs_calls=construction,
                           total_method_rhs_calls=construction + metrics["deployment_rhs_calls"],
                           uses_exact_solution_for_mesh=oracle,
                           mesh_analytic_samples=plan["oracle_density_cells"] if oracle else 0)
                for uses in plan["amortization_uses"]:
                    row[f"rhs_per_use_K{uses}"] = metrics["deployment_rhs_calls"] + construction / uses
                fixed.append(row)
                key = f"{name}__{method}__N{n}"
                trajectories[key + "__t"] = grids[method]
                trajectories[key + "__y"] = values
                trajectories[key + "__local"] = local

        for total in plan["total_call_budgets"]:
            for method, steps, m in [("euler_uniform", total, 0),
                                     ("heun_uniform", total // 2, 0)] + [
                    ("euler_pilot", total - 2 * m, m)
                    for m in plan["pilot_sensitivity_steps"] if total > 2 * m]:
                if m:
                    p = pilots[m]
                    grid = mesh_from_density(p["edges"], p["density"], steps)
                else:
                    grid = np.linspace(0.0, 1.0, steps + 1)
                metrics, _, _ = evaluate(problem, grid, "heun" if method == "heun_uniform" else "euler",
                                         "budget_deployment_rhs")
                spent = metrics["deployment_rhs_calls"] + 2 * m
                assert spent <= total
                budget.append(dict(problem=name, method=method, call_budget=total, steps=steps,
                                   pilot_steps=m, **metrics, construction_rhs_calls=2 * m,
                                   total_method_rhs_calls=spent, unused_budget=total - spent))

        for t in plan["local_probe_times"]:
            selected = []
            for inv in plan["local_probe_inverse_steps"]:
                row = scalar_probe(problem, float(t), 1.0 / inv, ledger)
                probes.append(row)
                selected.append(row)
            for metric in ("discrepancy", "euler_local_error", "heun_local_error"):
                last = selected[-4:]
                slope = float(np.polyfit(np.log([r["h"] for r in last]),
                                         np.log([r[metric] for r in last]), 1)[0])
                estimator_orders.append(dict(problem=name, time=t, metric=metric,
                                             fitted_order=slope, fit_smallest_h=float(last[-1]["h"])))

        convergence[name] = {}
        for method in methods:
            rows = [r for r in fixed if r["problem"] == name and r["method"] == method][-5:]
            slope = -float(np.polyfit(np.log([r["steps"] for r in rows]),
                                      np.log([r["endpoint_error"] for r in rows]), 1)[0])
            convergence[name][method] = slope

        f = CountedRHS(problem, ledger, "scipy_reference_rhs")
        ref = plan["reference"]
        sol = solve_ivp(f, (0.0, 1.0), [1.0], method=ref["scipy_method"],
                        rtol=ref["rtol"], atol=ref["atol"], dense_output=True)
        assert sol.success and sol.nfev == f.calls
        grid = np.linspace(0.0, 1.0, ref["dense_check_points"])
        discrepancy = np.abs(sol.sol(grid)[0] - problem.exact(grid))
        references.append(dict(problem=name, method=ref["scipy_method"], rtol=ref["rtol"],
                               atol=ref["atol"], rhs_calls=f.calls,
                               checked_points=len(grid), maximum_absolute_error=float(discrepancy.max()),
                               endpoint_error=float(discrepancy[-1])))

    write_csv(output / "fixed_steps.csv", fixed)
    write_csv(output / "equal_total_budget.csv", budget)
    write_csv(output / "local_estimator.csv", probes)
    write_csv(output / "local_orders.csv", estimator_orders)
    write_csv(output / "pilots.csv", pilot_rows)
    write_csv(output / "scipy_reference.csv", references)
    np.savez_compressed(output / "trajectories.npz", **trajectories)
    np.savez_compressed(output / "pilots.npz", **pilot_arrays)
    (output / "protocol_used.json").write_bytes(protocol_bytes)
    summary = dict(
        completed_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         platform=platform.platform()),
        experiments=dict(fixed_step_trajectories=len(fixed), equal_budget_trajectories=len(budget),
                         exact_start_estimator_probes=len(probes), pilots=len(pilot_rows)),
        convergence_orders=convergence, estimator_orders=estimator_orders, scipy_reference=references,
        actual_rhs_call_ledger=ledger, actual_total_rhs_calls=sum(ledger.values()),
        cost_scope="Actual ledger counts each executed RHS evaluation once. Row-level method costs charge a fresh pilot, even where this experiment reused a cached pilot for several comparisons. Exact-solution calculations and mesh algebra are not RHS calls. Oracle results are diagnostic only.",
        random_draws=0, new_gpu_hours=0.0, hpc_jobs_submitted=0,
        experiment_wall_seconds=time.perf_counter() - started,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))
                       if not p.name.startswith(".")},
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(experiments=summary["experiments"], rhs_calls=sum(ledger.values()),
                          convergence_orders=convergence, scipy_reference=references), indent=2))
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "results")
    run(parser.parse_args().output)
