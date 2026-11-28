"""Execute the frozen deterministic propagation and transfer experiments.

Every numerical CSV is deterministic. Timing/environment data are deliberately
kept in runtime.json so elapsed-time noise cannot masquerade as changed results.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from goal_core import (Model, ExactProblem, Counter, integrate, make_pilot, mesh,
                       oracle_monitor, predicted_endpoint_defect, evaluate)

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    """Write a stable field order, including columns absent in infeasible rows."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def load_problems(plan):
    """Return exact evaluation objects; deployable functions receive .model only."""
    return {c["id"]: ExactProblem(c["id"], Model(c["family"], c["parameter"], c["initial"]))
            for c in plan["cases"]}


def method_cost(method, m, jacobian_price=1):
    """Construction RHS, Jacobians and conservative work units, before deployment."""
    if method in {"local_pilot", "fresh_local", "frozen_local"}:
        return 2*m, 0, 2*m
    if method in {"goal_pilot", "fresh_goal", "frozen_goal"}:
        return 2*m, m+1, 2*m+jacobian_price*(m+1)
    return 0, 0, 0


def local_errors(problem, grid, method, ledger):
    """Exact-start local defects; RHS work is explicitly evaluation-only."""
    exact = problem.exact(grid)
    f = Counter(problem.model.rhs, ledger, "measurement_rhs")
    defects = np.empty(len(grid)-1)
    for i, h in enumerate(np.diff(grid)):
        k1 = f(float(grid[i]), float(exact[i]))
        predicted = exact[i]+h*k1
        if method == "heun":
            k2 = f(float(grid[i+1]), float(predicted))
            predicted = exact[i]+0.5*h*(k1+k2)
        defects[i] = exact[i+1]-predicted
    return defects


def run(output):
    """Generate all fixed-step, budget, propagation and held-out transfer outputs."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    protocol_bytes = (HERE/"protocol_goal.json").read_bytes()
    freeze=json.loads((HERE/"protocol_goal_freeze.json").read_text())
    assert hashlib.sha256(protocol_bytes).hexdigest()==freeze["design_sha256"], "Frozen phase-2 protocol changed"
    plan = json.loads(protocol_bytes); problems = load_problems(plan)
    ledger, arrays, pilot_arrays = {}, {}, {}
    fixed, budgets, pilots, references, adaptive = [], [], [], [], []
    price, m0 = plan["jacobian_price"], plan["main_pilot_steps"]
    floor = plan["density_floor_relative"]

    for case_id, problem in problems.items():
        cache = {}
        for m in plan["pilot_steps"]:
            p = make_pilot(problem.model, m, floor, ledger, True)
            cache[m] = p
            for key in ["edges", "values", "signed_coefficient", "local_density", "jacobian",
                        "log_z_edges", "propagation_midpoint", "goal_density"]:
                pilot_arrays[f"{case_id}__M{m}__{key}"] = p[key]
            mids = 0.5*(p["edges"][:-1]+p["edges"][1:])
            truth = problem.propagation(mids)
            pilots.append(dict(case=case_id, pilot_steps=m, rhs_calls=p["rhs_calls"],
                jacobian_calls=p["jacobian_calls"],
                maximum_relative_propagation_error=float(np.max(np.abs(p["propagation_midpoint"]/truth-1))),
                pilot_endpoint_error=abs(float(p["values"][-1]-problem.exact(1.0))),
                signed_coefficient_sign_changes=int(np.count_nonzero(np.diff(np.sign(p["signed_coefficient"]))))))
        p = cache[m0]
        local_oracle = oracle_monitor(problem, plan["oracle_cells"], False, floor)
        goal_oracle = oracle_monitor(problem, plan["oracle_cells"], True, floor)
        for n in plan["fixed_steps"]:
            uniform = np.linspace(0.0, 1.0, n+1)
            grids = dict(uniform_euler=uniform, uniform_heun=uniform,
                local_pilot=mesh(p["edges"], p["local_density"], n),
                goal_pilot=mesh(p["edges"], p["goal_density"], n),
                local_oracle=mesh(*local_oracle, n), goal_oracle=mesh(*goal_oracle, n))
            for method in plan["methods_fixed"]:
                grid = grids[method]; integrator = "heun" if method == "uniform_heun" else "euler"
                y, calls = integrate(problem.model, grid, integrator, ledger, "fixed_deployment_rhs")
                local = local_errors(problem, grid, integrator, ledger)
                metrics = evaluate(problem, grid, y)
                crhs, cjac, work = method_cost(method, m0, price)
                key = f"{case_id}__{method}__N{n}"
                arrays[key+"__t"], arrays[key+"__y"], arrays[key+"__local"] = grid, y, local
                prediction = ""; effectivity = ""; cancellation = ""
                if integrator == "euler":
                    prediction, terms = predicted_endpoint_defect(p, grid)
                    arrays[key+"__predicted_terms"] = terms
                    if metrics["endpoint_error"] > 1e-14:
                        effectivity = prediction/metrics["signed_endpoint_error"]
                    cancellation = abs(prediction)/max(float(np.sum(np.abs(terms))), np.finfo(float).tiny)
                fixed.append(dict(case=case_id, method=method, steps=n,
                    pilot_steps=m0 if "pilot" in method else 0, trajectory_key=key,
                    **metrics, max_local_error=float(np.max(np.abs(local))),
                    construction_rhs=crhs, construction_jacobian=cjac, deployment_rhs=calls,
                    total_rhs=calls+crhs, total_work=calls+work,
                    diagnostic_oracle="oracle" in method,
                    signed_endpoint_prediction=prediction, effectivity=effectivity,
                    predicted_cancellation_ratio=cancellation))

        for cost_model in plan["cost_models"]:
            for total in plan["total_budgets"]:
                candidates = [("uniform_euler", 0), ("uniform_heun", 0)]
                candidates += [(method, m) for m in plan["pilot_steps"]
                               for method in ["local_pilot", "goal_pilot"]]
                for method, m in candidates:
                    crhs, cjac, work = method_cost(method, m, price)
                    charged_construction = crhs if cost_model == "rhs_only" else work
                    n = (total-charged_construction)//(2 if method == "uniform_heun" else 1)
                    row = dict(case=case_id, method=method, cost_model=cost_model,
                        budget=total, pilot_steps=m, steps=max(0,n), feasible=n > 0,
                        construction_rhs=crhs, construction_jacobian=cjac)
                    if n < 1:
                        budgets.append(row); continue
                    if m:
                        p_budget = cache[m]
                        rho = p_budget["goal_density" if method == "goal_pilot" else "local_density"]
                        grid = mesh(p_budget["edges"], rho, n)
                    else:
                        grid = np.linspace(0.0,1.0,n+1)
                    y, calls = integrate(problem.model, grid, "heun" if method == "uniform_heun" else "euler",
                                         ledger, "budget_deployment_rhs")
                    key = f"budget__{case_id}__{cost_model}__B{total}__{method}__M{m}"
                    arrays[key+"__t"], arrays[key+"__y"] = grid,y
                    charged = calls+charged_construction
                    assert charged <= total
                    row.update(**evaluate(problem,grid,y), deployment_rhs=calls,
                        total_rhs=calls+crhs, total_work=calls+work,
                        charged_cost=charged, unused_budget=total-charged, trajectory_key=key)
                    budgets.append(row)

        ref = plan["reference"]
        f = Counter(problem.model.rhs, ledger, "reference_rhs")
        sol = solve_ivp(f,(0.0,1.0),[problem.model.initial],method=ref["method"],
                        rtol=ref["rtol"],atol=ref["atol"],dense_output=True)
        assert sol.success and sol.nfev == f.calls
        points = np.linspace(0.0,1.0,ref["check_points"])
        maximum = float(np.max(np.abs(sol.sol(points)[0]-problem.exact(points))))
        references.append(dict(case=case_id,method=ref["method"],rhs_calls=f.calls,
            maximum_error=maximum,checked_points=len(points)))
        for tol in plan["adaptive_reference_tolerances"]:
            f = Counter(problem.model.rhs,ledger,"adaptive_reference_rhs")
            sol = solve_ivp(f,(0.0,1.0),[problem.model.initial],method="RK23",rtol=tol,atol=tol*0.01)
            assert sol.success and f.calls == sol.nfev
            adaptive.append(dict(case=case_id,method="RK23",rtol=tol,atol=tol*0.01,
                rhs_calls=f.calls,accepted_steps=len(sol.t)-1,
                endpoint_error=abs(float(sol.y[0,-1]-problem.exact(1.0)))))

    batch_rows, target_rows, transfer_arrays, targets = run_transfer(plan, problems, ledger)
    for name,rows in [("fixed_steps.csv",fixed),("equal_budget.csv",budgets),
                      ("pilot_diagnostics.csv",pilots),("scipy_reference.csv",references),
                      ("adaptive_reference.csv",adaptive),("transfer_batches.csv",batch_rows),
                      ("transfer_cases.csv",target_rows),("transfer_target_table.csv",targets)]:
        write_csv(output/name,rows)
    np.savez_compressed(output/"trajectories.npz",**arrays)
    np.savez_compressed(output/"pilots.npz",**pilot_arrays)
    np.savez_compressed(output/"transfer_trajectories.npz",**transfer_arrays)
    (output/"protocol_used.json").write_bytes(protocol_bytes)
    summary = dict(protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
        case_count=len(problems),fixed_step_trajectories=len(fixed),budget_rows=len(budgets),
        feasible_budget_trajectories=sum(r["feasible"] for r in budgets),
        infeasible_budget_rows=sum(not r["feasible"] for r in budgets),
        transfer_batches=len(batch_rows),transfer_case_runs=len(target_rows),
        primary_cases=plan["primary_cases"],actual_call_ledger=ledger,
        cost_scope="Ledger counts actual executed callback calls. Fixed/budget sweeps reuse cached pilots, while row-level costs charge a fresh pilot. Transfer rebuilds fresh pilots on every target and charges each frozen calibration once per batch. Evaluation and reference calls are separate.",
        random_draws=0,new_gpu_hours=0,hpc_jobs_submitted=0,
        constructor_has_exact_solution_api=hasattr(Model,"exact"),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(HERE.glob("*.py")) if not p.name.startswith(".")})
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    runtime=dict(elapsed_seconds=time.perf_counter()-started,python=sys.version.split()[0],
                 numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform())
    (output/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    print("GOAL_EXPERIMENTS_WRITTEN",json.dumps({k:v for k,v in summary.items()
          if k not in {"source_sha256","actual_call_ledger","cost_scope"}}))
    return summary


def run_transfer(plan, problems, ledger):
    """Actually execute held-out parameter batches with fully charged construction."""
    transfer=plan["transfer"]; m=plan["main_pilot_steps"]
    source=problems[transfer["calibration_case"]]
    heldout=transfer["heldout_cases"]
    assert source.case_id not in heldout
    batches, cases, arrays, target_table = [], [], {}, []
    price=plan["jacobian_price"]; floor=plan["density_floor_relative"]
    for uses in transfer["uses"]:
        for offset in transfer["offsets"]:
            selected=[heldout[(offset+j)%len(heldout)] for j in range(uses)]
            for j,case_id in enumerate(selected):
                target_table.append(dict(uses=uses,offset=offset,target_index=j,case=case_id))
            for per_target in transfer["budget_per_target"]:
                total=uses*per_target
                for method in transfer["methods"]:
                    frozen=method.startswith("frozen_"); fresh=method.startswith("fresh_")
                    goal=method.endswith("goal")
                    single_rhs,single_jac,single_work=method_cost(method,m,price)
                    multiplier=uses if fresh else 1
                    construction_rhs=single_rhs*multiplier
                    construction_jac=single_jac*multiplier
                    construction_work=single_work*multiplier
                    n=(total-construction_work)//uses
                    if method=="uniform_heun":n=per_target//2
                    assert n > 0
                    frozen_pilot=None
                    if frozen:
                        frozen_pilot=make_pilot(source.model,m,floor,ledger,goal)
                    batch_id=f"K{uses}__O{offset}__B{per_target}__{method}"
                    errors=[]; actual_deployment=0
                    for j,case_id in enumerate(selected):
                        problem=problems[case_id]
                        p=frozen_pilot
                        if fresh:p=make_pilot(problem.model,m,floor,ledger,goal)
                        if p is None:grid=np.linspace(0.0,1.0,n+1)
                        else:grid=mesh(p["edges"],p["goal_density" if goal else "local_density"],n)
                        y,calls=integrate(problem.model,grid,"heun" if method=="uniform_heun" else "euler",
                                          ledger,"transfer_deployment_rhs")
                        actual_deployment+=calls; metrics=evaluate(problem,grid,y)
                        errors.append(metrics["endpoint_error"])
                        key=batch_id+f"__target{j}"
                        arrays[key+"__t"],arrays[key+"__y"]=grid,y
                        cases.append(dict(batch_id=batch_id,method=method,uses=uses,offset=offset,
                            budget_per_target=per_target,target_index=j,case=case_id,
                            calibration_case=source.case_id if frozen else case_id if fresh else "none",
                            steps=n,trajectory_key=key,**metrics))
                    spent=construction_work+actual_deployment
                    assert spent<=total
                    batches.append(dict(batch_id=batch_id,method=method,uses=uses,offset=offset,
                        budget_per_target=per_target,total_budget=total,steps_per_target=n,
                        construction_rhs=construction_rhs,construction_jacobian=construction_jac,
                        deployment_rhs=actual_deployment,total_rhs=construction_rhs+actual_deployment,
                        total_work=spent,unused_budget=total-spent,
                        mean_endpoint_error=float(math.fsum(errors)/len(errors)),
                        worst_endpoint_error=max(errors),
                        calibration_case=source.case_id if frozen else "per_target" if fresh else "none"))
    return batches,cases,arrays,target_table


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"goal_results")
    run(parser.parse_args().output)
