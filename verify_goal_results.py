"""Independent formula, mass, budget, information-boundary and transfer checks.

Trajectory checks use factored linear recurrences or an independently evaluated
logistic polynomial in long-double precision, rather than the deployed step
functions. No output is accepted solely because a runner reported success.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
import numpy as np


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def truth(case, t):
    """Independent closed forms for the three prespecified problem families."""
    t=np.asarray(t,dtype=np.longdouble); p=np.longdouble(case["parameter"])
    y0=np.longdouble(case["initial"])
    if case["family"]=="decay":return y0*np.exp(-p*t)
    if case["family"]=="variable_rate":return y0*np.exp(-t+p*t**3/3)
    return 1/(1+(1/y0-1)*np.exp(-p*t))


def independent_path(case, t, heun):
    """Closed linear multipliers or logistic polynomial recurrence."""
    t=np.asarray(t,dtype=np.longdouble); h=np.diff(t)
    p=np.longdouble(case["parameter"]); y0=np.longdouble(case["initial"])
    if case["family"] in {"decay","variable_rate"}:
        a0=(-p+np.zeros_like(t[:-1]) if case["family"]=="decay" else -1+p*t[:-1]**2)
        a1=(-p+np.zeros_like(t[1:]) if case["family"]=="decay" else -1+p*t[1:]**2)
        factor=1+h*a0
        if heun:factor=1+h*(a0+a1*(1+h*a0))/2
        return np.r_[y0,y0*np.cumprod(factor)]
    path=np.empty(len(t),dtype=np.longdouble);path[0]=y0
    for i,step in enumerate(h):
        y=path[i]; predicted=(1+p*step)*y-p*step*y*y
        if heun:path[i+1]=y+p*step*(y-y*y+predicted-predicted*predicted)/2
        else:path[i+1]=predicted
    return path


def independent_local(case,t,heun):
    """Exact-start one-step defects, independently in extended precision."""
    t=np.asarray(t,dtype=np.longdouble);h=np.diff(t);y=truth(case,t[:-1])
    p=np.longdouble(case["parameter"])
    if case["family"]=="logistic":
        predicted=(1+p*h)*y-p*h*y*y
        if heun:predicted=y+p*h*(y-y*y+predicted-predicted*predicted)/2
    else:
        a0=(-p+np.zeros_like(h) if case["family"]=="decay" else -1+p*t[:-1]**2)
        factor=1+h*a0
        if heun:
            a1=(-p+np.zeros_like(h) if case["family"]=="decay" else -1+p*t[1:]**2)
            factor=1+h*(a0+a1*(1+h*a0))/2
        predicted=y*factor
    return truth(case,t[1:])-predicted


def mass_error(grid,edges,density):
    """Integrate monitor mass at saved nodes without using the inversion code."""
    prefix=np.r_[0.0,np.cumsum(np.diff(edges)*density)]
    index=np.clip(np.searchsorted(edges,grid,side="right")-1,0,len(density)-1)
    mass=prefix[index]+(grid-edges[index])*density[index]
    desired=float(prefix[-1])/(len(grid)-1)
    return float(np.max(np.abs(np.diff(mass)/desired-1)))


def verify(output):
    output=Path(output);plan=json.loads((output/"protocol_used.json").read_text())
    summary=json.loads((output/"summary.json").read_text())
    assert hashlib.sha256((output/"protocol_used.json").read_bytes()).hexdigest()==summary["protocol_sha256"]
    cases={c["id"]:c for c in plan["cases"]}
    fixed=rows(output/"fixed_steps.csv");budget=rows(output/"equal_budget.csv")
    batches=rows(output/"transfer_batches.csv");transfers=rows(output/"transfer_cases.csv")
    references=rows(output/"scipy_reference.csv");adaptive=rows(output/"adaptive_reference.csv")
    data=np.load(output/"trajectories.npz",allow_pickle=False)
    pilot=np.load(output/"pilots.npz",allow_pickle=False)
    transfer_data=np.load(output/"transfer_trajectories.npz",allow_pickle=False)
    max_path,max_local,max_mass=0.0,0.0,0.0
    checked=0

    def check_path(row, archive, heun):
        nonlocal checked,max_path
        key=row["trajectory_key"];t,y=archive[key+"__t"],archive[key+"__y"]
        assert len(t)==int(row["steps"])+1 and t[0]==0 and t[-1]==1
        assert np.all(np.diff(t)>0) and np.all(np.isfinite(y))
        expected=independent_path(cases[row["case"]],t,heun)
        delta=float(np.max(np.abs(expected-y)));max_path=max(max_path,delta)
        np.testing.assert_allclose(expected,y,rtol=5e-12,atol=3e-13)
        error=float(truth(cases[row["case"]],t[-1])-np.longdouble(y[-1]))
        assert math.isclose(abs(error),float(row["endpoint_error"]),rel_tol=2e-8,abs_tol=3e-13)
        common=np.linspace(0,1,1001)
        common_error=float(np.max(np.abs(truth(cases[row["case"]],common)-np.interp(common,t,y))))
        assert math.isclose(common_error,float(row["common_grid_max_error"]),rel_tol=2e-8,abs_tol=3e-13)
        checked+=1
        return t,y

    for row in fixed:
        heun=row["method"]=="uniform_heun";t,y=check_path(row,data,heun)
        key=row["trajectory_key"]
        direct=independent_local(cases[row["case"]],t,heun)
        max_local=max(max_local,float(np.max(np.abs(direct-data[key+"__local"]))))
        np.testing.assert_allclose(direct,data[key+"__local"],rtol=3e-5,atol=3e-13)
        n=int(row["steps"]);m=int(row["pilot_steps"])
        crhs=2*m;cjac=m+1 if row["method"]=="goal_pilot" else 0
        assert int(row["construction_rhs"])==crhs
        assert int(row["construction_jacobian"])==cjac
        assert int(row["deployment_rhs"])==n*(2 if heun else 1)
        assert int(row["total_work"])==int(row["deployment_rhs"])+crhs+plan["jacobian_price"]*cjac
        if row["method"] in {"local_pilot","goal_pilot"}:
            base=f"{row['case']}__M{m}__"
            rho=pilot[base+("goal_density" if row["method"]=="goal_pilot" else "local_density")]
            max_mass=max(max_mass,mass_error(t,pilot[base+"edges"],rho))

    price=plan["jacobian_price"]
    for row in budget:
        method=row["method"];m=int(row["pilot_steps"]);b=int(row["budget"])
        crhs=2*m;cjac=m+1 if method=="goal_pilot" else 0
        assert int(row["construction_rhs"])==crhs and int(row["construction_jacobian"])==cjac
        c=crhs+(price*cjac if row["cost_model"]=="rhs_plus_jacobian" else 0)
        n=(b-c)//(2 if method=="uniform_heun" else 1)
        assert (row["feasible"]=="True")==bool(n>0)
        if n<1:continue
        assert int(row["steps"])==n
        t,_=check_path(row,data,method=="uniform_heun")
        deploy=n*(2 if method=="uniform_heun" else 1)
        assert int(row["charged_cost"])==deploy+c<=b
        assert int(row["unused_budget"])==b-deploy-c
        if m:
            base=f"{row['case']}__M{m}__"
            rho=pilot[base+("goal_density" if method=="goal_pilot" else "local_density")]
            max_mass=max(max_mass,mass_error(t,pilot[base+"edges"],rho))

    grouped=defaultdict(list)
    tr=plan["transfer"];m=plan["main_pilot_steps"]
    for row in transfers:
        t,_=check_path(row,transfer_data,row["method"]=="uniform_heun")
        grouped[row["batch_id"]].append(row)
        target=tr["heldout_cases"][(int(row["offset"])+int(row["target_index"]))%len(tr["heldout_cases"])]
        assert target==row["case"]
        if row["method"].startswith("frozen_"):
            assert row["calibration_case"]==tr["calibration_case"] not in tr["heldout_cases"]
        if row["method"].startswith(("fresh_","frozen_")):
            pcase=row["calibration_case"];base=f"{pcase}__M{m}__"
            rho=pilot[base+("goal_density" if row["method"].endswith("goal") else "local_density")]
            max_mass=max(max_mass,mass_error(t,pilot[base+"edges"],rho))
    construction_rhs=sum(2*v for v in plan["pilot_steps"])*len(cases)
    construction_jac=sum(v+1 for v in plan["pilot_steps"])*len(cases)
    for row in batches:
        children=grouped[row["batch_id"]];k=int(row["uses"])
        assert len(children)==k
        fresh=row["method"].startswith("fresh_")
        calibrated=row["method"].startswith(("fresh_","frozen_"))
        count=k if fresh else 1 if calibrated else 0
        rhs=2*m*count;jac=(m+1)*count if row["method"].endswith("goal") else 0
        construction_rhs+=rhs;construction_jac+=jac
        assert rhs==int(row["construction_rhs"]) and jac==int(row["construction_jacobian"])
        expected_n=(int(row["total_budget"])-rhs-price*jac)//k
        if row["method"]=="uniform_heun":expected_n=int(row["budget_per_target"])//2
        assert int(row["steps_per_target"])==expected_n
        dep=expected_n*k*(2 if row["method"]=="uniform_heun" else 1)
        assert int(row["deployment_rhs"])==dep
        assert int(row["total_work"])==rhs+price*jac+dep<=int(row["total_budget"])
        errors=[float(v["endpoint_error"]) for v in children]
        assert math.isclose(float(row["mean_endpoint_error"]),math.fsum(errors)/k,abs_tol=2e-14)
        assert float(row["worst_endpoint_error"])==max(errors)

    expected_ledger=dict(construction_rhs=construction_rhs,construction_jacobian=construction_jac,
        fixed_deployment_rhs=sum(int(v["deployment_rhs"]) for v in fixed),
        measurement_rhs=sum(int(v["deployment_rhs"]) for v in fixed),
        budget_deployment_rhs=sum(int(v["deployment_rhs"]) for v in budget if v["feasible"]=="True"),
        transfer_deployment_rhs=sum(int(v["deployment_rhs"]) for v in batches),
        reference_rhs=sum(int(v["rhs_calls"]) for v in references),
        adaptive_reference_rhs=sum(int(v["rhs_calls"]) for v in adaptive))
    assert summary["actual_call_ledger"]==expected_ledger,(summary["actual_call_ledger"],expected_ledger)
    assert max_mass<1e-9,max_mass
    assert max(float(v["maximum_error"]) for v in references)<1e-8
    # Jensen's exact counterexample: any positive sub-unit decay grid is no
    # better at the terminal value than the uniform grid of equal step count.
    for n in plan["fixed_steps"]:
        group=[v for v in fixed if v["case"]=="decay_a1" and int(v["steps"])==n]
        baseline=next(float(v["endpoint_error"]) for v in group if v["method"]=="uniform_euler")
        for v in group:
            if v["method"]!="uniform_heun":assert float(v["endpoint_error"])+1e-12>=baseline

    # A poisoned exact API catches an accidental information leak in a future
    # edit. These additional verifier callbacks have their own explicit ledger.
    from goal_core import Model,make_pilot
    class NoExact(Model):
        def exact(self,*args):raise AssertionError("Exact solution leaked")
        def propagation(self,*args):raise AssertionError("Exact propagation leaked")
    verification_ledger={}
    guarded=NoExact("logistic",5.0,0.05)
    make_pilot(guarded,m,plan["density_floor_relative"],verification_ledger,True)
    assert not hasattr(Model,"exact") and not summary["constructor_has_exact_solution_api"]
    result=dict(passed=True,independent_trajectories_checked=checked,
        fixed_local_defect_checks=len(fixed),budget_rows_checked=len(budget),
        transfer_batches_checked=len(batches),maximum_path_discrepancy=max_path,
        maximum_local_defect_discrepancy=max_local,maximum_relative_mass_discrepancy=max_mass,
        exact_call_ledger_reconciled=True,heldout_calibration_boundary_checked=True,
        constructor_no_exact_solution_test_passed=True,decay_uniform_endpoint_optimality_checked=True,
        extra_verifier_callback_calls=verification_ledger,random_draws=0)
    (output/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print("GOAL_INDEPENDENT_VERIFICATION_PASSED",json.dumps(result))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"goal_results")
    verify(parser.parse_args().output)
