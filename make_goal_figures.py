"""Static scientific figures and report numbers from the complete frozen sweep."""
from pathlib import Path
import csv
import json
import math
import os
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS={"uniform_euler":"#526677","uniform_heun":"#7345A0","local_pilot":"#007F86",
        "goal_pilot":"#C26B25","fresh_local":"#007F86","fresh_goal":"#C26B25",
        "frozen_local":"#287DB4","frozen_goal":"#BA4162"}
LABELS={"uniform_euler":"Uniform Euler","uniform_heun":"Uniform Heun",
        "local_pilot":"Local pilot","goal_pilot":"Goal pilot",
        "fresh_local":"Fresh local","fresh_goal":"Fresh goal",
        "frozen_local":"Frozen local","frozen_goal":"Frozen goal"}
CASES={"decay_a1":"Decay (a=1)","rate_b9":"Variable rate (b=9)","logistic_r10":"Logistic (r=10)"}


def read(path):
    with Path(path).open(encoding="utf-8") as f:return list(csv.DictReader(f))


def make(output,prior_output=None):
    """Plot all primary comparisons; no pilot or case is promoted post hoc."""
    output=Path(output);figures=output/"figures";figures.mkdir(exist_ok=True)
    fixed=read(output/"fixed_steps.csv");budget=read(output/"equal_budget.csv")
    batches=read(output/"transfer_batches.csv");transfer=read(output/"transfer_cases.csv")
    pilots=np.load(output/"pilots.npz",allow_pickle=False)
    data=np.load(output/"trajectories.npz",allow_pickle=False)
    plan=json.loads((output/"protocol_used.json").read_text())
    from goal_core import Model,ExactProblem
    problems={c["id"]:ExactProblem(c["id"],Model(c["family"],c["parameter"],c["initial"])) for c in plan["cases"]}
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.titleweight":"bold","figure.dpi":130,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.17,
        "savefig.dpi":180,"pdf.fonttype":42,"svg.fonttype":"none"})
    def save(fig,name):
        fig.savefig(figures/(name+".pdf"),bbox_inches="tight")
        fig.savefig(figures/(name+".png"),bbox_inches="tight")
        plt.close(fig)
    def fixed_row(case,method,n=128):
        return next(q for q in fixed if q["case"]==case and q["method"]==method and int(q["steps"])==n)

    numbers={"fixed_N128":{},"strict_B256":{},"transfer_B256":{},"design_selected_cases":list(CASES)}
    fig,axes=plt.subplots(1,2,figsize=(7.0,1.85),layout="constrained")
    x=np.arange(len(CASES));width=.33
    for i,method in enumerate(["local_pilot","goal_pilot"]):
        for ax,metric,title in zip(axes,["max_local_error","endpoint_error"],
                                   ["Maximum exact-start local error","Terminal error"]):
            ratios=[float(fixed_row(c,method)[metric])/float(fixed_row(c,"uniform_euler")[metric]) for c in CASES]
            ax.bar(x+(i-.5)*width,ratios,width,color=COLORS[method],label=LABELS[method])
            ax.axhline(1,color="#777777",lw=.8,ls="--")
            ax.set(xticks=x,xticklabels=[CASES[c] for c in CASES],ylabel="Error / equal-N uniform Euler",title=title)
            ax.tick_params(axis="x",labelsize=8)
    axes[1].legend(fontsize=8)
    save(fig,"01_local_terminal_tradeoff")
    for c in CASES:
        group={m:{k:float(fixed_row(c,m)[k]) for k in ["endpoint_error","max_local_error"]}
               for m in ["uniform_euler","uniform_heun","local_pilot","goal_pilot","goal_oracle"]}
        group["goal_improvement_over_local_percent"]=100*(1-group["goal_pilot"]["endpoint_error"]/group["local_pilot"]["endpoint_error"])
        numbers["fixed_N128"][c]=group

    for cost_model,suffix in [("rhs_plus_jacobian","02_full_cost"),("rhs_only","02b_rhs_only")]:
        fig,axes=plt.subplots(1,3,figsize=(7.0,1.85),layout="constrained")
        for ax,c in zip(axes,CASES):
            for method in ["uniform_euler","uniform_heun","local_pilot","goal_pilot"]:
                selected=[q for q in budget if q["case"]==c and q["method"]==method and q["cost_model"]==cost_model
                          and q["feasible"]=="True" and int(q["pilot_steps"]) in [0,plan["main_pilot_steps"]]]
                ax.loglog([int(q["budget"]) for q in selected],[float(q["endpoint_error"]) for q in selected],
                          "o-",ms=3,color=COLORS[method],label=LABELS[method])
                if cost_model=="rhs_plus_jacobian":
                    match=next(q for q in selected if q["budget"]=="256")
                    numbers["strict_B256"].setdefault(c,{})[method]={"steps":int(match["steps"]),"error":float(match["endpoint_error"])}
            ax.set(title=CASES[c],xlabel="Total budget per solve",ylabel="Absolute terminal error")
        axes[0].legend(fontsize=7.7)
        save(fig,suffix)

    fig,axes=plt.subplots(1,3,figsize=(7.0,1.85),layout="constrained")
    for ax,c in zip(axes,CASES):
        t=np.linspace(0,1,1001)
        ax.semilogy(t,problems[c].propagation(t),color="#526677",label="Exact diagnostic",lw=1.8)
        for m,style,color in [(8,":","#BD4352"),(32,"--","#C26B25"),(128,"-","#007F86")]:
            key=f"{c}__M{m}__";edges=pilots[key+"edges"]
            mids=.5*(edges[:-1]+edges[1:])
            ax.semilogy(mids,pilots[key+"propagation_midpoint"],style,color=color,label=f"Pilot M={m}",lw=1.2)
        ax.set(title=CASES[c],xlabel="Time t",ylabel="Propagation to T=1")
    axes[0].legend(fontsize=7.7)
    save(fig,"03_propagation_estimation")

    # Across the three cyclic offsets each target parameter has identical weight
    # at every K. The second panel exposes any per-target deterioration hidden
    # by a favorable mean of absolute errors.
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.05),layout="constrained")
    methods=["uniform_heun","fresh_local","fresh_goal","frozen_local","frozen_goal"]
    for method in methods:
        means=[];worst=[]
        for k in plan["transfer"]["uses"]:
            match=lambda q:q["method"]==method and int(q["uses"])==k and q["budget_per_target"]=="256"
            selected=[q for q in batches if match(q)]
            baseline=[q for q in batches if q["method"]=="uniform_euler" and int(q["uses"])==k and q["budget_per_target"]=="256"]
            mean=float(np.mean([float(q["mean_endpoint_error"]) for q in selected]))
            base=float(np.mean([float(q["mean_endpoint_error"]) for q in baseline]))
            per_case=[q for q in transfer if match(q)]
            ratios=[]
            for q in per_case:
                b=next(z for z in transfer if z["method"]=="uniform_euler" and z["case"]==q["case"]
                       and z["uses"]==q["uses"] and z["offset"]==q["offset"]
                       and z["target_index"]==q["target_index"] and z["budget_per_target"]==q["budget_per_target"])
                ratios.append(float(q["endpoint_error"])/float(b["endpoint_error"]))
            means.append(mean/base);worst.append(max(ratios))
            numbers["transfer_B256"].setdefault(str(k),{})[method]={"mean_error":mean,
                "mean_ratio_to_uniform_euler":mean/base,"worst_per_target_ratio":max(ratios)}
            numbers["transfer_B256"][str(k)]["uniform_euler_mean_error"]=base
        for ax,ys in zip(axes,[means,worst]):
            ax.plot(plan["transfer"]["uses"],ys,"o-",ms=3,label=LABELS[method],color=COLORS[method])
    for ax,title in zip(axes,["Balanced mean terminal error","Worst target error ratio"]):
        ax.axhline(1,color="#777777",ls="--",lw=.8)
        ax.set(xscale="log",yscale="log",xticks=plan["transfer"]["uses"],
               xticklabels=plan["transfer"]["uses"],xlabel="Uses K per separately charged batch",
               ylabel="Ratio to same-budget uniform Euler",title=title)
    axes[1].set_ylabel("")
    axes[0].legend(fontsize=7.5,ncol=2)
    save(fig,"04_heldout_transfer")

    fig,axes=plt.subplots(1,3,figsize=(7.0,1.85),layout="constrained")
    for ax,c in zip(axes,CASES):
        for method in ["uniform_euler","local_pilot","goal_pilot"]:
            selected=[q for q in fixed if q["case"]==c and q["method"]==method and q["effectivity"]!=""]
            ax.semilogx([int(q["steps"]) for q in selected],[float(q["effectivity"]) for q in selected],
                        "o-",ms=3,label=LABELS[method],color=COLORS[method])
        ax.axhline(1,color="#777777",ls="--",lw=.8)
        ax.set(title=CASES[c],xlabel="Euler deployment steps N",ylabel="Signed prediction / true signed error")
    axes[0].legend(fontsize=7.7)
    save(fig,"05_endpoint_prediction")

    fig,axes=plt.subplots(1,2,figsize=(7.0,1.85),layout="constrained")
    for ax,c in zip(axes,["rate_b9","logistic_r10"]):
        t=np.linspace(0,1,1001);problem=problems[c]
        ax.plot(t,problem.signed_coefficient(t),color="#526677",label="Exact Euler coefficient")
        key=f"{c}__M32__";edges=pilots[key+"edges"]
        ax.stairs(pilots[key+"signed_coefficient"],edges,color="#007F86",label="Pilot discrepancy coefficient")
        ax.axhline(0,color="#777777",lw=.8)
        ax.set(title=CASES[c],xlabel="Time t",ylabel="Signed local coefficient")
    axes[0].legend(fontsize=8)
    save(fig,"05b_signed_coefficients")

    if prior_output is not None:
        make_gpu_figure(Path(prior_output),figures)
    verification=json.loads((output/"verification.json").read_text())
    numbers["verification"]=verification
    numbers["summary"]={k:v for k,v in json.loads((output/"summary.json").read_text()).items()
                        if k not in {"source_sha256","actual_call_ledger"}}
    (output/"report_numbers.json").write_text(json.dumps(numbers,indent=2,allow_nan=False)+"\n")
    print("GOAL_FIGURES_AND_REPORT_NUMBERS_WRITTEN",figures)
    return numbers


def make_gpu_figure(prior_output,figures):
    """Replot all eight archived endpoint contrasts from table-reproduced CIs."""
    result=json.loads((prior_output/"prior_gpu_statistics_reproduction.json").read_text())
    checks={r["item"]:r["actual"] for r in result["checks"]}
    fig,axes=plt.subplots(2,2,figsize=(7.0,4.2),layout="constrained")
    for col,metric in enumerate(["mse","lpips"]):
        for row,study,items,labels in [
            (0,"Calibration replication",[f"half default {metric}",f"half full {metric}"],["Default - RET","Full-calibration - RET"]),
            (1,"Residual tilt",[f"tilt quadratic_lambda_15 {metric}",f"tilt reflected_tilt {metric}"],["Quadratic - tilt","Reflected - tilt"])]:
            ax=axes[row,col]
            values=np.asarray([checks[x] for x in items])
            ax.errorbar(values[:,0],[0,1],xerr=[values[:,0]-values[:,1],values[:,2]-values[:,0]],
                        fmt="o",color="#007F86",capsize=4)
            ax.axvline(0,color="#777777",ls="--",lw=.8)
            ax.set(yticks=[0,1],yticklabels=labels,title=f"{study}: {metric.upper()}",xlabel="Paired mean difference (positive favors RET/tilt)")
            ax.tick_params(axis="y",labelsize=8)
    fig.savefig(figures/"06b_all_archived_gpu_contrasts.pdf",bbox_inches="tight")
    fig.savefig(figures/"06b_all_archived_gpu_contrasts.png",bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.0,1.85),layout="constrained")
    for ax,metric in zip(axes,["mse","lpips"]):
        values=np.asarray([checks[f"half default {metric}"],checks[f"tilt quadratic_lambda_15 {metric}"]])
        ax.errorbar(values[:,0],[0,1],xerr=[values[:,0]-values[:,1],values[:,2]-values[:,0]],
                    fmt="o",color="#007F86",capsize=3)
        ax.axvline(0,color="#777777",ls="--",lw=.8)
        ax.set(yticks=[0,1],yticklabels=["Default - RET\n(replication)","Quadratic - tilt\n(tilt study)"],
               title=metric.upper(),xlabel="Paired mean difference",ylim=(-.55,1.55))
        ax.tick_params(axis="y",labelsize=7.5)
    fig.savefig(figures/"06_archived_gpu_contrasts.pdf",bbox_inches="tight")
    fig.savefig(figures/"06_archived_gpu_contrasts.png",bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"goal_results")
    p.add_argument("--prior-output",type=Path,default=Path(__file__).resolve().parent/"results")
    args=p.parse_args();make(args.output,args.prior_output)
