"""Generate every report table/value from outputs and assemble portable TeX inputs."""
from pathlib import Path
import json
import shutil

HERE=Path(__file__).resolve().parent


def number(value,digits=3):
    """Format deterministic values as readable TeX, without a TeX package API."""
    s=f"{value:.{digits}g}"
    if "e" in s:
        a,e=s.split("e");return r"\ensuremath{"+a+r"\times10^{"+str(int(e))+"}}"
    return s


def assemble_report(output):
    """Copy the report source, figures and computed tables into output/report/."""
    output=Path(output);dest=output/"report";dest.mkdir(exist_ok=True)
    figures=dest/"figures";figures.mkdir(exist_ok=True)
    numbers=json.loads((output/"phase2/report_numbers.json").read_text())
    gpu=json.loads((output/"phase1/prior_gpu_statistics_reproduction.json").read_text())
    publication=json.loads((HERE/"publication.json").read_text())
    commands=[]
    def macro(name,value):commands.append(chr(92)+"newcommand{"+chr(92)+name+"}{"+str(value)+"}")
    url=publication.get("repository_url")
    if url:
        macro("RepositoryLine",r"\textbf{Public repository:} \url{"+url+"}")
    else:
        macro("RepositoryLine",r"\textbf{Public repository:} publication pending; software archive supplied locally.")
    fixed=numbers["fixed_N128"];budget=numbers["strict_B256"];transfer=numbers["transfer_B256"]
    macro("RateGoalGain",f"{fixed['rate_b9']['goal_improvement_over_local_percent']:.2f}")
    macro("LogisticGoalGain",f"{fixed['logistic_r10']['goal_improvement_over_local_percent']:.2f}")
    macro("RateGoalError",number(fixed["rate_b9"]["goal_pilot"]["endpoint_error"],6))
    macro("RateOracleError",number(fixed["rate_b9"]["goal_oracle"]["endpoint_error"],6))
    macro("TransferMeanGain",f"{100*(1-transfer['20']['frozen_goal']['mean_ratio_to_uniform_euler']):.2f}")
    macro("TransferWorstLoss",f"{100*(transfer['20']['frozen_goal']['worst_per_target_ratio']-1):.2f}")
    macro("TransferMeanAtTwo",f"{100*(1-transfer['2']['frozen_goal']['mean_ratio_to_uniform_euler']):.2f}")
    macro("PathDiscrepancy",number(numbers["verification"]["maximum_path_discrepancy"]))
    macro("MassDiscrepancy",number(numbers["verification"]["maximum_relative_mass_discrepancy"]))
    for name,key in [("FixedCount","fixed_step_trajectories"),("BudgetCount","feasible_budget_trajectories"),
                     ("InfeasibleCount","infeasible_budget_rows"),("TransferCount","transfer_case_runs"),
                     ("BatchCount","transfer_batches"),("CaseCount","case_count")]:macro(name,numbers["summary"][key])
    macro("VerifiedCount",numbers["verification"]["independent_trajectories_checked"])
    table=[r"\begin{tabular}{lrrr}\toprule Method & Decay & Variable rate & Logistic \\\midrule"]
    for method,label in [("uniform_euler","Uniform Euler"),("uniform_heun","Uniform Heun"),
                         ("local_pilot","Local pilot + Euler"),("goal_pilot","Goal pilot + Euler"),
                         ("goal_oracle","Goal oracle (diagnostic)")]:
        table.append(label+" & "+" & ".join(number(fixed[c][method]["endpoint_error"],4) for c in numbers["design_selected_cases"])+r" \\")
    table.append(r"\bottomrule\end{tabular}")
    macro("FixedResultsTable","\n".join(table))
    table=[r"\begin{tabular}{lrrrr}\toprule Method & Steps & Decay & Variable rate & Logistic \\\midrule"]
    for method,label in [("uniform_euler","Uniform Euler"),("uniform_heun","Uniform Heun"),
                         ("local_pilot","Local pilot + Euler"),("goal_pilot","Goal pilot + Euler")]:
        table.append(label+" & "+str(budget["decay_a1"][method]["steps"])+" & "+
                     " & ".join(number(budget[c][method]["error"],4) for c in numbers["design_selected_cases"])+r" \\")
    table.append(r"\bottomrule\end{tabular}");macro("BudgetResultsTable","\n".join(table))
    table=[r"\begin{tabular}{rrrr}\toprule Uses $K$ & Frozen goal mean & Worst target & Heun mean \\\midrule"]
    for k in ["1","2","5","10","20"]:
        t=transfer[k]
        table.append(k+" & "+number(t["frozen_goal"]["mean_ratio_to_uniform_euler"],4)+" & "+
                     number(t["frozen_goal"]["worst_per_target_ratio"],4)+" & "+
                     number(t["uniform_heun"]["mean_ratio_to_uniform_euler"],4)+r" \\")
    table.append(r"\bottomrule\end{tabular}");macro("TransferResultsTable","\n".join(table))
    checks={r["item"]:r["actual"] for r in gpu["checks"]}
    macro("ArchivedCorrelation",f"{checks['LRX default_15_rho_corrector'][0]:.3f}")
    macro("ArchivedReduction",f"{100*checks['LRX paired_relative_maximum_reduction'][0]:.1f}")
    macro("RuntimeDraws",gpu["runtime_random_draws"])
    macro("RandomTableHash",gpu["random_table_sha256"][:16])
    (dest/"numbers.tex").write_text("% Generated from complete result tables by RUNME; do not edit numbers.\n"+"\n".join(commands)+"\n")
    source=HERE/"report/main.tex"
    if source.exists():shutil.copyfile(source,dest/"main.tex")
    for p in (output/"phase2/figures").glob("*.pdf"):
        if not p.name.startswith("."):shutil.copyfile(p,figures/p.name)
    (dest/"README.txt").write_text(
        "All numeric macros/tables are generated by RUNME from the complete result CSVs.\n"
        "Figures are regenerated vector PDFs. Compile main.tex with a normal LaTeX distribution or Tectonic.\n"
        "Report compilation is optional; reproducing numerical results/figures requires only the pinned Python packages.\n"
        "The repository URL is read from publication.json. An absent URL is displayed honestly as publication pending.\n")
    print("REPORT_INPUTS_ASSEMBLED",dest)
    return dest
