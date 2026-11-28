"""Publication-style static figures from the saved deterministic experiment data."""
from pathlib import Path
import csv
import json
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = dict(euler_uniform="Uniform Euler", heun_uniform="Uniform Heun",
              euler_pilot="Pilot-residual Euler (M=32)",
              euler_oracle_local="Local-error oracle Euler",
              euler_oracle_terminal="Terminal-aware oracle Euler")
COLORS = dict(euler_uniform="#526677", heun_uniform="#7345A0", euler_pilot="#007F86",
              euler_oracle_local="#D08229", euler_oracle_terminal="#BD4352")
PROBLEMS = dict(decay="Exponential decay", variable_rate="Time-varying rate")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def make(output):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fixed = read(output / "fixed_steps.csv")
    budget = read(output / "equal_total_budget.csv")
    probes = read(output / "local_estimator.csv")
    data = np.load(output / "trajectories.npz", allow_pickle=False)
    summary = json.loads((output / "summary.json").read_text())
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .17, "axes.titleweight": "bold",
                         "figure.dpi": 130, "savefig.dpi": 180, "pdf.fonttype": 42})

    def save(fig, name):
        fig.savefig(figures / (name + ".png"), bbox_inches="tight")
        fig.savefig(figures / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(10.6, 7.1), layout="constrained")
    for col, problem in enumerate(PROBLEMS):
        rows = [r for r in probes if r["problem"] == problem and float(r["time"]) == .5]
        h = np.array([float(r["h"]) for r in rows])
        for key, label, color, style in [
            ("euler_local_error", "Exact Euler local error", "#526677", "o-"),
            ("discrepancy", "Euler-Heun discrepancy", "#007F86", "x--"),
            ("heun_local_error", "Exact Heun local error", "#7345A0", "s-")]:
            ax[0, col].loglog(h, [float(r[key]) for r in rows], style, ms=4,
                              color=color, label=label)
        ax[0, col].set(title=PROBLEMS[problem] + ": exact start at t=0.5",
                       xlabel="Single-step width h", ylabel="Absolute local error / discrepancy")
        ax[0, col].legend(fontsize=8, loc="upper left")
        for t in (0, .25, .5, .75):
            rs = [r for r in probes if r["problem"] == problem and float(r["time"]) == t]
            ax[1, col].semilogx([float(r["h"]) for r in rs], [float(r["effectivity"]) for r in rs],
                                "o-", ms=3, label=f"t={t:g}")
        ax[1, col].axhline(1, color="#59656C", lw=1, ls="--")
        ax[1, col].set(xlabel="Single-step width h", ylabel="Discrepancy / exact Euler local error")
        ax[1, col].legend(ncol=2, fontsize=8)
    save(fig, "01_local_estimator")

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0), layout="constrained")
    for col, problem in enumerate(PROBLEMS):
        for method in ("euler_uniform", "heun_uniform", "euler_pilot"):
            rows = [r for r in fixed if r["problem"] == problem and r["method"] == method]
            order = summary["convergence_orders"][problem][method]
            ax[col].loglog([int(r["steps"]) for r in rows], [float(r["endpoint_error"]) for r in rows],
                           "o-", ms=4, color=COLORS[method], label=f"{LABELS[method]}: p={order:.3f}")
        ax[col].set(title=PROBLEMS[problem], xlabel="Integration steps N", ylabel="Absolute endpoint error")
        ax[col].legend(fontsize=8, loc="lower left")
    save(fig, "02_convergence")

    fig, ax = plt.subplots(2, 2, figsize=(10.6, 6.7), layout="constrained")
    for col, problem in enumerate(PROBLEMS):
        for method in ("euler_uniform", "euler_pilot", "euler_oracle_local"):
            prefix = f"{problem}__{method}__N128__"
            t, local = data[prefix + "t"], data[prefix + "local"]
            mids = (t[:-1] + t[1:]) / 2
            ax[0, col].plot(mids, np.diff(t), color=COLORS[method], label=LABELS[method])
            ax[1, col].semilogy(mids, local, color=COLORS[method], label=LABELS[method])
        ax[0, col].set(title=PROBLEMS[problem] + " (N=128)", xlabel="Interval midpoint", ylabel="Deployment step width")
        ax[0, col].legend(fontsize=8)
        ax[1, col].set(xlabel="Interval midpoint", ylabel="Exact-start Euler local error")
    save(fig, "03_mesh_and_local_errors")

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2), layout="constrained")
    for col, problem in enumerate(PROBLEMS):
        for method in ("euler_uniform", "heun_uniform"):
            rows = [r for r in budget if r["problem"] == problem and r["method"] == method]
            ax[col].loglog([int(r["total_method_rhs_calls"]) for r in rows],
                           [float(r["endpoint_error"]) for r in rows], "o-", ms=4,
                           color=COLORS[method], label=LABELS[method])
        for m, color in [(8, "#2F9D74"), (32, "#007F86"), (128, "#D08229")]:
            rows = [r for r in budget if r["problem"] == problem and r["method"] == "euler_pilot" and int(r["pilot_steps"]) == m]
            ax[col].loglog([int(r["total_method_rhs_calls"]) for r in rows],
                           [float(r["endpoint_error"]) for r in rows], "s--", ms=3,
                           color=color, label=f"Pilot Euler, M={m} (2M+N calls)")
        ax[col].set(title=PROBLEMS[problem], xlabel="Total RHS calls, including fresh pilot", ylabel="Absolute endpoint error")
        ax[col].legend(fontsize=7.8, loc="lower left")
    save(fig, "04_equal_cost")

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.7), layout="constrained")
    for col, problem in enumerate(PROBLEMS):
        base = next(float(r["endpoint_error"]) for r in budget
                    if r["problem"] == problem and r["method"] == "euler_uniform" and int(r["call_budget"]) == 256)
        rows = [r for r in budget if r["problem"] == problem and r["method"] == "euler_pilot" and int(r["call_budget"]) == 256]
        x, y = [int(r["pilot_steps"]) for r in rows], [float(r["endpoint_error"]) / base for r in rows]
        ax[col].plot(x, y, "o-", color="#007F86")
        for r, xx, yy in zip(rows, x, y):
            ax[col].annotate(f"N={r['steps']}", (xx, yy), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax[col].axhline(1, color="#526677", ls="--", label="Uniform Euler at same total cost")
        ax[col].set(title=PROBLEMS[problem] + ": budget = 256 calls", xlabel="Pilot steps M (pilot costs 2M)",
                    ylabel="Endpoint error / uniform Euler error", ylim=(min(.8, min(y) * .9), max(y) * 1.12))
        ax[col].legend(fontsize=7.5, loc="upper left")
    save(fig, "05_pilot_sensitivity")

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0), layout="constrained")
    for col, problem in enumerate(PROBLEMS):
        for method in ("euler_uniform", "heun_uniform"):
            rows = [r for r in fixed if r["problem"] == problem and r["method"] == method]
            ax[col].loglog([int(r["deployment_rhs_calls"]) for r in rows], [float(r["endpoint_error"]) for r in rows],
                           "-", color=COLORS[method], label=LABELS[method])
        rows = [r for r in fixed if r["problem"] == problem and r["method"] == "euler_pilot"]
        for uses, style, color in [(1, "--", "#D08229"), (10, "-.", "#007F86"), (100, ":", "#299B71")]:
            ax[col].loglog([float(r[f"rhs_per_use_K{uses}"]) for r in rows], [float(r["endpoint_error"]) for r in rows],
                           style, color=color, label=f"Pilot Euler, K={uses} reuses")
        ax[col].set(title=PROBLEMS[problem], xlabel="RHS calls per use: N + 64/K", ylabel="Absolute endpoint error")
        ax[col].legend(fontsize=8, loc="lower left")
    save(fig, "06_amortization")
    print("FIGURES_WRITTEN", figures)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    make(parser.parse_args().output)
