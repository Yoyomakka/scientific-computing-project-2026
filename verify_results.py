"""Independent verification by scalar linear-flow formulas, products and invariants."""
from pathlib import Path
import csv
import json
import math
import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def exact_value(name, t):
    return np.exp(-t) if name == "decay" else np.exp(-t + 3 * t**3)


def rate_value(name, t):
    return -np.ones_like(t) if name == "decay" else -1 + 9 * t**2


def verify(output):
    output = Path(output)
    plan = json.loads((output / "protocol_used.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    rows = read_csv(output / "fixed_steps.csv")
    budgets = read_csv(output / "equal_total_budget.csv")
    probes = read_csv(output / "local_estimator.csv")
    pilot_rows = read_csv(output / "pilots.csv")
    references = read_csv(output / "scipy_reference.csv")
    trajectories = np.load(output / "trajectories.npz", allow_pickle=False)
    pilots = np.load(output / "pilots.npz", allow_pickle=False)
    checked = 0
    maximum_path_discrepancy = 0.0
    maximum_local_discrepancy = 0.0
    maximum_mass_discrepancy = 0.0

    for row in rows:
        name, method, n = row["problem"], row["method"], int(row["steps"])
        key = f"{name}__{method}__N{n}"
        t, y, saved_local = [trajectories[key + "__" + k] for k in ("t", "y", "local")]
        h = np.diff(t)
        assert len(t) == n + 1 and t[0] == 0 and t[-1] == 1 and np.all(h > 0)
        a0, a1 = rate_value(name, t[:-1]), rate_value(name, t[1:])
        is_heun = method == "heun_uniform"
        multiplier = 1 + h * a0 if not is_heun else 1 + h / 2 * (a0 + a1 * (1 + h * a0))
        independent_y = np.r_[1.0, np.cumprod(multiplier)]
        discrepancy = float(np.max(np.abs(independent_y - y)))
        maximum_path_discrepancy = max(maximum_path_discrepancy, discrepancy)
        np.testing.assert_allclose(independent_y, y, rtol=3e-12, atol=3e-13)
        target = exact_value(name, t)
        direct_local = np.abs(target[1:] - target[:-1] * multiplier)
        local_discrepancy = float(np.max(np.abs(saved_local - direct_local)))
        maximum_local_discrepancy = max(maximum_local_discrepancy, local_discrepancy)
        np.testing.assert_allclose(saved_local, direct_local, rtol=2e-6, atol=3e-14)
        expected_cost = (2 if is_heun else 1) * n
        assert int(row["deployment_rhs_calls"]) == expected_cost
        assert int(row["measurement_rhs_calls"]) == expected_cost
        construction = 2 * plan["main_pilot_steps"] if method == "euler_pilot" else 0
        assert int(row["construction_rhs_calls"]) == construction
        assert int(row["total_method_rhs_calls"]) == expected_cost + construction
        for uses in plan["amortization_uses"]:
            assert float(row[f"rhs_per_use_K{uses}"]) == expected_cost + construction / uses
        np.testing.assert_allclose(float(row["endpoint_error"]), abs(y[-1] - target[-1]), rtol=0, atol=1e-15)
        np.testing.assert_allclose(float(row["max_local_error"]), saved_local.max(), rtol=0, atol=1e-15)

        if method == "euler_pilot":
            prefix = f"{name}__M{plan['main_pilot_steps']}__"
            edges, rho = pilots[prefix + "edges"], pilots[prefix + "density"]
            # Direct overlap integration is independent of inverse-CDF construction.
            overlaps = np.maximum(0, np.minimum(t[:, None], edges[1:]) - edges[:-1])
            mass = (overlaps * rho).sum(axis=1)
            targets = np.linspace(0, mass[-1], n + 1)
            mass_error = float(np.max(np.abs(mass - targets)) / mass[-1])
            maximum_mass_discrepancy = max(maximum_mass_discrepancy, mass_error)
            assert mass_error < 3e-13

        if name == "decay" and not is_heun:
            # Jensen: positive sub-unit Euler steps with fixed sum have endpoint
            # product maximized by a uniform mesh; all endpoints undershoot exp(-1).
            assert np.all(h < 1)
            optimum = (1 - 1 / n)**n
            assert independent_y[-1] <= optimum + 3e-13
            assert independent_y[-1] < math.exp(-1)
        checked += 1

    for row in budgets:
        n, m = int(row["steps"]), int(row["pilot_steps"])
        deployment = (2 if row["method"] == "heun_uniform" else 1) * n
        assert int(row["deployment_rhs_calls"]) == deployment
        assert int(row["construction_rhs_calls"]) == 2 * m
        assert int(row["total_method_rhs_calls"]) == deployment + 2 * m <= int(row["call_budget"])

    smallest_effectivities = [float(r["effectivity"]) for r in probes
                             if float(r["h"]) == 1 / max(plan["local_probe_inverse_steps"])]
    assert max(abs(v - 1) for v in smallest_effectivities) < 0.03
    for name in plan["problems"]:
        for method, (lo, hi) in {"euler_uniform": (0.9, 1.1), "heun_uniform": (1.8, 2.2)}.items():
            assert lo < summary["convergence_orders"][name][method] < hi
    for row in summary["estimator_orders"]:
        expected = 3 if row["metric"] == "heun_local_error" else 2
        assert abs(row["fitted_order"] - expected) < 0.15
    for row in references:
        scale = max(1, float(exact_value(row["problem"], 1.0)))
        assert float(row["maximum_absolute_error"]) < 1e-8 * scale

    expected_ledger = dict(
        pilot_rhs=sum(int(r["rhs_calls"]) for r in pilot_rows),
        fixed_step_deployment_rhs=sum(int(r["deployment_rhs_calls"]) for r in rows),
        measurement_rhs=sum(int(r["measurement_rhs_calls"]) for r in rows),
        budget_deployment_rhs=sum(int(r["deployment_rhs_calls"]) for r in budgets),
        estimator_probe_rhs=sum(int(r["rhs_calls"]) for r in probes),
        scipy_reference_rhs=sum(int(r["rhs_calls"]) for r in references),
    )
    assert expected_ledger == summary["actual_rhs_call_ledger"]
    assert sum(expected_ledger.values()) == summary["actual_total_rhs_calls"]
    report = dict(passed=True, independent_linear_recurrence_trajectories=checked,
                  budget_rows_checked=len(budgets), maximum_trajectory_absolute_difference=maximum_path_discrepancy,
                  maximum_local_error_absolute_difference=maximum_local_discrepancy,
                  maximum_relative_mesh_mass_discrepancy=maximum_mass_discrepancy,
                  largest_small_h_effectivity_deviation=max(abs(v - 1) for v in smallest_effectivities),
                  expected_euler_and_heun_orders_verified=True,
                  decay_uniform_endpoint_optimality_verified=True,
                  exact_rhs_ledger_reconciled=True, actual_total_rhs_calls=sum(expected_ledger.values()),
                  scipy_references_checked=True, extra_rhs_calls_for_verifier=0)
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("INDEPENDENT_VERIFICATION_PASSED", json.dumps(report))
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    verify(parser.parse_args().output)
