"""Recompute the seven-page report tables and check all 44 printed numbers."""

import csv
import re
import statistics
from pathlib import Path

ROOT = Path("paper/src")
OUT = Path("tables")


def printed_rows(source, number):
    """Read the reference precision from the published Typst table."""
    block = source.split("#tbl((")[number].split("#tab(")[0]
    return [
        re.findall(r'"([0-9][.0-9 /]*)"', line)
        for line in block.splitlines()[1:]
        if line.strip()
    ]


def records(name):
    """Read the replayed ODE results or the paired diffusion measurements."""
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def checked(audit, table, row, column, value, printed):
    """Format the computed value, keeping any significant trailing zeros."""
    digits = len(printed.partition(".")[2])
    result = f"{value:.{digits}f}"
    audit.append([table, row, column, value, printed, result == printed])
    return result


def endpoint_errors(source, audit):
    """Table 1 uses 128 steps for the first three columns and 256 work units for the last."""
    fixed = records("fixed_steps")
    equal = records("equal_budget")
    methods = (
        ("uniform_euler", "Uniform Euler"),
        ("local_pilot", "Local Euler"),
        ("goal_pilot", "Propagation Euler"),
        ("uniform_heun", "Uniform Heun"),
    )
    rows = []
    for (key, label), ref in zip(methods, printed_rows(source, 1), strict=True):
        row = [label]
        for case, target in zip(
            ("decay_a1", "rate_b9", "logistic_r10"), ref[:3], strict=True
        ):
            (value,) = [
                float(r["endpoint_error"])
                for r in fixed
                if r["case"] == case and r["method"] == key and r["steps"] == "128"
            ]
            row.append(checked(audit, 1, key, case, value, target))
        (value,) = [
            float(r["endpoint_error"])
            for r in equal
            if r["case"] == "rate_b9"
            and r["method"] == key
            and r["budget"] == "256"
            and r["cost_model"] == "rhs_plus_jacobian"
            and r["pilot_steps"] in ("0", "32")
        ]
        row.append(checked(audit, 1, key, "rate_b9_equal_work", value, ref[3]))
        rows.append(row)
    write_csv(
        OUT / "table1_endpoint_errors.csv",
        ["Method", "Decay", "Variable", "Logistic", "Variable, W"],
        rows,
    )


def matched_budgets(source, audit):
    """Table 2 pools the calibration cost across panels but computes each panel's means separately."""
    data = records("paired")
    panels = [(m, p) for m in ("sd15", "sdxl") for p in ("A", "B")]
    methods = ("local_15", "fullcost_local", "propagation_15", "fullcost_propagation")
    rows = []
    for (model, panel), ref in zip(panels, printed_rows(source, 2), strict=True):
        key = f"{model}/{panel}"
        count = len({r["case_id"] for r in data if r["model"] == model})
        k = checked(audit, 2, key, "K", count, ref[0])
        losses, calls = [], []
        for method, target in zip(methods, [ref[1], *ref[3:]], strict=True):
            sample = [
                r
                for r in data
                if r["model"] == model and r["panel"] == panel and r["method"] == method
            ]
            if len(sample) != count // 2:
                raise ValueError(f"Incomplete panel: {key} {method}")
            mean = statistics.mean(float(r["latent_mse"]) for r in sample)
            losses.append(checked(audit, 2, key, method, mean, target))
            if method.startswith("fullcost_"):
                (steps,) = {int(r["nfe"]) for r in sample}
                target_n = ref[2].split(" / ")[len(calls)]
                calls.append(checked(audit, 2, key, method + "_nfe", steps, target_n))
        label = ("SD1.5" if model == "sd15" else "SDXL") + " / " + panel
        rows.append([label, k, losses[0], " / ".join(calls), *losses[1:]])
    write_csv(
        OUT / "table2_matched_budgets.csv",
        ["Panel", "K", "Local 15", "Native n", "Native L", "Prop. 15", "Native P"],
        rows,
    )


def main():
    source = (ROOT / "paper.typ").read_text(encoding="utf-8")
    OUT.mkdir()
    audit = []
    endpoint_errors(source, audit)
    matched_budgets(source, audit)
    write_csv(
        Path("typeset-tables.csv"),
        [
            "table",
            "method_or_panel",
            "column",
            "computed",
            "printed",
            "agrees_at_printed_precision",
        ],
        audit,
    )
    mismatches = [r for r in audit if not r[-1]]
    if len(audit) != 44 or mismatches:
        raise ValueError(f"Checked {len(audit)} cells, disagreements: {mismatches}")
    print("Table entries verified:", len(audit))


if __name__ == "__main__":
    main()
