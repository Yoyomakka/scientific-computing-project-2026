"""From newly computed endpoints to the matched, case-level dataset and paired analysis."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
os.chdir(D)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def store(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def mse(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.mean((a.astype("float64") - b.astype("float64")) ** 2))


def native(n):
    return [round(999 * k / n) for k in range(n, 0, -1)]


spec = read("plan.json")


def extract():
    paired = []
    times = []
    calls = 0
    manifests = []
    expected = {
        (r["model"], r["case_id"]): r for r in csv.DictReader(open("frozen/cases.csv"))
    }
    assert len(expected) == 96
    for name, m in spec["models"].items():
        for i, cid in enumerate(m["ids"]):
            with np.load(D / "archive" / name / (cid + ".npz")) as z:
                saved = {k: z[k] for k in z.files}
            ref = saved["reference_400"]
            row = dict(model=name, panel="AB"[i // 24], case=cid)
            checkref = saved.get("reference_200")
            cols = dict(
                full=m["full"],
                sparse=m["sparse"],
                **{"native_" + str(n): native(n) for n in (15, 17, 19, 23)},
            )
            noises = set()
            for arm, grid in cols.items():
                dr = D / "cpu" / name / cid / arm
                e = read(dr / "result.json")
                assert e["nodes"] == grid and e["actual_guided_forwards"] == len(grid)
                assert (e["model"], e["case"], e["panel"], e["key"]) == (
                    name,
                    cid,
                    row["panel"],
                    arm,
                )
                assert sha(dr / "x.npz") == e["sha"]
                noises.add(e["noise_sha"])
                with np.load(dr / "x.npz") as z:
                    x = z["latent"]
                row[arm] = mse(x, ref)
                assert abs(row[arm] - e["mse"]) < 1e-12
                if checkref is not None:
                    row[arm + "_ref200"] = mse(x, checkref)
                else:
                    row[arm + "_ref200"] = ""
                if arm in ("full", "native_15"):
                    old = saved[
                        {"full": "propagation_15", "native_15": "native_15"}[arm]
                    ]
                    row["drift_" + arm] = mse(x, old)
                    assert abs(e["reference_drift"] - row["drift_" + arm]) < 1e-12
                calls += len(grid)
                times.append(e["seconds"])
                manifests.append(e)
            assert len(noises) == 1
            row["noise_sha256"] = noises.pop()
            for arm in [
                "propagation_15",
                "native_15",
                "shape_15",
                "local_15",
                "fullcost_propagation",
                "fullcost_local",
            ]:
                row["archived_" + arm] = mse(saved[arm], ref)
            want = expected[name, cid]
            assert (
                row["noise_sha256"] == want["noise_sha256"]
                and row["panel"] == want["panel"]
            )
            paired.append(row)
    assert len({(r["model"], r["case"]) for r in paired}) == 96
    assert calls == 9984 and len(manifests) == 576
    assert len(list((D / "cpu").glob("*/*/*/result.json"))) == 576
    store("paired.csv", paired)
    report = dict(
        calls=calls,
        trajectories=len(manifests),
        sum_worker_inference_seconds=sum(times),
        hosts=sorted({i["host"] for i in manifests}),
        workers=sorted({i["worker"] for i in manifests}),
    )
    Path("verified.json").write_text(json.dumps(report, indent=2))
    print("Independently verified", calls, len(manifests))


def summarize():
    with open("paired.csv") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 96
    rng = np.random.default_rng(spec["bootstrap_seed"])
    idx = np.hstack(
        [rng.integers(0, 24, (100000, 24)), rng.integers(24, 48, (100000, 24))]
    )
    contrasts = []
    groups = []
    drift = []
    for model, m in spec["models"].items():
        rows = [x for x in data if x["model"] == model]
        assert [x["case"] for x in rows] == m["ids"]
        assert [x["panel"] for x in rows] == ["A"] * 24 + ["B"] * 24

        def col(k):
            return np.array([float(x[k]) if x[k] else np.nan for x in rows])

        for key in ("full", "native_15"):
            old = "archived_" + ("propagation_15" if key == "full" else key)
            drift.append(
                dict(
                    model=model,
                    grid=key,
                    cpu=col(key).mean(),
                    main_backend=col(old).mean(),
                    mean_between_endpoint_mse=col("drift_" + key).mean(),
                    mean_abs_change_in_loss=np.abs(col(key) - col(old)).mean(),
                    max_change=np.abs(col(key) - col(old)).max(),
                )
            )
        for grid, cost, budgets in [
            ("full", 61568, [23, 19, 17, 15]),
            ("sparse", 192, [23, 19, 17, 15]),
        ]:
            for n in budgets:
                k = cost // (n - 15) if n > 15 else 0
                assert k == 0 or k * n == cost + 15 * k
                new = col(grid)
                cmp = col("native_" + str(n))
                delta = cmp - new
                q = np.quantile(delta[idx].mean(1), [0.0025, 0.025, 0.975, 0.9975])
                check = col("native_" + str(n) + "_ref200") - col(grid + "_ref200")
                mode = (
                    "free_pilot_limit"
                    if not k
                    else (
                        "shared_batch"
                        if grid == "sparse" and k <= 48
                        else "cost_scenario"
                    )
                )
                primary = n > 15 and (grid == "full" or n in (19, 23))
                contrasts.append(
                    dict(
                        model=model,
                        grid=grid,
                        calibration=cost,
                        K=k if k else "infinity",
                        kind=mode,
                        native_nfe=n,
                        measured_cases=48,
                        mean_grid=new.mean(),
                        mean_native=cmp.mean(),
                        mean_native_minus_grid=delta.mean(),
                        gain_percent=100 * delta.mean() / cmp.mean(),
                        grid_wins=int((delta > 0).sum()),
                        median_paired_gain=np.median(delta),
                        ci95_low=q[1],
                        ci95_high=q[2],
                        family_lo=q[0] if primary else "",
                        family_hi=q[3] if primary else "",
                        primary=primary,
                        reference200_count=int(np.isfinite(check).sum()),
                        reference200_delta=np.nanmean(check),
                        reference400_same_subset=delta[np.isfinite(check)].mean(),
                    )
                )
                for panel, s in [("A", slice(0, 24)), ("B", slice(24, 48))]:
                    groups.append(
                        dict(
                            model=model,
                            grid=grid,
                            panel=panel,
                            cases=24,
                            native_nfe=n,
                            mean_grid=new[s].mean(),
                            mean_native=cmp[s].mean(),
                            gain_percent=100 * delta[s].mean() / cmp[s].mean(),
                            wins=int((delta[s] > 0).sum()),
                        )
                    )
                print(
                    model,
                    grid,
                    k,
                    n,
                    round(new.mean(), 6),
                    round(cmp.mean(), 6),
                    round(100 * delta.mean() / cmp.mean(), 2),
                    np.round(q[[0, -1]], 5),
                )
    store("contrasts.csv", contrasts)
    store("panels.csv", groups)
    store("backend.csv", drift)


if __name__ == "__main__":
    if "--tables-only" not in sys.argv:
        extract()
    summarize()
