"""Full 960-case robustness calculation uses this study’s measured losses.
Extra guided calls allocated uniformly at random to a subset of images lifted
from Native15 to Native17 (SD1.5) or Native25 (SDXL). Exact expected loss
under this specified scheduling rule, not the uniform-NFE baseline.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from analyze import store

D = Path(__file__).resolve().parent
R = Path(os.environ["OLD"])
if "--tables-only" not in sys.argv:
    f = R / "results/paired.csv"
    report = json.loads((R / "results/analysis.json").read_text())
    assert report["complete"] and report["cases"] == 960
    assert hashlib.sha256(f.read_bytes()).hexdigest() == report["paired_csv_sha256"]
    pool = {}
    for row in csv.DictReader(open(f)):
        if row["method"] not in (
            "native_15",
            "propagation_15",
            "fullcost_local",
            "fullcost_propagation",
            "shape_15",
        ):
            continue
        m = row["model"]
        k = (m, row["case_id"])
        r = pool.setdefault(
            k,
            dict(
                model=m,
                case=row["case_id"],
                panel=row["panel"],
                prompt=row["prompt_id"],
            ),
        )
        if row["method"] == "fullcost_local":
            assert int(row["nfe"]) == (17 if m == "sd15" else 25)
        r[row["method"]] = float(row["latent_mse"])
    assert len(pool) == 960 and all(len(r) == 9 for r in pool.values())
    store("original_960.csv", list(pool.values()))
rows = list(csv.DictReader(open("original_960.csv")))
out = []
for m, high in [("sd15", 17), ("sdxl", 25)]:
    data = [r for r in rows if r["model"] == m]
    A = np.array(
        [
            [
                float(r[k])
                for k in (
                    "native_15",
                    "fullcost_local",
                    "propagation_15",
                    "shape_15",
                    "fullcost_propagation",
                )
            ]
            for r in data
        ]
    )
    assert len(A) == (768 if m == "sd15" else 192)
    for K in [30784, 61568, 123136]:
        nup = 61568 // (high - 15)
        assert nup <= K
        ratio = nup / K
        d = (1 - ratio) * A[:, 0] + ratio * A[:, 1] - A[:, 2]
        # Resample captions, not four noise draws independently.
        units = [
            np.array(
                [
                    d[[r["prompt"] == t for r in data]].mean()
                    for t in sorted({r["prompt"] for r in data if r["panel"] == panel})
                ]
            )
            for panel in ("A", "B")
        ]
        assert len(units[0]) == len(units[1]) == len(A) // 8
        rng = np.random.default_rng(20261220)
        B = np.empty(100000)
        for j in range(0, 100000, 1000):
            B[j : j + 1000] = 0.5 * sum(
                u[rng.integers(len(u), size=(1000, len(u)))].mean(axis=1) for u in units
            )
        prop = A[:, 2].mean()
        base = prop + d.mean()
        out.append(
            dict(
                model=m,
                archive_cases=len(A),
                billing_K=K,
                base_nfe=15,
                upgraded_nfe=high,
                upgraded_requests=nup,
                leftover=61568 - nup * (high - 15),
                propagation=prop,
                native_mixed=base,
                gain_pct=100 * d.mean() / base,
                lo95=np.quantile(B, 0.025),
                hi95=np.quantile(B, 0.975),
                historical15=A[:, 3].mean(),
                old_fullcost_native=A[:, 4].mean(),
            )
        )
        print(
            m,
            K,
            round(prop, 5),
            round(base, 5),
            round(d.mean() / base * 100, 2),
            np.quantile(B, [0.025, 0.975]),
        )
store("sensitivity.csv", out)
