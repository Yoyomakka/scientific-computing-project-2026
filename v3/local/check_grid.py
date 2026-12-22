"""Audit the archived calibration independently of any test predictions."""

import csv
import os
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
R = Path(os.environ["OLD"])
sys.path.insert(0, str(R / "src"))
from common import cases, read, sha, write
from grids import fit

S = read(D / "plan.json")
P = read(R / "protocol.json")
L = read(R / "calibration_lock.json")
lam = np.load(R / "inputs/physical_coordinate.npz")["lambdas"]


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


idx = S["probe"]
nd = P["calibration"]["pilot_nodes"]
mature = list(range(2, 32))
X = lam[np.array(nd[2:])]
out = {}
for model, M in S["models"].items():
    A = []
    calls = 0
    for row in cases(model, "calibration"):
        cid = row["case_id"]
        assert cid not in M["ids"]
        folder = R / "results" / model / "calibration" / cid
        path = folder / "complete.json"
        assert sha(path) == L["calibration_inventory"][str(path.relative_to(R))]
        rec = read(path)

        def fil(name):
            k = next(i for i in rec["files"] if i.endswith("/" + name))
            assert sha(folder / k) == rec["files"][k]
            return folder / k

        with open(fil("calls.csv")) as f:
            ts = [int(r["timestep"]) for r in csv.DictReader(f)]
        assert ts[:32] == nd
        offset = 32
        subset_calls = 32
        for i in mature:
            n = 2 * (32 - i)
            assert ts[offset : offset + n] == nd[i:] * 2
            if i in idx:
                subset_calls += n
            offset += n
        assert offset == 962 and subset_calls == 192
        calls += offset
        with np.load(fil("monitor.npz")) as z:
            coeff = z["coefficient"]
            gamma = z["gamma"]
            assert np.allclose(X, z["coord"])
        A.append(coeff * gamma)
        if cid != M["cal"]:
            continue
        with np.load(fil("pilot_tape.npz")) as tape:
            C = np.array(
                [
                    rms(tape[f"i{i:02d}_delta"]) / (lam[nd[i]] - lam[nd[i - 1]]) ** 3
                    for i in mature
                ]
            )
        ix = np.array(idx) - 2
        with np.load(fil("primary_interventions.npz")) as z:
            endpoints = z["endpoints"][ix].astype(float)
            g = [
                rms(e[0] - e[1]) / (2 * sep) if sep else 1.0
                for e, sep in zip(endpoints, z["actual_half_input_separation"][ix])
            ]
        np.testing.assert_allclose(g, gamma[ix], rtol=2e-12)
        np.testing.assert_allclose(C, coeff, rtol=2e-12)
        sparse = fit(15, lam, X, C * np.interp(X, X[ix], g))
        assert sparse == M["sparse"]
        out[model] = dict(
            one_calibration=cid,
            probe_indices=idx,
            subset_calls=subset_calls,
            probe_gamma=g,
            sparse=sparse,
        )
    assert calls == 61568 and len(A) == 64
    orig = fit(15, lam, X, np.mean(A, axis=0))
    assert orig == M["full"]
    out[model].update(full=orig, calibration_calls=calls)
    print(model, "full and sparse grids verified", flush=True)
write(D / "grid_audit.json", out)
