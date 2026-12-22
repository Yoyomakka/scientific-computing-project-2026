import csv
import os
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
R = Path(os.environ["OLD"])
sys.path.insert(0, str(R / "src"))
from common import npz, read, sha
from grids import native

from run import grid_id

spec = read(D / "plan.json")
for f, h in spec["sha"].items():
    assert sha(R / f) == h
old = {
    (r["model"], r["case_id"], r["method"]): r
    for r in csv.DictReader(open(R / "results/paired.csv"))
}
for name, m in spec["models"].items():
    dest = D / "archive" / name
    dest.mkdir(exist_ok=True, parents=True)
    for cid in m["ids"]:
        panel = old[name, cid, "native_15"]["panel"]
        folder = R / "results" / name / "test" / cid
        methods = read(folder / "logical_methods.json")["methods"]
        arrays = {}
        for k in [
            "reference_400",
            "propagation_15",
            "native_15",
            "shape_15",
            "local_15",
            "fullcost_propagation",
            "fullcost_local",
            "reference_200",
        ]:
            if k == "reference_200" and k not in methods:
                continue
            v = methods[k]
            assert v["grid_id"] == grid_id(v["nodes"])
            f = folder / v["grid_id"]
            meta = read(f / "complete.json")
            assert (
                meta["case"]["case_id"] == cid
                and meta["case"]["role"] == panel
                and meta["actual_guided_forwards"] == len(v["nodes"])
            )
            assert meta["nodes"] == v["nodes"]
            if k == "propagation_15":
                assert m["full"] == meta["nodes"]
            if k.startswith(("native_", "reference_", "fullcost")):
                assert native(len(v["nodes"])) == v["nodes"]
            fp = next(x for x in meta["files"] if x.endswith("/latent.npz"))
            assert sha(f / fp) == meta["files"][fp]
            a = np.load(f / fp)["latent"]
            arrays[k] = a
            if not k.startswith("reference"):
                check = np.mean(
                    (arrays["reference_400"].astype(float) - a.astype(float)) ** 2
                )
                assert abs(check - float(old[name, cid, k]["latent_mse"])) < 1e-12
        npz(dest / (cid + ".npz"), **arrays)
    print(name, len(list(dest.glob("p*.npz"))), flush=True)
