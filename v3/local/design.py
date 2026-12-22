"""Freeze pairings and grid choices before the new native trials, without reading test losses."""

import os
import sys
from pathlib import Path

import numpy as np

root = Path(os.environ["OLD"])
sys.path.insert(0, str(root / "src"))
import common as c
from grids import fit

D = Path(__file__).resolve().parent
probe = [2, 10, 16, 23, 29]
assert 32 + 2 * sum(32 - i for i in probe) == 192
p = c.plan()
L = c.read(root / "calibration_lock.json")
files = [
    "src/" + n + ".py"
    for n in ("model", "run", "scheduler", "grids", "common", "ledger")
] + [
    "protocol.json",
    "calibration_lock.json",
    "hpc/runtime.sh",
    "inputs/cases.json",
    "inputs/physical_coordinate.npz",
]
plan = dict(
    sha={f: c.sha(root / f) for f in files},
    probe=probe,
    models={},
    bootstrap_seed=20261220,
)
for name in ("sd15", "sdxl"):
    a = c.cases(name, "calibration")[0]
    mr = root / "results" / name / "calibration" / a["case_id"]
    meta = c.read(mr / "complete.json")
    assert (
        c.sha(mr / "complete.json")
        == L["calibration_inventory"][str((mr / "complete.json").relative_to(root))]
    )
    mf = next(n for n in meta["files"] if n.endswith("monitor.npz"))
    assert c.sha(mr / mf) == meta["files"][mf]
    mon = np.load(mr / mf)
    coord = np.load(root / "inputs/physical_coordinate.npz")["lambdas"]
    x = mon["coord"]
    ix = np.array(probe) - 2
    gamma = np.interp(x, x[ix], mon["gamma"][ix])
    small = fit(15, coord, x, mon["coefficient"] * gamma)
    data = []
    for panel in ("A", "B"):
        sub = [r for r in c.cases(name, panel) if r["replicate"] == 0][:24]
        assert len(sub) == 24
        data.extend(sub)
    assert len({r["prompt_id"] for r in data}) == 48 and all(
        r["prompt_id"] != a["prompt_id"] for r in data
    )
    plan["models"][name] = dict(
        ids=[r["case_id"] for r in data],
        cal=a["case_id"],
        sparse=small,
        full=L["grids"][name]["15"]["propagation"],
        native=[19, 23] + ([17] if name == "sdxl" else []),
        core_calls=192,
    )
assert plan["models"]["sd15"]["ids"] == plan["models"]["sdxl"]["ids"]
c.write(D / "plan.json", plan)

# The follow-up must use the same noise as the main run.
import csv

(D / "frozen").mkdir(exist_ok=True)
with (D / "frozen/cases.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["model", "case_id", "panel", "noise_sha256", "prompt"])
    for name, model in plan["models"].items():
        chosen = set(model["ids"])
        for panel in ("A", "B"):
            for row in c.cases(name, panel):
                if row["case_id"] in chosen:
                    writer.writerow(
                        [
                            name,
                            row["case_id"],
                            panel,
                            row["latent_sha256"],
                            row["prompt"],
                        ]
                    )
