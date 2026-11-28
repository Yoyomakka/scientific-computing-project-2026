"""Reproduce archived GPU-study summary statistics using only NumPy and local data."""
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "prior_gpu"


def reproduce(output):
    output = Path(output)
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, item in manifest["files"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == item["sha256"], name
    def read(name):
        return json.loads((DATA / name).read_text())
    def rows(name):
        with (DATA / name).open() as f:
            return list(csv.DictReader(f))
    table_dir = HERE / "random_tables"
    table_manifest = json.loads((table_dir / "manifest.json").read_text())
    table_path = table_dir / table_manifest["file"]
    assert hashlib.sha256(table_path.read_bytes()).hexdigest() == table_manifest["sha256"]
    tables = np.load(table_path, allow_pickle=False)
    def bootstrap(a, table_name, alpha):
        """Read actual fixed numerical indices; no random generator is invoked."""
        index = tables[table_name]
        spec = table_manifest["tables"][table_name]
        assert list(index.shape) == spec["shape"] and index.shape[1] == len(a)
        assert hashlib.sha256(index.tobytes(order="C")).hexdigest() == spec["uncompressed_value_sha256"]
        assert int(index.min()) >= 0 and int(index.max()) < len(a)
        draws = np.concatenate([a[index[start:start+500]].mean(axis=1)
                                for start in range(0, len(index), 500)])
        return np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    checks = []
    def check(label, actual, expected):
        difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        assert np.allclose(actual, expected, rtol=1e-11, atol=1e-13), (label, actual, expected)
        checks.append(dict(item=label, actual=[float(v) for v in actual],
                           maximum_absolute_difference=difference))

    p, per, primary = read("lrx_protocol.json"), read("lrx_per_case.json"), read("lrx_primary.json")
    lookup = {(r["prompt_id"], r["seed"]): r for r in per}
    endpoints = primary["primary_family"]
    a = np.array([[math.fsum(lookup[q["prompt_id"], s][r["endpoint"]] for s in p["seeds"]) / 2
                   for r in endpoints] for q in p["mechanism_prompts"]])
    ci = bootstrap(a, "lrx", .05 / 3)
    for i, r in enumerate(endpoints):
        check("LRX " + r["endpoint"], [a[:, i].mean(), *ci[:, i]], [r["mean"], r["lower"], r["upper"]])

    p, result = read("half_protocol.json"), read("half_results.json")
    lookup = {(int(r["prompt_id"]), int(r["seed"]), r["arm"]): r for r in rows("half_paired.csv")}
    ids = [q["prompt_id"] for q in p["full_captions"]]
    keys = [(arm, e) for arm in ("full", "default") for e in ("mse", "lpips")]
    a = np.array([[np.mean([float(lookup[q, s, arm]["gpu_" + e]) - float(lookup[q, s, "half"]["gpu_" + e])
                            for s in p["seeds"]]) for arm, e in keys] for q in ids])
    ci = bootstrap(a, "half", .05 / 4)
    for i, r in enumerate(result["contrasts"]):
        check("half " + r["comparator"] + " " + r["endpoint"], [a[:, i].mean(), *ci[:, i]],
              [r["comparator_minus_half"], r["lower"], r["upper"]])
    for arm in ("half", "full", "default"):
        for e in ("mse", "lpips"):
            mean = np.mean([float(lookup[q, s, arm]["gpu_" + e]) for q in ids for s in p["seeds"]])
            check("half mean " + arm + " " + e, [mean], [result["means"][arm][e]])

    p, result = read("tilt_protocol.json"), read("tilt_results.json")
    lookup = {(int(r["prompt_id"]), int(r["seed"]), r["method"]): r for r in rows("tilt_paired.csv")}
    keys = [(arm, e) for arm in ("quadratic_lambda_15", "reflected_tilt") for e in ("mse", "lpips")]
    a = np.array([[np.mean([float(lookup[q, s, arm][e]) - float(lookup[q, s, "residual_tilt"][e])
                            for s in p["seeds"]]) for arm, e in keys] for q in p["caption_ids"]])
    ci = bootstrap(a, "tilt", .05 / 4)
    for i, r in enumerate(result["comparisons"]):
        check("tilt " + r["comparator"] + " " + r["endpoint"], [a[:, i].mean(), *ci[:, i]],
              [r["mean"], r["lower"], r["upper"]])
    result = dict(passed=True, numpy_version=np.__version__, adjusted_intervals_reproduced=11,
                  image_arm_means_reproduced=6, model_calls=0, new_gpu_hours=0,
                  scope="CPU inference from archived measurements and per-case summaries. No image regeneration, metric recomputation or raw tensor extraction.",
                  checks=checks, largest_absolute_difference=max(r["maximum_absolute_difference"] for r in checks),
                  runtime_random_draws=0, random_table_sha256=table_manifest["sha256"],
                  random_table_shapes={k: v["shape"] for k, v in table_manifest["tables"].items()})
    output.mkdir(parents=True, exist_ok=True)
    (output / "prior_gpu_statistics_reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PRIOR_GPU_STATISTICS_PASSED", result["largest_absolute_difference"])
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "results")
    reproduce(parser.parse_args().output)
