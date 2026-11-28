"""One-time table manufacture; never called by RUNME or a statistical analysis.

The resulting actual integer tables, not merely their seeds, are distributed.
The default executable analysis reads and verifies these immutable tables.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    """Freeze the exact 100,000 whole-caption resampling indices per old study."""
    directory=HERE/"random_tables";directory.mkdir(exist_ok=True)
    target=directory/"bootstrap_indices.npz"
    if target.exists():raise FileExistsError("Frozen table already exists; it must not be silently replaced.")
    p=lambda name:json.loads((HERE/"prior_gpu"/name).read_text())
    specs={"lrx":(20261130,len(p("lrx_protocol.json")["mechanism_prompts"])),
           "half":(p("half_protocol.json")["bootstrap_seed"],len(p("half_protocol.json")["full_captions"])),
           "tilt":(2026112001,len(p("tilt_protocol.json")["caption_ids"]))}
    arrays={};metadata={}
    for name,(seed,clusters) in specs.items():
        rng=np.random.Generator(np.random.PCG64(seed))
        # Int64 generation matches the historical default-dtype generator exactly;
        # compact storage is a lossless cast, not a different random stream.
        table=np.concatenate([rng.integers(clusters,size=(500,clusters)) for _ in range(200)])
        table=table.astype(np.uint8 if clusters<=256 else np.uint16)
        arrays[name]=table
        metadata[name]=dict(shape=list(table.shape),dtype=str(table.dtype),
            manufacturing_seed=seed,manufacturing_generator="NumPy PCG64, historical int64 draw stream",
            uncompressed_value_sha256=hashlib.sha256(table.tobytes(order="C")).hexdigest(),
            minimum=int(table.min()),maximum=int(table.max()),cluster_count=clusters)
        with (directory/(name+"_first_20_rows.csv")).open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["draw"]+[f"index_{i}" for i in range(clusters)])
            w.writerows([[i,*row.tolist()] for i,row in enumerate(table[:20])])
    np.savez_compressed(target,**arrays)
    manifest=dict(purpose="Actual frozen whole-caption bootstrap index tables; zero runtime RNG calls.",
        draws_per_study=100000,file="bootstrap_indices.npz",bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),tables=metadata,
        interval_rule="Historical percentile intervals with original Bonferroni families; table row order is preserved.",
        provenance="Tables manufactured once from the original seeds and draw order, then supplied as immutable numerical inputs. prepare_random_tables.py is an audit/manufacturing utility and is not invoked during reproduction.")
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (directory/"README.txt").write_text(
        "Fixed numerical random tables / 固定随机数值表\n"
        "bootstrap_indices.npz contains ALL 100,000 bootstrap index rows for each study.\n"
        "These are the actual resampling integers, not just seeds.\n"
        "RUNME verifies their file/value hashes and reads these arrays directly.\n"
        "The CSV files show only the first 20 rows for convenient inspection.\n"
        "No new ODE or transfer experiment uses random inputs.\n"
        "The archived image measurements are fixed data; this package reproduces their statistics, not GPU image generation.\n"
        "Full tables can be loaded with numpy.load('random_tables/bootstrap_indices.npz', allow_pickle=False).\n")
    print("FROZEN_RANDOM_TABLES_WRITTEN",target.stat().st_size,manifest["sha256"])


if __name__=="__main__":main()
