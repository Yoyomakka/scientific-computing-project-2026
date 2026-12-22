"""Local CPU or single-GPU stages, explicit inputs, append-only failed attempts, exact journals."""

import argparse
import hashlib
import time

from common import (
    ROOT,
    array_sha,
    cases,
    checked_inputs,
    load_latent,
    npz,
    read,
    sha,
    write,
)
from ledger import Ledger


def valid_complete(folder, p):
    f = folder / "complete.json"
    if not f.exists():
        return None
    r = read(f)
    assert r["protocol_sha256"] == sha(ROOT / "protocol.json")
    for name, h in r["files"].items():
        assert sha(folder / name) == h, (folder, name)
    return r


def attempt(folder, model, ledger, p, calls_expected):
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"attempt{n:03d}").exists():
        n += 1
    path = folder / f"attempt{n:03d}"
    path.mkdir()
    key = str(path.relative_to(ROOT))
    ledger.reserve(key, calls_expected)
    model.begin(path / "calls.csv")
    return path, key, time.perf_counter()


def complete(folder, path, key, start, model, ledger, **extra):
    import torch

    if model.device == "cuda":
        torch.cuda.synchronize()
    journal = model.end()
    assert journal["actual_guided_forwards"] == extra.pop("expected_calls")
    record = dict(
        protocol_sha256=sha(ROOT / "protocol.json"),
        runtime=model.info,
        **journal,
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated()
        if model.device == "cuda"
        else 0,
        worker=ledger.worker,
        **extra,
    )
    record["files"] = {
        str(f.relative_to(folder)): sha(f)
        for f in sorted(path.rglob("*"))
        if f.is_file() and not f.name.startswith("._")
    }
    write(folder / "complete.json", record)
    ledger.finish(key, journal["actual_guided_forwards"])
    print("COMPLETE", key, journal["actual_guided_forwards"], flush=True)


def trajectory(model, raw, nodes):
    import torch
    from scheduler import make

    s = make(nodes, device=model.device)
    x = model.initial(raw)
    with torch.inference_mode():
        for t in nodes:
            x = s.step(
                model.epsilon(x, t),
                torch.tensor(t, device=model.device),
                x,
                return_dict=False,
            )[0]
    assert torch.isfinite(x).all()
    return x.detach()


def pilot(model, raw, nodes):
    import torch
    from scheduler import make

    s = make(nodes, device=model.device)
    x = model.initial(raw)
    tape = {}
    with torch.inference_mode():
        for i, t in enumerate(nodes):
            if i >= 2:
                r = dict(incoming=x.detach().cpu().clone(), cache=s.snapshot())
            x = s.step(
                model.epsilon(x, t),
                torch.tensor(t, device=model.device),
                x,
                return_dict=False,
            )[0]
            if i >= 2:
                assert s.discrepancy is not None
                r["delta"] = s.discrepancy.detach().cpu().clone()
                tape[i] = r
    assert torch.isfinite(x).all()
    return x.detach(), tape


def suffix(model, nodes, i, rec, x):
    import torch
    from scheduler import make

    s = make(nodes, device=model.device)
    s.restore(rec["cache"], model.device)
    with torch.inference_mode():
        for t in nodes[i:]:
            x = s.step(
                model.epsilon(x, t),
                torch.tensor(t, device=model.device),
                x,
                return_dict=False,
            )[0]
    assert torch.isfinite(x).all()
    return x.detach()


def interventions(model, nodes, tape, amplitude, indices, p):
    import numpy as np
    import torch
    from model import rms

    out = []
    responses = []
    input_scales = []
    center_drifts = []
    zero = []
    for i in indices:
        rec = tape[i]
        x = rec["incoming"].to(model.device)
        d = rec["delta"].to(model.device)
        norm = rms(d)
        scale = amplitude * max(rms(x), p["calibration"]["state_rms_floor"])
        direction = d / norm if norm else torch.zeros_like(d)
        xp = (x.float() + scale * direction).to(x.dtype)
        xm = (x.float() - scale * direction).to(x.dtype)
        separation = rms(xp.float() - xm.float())
        center_drifts.append(rms((xp.float() + xm.float()) / 2 - x.float()))
        ep = suffix(model, nodes, i, rec, xp).cpu().numpy()
        em = suffix(model, nodes, i, rec, xm).cpu().numpy()
        terminal = rms(ep.astype(np.float64) - em.astype(np.float64))
        gamma = (
            terminal / separation
            if separation
            else p["calibration"]["zero_direction_gamma"]
        )
        responses.append(gamma)
        input_scales.append(separation / 2)
        zero.append(norm == 0 or separation == 0)
        out.append(np.stack([ep, em]))
    return dict(
        endpoints=np.stack(out),
        gamma=np.asarray(responses),
        actual_half_input_separation=np.asarray(input_scales),
        input_center_drift=np.asarray(center_drifts),
        zero_direction=np.asarray(zero),
    )


def technical(model, ledger, p):
    import numpy as np
    import torch
    from model import rms
    from scheduler import tape_arrays

    c = cases(model.name, "technical")[0]
    folder = ROOT / "results" / model.name / "technical" / c["case_id"]
    old = valid_complete(folder, p)
    if old:
        return
    path, key, start = attempt(folder, model, ledger, p, 803)
    raw = load_latent(c)
    model.prompt(c["prompt"])
    nd = p["calibration"]["pilot_nodes"]
    indices = p["calibration"]["zero_replay_indices"]
    endpoint, tape = pilot(model, raw, nd)
    replay = []
    for i in indices:
        e = suffix(model, nd, i, tape[i], tape[i]["incoming"].to(model.device))
        equal = torch.equal(e, endpoint)
        replay.append(equal)
        assert equal, ("zero replay differs", model.name, i, rms(e - endpoint))
    inter = interventions(model, nd, tape, 0.02, indices, p)
    from grids import native

    a = trajectory(model, raw, native(15))
    im_a, flag_a = model.decode(a)
    b = trajectory(model, raw, native(15))
    im_b, flag_b = model.decode(b)
    assert (
        torch.equal(a, b)
        and np.array_equal(np.array(im_a), np.array(im_b))
        and flag_a == flag_b
    )
    r200 = trajectory(model, raw, native(200))
    r400 = trajectory(model, raw, native(400))
    im_a.save(path / "repeat_a.png")
    im_b.save(path / "repeat_b.png")
    npz(
        path / "technical.npz",
        endpoint=endpoint.cpu().numpy(),
        repeat=a.cpu().numpy(),
        reference200=r200.cpu().numpy(),
        reference400=r400.cpu().numpy(),
        **inter,
    )
    npz(path / "pilot_tape.npz", **tape_arrays(tape))
    complete(
        folder,
        path,
        key,
        start,
        model,
        ledger,
        expected_calls=803,
        case=c,
        zero_replay_bit_identical=replay,
        trajectory_and_png_replay_bit_identical=True,
        latent_raw_sha256=c["latent_sha256"],
        prepared_input_sha256=array_sha(raw.astype(np.float16)),
        numeric_reference_resolution_rms=rms(r200 - r400),
        safety_flag=flag_a,
    )


def calibrate(model, ledger, p, rank, nshards):
    import numpy as np
    import torch
    from model import rms
    from scheduler import tape_arrays

    td = (
        ROOT
        / "results"
        / model.name
        / "technical"
        / cases(model.name, "technical")[0]["case_id"]
    )
    assert valid_complete(td, p), "Technical stage has not passed"
    nd = p["calibration"]["pilot_nodes"]
    idx = p["calibration"]["mature_indices"]
    coord = np.load(ROOT / "inputs/physical_coordinate.npz")["lambdas"]
    roster = cases(model.name, "calibration")
    for number, c in enumerate(roster):
        if number % nshards != rank:
            continue
        folder = ROOT / "results" / model.name / "calibration" / c["case_id"]
        if valid_complete(folder, p):
            continue
        diagnostic = number in p["calibration"]["sensitivity_case_indices"]
        cost = 962 + (1860 + 47 if diagnostic else 0)
        path, key, start = attempt(folder, model, ledger, p, cost)
        raw = load_latent(c)
        model.prompt(c["prompt"])
        endpoint, tape = pilot(model, raw, nd)
        npz(path / "pilot_tape.npz", **tape_arrays(tape))
        coefficients = [
            rms(tape[i]["delta"]) / (coord[nd[i]] - coord[nd[i - 1]]) ** 3 for i in idx
        ]
        primary = interventions(model, nd, tape, 0.02, idx, p)
        npz(path / "primary_interventions.npz", **primary)
        replay = []
        if diagnostic:
            for amp in p["calibration"]["sensitivity_amplitudes"]:
                result = interventions(model, nd, tape, amp, idx, p)
                npz(path / f"amplitude_{amp:.2f}.npz", **result)
            for i in p["calibration"]["zero_replay_indices"]:
                e = suffix(model, nd, i, tape[i], tape[i]["incoming"].to(model.device))
                equal = torch.equal(e, endpoint)
                replay.append(equal)
                assert equal, ("zero replay failed", c["case_id"], i)
        npz(
            path / "monitor.npz",
            coefficient=np.asarray(coefficients),
            gamma=primary["gamma"],
            coord=coord[np.asarray(nd)[idx]],
            endpoint=endpoint.cpu().numpy(),
        )
        complete(
            folder,
            path,
            key,
            start,
            model,
            ledger,
            expected_calls=cost,
            case=c,
            zero_replay_bit_identical=replay,
            diagnostics=diagnostic,
            zero_directions=int(primary["zero_direction"].sum()),
            latent_raw_sha256=c["latent_sha256"],
            prepared_input_sha256=array_sha(raw.astype(np.float16)),
        )


def methods(model, p, lock):
    from grids import native

    bank = {}
    for n in p["evaluation"]["budgets"]:
        for arm, nodes in read(ROOT / "inputs/static_grids.json")[model][
            str(n)
        ].items():
            bank[f"{arm}_{n}"] = nodes
        for arm in ("local", "propagation"):
            bank[f"{arm}_{n}"] = lock["grids"][model][str(n)][arm]
    bank["reference_400"] = native(400)
    for arm, n in zip(
        ("fullcost_local", "fullcost_propagation"),
        p["models"][model]["full_cost_steps"],
    ):
        bank[arm] = native(n)
    return bank


def grid_id(nodes):
    return "g" + hashlib.sha256(",".join(map(str, nodes)).encode()).hexdigest()[:16]


def sample(model, ledger, p, rank, nshards):
    import numpy as np
    from grids import native

    assert (ROOT / "evidence/calibration_verified.json").exists()
    lock = read(ROOT / "calibration_lock.json")
    lock_sha = sha(ROOT / "calibration_lock.json")
    assert lock_sha == (ROOT / "calibration_lock.sha256").read_text().strip()
    assert lock["protocol_sha256"] == sha(ROOT / "protocol.json")
    all_cases = cases(model.name, "A") + cases(model.name, "B")
    bank = methods(model.name, p, lock)
    reference_subset = (
        p["evaluation"]["reference200_first_captions_per_panel"][model.name] * 4
    )
    panel_positions = {
        c["case_id"]: i
        for panel in ("A", "B")
        for i, c in enumerate(cases(model.name, panel))
    }
    for k, c in enumerate(all_cases):
        if k % nshards != rank:
            continue
        this = dict(bank)
        if panel_positions[c["case_id"]] < reference_subset:
            this["reference_200"] = native(200)
        physical = {grid_id(v): v for v in this.values()}
        case_folder = ROOT / "results" / model.name / "test" / c["case_id"]
        write(
            case_folder / "logical_methods.json",
            dict(
                calibration_lock_sha256=lock_sha,
                methods={
                    arm: dict(grid_id=grid_id(nodes), nodes=nodes)
                    for arm, nodes in this.items()
                },
            ),
        )
        raw = load_latent(c)
        model.prompt(c["prompt"])
        order = sorted(
            physical,
            key=lambda g: hashlib.sha256((c["case_id"] + "/" + g).encode()).hexdigest(),
        )
        for g in order:
            nodes = physical[g]
            folder = case_folder / g
            if valid_complete(folder, p):
                continue
            path, key, start = attempt(folder, model, ledger, p, len(nodes))
            x = trajectory(model, raw, nodes)
            npz(path / "latent.npz", latent=x.cpu().numpy())
            gen_seconds = time.perf_counter() - start
            image, flag = model.decode(x)
            image.save(path / "image.png", compress_level=6)
            complete(
                folder,
                path,
                key,
                start,
                model,
                ledger,
                expected_calls=len(nodes),
                case=c,
                nodes=nodes,
                logical_methods=[a for a, v in this.items() if v == nodes],
                calibration_lock_sha256=lock_sha,
                generation_seconds=gen_seconds,
                safety_flag=flag,
                latent_raw_sha256=c["latent_sha256"],
                prepared_input_sha256=array_sha(raw.astype(np.float16)),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["technical", "calibrate", "sample"])
    parser.add_argument("--model", choices=["sd15", "sdxl"], required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    a = parser.parse_args()
    p, _ = checked_inputs()
    for name, h in p["source_sha256"].items():
        assert sha(ROOT / name) == h, name
    ledger = Ledger(ROOT, p)
    ledger.start(a.stage)
    status = "failed"
    try:
        from model import Model

        model = Model(a.model, p, ledger)
        if a.stage == "technical":
            technical(model, ledger, p)
            del model
            import gc

            gc.collect()
            from score import technical_lpips

            technical_lpips(a.model)
        elif a.stage == "calibrate":
            calibrate(model, ledger, p, a.rank, a.shards)
        else:
            sample(model, ledger, p, a.rank, a.shards)
        status = "complete"
    finally:
        ledger.end(status)


if __name__ == "__main__":
    main()
