"""Independent full-resolution image metrics after generation; all outcomes retained."""

import argparse
import os
from pathlib import Path

import numpy as np
from common import ROOT, array_sha, cases, checked_inputs, load_latent, read, sha, write
from ledger import Ledger

DEVICE = os.environ.get("TIME_GRIDS_DEVICE", "cpu")
from run import valid_complete


def load_lpips():
    import inspect

    import lpips
    import torch

    weights = (
        Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/alexnet-owt-7be5be79.pth"
    )
    assert weights.is_file(), "Pinned pretrained AlexNet must already be cached"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    net = (
        lpips.LPIPS(
            net="alex", version="0.1", pretrained=True, pnet_rand=False, eval_mode=True
        )
        .eval()
        .requires_grad_(False)
        .to(DEVICE)
    )
    learned = Path(inspect.getfile(lpips)).parent / "weights/v0.1/alex.pth"
    return net, dict(
        alexnet_sha256=sha(weights),
        lpips_linear_sha256=sha(learned),
        torch=torch.__version__,
        lpips_version="0.1.4",
        input="full resolution RGB uint8 / 127.5 - 1; no resize, crop or mask",
    )


def tensor(image):
    import torch

    return (
        torch.from_numpy(image.copy())
        .permute(2, 0, 1)[None]
        .to(device=DEVICE, dtype=torch.float32)
        / 127.5
        - 1
    )


def technical_lpips(model):
    import torch
    from PIL import Image

    c = cases(model, "technical")[0]
    folder = ROOT / "results" / model / "technical" / c["case_id"]
    rec = read(folder / "complete.json")
    name = next(f for f in rec["files"] if f.endswith("repeat_a.png"))
    image = np.asarray(Image.open(folder / name).convert("RGB"))
    net, info = load_lpips()
    x = tensor(image)
    with torch.inference_mode():
        value = float(net(x, x).item())
    assert abs(value) < 1e-8, value
    write(
        ROOT / f"evidence/technical_lpips_{model}.json",
        dict(
            passed=True,
            weights=info,
            self_distance=value,
            image_sha256=sha(folder / name),
            complete_sha256=sha(folder / "complete.json"),
        ),
    )


def score_one(model, c, net, info, p):
    import torch
    from PIL import Image

    folder = ROOT / "results" / model / "test" / c["case_id"]
    mapping = read(folder / "logical_methods.json")
    methods = mapping["methods"]
    physical = {}
    inputs = {}
    raw = load_latent(c).astype(np.float16)
    for g in sorted({v["grid_id"] for v in methods.values()}):
        f = folder / g
        r = valid_complete(f, p)
        assert r
        assert r["case"] == c and r["runtime_rng_states_unchanged"]
        assert r["calibration_lock_sha256"] == sha(ROOT / "calibration_lock.json")
        assert (
            r["actual_guided_forwards"]
            == r["physical_batched_unet_forwards"]
            == len(r["nodes"])
        )
        csv = f / next(n for n in r["files"] if n.endswith("calls.csv"))
        calls = [int(l.split(",")[1]) for l in csv.read_text().splitlines()[1:]]
        assert calls == r["nodes"]
        assert r["prepared_input_sha256"] == array_sha(raw)
        assert r["first_cfg_input_sha256"] == array_sha(np.concatenate([raw, raw]))
        latent = f / next(n for n in r["files"] if n.endswith("latent.npz"))
        image = f / next(n for n in r["files"] if n.endswith("image.png"))
        with np.load(latent, allow_pickle=False) as z:
            a = z["latent"].astype(np.float64)
        rgb = np.asarray(Image.open(image).convert("RGB"))
        side = p["models"][model]["resolution"]
        assert (
            a.shape == (1, 4, side // 8, side // 8)
            and rgb.shape == (side, side, 3)
            and np.isfinite(a).all()
        )
        physical[g] = (a, rgb, r)
        inputs[str((f / "complete.json").relative_to(ROOT))] = sha(f / "complete.json")
    ref = physical[methods["reference_400"]["grid_id"]]
    ref200 = (
        physical[methods["reference_200"]["grid_id"]]
        if "reference_200" in methods
        else None
    )
    ref_tensor = tensor(ref[1])
    metrics = {}
    for g, (latent, rgb, rec) in physical.items():
        mse = float(np.mean((latent - ref[0]) ** 2))
        rgb_mse = float(
            np.mean(((rgb.astype(np.float64) - ref[1].astype(np.float64)) / 255) ** 2)
        )
        with torch.inference_mode():
            lp = float(net(tensor(rgb), ref_tensor).item())
        assert np.isfinite([mse, rgb_mse, lp]).all() and min(mse, rgb_mse, lp) > -1e-7
        metrics[g] = dict(
            latent_mse=mse,
            rgb_mse=rgb_mse,
            lpips=lp,
            latent_mse200=None
            if ref200 is None
            else float(np.mean((latent - ref200[0]) ** 2)),
            rgb_mse200=None
            if ref200 is None
            else float(
                np.mean(
                    ((rgb.astype(np.float64) - ref200[1].astype(np.float64)) / 255) ** 2
                )
            ),
            safety_flag=rec["safety_flag"],
            all_black=bool(np.max(rgb) == 0),
            generation_seconds=rec["generation_seconds"],
            total_seconds=rec["seconds"],
            png_sha256=next(
                h for n, h in rec["files"].items() if n.endswith("image.png")
            ),
        )
    return dict(
        protocol_sha256=sha(ROOT / "protocol.json"),
        calibration_lock_sha256=sha(ROOT / "calibration_lock.json"),
        model=model,
        case=c,
        weights=info,
        inputs=inputs,
        methods={
            arm: dict(
                grid_id=v["grid_id"], nfe=len(v["nodes"]), **metrics[v["grid_id"]]
            )
            for arm, v in methods.items()
        },
    )


def main():
    p, _ = checked_inputs()
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True, choices=list(p["models"]))
    a.add_argument("--rank", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    args = a.parse_args()
    ledger = Ledger(ROOT, p)
    ledger.start("image_metrics")
    status = "failed"
    try:
        import torch

        assert DEVICE in ("cpu", "cuda")
        net, info = load_lpips()
        pinned = read(ROOT / f"evidence/technical_lpips_{args.model}.json")["weights"]
        assert info == pinned
        rng_cpu = torch.get_rng_state().clone()
        rng_cuda = torch.cuda.get_rng_state().clone() if DEVICE == "cuda" else None
        rows = cases(args.model, "A") + cases(args.model, "B")
        for k, c in enumerate(rows):
            if k % args.shards != args.rank:
                continue
            path = ROOT / "results/metrics" / args.model / (c["case_id"] + ".json")
            if path.exists():
                old = read(path)
                assert old["weights"] == info and old["calibration_lock_sha256"] == sha(
                    ROOT / "calibration_lock.json"
                )
                for f, h in old["inputs"].items():
                    assert sha(ROOT / f) == h
                continue
            ledger.guard()
            result = score_one(args.model, c, net, info, p)
            write(path, result)
            print(
                "SCORED", args.model, c["case_id"], len(result["methods"]), flush=True
            )
        assert torch.equal(rng_cpu, torch.get_rng_state()) and (
            DEVICE == "cpu" or torch.equal(rng_cuda, torch.cuda.get_rng_state())
        )
        status = "complete"
    finally:
        ledger.end(status)


if __name__ == "__main__":
    main()
