"""Exercise real inference, scheduler replay, decoding and LPIPS before a long run."""

import gc
import sys
import time

import numpy as np
import torch
from common import ROOT, cases, checked_inputs, load_latent, sha, write
from grids import native
from ledger import Ledger
from model import Model
from score import load_lpips, tensor

from run import pilot, suffix


def probe(name):
    p, _ = checked_inputs()
    for f, h in p["source_sha256"].items():
        assert sha(ROOT / f) == h
    case = cases(name, "technical")[0]
    folder = ROOT / "smoke" / name
    folder.mkdir(parents=True, exist_ok=True)
    model = Model(name, p, Ledger(ROOT, p))
    nodes = native(5)
    model.prompt(case["prompt"])
    model.begin(folder / f"calls-{time.time_ns()}.csv")
    x, tape = pilot(model, load_latent(case), nodes)
    y = suffix(model, nodes, 3, tape[3], tape[3]["incoming"].to(model.device))
    assert torch.equal(x, y)
    image, flag = model.decode(x)
    check = model.end()
    assert check["actual_guided_forwards"] == 7
    side = p["models"][name]["resolution"]
    assert image.size == (side, side)
    image.save(folder / "probe.png")
    device = model.device
    del model
    gc.collect()
    net, weights = load_lpips()
    a = tensor(np.array(image.convert("RGB")))
    with torch.inference_mode():
        distance = float(net(a, a).item())
    assert abs(distance) < 1e-8
    write(
        folder / "check.json",
        dict(
            model=name,
            case=case["case_id"],
            device=device,
            guided_calls=7,
            steps=5,
            lpips_self=distance,
            identical_replay=True,
            safety_flag=flag,
            image_sha256=sha(folder / "probe.png"),
            weights=weights,
        ),
    )
    print("Real model smoke test passed", name, device, flush=True)


if __name__ == "__main__":
    probe(sys.argv[1])
