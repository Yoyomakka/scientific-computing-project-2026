"""Endpoint-only follow-up on the local CPU. Same UniPC, times and guidance;
CPU UNet uses fp32 math on weights rounded to fp16; keep fp16 step boundaries and prompts."""

import gc
import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
R = Path(os.environ["OLD"])
sys.path.insert(0, str(R / "src"))
import diffusers
import torch
from common import cases, load_latent, npz, plan, read, sha, write
from diffusers import UniPCMultistepScheduler
from grids import native
from scheduler import make

from run import grid_id

assert not torch.cuda.is_available()
assert (
    sha(inspect.getfile(UniPCMultistepScheduler))
    == plan()["runtime"]["scheduler_sha256"]
)
torch.set_num_interop_threads(1)
nthreads = 8
torch.set_num_threads(nthreads)
assert diffusers.__version__ == "0.38.0" and torch.__version__.split("+")[0] == "2.7.0"
rank = int(os.environ.get("REUSE_RANK", "0"))
total = int(os.environ.get("REUSE_SHARDS", "1"))
assert 0 <= rank < total
spec = read(D / "plan.json")
for f, h in spec["sha"].items():
    assert sha(R / f) == h, f
p = plan()
worker = f"cpu_{rank}"


def halfround(x):
    return x.half().float()


@torch.inference_mode()
def run_model(name):
    m = spec["models"][name]
    units = cases(name, "A") + cases(name, "B")
    chosen = [r for r in units if r["case_id"] in m["ids"]]
    assert [r["case_id"] for r in chosen] == m["ids"]
    todo = dict(
        full=m["full"],
        sparse=m["sparse"],
        **{"native_" + str(n): native(n) for n in [15, 17, 19, 23]},
    )
    out = D / "cpu" / name

    def done(cid, key):
        folder = out / cid / key
        return (folder / "result.json").exists() and read(folder / "result.json")[
            "sha"
        ] == sha(folder / "x.npz")

    ids = [
        i
        for i in range(rank, 48, total)
        if not all(done(chosen[i]["case_id"], k) for k in todo)
    ]
    if not ids:
        return
    mc = p["models"][name]
    location = (
        Path(os.environ["HUGGINGFACE_HUB_CACHE"])
        / ("models--" + mc["id"].replace("/", "--"))
        / "snapshots"
        / mc["revision"]
    )
    opts = dict(
        local_files_only=True, torch_dtype=torch.float32, use_safetensors=True, vae=None
    )
    if name == "sd15":
        cls = diffusers.StableDiffusionPipeline
        # Only numerical latent endpoints are saved; there is no decoding.
        opts.update(
            safety_checker=None, feature_extractor=None, requires_safety_checker=False
        )
    else:
        cls = diffusers.StableDiffusionXLPipeline
        opts["add_watermarker"] = False
    print("LOAD", name, worker, ids, nthreads, time.time())
    pipe = cls.from_pretrained(str(location), **opts)
    pipe.unet.eval().requires_grad_(False)
    pipe.unet.set_attn_processor(
        diffusers.models.attention_processor.AttnProcessor2_0()
    )
    for par in pipe.unet.parameters():
        par.copy_(halfround(par))
    pipe.unet.to(memory_format=torch.channels_last)
    counter = []

    def count(module, args, kwargs):
        assert args[0].shape[0] == 2
        counter.append(int(args[1]))

    hook = pipe.unet.register_forward_pre_hook(count, with_kwargs=True)
    print("READY", name, time.time())
    for i in ids:
        case = chosen[i]
        cid = case["case_id"]
        raw = load_latent(case)
        torch.set_num_threads(4)
        emb = [
            halfround(v)
            for v in pipe.encode_prompt(
                case["prompt"],
                device=torch.device("cpu"),
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=None,
            )
        ]
        torch.set_num_threads(nthreads)
        kw = dict(encoder_hidden_states=torch.cat([emb[1], emb[0]]), return_dict=False)
        if name == "sdxl":
            side = mc["resolution"]
            kw["added_cond_kwargs"] = dict(
                text_embeds=torch.cat([emb[3], emb[2]]),
                time_ids=torch.tensor(
                    [[side, side, 0, 0, side, side]], dtype=torch.float32
                ).repeat(2, 1),
            )

        def old(nodes):
            folder = R / "results" / name / "test" / cid / grid_id(nodes)
            r = read(folder / "complete.json")
            assert r["case"] == case and r["nodes"] == nodes
            assert r["calibration_lock_sha256"] == spec["sha"]["calibration_lock.json"]
            f = next(key for key in r["files"] if key.endswith("/latent.npz"))
            assert sha(folder / f) == r["files"][f]
            return np.load(folder / f)["latent"].astype(np.float64)

        ref = old(native(400))
        for key, grid in todo.items():
            folder = out / cid / key
            folder.mkdir(exist_ok=True, parents=True)
            if done(cid, key):
                continue
            counter.clear()
            start = time.time()
            s = make(grid, device="cpu")
            x = torch.from_numpy(raw).half()
            for step, t in enumerate(grid):
                ts = torch.tensor(t, dtype=torch.int64)
                both = (
                    torch.cat([x, x])
                    .float()
                    .contiguous(memory_format=torch.channels_last)
                )
                pred = pipe.unet(both, ts, **kw)[0].half()
                u, v = pred.chunk(2)
                x = s.step(u + 7.5 * (v - u), ts, x, return_dict=False)[0]
                assert torch.isfinite(x).all()
                if step == 1 and key == "full":
                    print("SPEED", name, cid, (time.time() - start) / 2)
            assert counter == grid
            a = x.contiguous().numpy()
            assert a.shape == ref.shape
            loss = float(np.mean((a.astype("float64") - ref) ** 2))
            drift = (
                float(np.mean((a.astype("float64") - old(grid)) ** 2))
                if key in ("full", "native_15")
                else None
            )
            npz(folder / "x.npz", latent=a)
            write(
                folder / "result.json",
                dict(
                    model=name,
                    case=cid,
                    panel=case["role"],
                    key=key,
                    nodes=grid,
                    mse=loss,
                    worker=worker,
                    seconds=time.time() - start,
                    sha=sha(folder / "x.npz"),
                    actual_guided_forwards=len(counter),
                    reference_drift=drift,
                    noise_sha=case["latent_sha256"],
                    host="local",
                    nthreads=nthreads,
                ),
            )
            print("DONE", name, cid, key, round(time.time() - start, 2))
    hook.remove()


for model in ("sd15", "sdxl"):
    run_model(model)
    gc.collect()
print("FINISHED", worker)
