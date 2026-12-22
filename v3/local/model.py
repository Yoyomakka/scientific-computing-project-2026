"""Explicit-table deterministic CFG. No runtime Gaussian or index sampling."""

import importlib.metadata
import inspect
import os
import time
from pathlib import Path

import diffusers
import numpy as np
import torch
from common import array_sha, sha


def rms(x):
    a = (
        x.detach().double().cpu().numpy()
        if torch.is_tensor(x)
        else np.asarray(x, dtype=np.float64)
    )
    return float(np.sqrt(np.mean(a * a)))


class Model:
    def __init__(self, name, p, ledger):
        self.name = name
        self.p = p
        self.ledger = ledger
        self.count = 0
        self.journal = None
        self.journal_count = 0
        self.first_input_sha = None
        self.device = os.environ["TIME_GRIDS_DEVICE"]
        assert self.device in ("cuda", "cpu")
        torch.set_num_threads(4)
        if self.device == "cuda":
            torch.cuda.set_device(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        spec = p["models"][name]
        model_path = (
            Path(os.environ["HUGGINGFACE_HUB_CACHE"])
            / ("models--" + spec["id"].replace("/", "--"))
            / "snapshots"
            / spec["revision"]
        )
        from common import write

        assets = {
            str(f.relative_to(model_path)): dict(bytes=f.stat().st_size, sha256=sha(f))
            for f in sorted(model_path.rglob("*"))
            if f.is_file() and not f.name.startswith("._")
        }
        write(
            ledger.root / f"evidence/assets_{name}_{ledger.worker}.json",
            dict(
                model_id=spec["id"],
                revision=spec["revision"],
                files=assets,
                dependencies={
                    d.metadata["Name"]: d.version
                    for d in importlib.metadata.distributions()
                    if d.metadata["Name"]
                },
            ),
        )
        extra = {}
        if name == "sdxl":
            vae_path = Path(p["runtime"]["sdxl_vae_path"])
            for f, h in p["runtime"]["sdxl_vae_sha256"].items():
                assert sha(vae_path / f) == h, f
            extra["vae"] = diffusers.AutoencoderKL.from_pretrained(
                str(vae_path),
                local_files_only=True,
                torch_dtype=torch.float32,
                use_safetensors=True,
            )
            extra["add_watermarker"] = False
        cls = (
            diffusers.StableDiffusionPipeline
            if name == "sd15"
            else diffusers.StableDiffusionXLPipeline
        )
        self.pipe = cls.from_pretrained(
            str(model_path),
            local_files_only=True,
            torch_dtype=torch.float32,
            use_safetensors=True,
            **extra,
        )
        from scheduler import CONFIG

        for k in (
            "num_train_timesteps",
            "beta_start",
            "beta_end",
            "beta_schedule",
            "prediction_type",
        ):
            assert self.pipe.scheduler.config[k] == CONFIG[k], k
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.unet.eval().requires_grad_(False)
        if self.device == "cuda":
            self.pipe.unet.to(device=self.device, dtype=torch.float16)
        else:
            # Round one layer at a time to limit peak host memory.
            with torch.no_grad():
                for par in self.pipe.unet.parameters():
                    par.copy_(par.half().float())
        if self.device == "cpu":
            # Use the same rounding convention as the endpoint-only CPU study.
            self.pipe.unet.to(memory_format=torch.channels_last)
        self.pipe.unet.set_attn_processor(
            diffusers.models.attention_processor.AttnProcessor2_0()
        )
        self.physical_count = 0
        self.physical_first_sha = None

        def audit_forward(module, args, kwargs):
            sample = args[0] if args else kwargs["sample"]
            assert sample.shape[0] == 2
            if self.physical_first_sha is None:
                self.physical_first_sha = array_sha(
                    sample.detach().half().cpu().numpy()
                )
            self.physical_count += 1

        self.forward_hook = self.pipe.unet.register_forward_pre_hook(
            audit_forward, with_kwargs=True
        )
        self.pipe.vae.eval().requires_grad_(False).to(
            device=self.device, dtype=torch.float32
        )
        if name == "sdxl":
            self.pipe.vae.enable_tiling()
        self.cache = {}
        self.last_guard = time.monotonic()
        from diffusers import UniPCMultistepScheduler

        scheduler_file = inspect.getfile(UniPCMultistepScheduler)
        assert sha(scheduler_file) == p["runtime"]["scheduler_sha256"]
        self.info = dict(
            model=name,
            model_revision=spec["revision"],
            device=self.device,
            gpu=torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            uuid=str(torch.cuda.get_device_properties(0).uuid)
            if self.device == "cuda"
            else None,
            scheduler_sha256=sha(scheduler_file),
            versions={
                k: importlib.metadata.version(k) for k in p["runtime"]["versions"]
            },
            unet_dtype="float16"
            if self.device == "cuda"
            else "float32 with float16-rounded weights, input and output",
            vae_dtype="float32",
            attention=p["runtime"]["attention"],
            cfg="batched unconditional+conditional, guidance 7.5",
            vae_tiling=name == "sdxl",
        )
        assert self.info["versions"] == p["runtime"]["versions"]
        print("MODEL_READY", self.info, flush=True)

    @torch.inference_mode()
    def prompt(self, text):
        if text not in self.cache:
            vals = self.pipe.encode_prompt(
                text,
                device=torch.device("cpu"),
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=None,
            )
            self.cache[text] = [v.detach().cpu() for v in vals]
        vals = [v.to(device=self.device, dtype=torch.float16) for v in self.cache[text]]
        if self.device == "cpu":
            vals = [v.float() for v in vals]
        if self.name == "sd15":
            pe, ne = vals
            self.kwargs = dict(
                encoder_hidden_states=torch.cat([ne, pe]), return_dict=False
            )
        else:
            pe, ne, pp, npool = vals
            side = self.p["models"][self.name]["resolution"]
            ids = torch.tensor(
                [[side, side, 0, 0, side, side]],
                device=self.device,
                dtype=torch.float16,
            ).repeat(2, 1)
            self.kwargs = dict(
                encoder_hidden_states=torch.cat([ne, pe]),
                added_cond_kwargs=dict(
                    text_embeds=torch.cat([npool, pp]), time_ids=ids.to(pe.dtype)
                ),
                return_dict=False,
            )

    def initial(self, raw):
        x = torch.from_numpy(raw).to(device=self.device, dtype=torch.float16)
        assert array_sha(x.cpu().numpy()) == array_sha(raw.astype(np.float16))
        return x

    def begin(self, path):
        assert self.journal is None
        self.journal = Path(path).open("x", buffering=8192)
        self.journal.write("forward,timestep,unix_time\n")
        self.journal_count = 0
        self.first_input_sha = None
        self.rng_cpu = torch.get_rng_state().clone()
        self.rng_cuda = (
            torch.cuda.get_rng_state().clone() if self.device == "cuda" else None
        )
        self.start_count = self.count
        self.start_physical_count = self.physical_count
        self.physical_first_sha = None

    def end(self):
        self.journal.flush()
        self.journal.close()
        self.journal = None
        assert torch.equal(self.rng_cpu, torch.get_rng_state()), (
            "CPU RNG used during execution"
        )
        assert self.device == "cpu" or torch.equal(
            self.rng_cuda, torch.cuda.get_rng_state()
        ), "CUDA RNG used during execution"
        assert (
            self.physical_count - self.start_physical_count
            == self.count - self.start_count
        )
        assert self.physical_first_sha == self.first_input_sha
        return dict(
            actual_guided_forwards=self.count - self.start_count,
            first_cfg_input_sha256=self.first_input_sha,
            physical_batched_unet_forwards=self.physical_count
            - self.start_physical_count,
            individual_cfg_branches=2 * (self.count - self.start_count),
            runtime_rng_states_unchanged=True,
        )

    @torch.inference_mode()
    def epsilon(self, x, t):
        if time.monotonic() - self.last_guard > 30:
            self.ledger.guard()
            self.last_guard = time.monotonic()
            if self.journal:
                self.journal.flush()
        both = torch.cat([x, x])
        if self.first_input_sha is None:
            self.first_input_sha = array_sha(both.detach().cpu().numpy())
        ts = torch.tensor(int(t), device=self.device, dtype=torch.int64)
        if self.device == "cpu":
            both = both.float().contiguous(memory_format=torch.channels_last)
        noise = self.pipe.unet(both, ts, **self.kwargs)[0].half()
        self.count += 1
        self.journal_count += 1
        if self.journal:
            self.journal.write(f"{self.journal_count},{int(t)},{time.time():.6f}\n")
        u, c = noise.chunk(2)
        return u + 7.5 * (c - u)

    @torch.inference_mode()
    def decode(self, x):
        image = (
            self.pipe.vae.decode(
                x.float() / self.pipe.vae.config.scaling_factor, return_dict=False
            )[0]
            .float()
            .cpu()
        )
        flags = None
        if self.name == "sd15":
            image, flags = self.pipe.run_safety_checker(
                image, torch.device("cpu"), torch.float32
            )
        normal = [True] if flags is None else [not bool(v) for v in flags]
        pil = self.pipe.image_processor.postprocess(
            image, output_type="pil", do_denormalize=normal
        )[0]
        return pil, None if flags is None else bool(flags[0])
