"""Prepare a new study using frozen inputs, never archived predictions."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

import archive_v2 as release

from . import weights

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = HERE / "local"
MODELS = ("sd15", "sdxl")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def call(*argv, cwd=None, env=None):
    print("Running", *(str(a) for a in argv[:3]), flush=True)
    subprocess.run(list(map(str, argv)), cwd=cwd, env=env, check=True)


def unpack(args):
    args.cache.mkdir(exist_ok=True, parents=True)
    manifest = read(ROOT / "RELEASE_MANIFEST.json")
    assert manifest["wrapper_sha256"] == release.sha(release.__file__)
    (item,) = [r for r in manifest["assets"] if r["role"] == "source"]
    archive = release.fetch(item, args.cache)
    dest = args.output / "original"
    if dest.exists():
        release.verify_source(dest)
    else:
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            release.extract_source(archive, Path(tmp) / "source")
            (Path(tmp) / "source").rename(dest)
    return dest / "diffusion"


def make_env(cache):
    req = HERE / "requirements-local.txt"
    folder = cache / ("inference-" + release.sha(req)[:12])
    py = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ready = folder / "installed.json"
    if not ready.exists():
        venv.EnvBuilder(with_pip=True).create(folder)
        call(py, "-m", "pip", "--disable-pip-version-check", "install", "-r", req)
        call(py, "-m", "pip", "check")
        write(ready, {"python": sys.version, "requirements": release.sha(req)})
    return py


def choose_device(python, requested):
    result = subprocess.check_output(
        [
            python,
            "-c",
            "import torch;print('cuda' if torch.cuda.is_available() else 'cpu')",
        ],
        text=True,
    ).strip()
    if requested == "cuda" and result != "cuda":
        raise SystemExit(
            "No CUDA device in the local PyTorch environment. Select --device cpu or auto."
        )
    return result if requested == "auto" else requested


def runtime_env(models, device):
    hf, torch, _ = weights.paths(models)
    env = os.environ.copy()
    for key in ("REUSE_RANK", "REUSE_SHARDS"):
        env.pop(key, None)
    env.update(
        HF_HOME=str(hf),
        HUGGINGFACE_HUB_CACHE=str(hf / "hub"),
        HF_HUB_CACHE=str(hf / "hub"),
        TORCH_HOME=str(torch),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DIFFUSERS_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TIME_GRIDS_DEVICE=device,
    )
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def adapt(source, target, python, device, models):
    """Build a separate device-specific working copy and bind source hashes."""
    parent = read(source / "protocol.json")
    assert (
        release.sha(source / "protocol.json")
        == (source / "protocol.sha256").read_text().strip()
    )
    for name, h in parent["source_sha256"].items():
        assert release.sha(source / name) == h, name
    for folder in ("src", "hpc", "inputs"):
        shutil.copytree(
            source / folder,
            target / folder,
            ignore=shutil.ignore_patterns("._*", "__pycache__"),
        )
    (target / "evidence").mkdir()
    for rel in (
        "RUNME.py",
        "VERIFY_ADAPTER_RUNTIME.py",
        "VERIFY_CALIBRATION_RAW.py",
        "BUILD_RESULTS.py",
        "MODEL_ASSETS.json",
        "evidence/official_coco_val2017.json",
    ):
        shutil.copyfile(source / rel, target / rel)
    for name in ("ledger", "model", "run", "score", "probe"):
        shutil.copyfile(LOCAL / (name + ".py"), target / "src" / (name + ".py"))
    shutil.copyfile(LOCAL / "charts.py", target / "charts.py")
    protocol = read(source / "protocol.json")
    protocol["parent_protocol_sha256"] = release.sha(source / "protocol.json")
    protocol["state"] = (
        "Local single-device study. Fresh predictions. No cross-GPU replay."
    )
    runtime = protocol["runtime"]
    versions = json.loads(
        subprocess.check_output(
            [
                python,
                "-c",
                "import importlib.metadata as m,json,sys;print(json.dumps({k:m.version(k) for k in sys.argv[1:]}))",
                *runtime["versions"],
            ],
            text=True,
        )
    )
    for package, value in versions.items():
        if value.split("+")[0] != runtime["versions"][package].split("+")[0]:
            raise RuntimeError(f"Unexpected dependency {package} {value}")
    runtime.update(
        versions=versions,
        hardware=device,
        sdxl_vae_path=str(weights.paths(models)[2]),
        unet_dtype="float16"
        if device == "cuda"
        else "float32 on float16-rounded weights, inputs and outputs",
    )
    if device == "cpu":
        runtime["attention"] = "CPU SDPA, deterministic algorithms"
    protocol["source_sha256"] = {
        name: release.sha(target / name)
        for name in [
            *parent["source_sha256"],
            "src/probe.py",
            "charts.py",
            "VERIFY_CALIBRATION_RAW.py",
            "VERIFY_ADAPTER_RUNTIME.py",
            "BUILD_RESULTS.py",
        ]
    }
    for key in (
        "calibration",
        "evaluation",
        "models",
        "inference",
        "input_manifest_sha256",
        "expected_guided_forwards",
    ):
        assert protocol[key] == parent[key]
    write(target / "protocol.json", protocol)
    (target / "protocol.sha256").write_text(
        release.sha(target / "protocol.json") + "\n"
    )
    assert (
        not (target / "calibration_lock.json").exists()
        and not (target / "results").exists()
    )


def copy_reuse(out):
    out.mkdir()
    for name in (
        "design",
        "archive_ref",
        "check_grid",
        "reuse_cpu",
        "analyze",
        "sensitivity",
    ):
        shutil.copyfile(LOCAL / (name + ".py"), out / (name + ".py"))


def fresh(args):
    out = args.output
    net = out / "diffusion"
    reuse = out / "grid_reuse"
    source = unpack(args)
    python = make_env(args.cache)
    device = choose_device(python, args.device)
    print("Local device:", device, " | No Slurm jobs.", flush=True)
    env = runtime_env(args.models_dir, device)
    config = dict(
        device=device,
        smoke=args.smoke,
        models_dir=str(args.models_dir),
        parent=release.sha(source / "protocol.json"),
        adapters={
            p.name: release.sha(p)
            for p in sorted(LOCAL.glob("*.py"))
            if not p.name.startswith("._")
        },
    )
    receipt = out / "local_run.json"
    if receipt.exists():
        if read(receipt) != config:
            raise SystemExit(
                "Device, model cache or code changed. Choose another --output."
            )
    else:
        if net.exists() or reuse.exists():
            raise SystemExit(
                "Incomplete preparation. Choose a new --output and reuse the same cache."
            )
        with tempfile.TemporaryDirectory(dir=out) as d:
            stage = Path(d) / "diffusion"
            adapt(source, stage, python, device, args.models_dir)
            copy_reuse(Path(d) / "reuse")
            stage.rename(net)
            (Path(d) / "reuse").rename(reuse)
        write(receipt, config)
    for f, h in read(net / "protocol.json")["source_sha256"].items():
        assert release.sha(net / f) == h, f
    for p in reuse.glob("*.py"):
        if not p.name.startswith("._"):
            assert release.sha(p) == config["adapters"][p.name], p

    def stage(path, *rest):
        call(python, net / path, *rest, cwd=net, env=env)

    stage("VERIFY_ADAPTER_RUNTIME.py")
    weights.prepare(source, args.models_dir)
    if args.smoke:
        for model in MODELS:
            stage("src/probe.py", model)
        print("Both five-step device checks passed. The full study was not run.")
        return
    for name in ("technical", "calibrate"):
        for model in MODELS:
            stage("src/run.py", name, "--model", model)
    lock = net / "calibration_lock.json"
    if not (net / "evidence/calibration_verified.json").exists():
        if lock.exists() and not any(
            (net / "results" / m / "test").exists() for m in MODELS
        ):
            lock.rename(net / "calibration_lock.interrupted.json")
        stage("src/lock_calibration.py")
    assert read(net / "evidence/calibration_verified.json")[
        "lock_sha256"
    ] == release.sha(lock)
    stage("VERIFY_CALIBRATION_RAW.py")
    for model in MODELS:
        stage("src/run.py", "sample", "--model", model)
        stage("src/score.py", "--model", model)
    for f in ("src/analyze.py", "src/verify_results.py", "charts.py"):
        stage(f)
    cpu = runtime_env(args.models_dir, "cpu")
    cpu["OLD"] = str(net)
    for task in (
        "design",
        "check_grid",
        "archive_ref",
        "reuse_cpu",
        "analyze",
        "sensitivity",
    ):
        call(python, reuse / (task + ".py"), cwd=reuse, env=cpu)
    analysis = read(net / "results/analysis.json")
    checked = read(net / "evidence/results_verified.json")
    counts = read(reuse / "verified.json")
    assert (
        checked["passed"]
        and checked["checked_cases"] == 960
        and analysis["logical_rows"] == 26016
    )
    assert counts["trajectories"] == 576 and counts["calls"] == 9984
    write(
        out / "FULL_RESULTS.json",
        dict(
            passed=True,
            device=device,
            source="fresh local inference",
            cross_gpu_replay=False,
            cases=analysis["cases"],
            method_rows=analysis["logical_rows"],
            main_sha256=release.sha(net / "results/paired.csv"),
            reuse_sha256=release.sha(reuse / "contrasts.csv"),
            reuse_trajectories=counts["trajectories"],
            protocol_sha256=release.sha(net / "protocol.json"),
        ),
    )
    print("Fresh local study completed.", out)


def start(args):
    if args.plan:
        print(
            "Fresh generation uses the published solver and inputs, about 19.6 GB of verified weights,",
            "960 paired cases, 26,016 method rows, new LPIPS measurements and 576 reuse endpoints.",
        )
        if args.mode == "full":
            print(
                f"Local device selection: {args.device}. No account, job scheduler or second GPU needed.",
            )
            print(
                "Smoke runs use the same model download and five solver calls per model plus two replay calls."
            )
        else:
            print(
                "Optional Slurm path with two RTX 3080 Ti GPUs, Linux x86_64, Python 3.11.17 and CUDA 11.8."
            )
        return
    if args.mode == "cluster":
        from .cluster import submit

        return submit(args)
    if args.output.exists() and not args.resume:
        raise SystemExit(
            "Use --resume for the same local run or choose a new --output."
        )
    if args.resume and not args.output.exists():
        raise SystemExit(
            "No existing run. Remove --resume to start a fresh calculation."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    # The output lock is released by the OS even after an interruption.
    if os.name == "posix":
        import fcntl

        guard = (args.output / ".active").open("a")
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not args.smoke:
        ode = args.output / "ode"
        if not ode.exists():
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                run = Path(tmp) / "scalar"
                call(
                    sys.executable,
                    ROOT / "reproduce_v3.py",
                    "--ode-only",
                    "--output",
                    run,
                )
                (run / "ode").rename(ode)
        assert read(ode / "REFERENCE_COMPARISON.json")["passed"]
    fresh(args)
