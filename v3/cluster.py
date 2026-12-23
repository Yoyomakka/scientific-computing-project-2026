"""Optional Slurm deployment for the original two-GPU validation protocol."""

import json
import platform
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import archive_v2 as release

from . import weights
from .generate import ROOT, call, copy_reuse, read, unpack, write


def wheels(source, cache):
    # Fetch the two Linux wheel archives and the manifest, without importing
    # any measured outcomes into the fresh campaign.
    records = read(ROOT / "RELEASE_MANIFEST.json")["assets"]
    (index,) = [r for r in records if r["name"] == "summary-and-verification.zip"]
    base = source / "reproduction/complete_flow_v1"
    directory = base / "wheelhouse"
    directory.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(release.fetch(index, cache)) as z:
        meta = json.loads(
            z.read("reproduction/complete_flow_v1/wheelhouse_manifest.json")
        )
    assert meta["requirements_sha256"] == release.sha(
        source / "requirements-gpu-observed.lock"
    )
    seen = set()
    for record in records:
        if record["role"] != "wheels":
            continue
        with zipfile.ZipFile(release.fetch(record, cache)) as archive:
            for item in archive.infolist():
                f = release.relative_path(item.filename)
                assert f.parent == Path("reproduction/complete_flow_v1/wheelhouse")
                assert (
                    f.suffix == ".whl"
                    and f.name in meta["files"]
                    and f.name not in seen
                )
                target = directory / f.name
                with archive.open(item) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                assert release.sha(target) == meta["files"][f.name]["sha256"]
                seen.add(f.name)
    assert seen == set(meta["files"])
    write(base / "wheelhouse_manifest.json", meta)


def queue_reuse(args, python, campaign, reuse):
    # Depend on the verified main experiment and derive the grids from its
    # *new* calibration. No results from the previous campaign are copied.
    manifest = read(campaign / "evidence/submissions.json")
    parent = manifest["package"]["job_id"]
    jobs = {}
    hf, torch, _ = weights.paths(args.models_dir)
    env = {
        "OLD": campaign,
        "HUGGINGFACE_HUB_CACHE": hf / "hub",
        "HF_HOME": hf,
        "TORCH_HOME": torch,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    header = (
        "set -eu\n"
        + "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in env.items())
        + "\n"
    )
    for name, files in [
        ("prepare", ["design", "check_grid", "archive_ref"]),
        ("solve", ["reuse_cpu"]),
        ("summarize", ["analyze", "sensitivity"]),
    ]:
        script = header
        options = []
        if name == "solve":
            script += 'export REUSE_SHARDS=16 REUSE_RANK="$SLURM_ARRAY_TASK_ID"\n'
            options = ["--array=0-15%16"]
        script += "\n".join(shlex.join([str(python), f + ".py"]) for f in files)
        command = [
            "sbatch",
            "--parsable",
            "--account=" + args.account,
            "--partition=" + args.cpu_partition,
            "--dependency=afterok:" + str(parent),
            "--job-name=grid-" + name,
            "--cpus-per-task=8",
            "--mem=42G",
            "--time=04:00:00",
            *options,
            "--wrap",
            script,
        ]
        result = subprocess.run(
            command, cwd=reuse, capture_output=True, text=True, check=True
        )
        parent = result.stdout.strip().split(";")[0]
        assert parent.isdecimal()
        jobs[name] = parent
        write(reuse / "submissions.json", jobs)
    print("Submitted reuse jobs", jobs)


def submit(args):
    if not args.submit:
        raise SystemExit(
            "Cluster mode requires --submit. No job was sent. Use full for local generation."
        )
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("The cluster workflow needs a Linux x86_64 submission host.")
    for key in ["account", "gpu_partition", "cpu_partition", "gres"]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", getattr(args, key) or ""):
            raise SystemExit(
                "Supply --account, --gpu-partition, --cpu-partition and a valid --gres label."
            )
    if not all(shutil.which(c) for c in ("sbatch", "scontrol", "sacct")):
        raise SystemExit(
            "Slurm commands unavailable. Choose full for local generation."
        )
    exe = shutil.which(args.gpu_python or "python3.11")
    if not exe:
        raise SystemExit(
            "Supply --gpu-python pointing to Python 3.11.17 on the shared filesystem."
        )
    base = Path(exe).absolute()
    call(base, "-c", "import sys; assert sys.version_info[:3]==(3,11,17)")
    if args.output.exists():
        raise SystemExit(
            "Choose a new --output directory. Inspect any existing jobs before resubmitting."
        )
    args.output.mkdir(parents=True)
    source = unpack(args)
    wheels(source, args.cache)
    hf, torch, vae = weights.paths(args.models_dir)
    weights.prepare(source, args.models_dir)
    env = args.output / "cuda_env"
    call(base, "-m", "venv", "--copies", env)
    py = env / "bin/python"
    index = source / "reproduction/complete_flow_v1/wheelhouse"
    pip = [py, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", index]
    call(*pip, "pip==26.2.1", "setuptools==65.5.1", "wheel==0.47.0")
    call(*pip, "-r", source / "requirements-gpu-observed.lock")
    call(py, "-m", "pip", "check")
    campaign = args.output / "diffusion"
    call(
        py,
        source / "PREPARE_REPLICA_PORTABLE.py",
        "--destination",
        campaign,
        "--account",
        args.account,
        "--gpu-partition",
        args.gpu_partition,
        "--gpu-gres-type",
        args.gres,
        "--python",
        py,
        "--hf-home",
        hf,
        "--torch-home",
        torch,
        "--sdxl-vae",
        vae,
    )
    call(
        sys.executable,
        ROOT / "reproduce_v3.py",
        "--ode-only",
        "--output",
        args.output / "ode",
    )
    reuse = args.output / "grid_reuse"
    copy_reuse(reuse)
    call(
        py,
        campaign / "RUN_FULL_REPRODUCTION.py",
        "--cpu-partition",
        args.cpu_partition,
        cwd=campaign,
    )
    queue_reuse(args, py, campaign, reuse)
    print(
        "Jobs submitted. Completion requires successful Slurm execution. See",
        campaign / "evidence/submissions.json",
    )
