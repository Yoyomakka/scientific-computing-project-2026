"""Resume public model downloads, then verify every file against MODEL_ASSETS.json."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get(target, spec):
    url = spec["url"]
    if not url.startswith(("https://huggingface.co/", "https://download.pytorch.org/")):
        raise ValueError("Unexpected model host")
    expected = spec["bytes"]
    if target.exists():
        if target.stat().st_size != expected or digest(target) != spec["sha256"]:
            raise ValueError(f"Unexpected file in model cache: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    for trial in range(4):
        size = temp.stat().st_size if temp.exists() else 0
        if size == expected:
            break
        if size > expected:
            raise ValueError(f"Unexpected partial file: {temp}")
        headers = {"User-Agent": "TimeGrids/3.1", "Accept-Encoding": "identity"}
        if size:
            headers["Range"] = f"bytes={size}-"
        print(f"Downloading {target.name} from byte {size} of {expected}", flush=True)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=120
            ) as src:
                if src.status == 206:
                    if not src.headers.get("Content-Range", "").startswith(
                        f"bytes {size}-"
                    ):
                        raise ValueError("Unexpected model byte range")
                elif src.status == 200:
                    size = 0
                else:
                    raise ValueError(f"Unexpected HTTP response {src.status}")
                with temp.open("ab" if size else "wb") as out:
                    shutil.copyfileobj(src, out, 4 * 1024 * 1024)
            if temp.stat().st_size == expected:
                break
        except (OSError, IncompleteRead, urllib.error.URLError) as e:
            if trial == 3:
                raise RuntimeError(
                    f"Could not download {target.name}. Retry with the same cache."
                ) from e
            time.sleep(2**trial)
    if temp.stat().st_size != expected or digest(temp) != spec["sha256"]:
        raise ValueError(
            f"Model checksum mismatch. Check the partial download at {temp}"
        )
    temp.replace(target)


def paths(base):
    return [base / name for name in ("hf", "torch", "sdxl_vae")]


def prepare(source, base):
    hf, torch, vae = paths(base)
    manifest = json.loads((source / "MODEL_ASSETS.json").read_text())
    files = []
    for group in manifest["models"].values():
        folder = (
            hf
            / "hub"
            / ("models--" + group["id"].replace("/", "--"))
            / "snapshots"
            / group["revision"]
        )
        for name, spec in group["files"].items():
            files.append((folder / name, spec))
    for name, spec in manifest["sdxl_vae"].items():
        files.append((vae / name, spec))
    files.append(
        (torch / "hub/checkpoints/alexnet-owt-7be5be79.pth", manifest["alexnet"])
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(get, dst, spec) for dst, spec in files]
        for job in jobs:
            job.result()
    subprocess.run(
        [
            sys.executable,
            source / "GET_MODEL_ASSETS.py",
            "--verify-only",
            "--hf-home",
            hf,
            "--torch-home",
            torch,
            "--sdxl-vae",
            vae,
        ],
        check=True,
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
