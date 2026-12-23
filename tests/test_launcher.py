"""Offline checks for the public launcher. No large downloads or model imports."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import archive_v2
from v3 import weights
from v3.generate import choose_device, runtime_env

ENTRY = Path(__file__).resolve().parents[1] / "RUNME.py"


class Launcher(unittest.TestCase):
    def run_cli(self, *argv):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-B", ENTRY, *argv],
                cwd=folder,
                check=False,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(list(Path(folder).iterdir()), [])
            return result

    def test_default_is_seven_page_replay(self):
        default = self.run_cli("--plan")
        explicit = self.run_cli("quick", "--plan")
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(default.stdout, explicit.stdout)
        self.assertIn("10 figures and 2 tables", default.stdout)

    def test_frozen_archive_code_still_matches(self):
        manifest = json.loads((ENTRY.parent / "RELEASE_MANIFEST.json").read_text())
        self.assertEqual(
            archive_v2.sha(archive_v2.__file__), manifest["wrapper_sha256"]
        )

    def test_default_pins_include_scalar_lock(self):
        pins = (ENTRY.parent / "requirements.txt").read_text().splitlines()
        scalar = (ENTRY.parent / "requirements-scalar.lock").read_text().splitlines()
        self.assertFalse(set(scalar) - set(pins))
        self.assertTrue(any(line.startswith("typst==") for line in pins))

    def test_plans_do_no_work(self):
        for mode in ("full", "quick", "raw", "ode", "cluster"):
            with self.subTest(mode=mode):
                result = self.run_cli(mode, "--plan")
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_job_submission_is_explicit(self):
        for args in (
            ("cluster",),
            ("cluster", "--sub"),
            ("full", "--submit"),
            ("quick", "--smoke"),
        ):
            self.assertNotEqual(self.run_cli(*args).returncode, 0)

    def test_local_fallback(self):
        with patch("subprocess.check_output", return_value="cpu\n"):
            self.assertEqual(choose_device(sys.executable, "auto"), "cpu")
            with self.assertRaises(SystemExit):
                choose_device(sys.executable, "cuda")
        with patch("subprocess.check_output", return_value="cuda\n"):
            self.assertEqual(choose_device(sys.executable, "auto"), "cuda")
            self.assertEqual(choose_device(sys.executable, "cpu"), "cpu")
        with patch.dict("os.environ", REUSE_RANK="3", REUSE_SHARDS="4"):
            env = runtime_env(Path("models"), "cpu")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertNotIn("REUSE_RANK", env)
            self.assertNotIn("REUSE_SHARDS", env)

    def test_weight_download_restarts_and_verifies(self):
        data = b"example weights"
        record = {
            "url": "https://huggingface.co/example",
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "weights.bin"
            partial = Path(folder) / "weights.bin.part"
            for status in (200, 206):
                partial.write_bytes(data[:3])
                response = io.BytesIO(data[3:] if status == 206 else data)
                response.status = status
                response.headers = {
                    "Content-Range": f"bytes 3-{len(data) - 1}/{len(data)}"
                }
                with patch("urllib.request.urlopen", return_value=response) as request:
                    weights.get(target, record)
                    self.assertEqual(
                        request.call_args.args[0].get_header("Range"), "bytes=3-"
                    )
                    self.assertEqual(target.read_bytes(), data)
                    weights.get(target, record)
                    request.assert_called_once()
                    target.write_bytes(data[::-1])
                    with self.assertRaises(ValueError):
                        weights.get(target, record)
                target.unlink()


if __name__ == "__main__":
    unittest.main()
