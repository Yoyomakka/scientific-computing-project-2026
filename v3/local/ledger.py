"""Append-only per-attempt call accounting for a single local experiment."""

import json
import os
import time
from pathlib import Path

from common import sha, write


class Ledger:
    def __init__(self, root, protocol):
        self.root = Path(root)
        self.worker = f"local_{os.environ['TIME_GRIDS_DEVICE']}_{time.time_ns()}"
        self.max_calls = protocol["resource_guards"]["guided_forwards"]
        self.folder = self.root / "evidence/local"
        self.folder.mkdir(exist_ok=True, parents=True)
        self.calls = self.folder / "calls.jsonl"
        self.reserved = 0
        if self.calls.exists():
            with self.calls.open() as f:
                for line in f:
                    self.reserved += int(json.loads(line).get("reserved", 0))

    def start(self, stage):
        self.job = dict(
            worker=self.worker,
            stage=stage,
            started=time.time(),
            protocol_sha256=sha(self.root / "protocol.json"),
        )
        write(self.folder / (self.worker + ".json"), self.job)

    def guard(self):
        if self.reserved > self.max_calls:
            raise RuntimeError("The cumulative forward budget has been exceeded")

    def record(self, **record):
        with self.calls.open("a") as f:
            f.write(
                json.dumps(dict(worker=self.worker, time=time.time(), **record)) + "\n"
            )

    def reserve(self, key, calls):
        self.reserved += calls
        self.guard()
        self.record(key=key, reserved=calls)

    def finish(self, key, actual):
        self.record(key=key, completed=actual)

    def end(self, status):
        self.job.update(
            ended=time.time(), status=status, cumulative_reserved=self.reserved
        )
        write(self.folder / (self.worker + ".json"), self.job)
