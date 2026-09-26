"""Durable, single-writer state and explicit resource accounting."""

from contextlib import contextmanager
import fcntl
import time
from pathlib import Path
from ..environment.kernels.common import (
    digest,
    load,
    write,
)


@contextmanager
def run_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Budget:
    def __init__(self, path, limits):
        self.path = Path(path)
        if any(type(v) is not int or v < 0 for v in limits.values()):
            raise ValueError("Budget limits must be nonnegative integers")
        self.data = (
            load(path) if self.path.exists() else {"limits": limits, "entries": {}}
        )
        if self.data["limits"] != limits:
            raise ValueError("Frozen budget changed")
        write(self.path, self.data)

    def reserve(self, key, kind, request):
        entries = self.data["entries"]
        if key in entries:
            raise ValueError("Duplicate or ambiguous operation: " + key)
        if kind not in self.data["limits"]:
            raise ValueError("Unbudgeted operation: " + kind)
        used = sum(e["kind"] == kind for e in entries.values())
        if used >= self.data["limits"][kind]:
            raise ValueError("Budget exhausted: " + kind)
        entries[key] = {
            "kind": kind,
            "status": "intent",
            "request_hash": digest(request),
            "started_at": time.time(),
        }
        write(self.path, self.data)

    def finish(self, key, result, status="complete"):
        entry = self.data["entries"][key]
        if entry["status"] != "intent":
            raise ValueError("Operation already completed")
        entry.update(
            status=status, result=result, elapsed_s=time.time() - entry["started_at"]
        )
        write(self.path, self.data)

    def counts(self):
        return {
            k: sum(e["kind"] == k for e in self.data["entries"].values())
            for k in self.data["limits"]
        }

    def usage(self):
        roles = {}
        for key, entry in self.data["entries"].items():
            if entry["kind"] != "model_calls":
                continue
            role = key.split("/")[1]
            stats = roles.setdefault(
                role,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "unknown_usage_calls": 0,
                },
            )
            stats["calls"] += 1
            usage = entry.get("result", {}).get("usage")
            if not isinstance(usage, dict):
                stats["unknown_usage_calls"] += 1
                continue
            for source, dest in (
                ("input", "input_tokens"),
                ("output", "output_tokens"),
                ("cacheRead", "cache_read_tokens"),
                ("cacheWrite", "cache_write_tokens"),
            ):
                stats[dest] += usage.get(source, 0)
        return roles
